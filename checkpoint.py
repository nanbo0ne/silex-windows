"""Verify official Safetensors and build local W2 / FP4 caches on NTFS."""

import argparse
from dataclasses import dataclass
import ctypes
import hashlib
import json
from pathlib import Path
import shutil
import time

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs"
LOCAL = ROOT / "model-local.json"
RESERVE = 35 << 30
VARIANTS = ("preview", "0731")
PARTS = {"fp13": 2 << 30, "fp2": 1 << 30, "planes13": 1 << 30,
         "planes2": 512 << 20, "sc13": 128 << 20, "sc2": 64 << 20}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    new = path.with_suffix(path.suffix + ".writing")
    new.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    new.replace(path)


def active_variant():
    return read(LOCAL)["variant"] if LOCAL.is_file() else "preview"


def served_id():
    return "deepseek-v4-flash-" + active_variant()


@dataclass(frozen=True)
class Checkpoint:
    variant: str
    path: Path
    identity: str
    mtp_shard: str | None

    @property
    def pack(self):
        return ROOT / "cache" / self.variant / self.identity[:16] / "fp4-store"

    @property
    def planes(self):
        return self.pack.parent / "w2-planes"

    @property
    def receipt(self):
        return self.pack.parent / "ready.json"


def verifier(spec):
    if spec.get("sha256"):
        return hashlib.sha256(), spec["sha256"]
    return hashlib.sha1(f"blob {spec['size']}\0".encode()), spec["git_blob"]


def register(variant, source):
    lock = read(ROOT / "locks" / f"{variant}.json")
    source = source.resolve(strict=True)
    index = read(source / "model.safetensors.index.json")["weight_map"]
    names = {name for name in lock["files"] if name.endswith(".safetensors")}
    if not set(index.values()) <= names:
        raise RuntimeError("The index references shards outside the pinned checkpoint.")
    config = read(source / "config.json")
    if (config.get("model_type"), config.get("num_hidden_layers")) != ("deepseek_v4", 43):
        raise RuntimeError("Expected the 43-layer DeepSeek V4 Flash architecture.")
    if variant == "0731" and not config.get("dspark_block_size"):
        raise RuntimeError("0731 checkpoint did not advertise DSpark.")
    signatures = {}
    fingerprint = hashlib.sha256(lock["revision"].encode())
    for name, spec in sorted(lock["files"].items()):
        if Path(name).name != name:
            raise ValueError(f"Unsafe checkpoint path: {name}")
        file = source / name
        if not file.is_file() or file.stat().st_size != spec["size"]:
            raise RuntimeError(f"Checkpoint file missing or wrong size: {name}")
        print(f"Verifying {name}", flush=True)
        algo, expected = verifier(spec)
        before = file.stat()
        with file.open("rb") as handle:
            actual = hashlib.file_digest(handle, lambda: algo).hexdigest()
        after = file.stat()
        if actual != expected or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError(f"Checksum failed or input changed during verification: {name}")
        fingerprint.update(name.encode() + b"\0" + actual.encode())
        signatures[name] = [after.st_size, after.st_mtime_ns]
    write_json(LOCAL, {"variant": variant, "path": str(source), "identity": fingerprint.hexdigest(),
                       "mtp_shard": lock["mtp_shard"], "signatures": signatures})
    print(f"Registered {lock['repo']} at revision {lock['revision']}")


def loaded_checkpoint():
    if not LOCAL.is_file():
        raise RuntimeError("Register the local Safetensors with checkpoint.py register first.")
    config = read(LOCAL)
    source = Path(config["path"])
    for name, signature in config["signatures"].items():
        info = (source / name).stat()
        if [info.st_size, info.st_mtime_ns] != signature:
            raise RuntimeError(f"Checkpoint file changed. Re-register the checkpoint: {name}")
    return Checkpoint(config["variant"], source, config["identity"], config["mtp_shard"])


def cache_files(model):
    results = []
    for meta in model.planes.glob("v2/*/tp1-rank0/meta.json"):
        record = read(meta)
        if (record.get("ckpt_id"), record.get("version"), record.get("world"), record.get("rank"),
                record.get("zero_mode"), record.get("fp4_split")) != (model.identity, 2, 1, 0, "auto", False):
            continue
        files = [meta, *(meta.parent / f"layer{i}.{part}.bin" for i in range(43) for part in PARTS)]
        if all(path.is_file() and path.stat().st_size == PARTS[path.name.split(".")[1]]
               for path in files[1:]):
            results.append(files)
    packs = []
    for index in model.pack.glob("delta.v2.*.rank0of1.json"):
        meta = read(index)
        pack = index.with_suffix(".pack")
        layers = meta.get("layers", ())
        if (meta.get("ckpt_id") == model.identity and sorted(layers) == list(range(43))
                and pack.is_file() and pack.stat().st_size >= (132 << 30)):
            packs.append((index, pack))
    if len(results) != 1 or len(packs) != 1:
        raise RuntimeError("Waiting for 43 verified W2 layers and one complete FP4 pack.")
    return [*results[0], *packs[0]]


def cache_receipt(model):
    return {f.relative_to(ROOT).as_posix(): [f.stat().st_size, f.stat().st_mtime_ns]
            for f in cache_files(model)}


def preflight(preparing=False, verify_disk=True):
    model = loaded_checkpoint()
    if verify_disk:
        drive = ROOT.anchor
        fs = ctypes.create_unicode_buffer(32)
        if not ctypes.windll.kernel32.GetVolumeInformationW(drive, None, 0, None, None, None, fs, len(fs)):
            raise OSError(f"Cannot identify the Windows filesystem at {drive}")
        if fs.value.upper() != "NTFS":
            raise RuntimeError("Keep the runtime and its caches on a local NTFS SSD.")
        free = shutil.disk_usage(ROOT).free
        # Count only completed files in this checkpoint’s private cache directory.
        previous = sum(f.stat().st_size for f in model.pack.parent.rglob("*")
                       if f.is_file() and f.suffix in (".pack", ".bin"))
        required = RESERVE + (max(0, (336 << 30) - previous) if preparing else 0)
        if free < required:
            raise RuntimeError(f"The SSD requires {required / 2**30:.1f} GiB free for this step.")
    if not preparing and (not model.receipt.is_file() or read(model.receipt) != cache_receipt(model)):
        raise RuntimeError("Build and verify this checkpoint's caches with checkpoint.py build first.")
    return model


def build(timeout_minutes):
    import psutil
    from engine import Engine, Settings, exclusive_engine, gpu_info
    LOGS.mkdir(exist_ok=True)
    with exclusive_engine():
        model = preflight(preparing=True)
        model.pack.mkdir(parents=True, exist_ok=True)
        model.planes.mkdir(parents=True, exist_ok=True)
        engine = Engine(Settings(profile="full-ssd", context=8192, gpu_fraction=.905,
                                 kv_mib=640, mtp=0), preparing=True)
        deadline = time.monotonic() + timeout_minutes * 60
        try:
            engine.start()
            print(f"Converting the official checkpoint. Follow {engine.log}", flush=True)
            hot = low_ram = 0
            while time.monotonic() < deadline:
                try:
                    temperature = gpu_info()["temp_c"]
                    hot = hot + 1 if temperature >= 88 else 0
                except (OSError, RuntimeError, ValueError):
                    hot = 0
                low_ram = low_ram + 1 if psutil.virtual_memory().available < 8 << 30 else 0
                if hot >= 2 or low_ram >= 2:
                    raise RuntimeError("GPU reached 88°C or available system RAM fell below 8 GiB.")
                if engine.ready():
                    try:
                        receipt = cache_receipt(model)
                    except RuntimeError:
                        pass
                    else:
                        write_json(model.receipt, receipt)
                        print("W2 and FP4 caches verified. Restart the panel to use the selected checkpoint.")
                        return
                time.sleep(10)
            raise TimeoutError(f"Cache build timed out. Inspect {engine.err} before retrying.")
        finally:
            engine.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    select = commands.add_parser("register", help="Select and authenticate local model files")
    select.add_argument("variant", choices=VARIANTS)
    select.add_argument("path", type=Path)
    prepare = commands.add_parser("build", help="Convert once and verify local caches")
    prepare.add_argument("--timeout-minutes", type=int, default=180)
    commands.add_parser("verify", help="Verify the selected model and prepared caches")
    args = parser.parse_args()
    if args.command == "register":
        from engine import exclusive_engine
        LOGS.mkdir(exist_ok=True)
        with exclusive_engine():
            register(args.variant, args.path)
    elif args.command == "build":
        build(args.timeout_minutes)
    else:
        verified = preflight()
        print(f"{verified.variant}: {len(cache_files(verified))} cache files verified")
