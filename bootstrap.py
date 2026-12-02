"""Rebuild the pinned Windows runtime from public upstream artifacts."""

from pathlib import Path, PurePosixPath
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
DOWNLOADS = ROOT / "downloads"
PYTHON = ROOT / "python-nuget/tools/python.exe"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_lock(filename):
    return json.loads((ROOT / "locks" / filename).read_text(encoding="utf-8"))


def obtain(entry):
    path = DOWNLOADS / entry["name"]
    if path.is_file() and path.stat().st_size == entry["bytes"] and digest(path) == entry["sha256"]:
        return path
    if path.exists():
        raise RuntimeError(f"Checksum mismatch in {path}. Move it aside before retrying.")
    print(f"Downloading {entry['name']}", flush=True)
    part = path.with_suffix(path.suffix + ".downloading")
    request = urllib.request.Request(entry["url"], headers={"User-Agent": "Silex runtime installer"})
    with urllib.request.urlopen(request, timeout=120) as response, part.open("wb") as output:
        shutil.copyfileobj(response, output, length=8 << 20)
    if part.stat().st_size != entry["bytes"] or digest(part) != entry["sha256"]:
        raise RuntimeError(f"Downloaded file failed verification: {part.name}")
    part.replace(path)
    return path


def extract(path, package):
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            if member.is_dir():
                continue
            parts = PurePosixPath(member.filename).parts
            if not parts or any(p in ("..", "/") or ":" in p or "\\" in p for p in parts):
                raise ValueError(f"Unexpected zip path: {member.filename}")
            if package["kind"] == "kernels":
                if parts[1:3] != ("kernels", "cubins-sm120-s1"):
                    continue
                destination = ROOT / "sources" / Path(*parts)
            elif package["kind"] == "cuda":
                remainder = parts[1:]
                if not remainder:
                    continue
                destination = ROOT / "cuda-13.2.1" / Path(*remainder)
                if len(remainder) == 1 and "license" in remainder[0].lower():
                    destination = (ROOT / "cuda-13.2.1/licenses" / package["target"] / remainder[0])
            else:
                destination = ROOT / package["target"] / Path(*parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                with archive.open(member) as source:
                    if digest(destination) == hashlib.file_digest(source, "sha256").hexdigest():
                        continue
                raise FileExistsError(f"Existing file conflicts with archive: {destination}")
            pending = destination.with_suffix(destination.suffix + ".extracting")
            with archive.open(member) as source, pending.open("wb") as output:
                shutil.copyfileobj(source, output, length=1 << 20)
            pending.replace(destination)


def apply_overlay():
    staged = []
    for entry in read_lock("engine-overlay.json"):
        target = ROOT / entry["path"]
        source = ROOT / "engine-overlay" / entry["path"]
        current = digest(target) if target.is_file() else None
        if digest(source) != entry["after"]:
            raise RuntimeError(f"Overlay hash mismatch: {source}")
        if current == entry["after"]:
            continue
        if current != entry["before"]:
            raise RuntimeError(f"The installed wheel has the wrong base file: {target}")
        staged.append((source, target))
    for source, target in staged:
        target.parent.mkdir(parents=True, exist_ok=True)
        pending = target.with_suffix(target.suffix + ".installing")
        shutil.copyfile(source, pending)
        pending.replace(target)
    print(f"Verified the Windows engine overlay ({len(staged)} files applied)", flush=True)


def install(preloaded_only):
    DOWNLOADS.mkdir(exist_ok=True)
    packages = read_lock("runtime-assets.json")
    wheels = []
    for package in packages:
        if preloaded_only and not (DOWNLOADS / package["name"]).is_file():
            raise FileNotFoundError(f"Preloaded asset is missing: {package['name']}")
        path = obtain(package)
        if package["kind"] == "wheel":
            wheels.append(str(path))
        else:
            extract(path, package)
    toolkit = ROOT / "cuda-13.2.1/include"
    for name in ("cub", "cuda", "thrust"):
        if not (toolkit / name).is_dir():
            shutil.copytree(toolkit / "cccl" / name, toolkit / name)
    if subprocess.run([str(PYTHON), "-m", "pip", "--version"], check=False).returncode:
        subprocess.run([str(PYTHON), "-m", "ensurepip"], check=True)
    subprocess.run([str(PYTHON), "-m", "pip", "install", "--no-deps", *wheels], check=True)
    for target in ("base", "tilelang-deps", "quack-deps", "cute-deps", "xgrammar-021"):
        location = [] if target == "base" else ["--target", str(ROOT / target)]
        subprocess.run([str(PYTHON), "-m", "pip", "install", "--no-deps", *location,
                        "-r", str(ROOT / "locks" / f"{target}.txt")], check=True)
    apply_overlay()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overlay-only", action="store_true", help="Use existing pinned wheels and Python packages")
    parser.add_argument("--preloaded-assets", action="store_true", help="Read locked archives from downloads/")
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("This runtime targets native Windows x64.")
    if args.overlay_only:
        apply_overlay()
    else:
        install(args.preloaded_assets)
