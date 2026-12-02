"""Preflight the verified deployment and manage only the engine started here."""

import datetime as dt
from contextlib import contextmanager
import json
import msvcrt
import os
from pathlib import Path
import socket
import subprocess
import time
import urllib.request
from typing import Literal

import psutil
from pydantic import BaseModel, Field, model_validator

import checkpoint as stage

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs"
PROFILES = {"full-ssd"}
LOOPBACK = "127.0.0.1"
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


@contextmanager
def exclusive_engine():
    file = (LOGS / "managed-engine.lock").open("a+b")
    file.seek(0)
    try:
        try:
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise RuntimeError("另一个 MoET 测试或启动器已占用运行锁") from error
        yield
    finally:
        file.close()


class Settings(BaseModel):
    profile: str = "full-ssd"
    port: int = Field(default=8154, ge=1024, le=65535)
    context: int = -1
    gpu_fraction: float = Field(default=0.935, ge=0.88, le=0.95)
    batch_tokens: int = Field(default=512, ge=256, le=2048)
    kv_mib: int = Field(default=640, ge=256, le=6144)
    kv_dtype: Literal["fp8", "fp8_ds_mla"] = "fp8"
    mtp: int = Field(default=2, ge=0, le=2)
    auto_tune: bool = False
    expert_monitor: bool = False

    @model_validator(mode="after")
    def validate_launch(self):
        if self.profile not in PROFILES:
            raise ValueError("未知数据配置")
        if self.context != -1 and not 4096 <= self.context <= 1048576:
            raise ValueError("上下文须为 -1（自动）或 4096–1048576")
        if self.batch_tokens % 256:
            raise ValueError("预填充批次须为 256 的整数倍")
        return self


def reserve_port(port=0):
    sock = socket.socket()
    try:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        sock.bind((LOOPBACK, port))
        sock.listen()
        return sock
    except OSError:
        sock.close()
        raise


def gpu_info():
    fields = "index,pci.bus_id,memory.total,memory.used,memory.free,temperature.gpu,utilization.gpu"
    command = ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"]
    try:
        line = subprocess.check_output(command, text=True, timeout=8, creationflags=subprocess.CREATE_NO_WINDOW)
    except subprocess.SubprocessError as error:
        raise RuntimeError("nvidia-smi 暂时无法读取 GPU 资源") from error
    rows = [tuple(part.strip() for part in row.split(",")) for row in line.splitlines() if row]
    if len(rows) != 1:
        raise RuntimeError("此已验证配置要求 nvidia-smi 只列出一张 NVIDIA 显卡")
    index, pci, total, used, free, temp, utilization = rows[0]
    return dict(index=int(index), pci=pci, total_mib=int(total), used_mib=int(used),
                free_mib=int(free), temp_c=int(temp), utilization_pct=int(utilization))


def resource_snapshot(running=None):
    gpu = gpu_info()
    ram = psutil.virtual_memory()
    own = None if running else 0
    if running and running.is_alive():
        pids = ",".join(str(process.pid) for process in running.members())
        if pids:
            shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
            try:
                data = json.loads(subprocess.check_output(
                    [str(shell), "-NoProfile", "-NonInteractive", "-File", str(ROOT / "gpu_usage.ps1"),
                     "-PidList", pids], timeout=6, creationflags=subprocess.CREATE_NO_WINDOW))
                if data["processes"]:
                    own = round(sum(row["value"] for row in data["processes"]) / 2**20)
            except (OSError, subprocess.SubprocessError, ValueError, KeyError):
                pass
    other = max(0, gpu["used_mib"] - own) if own is not None else None
    return {"gpu": gpu, "own_mib": own, "other_mib": other, "ram_used": ram.total - ram.available,
            "ram_total": ram.total, "ram_available": ram.available, "sampled_at": time.monotonic()}


def preflight(settings, running=None, *, files_only=False, preparing=False):
    model = stage.preflight(preparing=preparing)
    if settings.mtp and not model.mtp_shard:
        raise RuntimeError("0731 uses DSpark. The experimental Windows profile requires MTP 0.")
    if files_only:
        return model
    gpu = gpu_info()
    required = int(gpu["total_mib"] * settings.gpu_fraction + 256)
    estimated_free = gpu["free_mib"]
    ram = psutil.virtual_memory()
    if running and running.is_alive():
        estimated_free += max(0, running.before_gpu["free_mib"] - gpu["free_mib"])
    if estimated_free < required:
        raise RuntimeError(f"预检可用显存 {estimated_free} MiB，启动需要至少 {required} MiB")
    if gpu["temp_c"] >= 88 or ram.available < 8 << 30:
        raise RuntimeError("GPU 温度或可用内存已触发保护限制")
    return model


class Engine:
    def __init__(self, settings, tag=None, preparing=False):
        self.settings = settings
        self.preparing = preparing
        self.tag = tag or dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        self.log = LOGS / f"{self.tag}.stdout.log"
        self.err = LOGS / f"{self.tag}.stderr.log"
        self.fp4_log = LOGS / f"{self.tag}.fp4.jsonl"
        self.expert_dir = LOGS / f"{self.tag}.experts"
        self.probe_id = f"moet-autotune-{self.tag}"
        self.started = None
        self.process = None
        self.port = None
        self.model = None
        self._creation = None
        self._known = {}

    def start(self):
        model = preflight(self.settings, preparing=self.preparing)
        self.checkpoint = model
        self.before_gpu = gpu_info()
        self.before_ram = psutil.virtual_memory()
        with reserve_port() as handle:
            self.port = handle.getsockname()[1]
        env = os.environ.copy()
        env.update(MOET_ENGINE_MODEL=str(model.path), MOET_ENGINE_PACK=str(model.pack),
                   MOET_ENGINE_BASE=str(ROOT), MOET_ENGINE_CACHE_ID=model.identity,
                   MOET_ENGINE_ID="deepseek-v4-flash-" + model.variant,
                   MOET_ENGINE_PLANES=str(model.planes), MOET_FP4_STATS=str(self.fp4_log),
                   MOET_ENGINE_CACHE_BUILD="1" if self.preparing else "0")
        env.pop("VLLM_MOET_LOCAL_MTP_SHARD", None)
        if model.mtp_shard:
            env["VLLM_MOET_LOCAL_MTP_SHARD"] = model.mtp_shard
        env.pop("MOET_EXPERT_DIR", None)
        if self.settings.expert_monitor:
            self.expert_dir.mkdir()
            env.update(MOET_EXPERT_DIR=str(self.expert_dir), MOET_PROBE_ID=self.probe_id,
                       VLLM_MOE_W2_DELTA_DUMP=str(self.expert_dir / "residency.json"))
        power_shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        script = ROOT / "Start-Engine.ps1"
        argv = [str(power_shell), "-NoLogo", "-NoProfile", "-NonInteractive", "-File",
                str(script), "-Port", str(self.port), "-Context", str(self.settings.context),
                "-GpuFraction", str(self.settings.gpu_fraction), "-BatchTokens",
                str(self.settings.batch_tokens), "-KvCacheMiB", str(self.settings.kv_mib),
                "-KvCacheDtype", self.settings.kv_dtype,
                "-Mtp", str(self.settings.mtp), "-LogTag", self.tag,
                "-DisableFlashInferAutotune"]
        self.started = time.time()
        with (LOGS / f"{self.tag}.bootstrap.log").open("ab") as boot:
            self.process = subprocess.Popen(argv, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                            stdout=boot, stderr=boot, creationflags=subprocess.CREATE_NO_WINDOW)
        self._creation = psutil.Process(self.process.pid).create_time()
        return self

    def is_alive(self):
        return self.process is not None and self.process.poll() is None

    def members(self):
        if self.is_alive():
            try:
                root = psutil.Process(self.process.pid)
                if root.create_time() == self._creation:
                    self._known.update({p.pid: p for p in [root, *root.children(recursive=True)]})
            except psutil.NoSuchProcess:
                pass
        return [p for p in self._known.values() if p.is_running()]

    def ready(self):
        if not self.is_alive():
            raise RuntimeError(f"引擎已退出，退出码 {self.process.returncode}；日志 {self.err}")
        if self.err.is_file():
            with self.err.open("rb") as stream:
                stream.seek(max(0, self.err.stat().st_size - 4096))
                tail = stream.read()
            if b"RuntimeError: Did not receive response from front-end process" in tail:
                raise RuntimeError(f"引擎启动握手失败，详见 {self.err}")
            for line in tail.decode("utf-8", errors="replace").splitlines():
                if "ValueError: To serve at least one request with the model's max seq len" in line:
                    detail = line.split("ValueError: ", 1)[1].split(" Try increasing", 1)[0]
                    raise RuntimeError(f"KV 缓存不足。{detail} 日志 {self.err}")
                if "RuntimeError: moe_w2 RESIDENT planes do not fit" in line:
                    raise RuntimeError(f"W2 权重显存预算不足，详见 {self.err}")
        try:
            with HTTP.open(f"http://{LOOPBACK}:{self.port}/v1/models", timeout=2) as reply:
                model = json.load(reply)["data"][0]
        except (OSError, ValueError, KeyError, IndexError):
            return False
        if model["id"] != ("deepseek-v4-flash-" + self.checkpoint.variant) or Path(model["root"]) != self.checkpoint.path:
            raise RuntimeError(f"端口 {self.port} 返回了不匹配的模型")
        self.model = model
        return True

    def stop(self):
        members = self.members()
        if members:
            for proc in reversed(members):
                try:
                    proc.kill()
                except psutil.NoSuchProcess:
                    continue
            _, alive = psutil.wait_procs(members, timeout=12)
            if alive:
                raise RuntimeError(f"引擎进程未退出: {[p.pid for p in alive]}")
        if self.process:
            self.process.wait(timeout=10)
        self.model = None

    def progress(self):
        for path in (self.log, self.err, LOGS / f"{self.tag}.bootstrap.log"):
            if path.is_file() and path.stat().st_size:
                with path.open("rb") as stream:
                    stream.seek(max(0, path.stat().st_size - 4096))
                    content = stream.read().decode("utf-8", "replace")
                lines = [line.strip() for line in content.splitlines() if line.strip()]
                if lines:
                    return lines[-1][-420:]
        return "等待引擎日志"
