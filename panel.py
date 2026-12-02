"""Loopback launcher and OpenAI-compatible sampling-default gateway."""

import argparse
import asyncio
from contextlib import asynccontextmanager, nullcontext
import hmac
import json
from pathlib import Path
import secrets
import struct
import time
import webbrowser

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
import httpx
from pydantic import BaseModel, Field
import psutil
import uvicorn

import autotune
from engine import Engine, LOGS, LOOPBACK, ROOT, Settings, exclusive_engine, gpu_info, preflight, reserve_port, resource_snapshot
from checkpoint import active_variant, served_id, write_json

MODEL_ID = served_id()
REASONING_MODELS = {f"{MODEL_ID}-{effort}": effort for effort in ("none", "low", "high", "max")}
REASONING_LABELS = {"none": "关闭思考", "low": "低 · 简单任务",
                    "high": "高 · 日常推理", "max": "最高 · 复杂问题"}


def audit(event, **data):
    try:
        with (LOGS / "panel-events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"time": time.time(), "event": event, **data}, ensure_ascii=False) + "\n")
    except OSError:
        pass


class Sampling(BaseModel):
    temperature: float = Field(default=0.7, ge=0, le=2)
    top_p: float = Field(default=0.95, gt=0, le=1)
    top_k: int = Field(default=-1, ge=-1)
    min_p: float = Field(default=0, ge=0, le=1)
    repetition_penalty: float = Field(default=1.0, gt=0, le=2)
    output_limit: int | None = Field(default=None, ge=1, le=1048576)
    seed: int | None = Field(default=None, ge=-(2**63), le=2**63-1)


def proxy_payload(body, defaults, chat):
    values = defaults.model_dump(exclude_none=True)
    limit = values.pop("output_limit", None)
    new = {**values, **body}
    selected = new.get("model")
    if isinstance(selected, str) and selected in REASONING_MODELS:
        if not chat:
            raise ValueError("思考档位需要 /v1/chat/completions")
        effort = REASONING_MODELS[selected]
        template = new.get("chat_template_kwargs")
        if template is not None and not isinstance(template, dict):
            raise ValueError("chat_template_kwargs 必须是 JSON object")
        new.update(model=MODEL_ID, reasoning_effort=effort, chat_template_kwargs={
            **(template or {}), "reasoning_effort": effort,
            "thinking": effort != "none", "enable_thinking": effort != "none",
        })
    if body.get("max_tokens") is None and body.get("max_completion_tokens") is None:
        new["max_completion_tokens" if chat else "max_tokens"] = limit
    return new


def reported_limit(payload):
    value = payload.get("max_completion_tokens")
    if value is None:
        value = payload.get("max_tokens")
    return value if type(value) is int else None


class GatewayServer(uvicorn.Server):
    def capture_signals(self):
        return nullcontext()


class Controller:
    def __init__(self, config_path=None):
        self.file = config_path or ROOT / "launcher-settings.json"
        saved = json.loads(self.file.read_text(encoding="utf-8")) if self.file.exists() else {}
        self.settings = Settings.model_validate({"context": 208192, "gpu_fraction": .905, "kv_mib": 1056} | saved.get("load", {}) | {"profile": "full-ssd"})
        if active_variant() == "0731":
            self.settings.mtp = 0
        self.sampling = Sampling.model_validate(saved.get("sampling", {}))
        self.engine = None
        self.gateway = self.gateway_task = None
        self.state = "stopped"
        self.error = ""
        self.task = None
        self.client = None
        self.active = 0
        self.changed = asyncio.Lock()
        self.live = {}
        self.panel_server = None
        self.available = False
        self.abort_start = False
        self.engine_lock = None
        self.verified_window = None
        self.tuning = None
        self.vram_pressure = False
        self.warning = ""

    def persist(self):
        write_json(self.file, {"load": self.settings.model_dump(), "sampling": self.sampling.model_dump()})

    def open_gateway(self, sock):
        old = self.gateway
        self.gateway = GatewayServer(uvicorn.Config(api(self), log_level="warning", access_log=False))
        self.gateway_task = asyncio.create_task(self.gateway.serve(sockets=[sock]))
        if old:
            old.should_exit = True

    async def apply(self, settings):
        async with self.changed:
            if self.task and not self.task.done():
                raise HTTPException(409, "正在执行上一次启动或重载")
            new_socket = None
            try:
                if self.gateway is None or settings.port != self.settings.port:
                    new_socket = reserve_port(settings.port)
                self.lock_engine()
                if settings.auto_tune:
                    await asyncio.to_thread(preflight, settings, files_only=True)
                    sample = await asyncio.to_thread(resource_snapshot, self.engine)
                    gpu = sample["gpu"].copy()
                    if self.engine:
                        if sample["own_mib"] is None:
                            raise RuntimeError("无法采集本启动器的 WDDM 显存用量，请停止服务后重新启动")
                        gpu["free_mib"] = min(gpu["total_mib"], gpu["free_mib"] + sample["own_mib"])
                    autotune.choose(settings, gpu, sample["ram_available"])
                else:
                    await asyncio.to_thread(preflight, settings, self.engine)
            except (RuntimeError, OSError, ValueError) as error:
                if new_socket:
                    new_socket.close()
                if not self.engine:
                    self.unlock_engine()
                raise HTTPException(409, str(error)) from error
            self.state = "reloading" if self.engine else "loading"
            self.available = False
            self.abort_start = False
            self.error = ""
            self.task = asyncio.create_task(self.complete_apply(settings, new_socket))

    def lock_engine(self):
        if not self.engine_lock:
            lock = exclusive_engine()
            lock.__enter__()
            self.engine_lock = lock

    def unlock_engine(self):
        if self.engine_lock:
            self.engine_lock.__exit__(None, None, None)
            self.engine_lock = None

    async def complete_apply(self, settings, new_socket):
        try:
            await self.drain_and_stop()
            if self.abort_start:
                return
            if new_socket:
                self.open_gateway(new_socket)
                new_socket = None
            self.settings = settings
            self.persist()
            self.verified_window = self.tuning = None
            if settings.auto_tune:
                await self.start_tuned(settings)
            else:
                await self.start_engine(settings)
            if not self.abort_start:
                self.available = True
                self.state = "ready"
        except Exception as error:
            self.error = str(error)
            self.state = "failed"
            self.available = False
            if self.engine:
                await asyncio.to_thread(self.engine.stop)
                self.engine = None
            self.unlock_engine()
        finally:
            if new_socket:
                new_socket.close()

    async def start_engine(self, effective):
        self.engine = Engine(effective)
        self.state = "loading"
        await asyncio.to_thread(self.engine.start)
        deadline = time.monotonic() + 4200
        while not self.abort_start and not await asyncio.to_thread(self.engine.ready):
            if time.monotonic() > deadline:
                raise RuntimeError("加载 70 分钟后仍未就绪")
            await asyncio.sleep(2)

    async def start_tuned(self, settings):
        previous = None
        for fallback in (False, True):
            gpu = await asyncio.to_thread(gpu_info)
            effective = autotune.choose(settings, gpu, psutil.virtual_memory().available,
                                        fallback=fallback, previous=previous)
            previous = effective.context
            self.tuning = {"candidate": effective.context, "kv_mib": effective.kv_mib,
                           "fallback": fallback, "message": "加载候选窗口"}
            try:
                await self.start_engine(effective)
                if self.abort_start:
                    return
                window = min(effective.context, self.engine.model["max_model_len"])
                self.state = "probing"
                self.tuning["message"] = f"正在验证 {window:,} token"
                await autotune.probe(self.client, f"http://{LOOPBACK}:{self.engine.port}",
                                     self.engine, window, lambda: self.abort_start)
                self.verified_window = window
                self.tuning["message"] = "上下文验证通过"
                return
            except (RuntimeError, ValueError, OSError, httpx.HTTPError) as error:
                self.tuning["message"] = str(error)
                if self.abort_start:
                    return
                if fallback:
                    raise
                await self.drain_and_stop()

    async def drain_and_stop(self):
        deadline = time.monotonic() + 30
        while self.active and time.monotonic() < deadline:
            await asyncio.sleep(0.25)
        if self.engine:
            await asyncio.to_thread(self.engine.stop)
            self.engine = None

    async def stop(self):
        async with self.changed:
            self.available = False
            self.state = "stopping"
            self.abort_start = True
            if self.task and not self.task.done():
                await self.task
            await self.drain_and_stop()
            self.unlock_engine()
            self.verified_window = None
            self.state = "stopped"

    async def watch(self):
        hot = low_ram = pressure = recovery = 0
        previous = None
        while True:
            try:
                running = self.engine
                self.live = await asyncio.to_thread(resource_snapshot, running)
                gpu = self.live["gpu"]
                if running is not previous:
                    hot = low_ram = pressure = recovery = 0
                    self.vram_pressure = False
                    previous = running
                self.warning = ""
                if running is self.engine and running:
                    free = gpu["free_mib"]
                    pressure = pressure + 1 if free < 512 else 0
                    recovery = recovery + 1 if free >= 768 else 0
                    if pressure >= 4 and not self.vram_pressure:
                        self.vram_pressure = True
                        audit("vram_pressure", free_mib=free, engine=running.tag, active=self.active,
                              ram_available=self.live["ram_available"], temp_c=gpu["temp_c"])
                    if self.vram_pressure and recovery >= 2:
                        self.vram_pressure = False
                        audit("vram_recovered", free_mib=free, engine=running.tag, active=self.active)
                    if free < 1536 or self.vram_pressure:
                        action = "暂缓新请求，已加载模型继续运行" if self.vram_pressure else "模型继续运行"
                        self.warning = f"可用专用显存 {free:,} MiB。{action}。"
                    ram = self.live["ram_available"]
                    hot = hot + 1 if gpu["temp_c"] >= 88 else 0
                    low_ram = low_ram + 1 if ram < 8 << 30 else 0
                    if hot >= 2 or low_ram >= 2 or (self.state == "ready" and not running.is_alive()):
                        diagnostic = (f"GPU 温度 {gpu['temp_c']}°C" if hot >= 2 else
                                      f"可用 RAM {ram / 2**30:.2f} GiB" if low_ram >= 2 else "引擎已退出")
                        audit("engine_stop", reason=diagnostic, free_mib=free,
                              ram_available=ram, temp_c=gpu["temp_c"], engine=running.tag, active=self.active)
                        await self.stop()
                        self.error, self.state = diagnostic, "failed"
                else:
                    hot = low_ram = pressure = recovery = 0
                    self.vram_pressure = False
            except (RuntimeError, OSError, ValueError) as error:
                hot = low_ram = pressure = recovery = 0
                self.live = {}
                self.warning = f"资源采样失败，保留当前模型。{error}"
            await asyncio.sleep(3)

    def status(self):
        live = self.live if time.monotonic() - self.live.get("sampled_at", -30) < 10 else {}
        return {"state": self.state, "mtp_available": active_variant() == "preview", "error": self.error, "warning": self.warning, "load": self.settings.model_dump(),
                "sampling": self.sampling.model_dump(), "active": self.active, "live": live,
                "verified_window": self.verified_window, "tuning": self.tuning,
                "window": self.engine.model.get("max_model_len") if self.engine and self.engine.model else None,
                "model": self.engine.model["id"] if self.engine and self.engine.model else None,
                "progress": self.engine.progress() if self.engine else "",
                "api": f"http://{LOOPBACK}:{self.settings.port}/v1" if self.gateway else None}


def unavailable():
    return JSONResponse({"error": {"message": "MoET 尚未就绪，服务可能正在加载或重载",
                                   "type": "service_unavailable"}}, 503)


async def relay(controller, request, endpoint):
    if not controller.available or controller.engine is None:
        return unavailable()
    engine = controller.engine
    backend = f"http://{LOOPBACK}:{engine.port}"
    outgoing = None
    request_id = secrets.token_hex(12)
    supplied_limit = None
    try:
        if request.method != "GET":
            incoming = await request.json()
            if not isinstance(incoming, dict):
                raise ValueError("请求必须是 JSON object")
            outgoing = proxy_payload(incoming, controller.sampling, endpoint.startswith("chat/"))
            supplied_limit = reported_limit(incoming)
            if controller.vram_pressure:
                audit("admission_delayed", request=request_id, reason="vram_pressure")
                return resource_pressure()
            if outgoing.get("stream") and outgoing.get("stream_options") is None:
                outgoing["stream_options"] = {"include_usage": True}
            window = controller.verified_window
            chat = endpoint.startswith("chat/")
            output = outgoing.get("max_completion_tokens" if chat else "max_tokens")
            if chat and output is None:
                output = outgoing.get("max_tokens")
            if not chat and output is None and window is None:
                # The vLLM text endpoint converts a null max_tokens to 16.
                window = engine.model["max_model_len"]
            if window:
                count = await autotune.count_prompt(controller.client, backend, outgoing, chat)
                truncate = outgoing.get("truncate_prompt_tokens")
                if type(truncate) is int and (truncate == -1 or truncate > 0):
                    count = min(count, window if truncate == -1 else truncate)
                if output is None:
                    output = window - count
                    if output <= 0:
                        raise ValueError(f"输入 {count:,} token 已用尽窗口 {window:,}")
                    outgoing["max_completion_tokens" if chat else "max_tokens"] = output
                if type(output) is not int or output < 1:
                    raise ValueError("输出 token 上限必须是正整数")
                if count + output > window:
                    raise ValueError(f"输入 {count:,} ＋输出 {output:,} 超过窗口 {window:,} token")
                if controller.vram_pressure:
                    return resource_pressure()
        if not controller.available or controller.engine is not engine:
            return unavailable()
        controller.active += 1
        try:
            sent = controller.client.build_request(request.method, f"{backend}/v1/{endpoint}",
                                                   json=outgoing, headers={"X-Request-Id": request_id})
            reply = await controller.client.send(sent, stream=True)
        except BaseException:
            controller.active -= 1
            raise
    except (ValueError, json.JSONDecodeError) as error:
        return JSONResponse({"error": {"type": "invalid_request", "message": str(error)}}, 400)
    except httpx.RequestError:
        audit("upstream_unavailable", request=request_id)
        return unavailable()
    content_type = reply.headers.get("content-type", "application/json")
    streaming = "text/event-stream" in content_type
    output_limit = reported_limit(outgoing or {})

    async def chunks():
        data = b""
        finish = None
        usage = {}
        outcome = "interrupted"

        def observe(raw):
            nonlocal finish, usage
            try:
                item = json.loads(raw)
                for choice in item.get("choices", ()):
                    reason = choice.get("finish_reason")
                    if reason in ("stop", "length", "tool_calls", "function_call", "content_filter", "abort", "error"):
                        finish = reason
                if isinstance(item.get("usage"), dict):
                    usage = {key: value for key, value in item["usage"].items()
                             if key in ("prompt_tokens", "completion_tokens", "total_tokens") and type(value) is int}
            except (ValueError, AttributeError, TypeError):
                pass

        try:
            async for chunk in reply.aiter_bytes():
                data += chunk
                if streaming:
                    lines = data.split(b"\n")
                    data = lines.pop()
                    for line in lines:
                        if line.startswith(b"data:"):
                            if line[5:].strip() == b"[DONE]":
                                outcome = "completed"
                            else:
                                observe(line[5:])
                yield chunk
            if not streaming:
                observe(data)
                outcome = "completed" if reply.is_success else "upstream_error"
            elif outcome == "interrupted":
                yield '\n\ndata: {"error":{"message":"本机推理流提前结束","type":"upstream_interrupted"}}\n\n'.encode("utf-8")
        except (httpx.RequestError, TimeoutError) as error:
            outcome = type(error).__name__
            if streaming:
                yield '\n\ndata: {"error":{"message":"本机推理连接中断","type":"upstream_interrupted"}}\n\n'.encode("utf-8")
        finally:
            await reply.aclose()
            controller.active -= 1
            audit("completion", request=request_id, engine=getattr(engine, "tag", None), outcome=outcome,
                  status=reply.status_code, finish_reason=finish, client_limit=supplied_limit,
                  output_limit=output_limit, usage=usage)

    return StreamingResponse(chunks(), status_code=reply.status_code,
                             headers={"Content-Type": content_type, "Cache-Control": "no-store",
                                      "X-Request-Id": request_id})


def resource_pressure():
    return JSONResponse({"error": {"message": "持续显存压力，暂缓新请求。模型仍在运行。",
                                   "type": "resource_pressure"}}, 503, headers={"Retry-After": "6"})


def api(controller):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def only_loopback(request, call_next):
        if request.headers.get("host") != f"{LOOPBACK}:{request.url.port}":
            return Response(status_code=403)
        if request.headers.get("origin"):
            return Response(status_code=403)
        return await call_next(request)

    @app.get("/v1/models")
    async def models():
        card = {"id": MODEL_ID, "object": "model", "created": 0, "owned_by": "local"}
        if controller.available and controller.engine and controller.engine.model:
            card.update(controller.engine.model)
        if controller.verified_window:
            card["max_model_len"] = controller.verified_window
        aliases = [card | {"id": name, "parent": MODEL_ID, "name": REASONING_LABELS[effort]}
                   for name, effort in REASONING_MODELS.items()]
        return {"object": "list", "data": [card, *aliases]}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        return await relay(controller, request, "chat/completions")

    @app.post("/v1/completions")
    async def completions(request: Request):
        return await relay(controller, request, "completions")

    return app


def panel(controller, key, port):
    @asynccontextmanager
    async def lifespan(_app):
        async with httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(1800, connect=4)) as client:
            controller.client = client
            watcher = asyncio.create_task(controller.watch())
            try:
                controller.open_gateway(reserve_port(controller.settings.port))
            except OSError as error:
                controller.error = f"无法监听 API 端口 {controller.settings.port}，可在加载设置改端口。{error}"
            try:
                yield
            finally:
                watcher.cancel()
                if controller.gateway:
                    controller.gateway.should_exit = True
                await controller.stop()
                if controller.gateway_task:
                    await controller.gateway_task

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def private_controls(request, call_next):
        if request.headers.get("host") != f"{LOOPBACK}:{port}":
            return Response(status_code=403)
        origin = request.headers.get("origin")
        if origin and origin != f"http://{LOOPBACK}:{port}":
            return Response(status_code=403)
        if request.url.path.startswith("/control/"):
            supplied = request.headers.get("authorization", "")
            if not hmac.compare_digest(supplied.encode("utf-8"), f"Bearer {key}".encode()):
                return Response(status_code=403)
        return await call_next(request)

    @app.get("/")
    async def display():
        return FileResponse(ROOT / "panel.html", headers={
            "Cache-Control": "no-store", "Referrer-Policy": "no-referrer",
            "X-Frame-Options": "DENY"})

    @app.get("/control/status")
    async def status():
        return controller.status()

    @app.get("/control/experts")
    async def experts():
        engine = controller.engine
        if not engine or not engine.settings.expert_monitor:
            return {"enabled": False}
        result = {"enabled": True}
        for key in ("summary", "residency"):
            try:
                result[key] = json.loads((engine.expert_dir / f"{key}.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                result[key] = None
        return result

    @app.get("/control/experts/recent/{number}")
    async def recent(number: int, layer: int = 0):
        engine = controller.engine
        if not engine or not engine.settings.expert_monitor or not 0 <= layer < 43:
            raise HTTPException(404, "专家记录不可用")
        row = struct.Struct("<QB258H")
        try:
            content = (engine.expert_dir / "recent.bin").read_bytes()
        except OSError:
            content = b""
        for item in row.iter_unpack(content[:len(content) // row.size * row.size]):
            if item[0] == number:
                choices = []
                for value in item[2 + layer * 6:2 + (layer + 1) * 6]:
                    if value & 4096:
                        choices.append({"expert": value & 255,
                                        "precision": "FP4" if value & 16384 else "W2" if value & 8192 else None})
                return {"number": number, "prompt": bool(item[1]), "layer": layer, "choices": choices}
        raise HTTPException(404, "该 token 已超出最近记录或尚未采集")

    @app.put("/control/load")
    async def load(settings: Settings):
        if settings.profile != "full-ssd":
            raise HTTPException(400, "启动器使用本地已验证模型和 NTFS SSD 缓存")
        await controller.apply(settings)
        return {"accepted": True}

    @app.put("/control/sampling")
    async def sampling(settings: Sampling):
        controller.sampling = settings
        controller.persist()
        return settings

    @app.post("/control/stop")
    async def stop():
        await controller.stop()
        return {"stopped": True}

    @app.post("/control/quit")
    async def quit_panel():
        controller.panel_server.should_exit = True
        return {"closing": True}

    @app.post("/control/chat")
    async def chat(request: Request):
        return await relay(controller, request, "chat/completions")

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-ready", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    LOGS.mkdir(exist_ok=True)
    key = secrets.token_urlsafe(24)
    controller = Controller(args.test_ready.with_name("launcher-test-config.json") if args.test_ready else None)
    with reserve_port() as sock:
        port = sock.getsockname()[1]
        app = panel(controller, key, port)
        controller.panel_server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False))
        if args.test_ready:
            write_json(args.test_ready, {"port": port, "key": key})
        else:
            webbrowser.open(f"http://{LOOPBACK}:{port}/#{key}", new=2)
        asyncio.run(controller.panel_server.serve(sockets=[sock]))


if __name__ == "__main__":
    main()
