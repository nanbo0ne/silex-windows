"""Exercise the panel, compatibility gateway, and SSE on synthetic upstream data."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
import httpx
import numpy as np

import autotune
from expert_stats import ExpertStats
import panel


def client(app, name, port):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                             base_url=f"http://127.0.0.1:{port}", headers={"User-Agent": name})


async def test_paths(path):
    issued = []
    backend = FastAPI()

    @backend.post("/v1/{endpoint:path}")
    async def observe(request: Request, endpoint: str):
        issued.append(await request.json())

        async def stream():
            yield b'data: {"choices": []}\n\n'
            yield b'data: [DONE]\n\n'

        return StreamingResponse(stream(), media_type="text/event-stream")

    controller = panel.Controller(path)
    controller.engine = SimpleNamespace(port=27772, progress=lambda: "ready", model={
        "id": "fixture", "max_model_len": 10000})
    gateway = panel.api(controller)
    admin = panel.panel(controller, "private-key", 27771)
    token = {"Authorization": "Bearer private-key"}
    async with (client(admin, "panel", 27771) as control,
                client(gateway, "external", 27773) as external,
                client(backend, "backend", 27772) as upstream):
        controller.client = upstream
        assert (await control.get("/control/status")).status_code == 403
        models = (await external.get("/v1/models")).raise_for_status().json()["data"]
        assert [item["id"] for item in models] == [panel.MODEL_ID, *panel.REASONING_MODELS]
        assert (await external.post("/v1/chat/completions", json={})).status_code == 503
        controller.available = True
        settings = panel.Sampling(temperature=.22, top_p=.54, output_limit=99, seed=514)
        assert (await control.put("/control/sampling", headers=token, json=settings.model_dump())).is_success
        async with external.stream("POST", "/v1/chat/completions",
                                   json={"model": "fixture", "messages": [], "stream": True}) as result:
            assert result.status_code == 200
            assert result.headers["content-type"].startswith("text/event-stream")
            assert b"data: [DONE]" in await result.aread()
        assert issued[-1]["temperature"] == .22 and issued[-1]["max_completion_tokens"] == 99
        assert issued[-1]["seed"] == 514 and issued[-1]["top_p"] == .54
        for model_id, effort in panel.REASONING_MODELS.items():
            response = await external.post("/v1/chat/completions", json={
                "model": model_id, "messages": [], "reasoning_effort": "medium",
                "chat_template_kwargs": {"thinking": True, "drop_thinking": False},
            })
            response.raise_for_status()
            assert issued[-1]["model"] == panel.MODEL_ID
            assert issued[-1]["reasoning_effort"] == effort
            assert issued[-1]["max_completion_tokens"] == 99
            assert issued[-1]["chat_template_kwargs"] == {
                "thinking": effort != "none", "enable_thinking": effort != "none",
                "reasoning_effort": effort, "drop_thinking": False,
            }
        response = await external.post("/v1/completions", json={"model": model_id, "prompt": "fixture"})
        assert response.status_code == 400
        request = {"model": "fixture", "prompt": "fixture", "temperature": 0.0, "top_p": .99, "max_tokens": 9}
        assert (await external.post("/v1/completions", json=request)).is_success
        assert issued[-1] == request | {"top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0, "seed": 514}
        test = await control.post("/control/chat", headers=token,
                                  json={"model": "fixture", "messages": [], "stream": True})
        assert b"data: [DONE]" in test.content
        assert controller.active == 0
        controller.sampling = panel.Sampling()
        assert (await external.post("/v1/chat/completions", json={
            "model": model_id, "messages": [],
        })).is_success
        assert issued[-1]["max_completion_tokens"] is None
        with patch.object(autotune, "count_prompt", new=AsyncMock(return_value=23)):
            assert (await external.post("/v1/completions", json={
                "model": "fixture", "prompt": "fixture",
            })).is_success
            assert issued[-1]["max_tokens"] == 9977
        assert (await external.post("/v1/completions", headers={"Origin": "https://example.test"},
                                    json=request)).status_code == 403
        with patch.object(panel, "reserve_port", side_effect=OSError("port in use")):
            target = panel.Settings(profile="full-ssd", port=27774).model_dump()
            failure = await control.put("/control/load", headers=token, json=target)
            assert failure.status_code == 409
            assert controller.available and "port in use" in failure.text
        assert json.loads(path.read_text(encoding="utf-8"))["sampling"]["temperature"] == .22
        controller.verified_window = 8192
        controller.vram_pressure = True
        payload = {"model": "fixture", "messages": [], "max_completion_tokens": 100}
        result = await external.post("/v1/chat/completions", json=payload)
        assert result.status_code == 503 and result.json()["error"]["type"] == "resource_pressure"
        controller.vram_pressure = False
        controller.live = {"sampled_at": time.monotonic(), "gpu": {"free_mib": 4000, "temp_c": 50},
                           "ram_available": 17 << 30}
        with patch.object(autotune, "count_prompt", new=AsyncMock(return_value=8190)):
            result = await external.post("/v1/chat/completions", json=payload)
            assert result.status_code == 400 and "8,192" in result.json()["error"]["message"]
            result = await external.post("/v1/chat/completions", json={"model": "fixture", "messages": []})
            assert result.is_success and issued[-1]["max_completion_tokens"] == 2

    gpu = {"total_mib": 97887, "free_mib": 96500, "temp_c": 41}
    settings = panel.Settings(auto_tune=True, kv_mib=1056, gpu_fraction=.905)
    assert autotune.choose(settings, gpu, 32 << 30).context == 204800
    assert autotune.choose(settings, gpu, 32 << 30, fallback=True).context == 32768
    try:
        autotune.choose(settings, gpu | {"free_mib": 91100}, 32 << 30)
    except RuntimeError as error:
        assert "余量" in str(error)
    else:
        raise AssertionError("No resource gating")

    controller.settings = settings
    options = []
    async def boot(effective):
        options.append((effective.context, effective.kv_mib))
        controller.engine = SimpleNamespace(port=27772, model={"max_model_len": 220000})
    controller.start_engine = boot
    controller.drain_and_stop = AsyncMock()
    with (patch.object(panel, "gpu_info", return_value=gpu),
          patch.object(panel.psutil, "virtual_memory", return_value=SimpleNamespace(available=32 << 30)),
          patch.object(autotune, "probe", new=AsyncMock(side_effect=[RuntimeError("trial"), None]))):
        await controller.start_tuned(settings)
    assert options == [(204800, 1056), (32768, 640)] and controller.verified_window == 32768
    controller.drain_and_stop.assert_awaited_once()

    stats = ExpertStats(path.parent)
    request = SimpleNamespace(request_id="fixture", num_prompt_tokens=2)
    rows = np.full((3, 43, 6), 0x3007, dtype=np.int32)
    rows[:, :, 0] = 0x5009
    stats.observe(request, 0, rows, 3, 2)
    stats.observe(request, 0, rows, 3, 0)
    stats.flush(force=True)
    written = json.loads((path.parent / "summary.json").read_text())
    assert written["tokens"] == 3 and written["prompt"] == 2 and written["emitted"] == 2
    assert written["counts"][0][7] == 15 and written["counts"][1][9] == 3
    assert (path.parent / "recent.bin").stat().st_size == (9 + 258 * 2) * 3


async def test_vram_watch(path):
    controller = panel.Controller(path)
    controller.state = "ready"
    controller.engine = SimpleNamespace(tag="fixture", is_alive=lambda: True)
    controller.stop = AsyncMock()
    controller.active = 1
    samples = iter([
        (460, 40, 24), (1500, 40, 24),
        (460, 40, 24), (410, 40, 24), (500, 40, 24), (450, 40, 24),
        (770, 40, 24), (790, 40, 24),
        (1900, 89, 22), (1900, 40, 7), (1900, 40, 7),
    ])
    states = []

    async def snapshot(_reader, _engine):
        free, temp, ram = next(samples, (None, None, None))
        if free is None:
            raise asyncio.CancelledError()
        return {"gpu": {"free_mib": free, "temp_c": temp}, "ram_available": ram << 30}

    async def record(_seconds):
        states.append((controller.vram_pressure, controller.stop.await_count))

    with (patch.object(panel.asyncio, "to_thread", new=snapshot),
          patch.object(panel.asyncio, "sleep", new=record),
          patch.object(panel, "audit") as log):
        try:
            await controller.watch()
        except asyncio.CancelledError:
            pass
    assert states == [(False, 0)] * 5 + [(True, 0)] * 2 + [(False, 0)] * 3 + [(False, 1)]
    assert log.call_args_list[0].args == ("vram_pressure",)
    assert log.call_args_list[1].args == ("vram_recovered",)
    assert log.call_args_list[2].kwargs["reason"] == "可用 RAM 7.00 GiB"


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        asyncio.run(test_paths(Path(directory) / "mock-config.json"))
        asyncio.run(test_vram_watch(Path(directory) / "monitor-config.json"))
    print("Passed: gateway, reasoning aliases, VRAM pressure and recovery, context fallback, and expert totals")
