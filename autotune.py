"""Choose a bounded context probe and validate real request sizes."""

import asyncio

from engine import gpu_info
import psutil

GPU_RESERVE = 3072
RAM_RESERVE = 12 << 30
CANDIDATES = ((204800, 1056, 1344), (98304, 640, 1024),
              (32768, 640, 512), (24576, 384, 448), (8192, 256, 384))


def headroom(gpu, ram_available):
    return gpu["free_mib"] >= GPU_RESERVE and ram_available >= RAM_RESERVE and gpu["temp_c"] < 88


def choose(settings, gpu, ram_available, *, fallback=False, previous=None):
    if not headroom(gpu, ram_available):
        raise RuntimeError("自动调优需要至少 3 GiB 可用专用显存、12 GiB 可用内存，且 GPU 低于 88°C")
    cap = settings.context if settings.context > 0 else CANDIDATES[0][0]
    if fallback:
        cap = min(cap, 32768)
        if previous is not None:
            cap = min(cap, previous - 1)
    if cap < 4096:
        raise RuntimeError("没有比上一档更小的可用上下文")
    for context, kv_mib, workspace in CANDIDATES:
        if context > cap and context != 8192:
            continue
        if kv_mib > settings.kv_mib:
            continue
        # Historical idle resident footprint minus the 640 MiB KV allocation.
        model_mib = 87 * 1024 + 256
        monitor_mib = 128 if settings.expert_monitor else 0
        batch_mib = max(0, settings.batch_tokens - 512)
        estimated = model_mib + kv_mib + workspace + monitor_mib + batch_mib
        configured = int(gpu["total_mib"] * settings.gpu_fraction + 256)
        if gpu["free_mib"] >= max(estimated, configured) + GPU_RESERVE:
            return settings.model_copy(update={"context": min(cap, context), "kv_mib": kv_mib})
    raise RuntimeError(f"显存可用 {gpu['free_mib']} MiB，基础模型、工作区和 3 GiB 余量无法同时满足")


async def count_prompt(client, backend, payload, chat):
    if chat:
        options = {key: payload[key] for key in (
            "messages", "tools", "add_generation_prompt", "continue_final_message",
            "chat_template", "chat_template_kwargs", "add_special_tokens") if key in payload}
        effort = payload.get("reasoning_effort")
        if effort is not None:
            options["chat_template_kwargs"] = {
                "enable_thinking": effort != "none", "reasoning_effort": effort,
                **(options.get("chat_template_kwargs") or {}),
            }
        prompts = [options]
    else:
        prompt = payload.get("prompt")
        if isinstance(prompt, list):
            if not prompt:
                raise ValueError("prompt 不能为空")
            if all(type(item) is int for item in prompt):
                return len(prompt)
            if all(isinstance(item, list) for item in prompt):
                return max(map(len, prompt))
            if not all(isinstance(item, str) for item in prompt):
                raise ValueError("prompt 格式无效")
        prompts = [{"prompt": item, "add_special_tokens": payload.get("add_special_tokens", True)}
                   for item in (prompt if isinstance(prompt, list) else [prompt])]
    longest = 0
    for item in prompts:
        result = await client.post(backend + "/tokenize", json={"model": payload.get("model"), **item}, timeout=30)
        if result.status_code != 200:
            raise ValueError(f"无法计算输入 token（HTTP {result.status_code}）")
        longest = max(longest, result.json()["count"])
    return longest


async def probe(client, backend, engine, context, abort):
    async def trial():
        tokenized = (await client.post(backend + "/tokenize", json={
            "model": engine.model["id"], "prompt": " a", "add_special_tokens": False,
        })).raise_for_status().json()
        prompt = [tokenized["tokens"][-1]] * (context - 256)
        result = (await client.post(backend + "/v1/completions", json={
            "model": engine.model["id"], "prompt": prompt, "max_tokens": 256,
            "ignore_eos": True, "temperature": 0, "request_id": engine.probe_id,
        })).raise_for_status().json()
        usage = result.get("usage") or {}
        if usage.get("prompt_tokens") != len(prompt) or usage.get("completion_tokens") != 256:
            raise RuntimeError("试探请求未实际跑满设定的输入与输出长度")

    task = asyncio.create_task(trial())
    try:
        async with asyncio.timeout(180):
            while True:
                if abort():
                    raise RuntimeError("已取消试探")
                gpu = await asyncio.to_thread(gpu_info)
                if not headroom(gpu, psutil.virtual_memory().available):
                    raise RuntimeError("试探期间可用显存或内存低于安全余量")
                done, _ = await asyncio.wait((task,), timeout=0.75)
                if done:
                    task.result()
                    return
    except TimeoutError as error:
        raise RuntimeError("上下文试探超过 3 分钟") from error
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
