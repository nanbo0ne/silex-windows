"""Install opt-in expert capture hooks against the pinned MoET Python sources."""

import argparse
from pathlib import Path

VLLM = Path("python-nuget/tools/Lib/site-packages/vllm")
UTIL = Path("model_executor/layers/quantization/utils")
MARK = "# MOET_PANEL_EXPERT_MONITOR"
KV_FLOOR = "        kv_floor = max_len * 16 * 1024            # ~15.6 KB/tok measured\n"
V4_KV_FLOOR = KV_FLOOR + '''        explicit_kv = vcfg.cache_config.kv_cache_memory_bytes
        if (max_len > 262144 and getattr(hf, "model_type", "") == "deepseek_v4"
                and explicit_kv is not None):
            # The worker allocates this bounded FP8 hybrid cache and validates
            # the requested window against its live block geometry.
            kv_floor = explicit_kv
'''


def replace(source, before, after):
    if source.count(before) != 1:
        raise RuntimeError(f"Expected one source match for {before[:100]!r}")
    return source.replace(before, after)


def cubit(source):
    source = replace(source, KV_FLOOR, V4_KV_FLOOR)
    anchor = "@triton.jit\ndef _desc_build_kernel(\n"
    source = replace(source, anchor, '''_panel_routes = None


@triton.jit
def _record_panel_routes(
    sorted_ptr, experts_ptr, post_ptr, desc_ptr, out_ptr,
    cap: tl.constexpr, mblock: tl.constexpr, prefill4: tl.constexpr,
    layer: tl.constexpr, layers: tl.constexpr, topk: tl.constexpr,
    tokens: tl.constexpr, tiles: tl.constexpr, block: tl.constexpr,
):
    r = tl.program_id(0) * block + tl.arange(0, block)
    valid = (r < tiles * mblock) & (r < tl.load(post_ptr))
    route = tl.load(sorted_ptr + r, valid, other=tokens * topk)
    valid &= (route >= 0) & (route < tokens * topk)
    pair = r // mblock
    expert = tl.load(experts_ptr + pair, valid, other=0).to(tl.int32)
    valid &= (expert >= 0) & (expert < 256)
    rows2 = tl.load(desc_ptr + pair * 6 + 5, valid, other=0)
    slot4 = r // 4 if prefill4 else pair
    rows4 = tl.load(desc_ptr + (2 * cap + slot4) * 6 + 5, valid, other=0)
    tag = tl.where(rows4 > 0, 0x5000, tl.where(rows2 > 0, 0x3000, 0x1000))
    tl.store(out_ptr + ((route // topk) * layers + layer) * topk + route % topk,
             tag | expert, valid)


''' + anchor)
    anchor = "    # ---- w13 GEMMs (both tiers) -> fused silu*up -> quant -> w2 GEMMs\n"
    return replace(source, anchor, '''    # Read the very descriptors consumed by the GEMMs, after tier selection.
    # Base-cache, EXL3 and split refinement paths retain unknown precision.
    if (_panel_routes is not None and not base_mode and not moe_w2_delta.split_enabled()
            and layer_key < _panel_routes.shape[1] and T <= _panel_routes.shape[0]
            and top_k == _panel_routes.shape[2]):
        _record_panel_routes[(triton.cdiv(pairs * mblock, 256),)](
            sorted_ids, expert_blocks, num_post, d, _panel_routes, cap, mblock,
            use_pf4, layer_key, _panel_routes.shape[1], top_k, T, pairs, 256)

''' + anchor)


def capturer(source):
    source = replace(source, "import logging\n", "import logging\nimport os\n")
    anchor = "        self.dp_rank = vllm_config.parallel_config.data_parallel_rank"
    source = replace(source, anchor, '''        self._panel_monitor = bool(os.getenv("MOET_EXPERT_DIR"))
        if self._panel_monitor:
            from vllm.model_executor.layers.quantization.utils import moe_w2_cubit
            moe_w2_cubit._panel_routes = self.device_buffer
''' + anchor)
    anchor = "        self.device_buffer[:token_num_per_dp, layer_id, :] = topk_ids["
    return replace(source, anchor, '''        if self._panel_monitor:
            topk_ids = topk_ids | 0x1000
''' + anchor)


def scheduler(source):
    source = replace(source, "import itertools\n", "import itertools\nimport os\n")
    source = replace(source, "        routing_data = None\n", '''        panel_monitor = bool(os.getenv("MOET_EXPERT_DIR"))
        panel_routing = None
        routing_data = None
''')
    source = replace(source, "            self.routed_experts_mgr.store_batch(re.routing_data, re.slot_mapping)\n",
                     '''            if panel_monitor:
                panel_routing = re.routing_data
            else:
                self.routed_experts_mgr.store_batch(re.routing_data, re.slot_mapping)
''')
    anchor = "            routed_experts = None\n            if (\n                self.enable_return_routed_experts\n"
    return replace(source, anchor, '''            if panel_monitor:
                from expert_stats import observe_request
                try:
                    observe_request(self, scheduler_output, request,
                                    routing_offsets.get(req_id), panel_routing,
                                    num_output_tokens_before, len(new_token_ids), stopped)
                except (OSError, ValueError):
                    logger.exception("Expert monitor could not update its local snapshot")
            routed_experts = None
            if (
                not panel_monitor
                and self.enable_return_routed_experts
''')


def delta(source):
    anchor = "        if _TRACE and self._tick - self._last_summary_tick >= _TRACE_EVERY:\n"
    return replace(source, anchor, '''        if _DUMP_PATH and time.monotonic() >= getattr(self, "_panel_dump_after", 0):
            self._panel_dump_after = time.monotonic() + 0.25
            self._dump(_DUMP_PATH)
''' + anchor)


def install(root, check):
    edits = {
        UTIL / "moe_w2_cubit.py": cubit,
        UTIL / "moe_w2_delta.py": delta,
        Path("model_executor/layers/fused_moe/routed_experts_capturer.py"): capturer,
        Path("v1/core/sched/scheduler.py"): scheduler,
    }
    backup = root / "sources" / "panel-expert-monitor-original"
    updated = {}
    for relative, patch in edits.items():
        target = root / VLLM / relative
        saved = backup / relative
        current = target.read_text(encoding="utf-8")
        original = saved.read_text(encoding="utf-8") if saved.is_file() else current
        if MARK in original:
            raise RuntimeError(f"Missing original for {target}")
        revised = patch(original) + "\n" + MARK + "\n"
        previous = revised.replace(
            "num_output_tokens_before, len(new_token_ids), stopped)",
            "len(new_token_ids), stopped)",
        ) if patch is scheduler else revised
        if patch is cubit:
            previous = revised.replace(V4_KV_FLOOR, KV_FLOOR)
        if current not in (original, revised, previous):
            raise RuntimeError(f"Unexpected edits in {target}")
        compile(revised, str(target), "exec")
        updated[target] = (saved, original, revised)
    if not check:
        for target, (saved, original, revised) in updated.items():
            if not saved.exists():
                saved.parent.mkdir(parents=True, exist_ok=True)
                saved.write_text(original, encoding="utf-8")
            staging = target.with_suffix(".panel-next")
            staging.write_text(revised, encoding="utf-8")
            staging.replace(target)
    print(f"{'Checked' if check else 'Installed'} {len(updated)} expert monitor hooks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    install(args.root, args.check)
