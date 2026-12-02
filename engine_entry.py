"""Compose JSON-valued arguments inside Python, after Windows shell parsing."""

import json
import os
import runpy
import sys

if __name__ == "__main__":
    args = sys.argv
    position = args.index("--moet-mtp")
    depth = int(args[position + 1])
    del args[position:position + 2]
    if depth:
        args.extend(["--speculative-config", json.dumps(
            {"method": "deepseek_mtp", "num_speculative_tokens": depth})])
    if os.environ.get("MOET_EXPERT_DIR"):
        args.append("--enable-return-routed-experts")
    args.extend(["--compilation-config", json.dumps(
        {"cudagraph_mode": "FULL_AND_PIECEWISE", "custom_ops": ["all"]})])
    runpy.run_module("vllm.entrypoints.openai.api_server", run_name="__main__")
