"""Measure single-request FP8-KV inference at exact input lengths over local vLLM."""

import argparse
import datetime
import http.client
import json
from pathlib import Path
import psutil
import statistics
import time

from tokenizers import Tokenizer


def request(port, route, payload=None, timeout=1800):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    if payload is None:
        conn.request("GET", route)
    else:
        conn.request("POST", route, body=json.dumps(payload, separators=(",", ":")),
                     headers={"Content-Type": "application/json"})
    response = conn.getresponse()
    if response.status != 200:
        message = response.read(2000).decode(errors="replace")
        conn.close()
        raise RuntimeError(f"{route} failed with HTTP {response.status}: {message}")
    return conn, response


def server_model(port, wait_ready, parent_pid):
    deadline = time.monotonic() + wait_ready
    while True:
        try:
            conn, response = request(port, "/v1/models", timeout=5)
            try:
                return json.load(response)["data"][0]
            finally:
                conn.close()
        except (OSError, RuntimeError) as error:
            if parent_pid and not psutil.pid_exists(parent_pid):
                raise RuntimeError(f"The MoET launcher exited before serving: {error}") from error
            if time.monotonic() >= deadline:
                raise RuntimeError(f"The local MoET server is not ready: {error}") from error
            time.sleep(5)


def make_prompt(tokenizer, length, iteration):
    intro = tokenizer.encode(f"Archive trial {iteration}. Read the numbered notes below.\n",
                             add_special_tokens=False).ids
    corpus_text = (
        "- The harbor was closed in winter and reopened once the repairs were certified.\n"
        "- The engineers recorded several independent measurements for each inspection.\n"
        "- A librarian indexed the old newspaper before moving it between buildings.\n"
        "- The delivery driver took the longer route after the roadworks began.\n"
        "- Industrial records cite batches, weights, and dates for inventory checks.\n"
    )
    corpus = tokenizer.encode(corpus_text, add_special_tokens=False).ids
    tail = tokenizer.encode("\nWrite a detailed original account of the inspection in English, "
                            "explaining the chronology, findings, and next actions.\nAccount:\n",
                            add_special_tokens=False).ids
    fill = length - len(intro) - len(tail)
    if fill < 0:
        raise ValueError(f"Context {length} too small for the prompt")
    repetitions, remainder = divmod(fill, len(corpus))
    return intro + corpus * repetitions + corpus[:remainder] + tail


def bench_one(args, model, tokenizer, length, repetition):
    tokens = make_prompt(tokenizer, length, f"{length}-{repetition}")
    assert len(tokens) == length
    payload = {"model": model, "prompt": tokens, "temperature": 0.0, "seed": 42,
               "max_tokens": args.output_tokens, "ignore_eos": True, "stream": True,
               "stream_options": {"include_usage": True}, "skip_special_tokens": False}
    begin, first, last = time.perf_counter(), None, None
    usage = None
    conn, response = request(args.port, "/v1/completions", payload, timeout=args.timeout)
    try:
        for raw in response:
            now = time.perf_counter()
            if now - begin > args.timeout:
                raise TimeoutError(f"Request took longer than {args.timeout:g} s")
            prefix, sep, value = raw.strip().partition(b":")
            if not sep or prefix != b"data":
                continue
            if value.strip() == b"[DONE]":
                break
            data = json.loads(value)
            usage = data.get("usage") or usage
            if data.get("error"):
                raise RuntimeError(data["error"])
            if any(choice.get("text") for choice in data.get("choices", [])):
                first = first if first is not None else now
                last = now
    finally:
        conn.close()
    if not usage or first is None or last is None:
        raise RuntimeError("Incomplete API stream")
    if usage["prompt_tokens"] != length or usage["completion_tokens"] != args.output_tokens:
        raise RuntimeError(f"Unexpected processed token counts: {usage}")
    elapsed = last - first
    if elapsed <= 0:
        raise RuntimeError("All text arrived in one chunk. Check API buffering.")
    ttft = first - begin
    return {"input_tokens": length, "output_tokens": usage["completion_tokens"],
            "repeat": repetition, "warmup": repetition == 0, "ttft_s": ttft,
            "effective_prefill_tps": length / ttft,
            "decode_tps": (usage["completion_tokens"] - 1) / elapsed}


def main(args):
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    model = server_model(args.port, args.wait_ready, args.parent_pid)
    context = model.get("max_model_len")
    ceiling = context - args.output_tokens if context else None
    lengths = set(args.lengths)
    if args.include_limit and ceiling and ceiling > 0:
        lengths.add(ceiling)
    report = {"started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "model": model, "samples": [], "summary": [], "planned_input_lengths": sorted(lengths)}
    for length in sorted(lengths):
        if ceiling and length > ceiling:
            report["summary"].append({"input_tokens": length, "status": "over_configured_limit"})
            save(args.report, report)
            continue
        try:
            current = []
            repeats = args.repeats if length in args.lengths else 1
            for rep in range(repeats + 1):
                result = bench_one(args, model["id"], tokenizer, length, rep)
                report["samples"].append(result)
                print(json.dumps(result), flush=True)
                if rep:
                    current.append(result)
                save(args.report, report)
            summary = {"input_tokens": length, "status": "passed", "measured_repeats": repeats}
            for field in ("ttft_s", "effective_prefill_tps", "decode_tps"):
                data = [entry[field] for entry in current]
                summary[field] = dict(median=statistics.median(data), minimum=min(data), maximum=max(data))
            report["summary"].append(summary)
        except (RuntimeError, OSError, ValueError) as error:
            report["summary"].append({"input_tokens": length, "status": "failed", "detail": str(error)})
            print(json.dumps(report["summary"][-1]), flush=True)
            save(args.report, report)
            break
        save(args.report, report)


def save(path, report):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8154)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--lengths", type=int, nargs="+", default=[2048, 32768, 131072, 204800])
    parser.add_argument("--output-tokens", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--wait-ready", type=float, default=0)
    parser.add_argument("--parent-pid", type=int)
    parser.add_argument("--include-limit", action="store_true")
    config = parser.parse_args()
    if config.repeats < 1 or config.output_tokens < 2:
        parser.error("need at least one timed repeat and two output tokens")
    main(config)
