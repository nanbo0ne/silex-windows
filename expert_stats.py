"""Bounded local telemetry for committed MoET routes."""

from collections import deque
import json
import os
from pathlib import Path
import time

import numpy as np

LAYERS, EXPERTS, TOP_K = 43, 256, 6
ROUTED, W2, FP4 = 0x1000, 0x2000, 0x4000


def write_snapshot(path, record):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, separators=(",", ":")), encoding="utf-8")
    os.replace(temp, path)


class ExpertStats:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.counts = np.zeros((3, LAYERS * EXPERTS), dtype=np.int64)
        self.last = np.zeros(LAYERS * EXPERTS, dtype=np.int64)
        self.layers = np.arange(LAYERS)[None, :, None] * EXPERTS
        self.recent = deque(maxlen=1024)
        self.by_request = {}
        self.window = deque(maxlen=1024)
        self.tokens = self.prompt_tokens = self.emitted = 0
        self.next_write = 0.0
        self.sequence = 0
        self.last_published = 0

    def observe(self, request, start, rows, count, emitted):
        end = start + count
        first = max(start, self.by_request.get(request.request_id, 0))
        self.emitted += emitted
        if end <= first:
            return
        rows = rows[first - start:count] if rows is not None else None
        size = end - first
        if rows is None or rows.shape != (size, LAYERS, TOP_K):
            rows = np.zeros((size, LAYERS, TOP_K), dtype=np.int32)
        self.by_request[request.request_id] = end
        valid = (rows & ROUTED) != 0
        cell_ids = self.layers + (rows & 255)
        for index, precision in enumerate((W2, FP4, 0)):
            matched = valid & ((rows & (W2 | FP4)) == precision)
            self.counts[index] += np.bincount(cell_ids[matched], minlength=LAYERS * EXPERTS)
        np.maximum.at(self.last, cell_ids[valid], self.sequence + 1)
        self.sequence += 1
        self.tokens += size
        self.prompt_tokens += max(0, min(end, request.num_prompt_tokens) - first)
        for index, (row, known_fp4, known_w2) in enumerate(zip(
                rows, np.count_nonzero(rows & FP4, axis=(1, 2)), np.count_nonzero(rows & W2, axis=(1, 2)))):
            self.recent.append((self.tokens - size + index + 1, first + index < request.num_prompt_tokens,
                                row.astype(np.uint16).tobytes()))
            self.window.append((int(known_fp4), int(known_w2)))

    def flush(self, force=False):
        now = time.monotonic()
        if not force and now < self.next_write:
            return
        self.next_write = now + 0.25
        hot = np.flatnonzero(self.last > self.last_published).tolist()
        write_snapshot(self.directory / "summary.json", {
            "sequence": self.sequence, "tokens": self.tokens, "prompt": self.prompt_tokens,
            "emitted": self.emitted, "counts": self.counts.tolist(), "hot": hot,
            "recent_first": self.recent[0][0] if self.recent else 0,
            "recent_last": self.recent[-1][0] if self.recent else 0,
            "short": [sum(x[0] for x in self.window), sum(x[1] for x in self.window), len(self.window)],
        })
        path = self.directory / "recent.bin"
        temp = path.with_suffix(".tmp")
        with temp.open("wb") as stream:
            for number, prompt, row in self.recent:
                stream.write(number.to_bytes(8, "little"))
                stream.write(bytes((prompt,)))
                stream.write(row)
        os.replace(temp, path)
        self.last_published = self.sequence


_stats = None


def observe_request(scheduler, scheduled, request, offset, routing, previous_output, emitted, stopped):
    global _stats
    directory = os.getenv("MOET_EXPERT_DIR")
    if not directory:
        return
    if _stats is None:
        _stats = ExpertStats(directory)
    for finished_id in scheduled.finished_req_ids:
        _stats.by_request.pop(finished_id, None)
    request_id = request.request_id
    if os.getenv("MOET_PROBE_ID") and os.environ["MOET_PROBE_ID"] in request_id:
        return
    starts = {item.req_id: item.num_computed_tokens for item in scheduled.scheduled_new_reqs}
    cached = scheduled.scheduled_cached_reqs
    starts.update(zip(cached.req_ids, cached.num_computed_tokens))
    if request_id not in starts:
        return
    start = starts[request_id]
    count = scheduled.num_scheduled_tokens[request_id]
    drafts = len(scheduled.scheduled_spec_decode_tokens.get(request_id, ()))
    accepted = min(drafts, max(0, emitted - scheduler.num_sampled_tokens_per_step))
    if previous_output and emitted and count <= drafts + 1:
        # The asynchronous scheduler's computed offset can include speculative
        # placeholders. The last committed output position anchors this row.
        start = request.num_prompt_tokens + previous_output - 1
        committed = min(count, emitted)
    else:
        committed = min(max(0, count - drafts + accepted), max(0, request.num_tokens - start))
    rows = routing[offset:offset + count] if routing is not None and offset is not None else None
    _stats.observe(request, start, rows, committed, emitted)
    _stats.flush(force=stopped)
