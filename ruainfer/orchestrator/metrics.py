# Copyright 2026 The RUAInfer Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Per-request inference telemetry, JSONL sink, and scheduler span joining."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from threading import Lock
from typing import Any
from urllib.parse import urlsplit

_STATS_RE = re.compile(
    r"ReqTimeStats\(rid=(?P<rid>[^,]+), input_len=(?P<prompt>\d+), "
    r"cached_input_len=(?P<cached>\d+), output_len=(?P<output>\d+),.*?"
    r"prefill_ms=(?P<prefill>[\d.]+), decode_ms=(?P<decode>[\d.]+)"
)


def parse_scheduler_stats_line(line: str) -> dict[str, Any] | None:
    """Parse one scheduler ``ReqTimeStats(...)`` line if present."""
    match = _STATS_RE.search(line)
    if match is None:
        return None
    return {
        "rid": match.group("rid"),
        "prompt": int(match.group("prompt")),
        "cached": int(match.group("cached")),
        "output": int(match.group("output")),
        "prefill_ms": float(match.group("prefill")),
        "decode_ms": float(match.group("decode")),
    }


def find_scheduler_log(base_url: str) -> Path | None:
    """Locate a local engine stdout log by port when running on loopback."""
    override = os.getenv("RUAINFER_TIMING_LOG")
    if override:
        return Path(override)
    url = urlsplit(base_url)
    if url.hostname not in ("localhost", "127.0.0.1", "::1"):
        return None
    port = str(url.port or 80).encode()
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            args = (proc / "cmdline").read_bytes().split(b"\0")
            if b"--port" in args:
                idx = args.index(b"--port")
                if idx + 1 < len(args) and args[idx + 1] == port:
                    fd_path = (proc / "fd/1").resolve()
                    if fd_path.is_file():
                        return fd_path
        except (OSError, IndexError):
            continue
    return None


class RequestMetrics:
    """Thread-safe per-request latency and token counter store with JSONL output."""

    def __init__(
        self,
        output_dir: str | Path | None = None,
        scheduler_log: str | Path | None = None,
    ) -> None:
        self.output_path = (
            Path(output_dir) / "inference_requests.jsonl"
            if output_dir is not None
            else None
        )
        self.rows: list[dict[str, Any]] = []
        self._lock = Lock()
        self._spans: dict[str, dict[str, Any]] = {}
        self._reader = None
        self._cp_counters: dict[str, int] = {
            "media_uploads": 0,
            "media_bytes": 0,
            "observation_uploads": 0,
            "vit_uuid_injections": 0,
            "vit_uuid_cache_hits": 0,
            "stale_dropped": 0,
            "session_aborts": 0,
            "kv_evictions": 0,
        }
        self._decide_latencies_ms: list[float] = []
        if scheduler_log is not None:
            log_path = Path(scheduler_log)
            if log_path.is_file():
                self._reader = log_path.open("r", encoding="utf-8", errors="replace")

    def _poll_scheduler_spans(self) -> None:
        if self._reader is None:
            return
        for line in self._reader:
            parsed = parse_scheduler_stats_line(line)
            if parsed is not None:
                self._spans[parsed["rid"]] = parsed

    def record_control_plane(
        self,
        *,
        media_uploads: int = 0,
        media_bytes: int = 0,
        observation_uploads: int = 0,
        vit_uuid_injections: int = 0,
        vit_uuid_cache_hits: int = 0,
        stale_dropped: int = 0,
        session_aborts: int = 0,
        kv_evictions: int = 0,
        decide_latency_ms: float | None = None,
    ) -> None:
        """Increment control-plane telemetry counters safely across threads."""
        with self._lock:
            deltas = {
                "media_uploads": media_uploads,
                "media_bytes": media_bytes,
                "observation_uploads": observation_uploads,
                "vit_uuid_injections": vit_uuid_injections,
                "vit_uuid_cache_hits": vit_uuid_cache_hits,
                "stale_dropped": stale_dropped,
                "session_aborts": session_aborts,
                "kv_evictions": kv_evictions,
            }
            for k, v in deltas.items():
                if v:
                    self._cp_counters[k] += int(v)
            if decide_latency_ms is not None:
                self._decide_latencies_ms.append(float(decide_latency_ms))

    def record(
        self,
        role: str,
        step_or_turn: int,
        request_id: str | None = None,
        prompt_tokens: int | None = None,
        cached_tokens: int | None = None,
        output_tokens: int | None = None,
        *,
        latency_ms: float | None = None,
        ok: bool = True,
    ) -> dict[str, Any]:
        """Record one inference request event."""
        with self._lock:
            self._poll_scheduler_spans()
            span = self._spans.get(request_id) if request_id else None
            row = {
                "role": role,
                "step": int(step_or_turn),
                "request_id": request_id,
                "prompt_tokens": (
                    span["prompt"] if span is not None else prompt_tokens
                ),
                "cached_tokens": (
                    span["cached"] if span is not None else cached_tokens
                ),
                "output_tokens": (
                    span["output"] if span is not None else output_tokens
                ),
                "prefill_ms": span["prefill_ms"] if span is not None else None,
                "decode_ms": span["decode_ms"] if span is not None else None,
                "latency_ms": float(latency_ms) if latency_ms is not None else None,
                "ok": bool(ok),
            }
            self.rows.append(row)
            return dict(row)

    def summary(self) -> dict[str, Any]:
        """Return aggregate request counts and token/latency statistics."""
        with self._lock:
            by_role: dict[str, dict[str, Any]] = {}
            for row in self.rows:
                role = row["role"]
                bucket = by_role.setdefault(
                    role,
                    {
                        "count": 0,
                        "prompt_tokens": 0,
                        "cached_tokens": 0,
                        "output_tokens": 0,
                        "latencies_ms": [],
                    },
                )
                bucket["count"] += 1
                bucket["prompt_tokens"] += int(row.get("prompt_tokens") or 0)
                bucket["cached_tokens"] += int(row.get("cached_tokens") or 0)
                bucket["output_tokens"] += int(row.get("output_tokens") or 0)
                if row.get("latency_ms") is not None:
                    bucket["latencies_ms"].append(float(row["latency_ms"]))
            roles_out: dict[str, Any] = {}
            for role, bucket in by_role.items():
                lats = bucket.pop("latencies_ms")
                bucket["mean_latency_ms"] = sum(lats) / len(lats) if lats else 0.0
                roles_out[role] = bucket
            dlats = sorted(self._decide_latencies_ms)
            n_d = len(dlats)

            def _pct(q: float) -> float:
                if not dlats:
                    return 0.0
                idx = min(n_d - 1, max(0, int(round(q * (n_d - 1)))))
                return dlats[idx]

            cp_out: dict[str, Any] = {
                **self._cp_counters,
                "decide": {
                    "count": n_d,
                    "p50_ms": _pct(0.50),
                    "p95_ms": _pct(0.95),
                    "p99_ms": _pct(0.99),
                },
            }
            return {
                "total_requests": len(self.rows),
                "roles": roles_out,
                "control_plane": cp_out,
                **self._cp_counters,
            }

    def flush(self) -> Path | None:
        """Write recorded rows to ``inference_requests.jsonl`` if configured."""
        if self.output_path is None:
            return None
        with self._lock:
            self._poll_scheduler_spans()
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            with self.output_path.open("w", encoding="utf-8") as handle:
                for row in self.rows:
                    handle.write(json.dumps(row) + "\n")
            return self.output_path

    def close(self) -> None:
        """Flush metrics to disk and close any open scheduler log reader."""
        self.flush()
        with self._lock:
            if self._reader is not None:
                self._reader.close()
                self._reader = None
