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

"""Zero-media-copy ``LocalControlShim`` with Latest-Wins admission and session aborts."""

from __future__ import annotations

import http.client
import json
import socket
import ssl
import threading
import time
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx

from ruainfer.media.shm_store import ShmMediaStore
from ruainfer.orchestrator.fast_decider import (
    FastLogprobDecider,
    chat_completions_url,
)
from ruainfer.orchestrator.media_rewriter import MediaUuidRewriter
from ruainfer.orchestrator.metrics import RequestMetrics


class AdmissionRejected(RuntimeError):
    """Raised when a stale-epoch or superseded streaming request is dropped."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = int(status_code)
        self.code = code


def _root_url(base_url: str) -> str:
    b = base_url.rstrip("/")
    for sfx in ("/v1/chat/completions", "/chat/completions", "/v1"):
        if b.endswith(sfx):
            return b[: -len(sfx)]
    return b


def _parse_int_opt(val: Any) -> int | None:
    if val is None or val == "":
        return None
    return int(val)


@dataclass
class _InflightRequest:
    request_id: int
    role: str
    session_id: str
    epoch: int | None
    supersede_group: str
    obs_seq: int | None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    cancel_reason: str = ""
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _response: Any = None
    _sock: socket.socket | None = None

    def attach_socket(self, sock: socket.socket | None) -> bool:
        with self._lock:
            self._sock = sock
            if self.cancel_event.is_set():
                if sock is not None:
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                return False
            return True

    def attach_response(self, resp: Any) -> bool:
        with self._lock:
            self._response = resp
            if self.cancel_event.is_set():
                try:
                    resp.close()
                except Exception:
                    pass
                return False
            return True

    def cancel(self, reason: str) -> None:
        with self._lock:
            if not self.cancel_event.is_set():
                self.cancel_reason = reason
                self.cancel_event.set()
            sock, resp = self._sock, self._response
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        if resp is not None:
            try:
                resp.close()
            except Exception:
                pass


class LocalControlShim:
    """Zero-media-copy control shim with ViT UUID injection, Latest-Wins, and abort."""

    def __init__(
        self,
        *,
        shm_store: ShmMediaStore | None = None,
        metrics: RequestMetrics | None = None,
        request_timeout_s: float = 120.0,
    ) -> None:
        self._shm = shm_store or ShmMediaStore()
        self._metrics = metrics or RequestMetrics()
        self._timeout_s = float(request_timeout_s)
        self._rewriter = MediaUuidRewriter(self._shm)
        self._lock = threading.Lock()
        self._upstreams: dict[str, tuple[str, str]] = {}
        self._session_min_epoch: dict[str, int] = {}
        self._latest_seq: dict[tuple[str, str], int] = {}
        self._inflight: dict[int, _InflightRequest] = {}
        self._next_req_id = 0

    @property
    def shm(self) -> ShmMediaStore:
        """Return the ``ShmMediaStore`` bound to this shim."""
        return self._shm

    def set_upstreams(self, upstreams: Mapping[str, tuple[str, str]]) -> None:
        """Register upstream ``(url, model_id)`` targets keyed by logical role."""
        with self._lock:
            self._upstreams = {
                str(k).lower(): (str(u), str(m)) for k, (u, m) in upstreams.items() if u
            }

    def resolve_upstream(self, role: str) -> tuple[str, str]:
        """Return ``(base_url, model_id)`` for ``role`` or raise ``KeyError``."""
        key = str(role or "").strip().lower()
        with self._lock:
            if key in self._upstreams:
                return self._upstreams[key]
            base_key = key.split(".", 1)[0]
            if base_key in self._upstreams:
                return self._upstreams[base_key]
        raise KeyError(f"no upstream registered for OpenAI role {role!r}")

    def resolve_decider_upstream(
        self, preferred_role: str = "decider"
    ) -> tuple[str, str]:
        """Pick upstream for ``/v1/ruainfer/decide`` (``decider -> observer -> planner``)."""
        with self._lock:
            for cand in (preferred_role, "decider", "observer", "planner"):
                key = str(cand or "").strip().lower()
                if key in self._upstreams:
                    return self._upstreams[key]
        raise KeyError("no decider, observer, or planner OpenAI upstream registered")

    def resolve_media_and_uuid(self, url_value: str) -> tuple[str, str, bool]:
        """Resolve ``ruainfer://`` or local URL and report ``(resolved_url, uuid, hit)``."""
        return self._rewriter.resolve_media_and_uuid(url_value)

    def build_decide_media(
        self, payload: Mapping[str, Any]
    ) -> tuple[list[dict[str, Any]], dict[str, list[str]], int, int]:
        """Build resolved multimodal blocks and ``multi_modal_uuids`` for ``decide``."""
        return self._rewriter.build_decide_media(payload)

    def prepare_openai_body(
        self, role: str, body: Mapping[str, Any]
    ) -> tuple[dict[str, Any], int, int]:
        """Rewrite ``ruainfer://`` URIs, inject ``multi_modal_uuids``, and enforce policy."""
        out, mm_uuids, injections, hits = self._rewriter.prepare_openai_body(role, body)
        if mm_uuids and "multi_modal_uuids" not in body:
            self._metrics.record_control_plane(
                vit_uuid_injections=injections,
                vit_uuid_cache_hits=hits,
            )
        return out, injections, hits

    def _begin_request(
        self,
        role: str,
        headers: Mapping[str, str],
        body: Mapping[str, Any],
    ) -> _InflightRequest:
        meta = body.get("ruainfer_meta")
        meta_map = meta if isinstance(meta, Mapping) else {}
        low_hdr = {k.lower(): v for k, v in headers.items()}

        sid = str(
            low_hdr.get("x-ruainfer-session") or meta_map.get("session_id") or ""
        ).strip()
        epoch = _parse_int_opt(
            low_hdr.get("x-ruainfer-epoch")
            if "x-ruainfer-epoch" in low_hdr
            else meta_map.get("epoch")
        )
        sup = str(
            low_hdr.get("x-ruainfer-supersede") or meta_map.get("supersede_group") or ""
        ).strip()
        obs_seq = _parse_int_opt(
            low_hdr.get("x-ruainfer-obs-seq")
            if "x-ruainfer-obs-seq" in low_hdr
            else meta_map.get("obs_seq")
        )

        to_cancel: list[_InflightRequest] = []
        with self._lock:
            if sid and epoch is not None:
                min_ep = self._session_min_epoch.get(sid, 0)
                if epoch < min_ep:
                    raise AdmissionRejected(
                        409,
                        "stale_epoch",
                        f"session {sid!r} epoch {epoch} < min_epoch {min_ep}",
                    )
            if sup and obs_seq is not None:
                skey = (sid, sup)
                prev_seq = self._latest_seq.get(skey)
                if prev_seq is not None and obs_seq < prev_seq:
                    self._metrics.record_control_plane(stale_dropped=1)
                    raise AdmissionRejected(
                        409,
                        "stale_dropped",
                        f"obs_seq {obs_seq} superseded by {prev_seq} in {sup!r}",
                    )
                self._latest_seq[skey] = obs_seq
                for active in self._inflight.values():
                    if (
                        active.session_id == sid
                        and active.supersede_group == sup
                        and active.obs_seq is not None
                        and active.obs_seq < obs_seq
                    ):
                        to_cancel.append(active)
            self._next_req_id += 1
            req = _InflightRequest(
                request_id=self._next_req_id,
                role=role,
                session_id=sid,
                epoch=epoch,
                supersede_group=sup,
                obs_seq=obs_seq,
            )
            self._inflight[req.request_id] = req

        if to_cancel:
            self._metrics.record_control_plane(stale_dropped=len(to_cancel))
            for victim in to_cancel:
                victim.cancel("stale_dropped")
        return req

    def _end_request(self, req: _InflightRequest) -> None:
        with self._lock:
            self._inflight.pop(req.request_id, None)

    def abort_session(
        self,
        session_id: str,
        *,
        min_epoch: int | None = None,
        roles: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Advance session generation fence and cancel matching in-flight streams."""
        role_set = (
            {str(r).strip().lower() for r in roles if str(r).strip()} if roles else None
        )
        victims: list[_InflightRequest] = []
        with self._lock:
            cur = self._session_min_epoch.get(session_id, 0)
            target_ep = max(cur, int(min_epoch)) if min_epoch is not None else cur + 1
            self._session_min_epoch[session_id] = target_ep
            for active in self._inflight.values():
                if active.session_id != session_id:
                    continue
                if role_set is not None:
                    rlow = active.role.lower()
                    if rlow not in role_set and rlow.split(".", 1)[0] not in role_set:
                        continue
                if active.epoch is None or active.epoch < target_ep:
                    victims.append(active)
        for victim in victims:
            victim.cancel("session_aborted")
        self._metrics.record_control_plane(session_aborts=1)
        return {
            "ok": True,
            "session_id": session_id,
            "min_epoch": target_ep,
            "aborted": len(victims),
        }

    def proxy_chat_completions(
        self,
        role: str,
        body: Mapping[str, Any],
        *,
        headers: Mapping[str, str],
        on_start: Callable[[int, str, int | None], None],
        on_chunk: Callable[[bytes], None],
        timeout_s: float | None = None,
    ) -> None:
        """Forward an OpenAI ``/v1/chat/completions`` call with zero-copy rewrite."""
        base_url, default_model = self.resolve_upstream(role)
        req = self._begin_request(role, headers, body)
        eff_timeout = float(timeout_s) if timeout_s is not None else self._timeout_s
        t0 = time.perf_counter()
        try:
            fwd_body, _, _ = self.prepare_openai_body(role, body)
            if not fwd_body.get("model") and default_model:
                fwd_body["model"] = default_model
            is_stream = bool(fwd_body.get("stream"))
            fwd_headers = {"Content-Type": "application/json"}
            if auth := headers.get("Authorization") or headers.get("authorization"):
                fwd_headers["Authorization"] = auth
            if is_stream:
                fwd_headers["Accept"] = "text/event-stream"

            url = chat_completions_url(base_url)
            if not is_stream:
                with httpx.Client(timeout=eff_timeout, trust_env=False) as client:
                    resp = client.post(url, json=fwd_body, headers=fwd_headers)
                    if req.cancel_event.is_set():
                        return
                    on_start(
                        resp.status_code,
                        resp.headers.get("content-type", "application/json"),
                        len(resp.content),
                    )
                    on_chunk(resp.content)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    usage = {}
                    if resp.status_code == 200:
                        try:
                            usage = resp.json().get("usage") or {}
                        except Exception:
                            usage = {}
                    self._metrics.record(
                        role,
                        req.obs_seq or 0,
                        prompt_tokens=usage.get("prompt_tokens"),
                        output_tokens=usage.get("completion_tokens"),
                        latency_ms=dt_ms,
                        ok=resp.status_code == 200,
                    )
                    return

            parsed = urllib.parse.urlsplit(url)
            host = parsed.hostname or "127.0.0.1"
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            req_path = parsed.path or "/v1/chat/completions"
            if parsed.query:
                req_path = f"{req_path}?{parsed.query}"
            conn: http.client.HTTPConnection = (
                http.client.HTTPSConnection(
                    host,
                    port,
                    timeout=eff_timeout,
                    context=ssl.create_default_context(),
                )
                if parsed.scheme == "https"
                else http.client.HTTPConnection(host, port, timeout=eff_timeout)
            )
            resp_obj: http.client.HTTPResponse | None = None
            try:
                conn.connect()
                if conn.sock is not None:
                    try:
                        conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    except OSError:
                        pass
                if not req.attach_socket(conn.sock):
                    return
                payload_bytes = json.dumps(fwd_body).encode("utf-8")
                stream_hdrs = {
                    **fwd_headers,
                    "Connection": "close",
                    "Content-Length": str(len(payload_bytes)),
                }
                conn.request("POST", req_path, body=payload_bytes, headers=stream_hdrs)
                resp_obj = conn.getresponse()
                if not req.attach_response(resp_obj):
                    return
                on_start(
                    resp_obj.status,
                    resp_obj.getheader("Content-Type") or "text/event-stream",
                    None,
                )
                while not req.cancel_event.is_set():
                    try:
                        chunk = resp_obj.read1(16384)
                    except (OSError, http.client.HTTPException):
                        if req.cancel_event.is_set():
                            break
                        raise
                    if not chunk:
                        break
                    on_chunk(chunk)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self._metrics.record(
                    role,
                    req.obs_seq or 0,
                    latency_ms=dt_ms,
                    ok=resp_obj.status == 200 and not req.cancel_event.is_set(),
                )
            finally:
                if resp_obj is not None:
                    try:
                        resp_obj.close()
                    except Exception:
                        pass
                try:
                    conn.close()
                except Exception:
                    pass
        finally:
            self._end_request(req)

    def proxy_simple_get(self, role: str, suffix: str) -> tuple[int, str, bytes]:
        """Forward ``GET /v1/models`` or ``GET /health`` for a proxied role."""
        base_url, _ = self.resolve_upstream(role)
        target = (
            f"{_root_url(base_url)}{suffix}"
            if suffix.startswith("/v1/")
            else f"{_root_url(base_url)}/{suffix.lstrip('/')}"
        )
        with httpx.Client(
            timeout=min(self._timeout_s, 10.0), trust_env=False
        ) as client:
            resp = client.get(target)
            return (
                resp.status_code,
                resp.headers.get("content-type", "application/json"),
                resp.content,
            )


__all__ = [
    "AdmissionRejected",
    "FastLogprobDecider",
    "LocalControlShim",
]
