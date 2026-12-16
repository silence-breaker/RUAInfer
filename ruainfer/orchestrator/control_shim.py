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

"""Zero-media-copy LocalControlShim and 1-token logprob FastLogprobDecider."""

from __future__ import annotations

import copy
import hashlib
import http.client
import json
import math
import socket
import ssl
import threading
import time
import urllib.parse
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import httpx

from ruainfer.media.shm_store import (
    FRAME_REF_SCHEME,
    MEDIA_REF_SCHEME,
    SHM_URI_SCHEME,
    ShmMediaStore,
)
from ruainfer.orchestrator.metrics import RequestMetrics

_MAX_SEEN_MM_SHAS = 2048
_FAST_DECIDE_SYSTEM = (
    "You are a fast embodied robot classifier. Answer using ONLY the requested token."
)


class AdmissionRejected(RuntimeError):
    """Raised when a stale-epoch or superseded streaming request is dropped."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = int(status_code)
        self.code = code


def _chat_url(base_url: str) -> str:
    b = base_url.rstrip("/")
    if b.endswith("/chat/completions"):
        return b
    return f"{b}/chat/completions" if b.endswith("/v1") else f"{b}/v1/chat/completions"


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


def _norm_token(tok: str) -> str:
    return tok.strip().lower().strip(".:,;!?\"'()[]{}")


def _extract_top_logprobs(choice: Mapping[str, Any]) -> list[tuple[str, float]]:
    lp = choice.get("logprobs")
    if not isinstance(lp, Mapping):
        return []
    content = lp.get("content")
    if (
        not isinstance(content, list)
        or not content
        or not isinstance(content[0], Mapping)
    ):
        return []
    top = content[0].get("top_logprobs")
    out: list[tuple[str, float]] = []
    if isinstance(top, list):
        for item in top:
            if isinstance(item, Mapping) and isinstance(item.get("token"), str):
                raw_lp = item.get("logprob")
                if isinstance(raw_lp, (int, float)) and math.isfinite(float(raw_lp)):
                    out.append((item["token"], float(raw_lp)))
    if not out and isinstance(content[0].get("token"), str):
        raw_lp = content[0].get("logprob", 0.0)
        if isinstance(raw_lp, (int, float)) and math.isfinite(float(raw_lp)):
            out.append((content[0]["token"], float(raw_lp)))
    return out


def _score_question_reply(
    q: Mapping[str, Any], choice: Mapping[str, Any]
) -> dict[str, Any]:
    kind = str(q.get("kind") or "yes_no").strip().lower()
    name = str(q.get("name") or "question")
    msg = choice.get("message")
    raw_text = str(msg.get("content") or "") if isinstance(msg, Mapping) else ""
    tops = _extract_top_logprobs(choice)

    if kind == "yes_no":
        p_yes = 0.0
        p_no = 0.0
        for tok, lp in tops:
            nt = _norm_token(tok)
            prob = math.exp(max(-50.0, min(0.0, lp)))
            if nt in {"yes", "y", "true", "1"} or nt.startswith("yes"):
                p_yes += prob
            elif nt in {"no", "n", "false", "0"} or nt.startswith("no"):
                p_no += prob
        tot = p_yes + p_no
        if tot > 0.0:
            prob = max(0.0, min(1.0, p_yes / tot))
        else:
            nt = _norm_token(raw_text)
            if nt.startswith(("yes", "true", "1")):
                prob = 1.0
            elif nt.startswith(("no", "false", "0")):
                prob = 0.0
            else:
                prob = 0.5
        return {
            "name": name,
            "kind": "yes_no",
            "answer": prob >= 0.5,
            "probability": round(prob, 6),
        }

    if kind == "choice":
        opts = [str(o) for o in (q.get("options") or ())]
        if not opts:
            return {
                "name": name,
                "kind": "choice",
                "choice": raw_text.strip(),
                "probabilities": {},
            }
        letters = [chr(ord("A") + i) for i in range(len(opts))]
        weights = [0.0] * len(opts)
        for tok, lp in tops:
            nt = _norm_token(tok).upper()
            prob = math.exp(max(-50.0, min(0.0, lp)))
            for idx, (let, opt) in enumerate(zip(letters, opts)):
                if nt == let or nt == opt.strip().upper():
                    weights[idx] += prob
                    break
        tot = sum(weights)
        if tot > 0.0:
            probs = {opt: round(w / tot, 6) for opt, w in zip(opts, weights)}
            best_idx = max(range(len(opts)), key=lambda i: weights[i])
        else:
            nt = _norm_token(raw_text).upper()
            best_idx = 0
            for idx, (let, opt) in enumerate(zip(letters, opts)):
                if nt.startswith(let) or opt.strip().upper() == nt:
                    best_idx = idx
                    break
            probs = {opt: (1.0 if i == best_idx else 0.0) for i, opt in enumerate(opts)}
        return {
            "name": name,
            "kind": "choice",
            "choice": opts[best_idx],
            "probabilities": probs,
        }

    if kind == "score":
        levels = max(2, min(10, int(q.get("levels") or 5)))
        weights = [0.0] * levels
        for tok, lp in tops:
            nt = _norm_token(tok)
            if nt.isdigit():
                val = int(nt)
                if 0 <= val < levels:
                    weights[val] += math.exp(max(-50.0, min(0.0, lp)))
        tot = sum(weights)
        if tot > 0.0:
            score = sum(k * w for k, w in enumerate(weights)) / tot
        else:
            nt = _norm_token(raw_text)
            score = float(int(nt)) if nt.isdigit() and 0 <= int(nt) < levels else 0.0
        return {"name": name, "kind": "score", "score": round(score, 6)}

    raise ValueError(f"unsupported decide question kind: {kind!r}")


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
            sock = self._sock
            resp = self._response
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
        self._lock = threading.Lock()
        self._upstreams: dict[str, tuple[str, str]] = {}
        self._seen_shas: OrderedDict[str, None] = OrderedDict()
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
        candidates = (preferred_role, "decider", "observer", "planner")
        with self._lock:
            for cand in candidates:
                key = str(cand or "").strip().lower()
                if key in self._upstreams:
                    return self._upstreams[key]
        raise KeyError("no decider, observer, or planner OpenAI upstream registered")

    def _track_sha(self, resolved_url: str, sha: str | None) -> tuple[str, bool]:
        uid = sha or hashlib.sha256(resolved_url.encode("utf-8")).hexdigest()
        with self._lock:
            hit = uid in self._seen_shas
            if hit:
                self._seen_shas.move_to_end(uid)
            else:
                self._seen_shas[uid] = None
                if len(self._seen_shas) > _MAX_SEEN_MM_SHAS:
                    self._seen_shas.popitem(last=False)
        return uid, hit

    def resolve_media_and_uuid(self, url_value: str) -> tuple[str, str, bool]:
        """Resolve ``ruainfer://`` or local URL and report ``(resolved_url, uuid, hit)``."""
        raw = str(url_value or "").strip()
        if raw.startswith(
            (MEDIA_REF_SCHEME, FRAME_REF_SCHEME, SHM_URI_SCHEME, "file://")
        ):
            resolved_url, sha = self._shm.resolve_media_uri(raw)
        else:
            resolved_url = raw
            sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        uid, hit = self._track_sha(resolved_url, sha)
        return resolved_url, uid, hit

    def prepare_openai_body(
        self, role: str, body: Mapping[str, Any]
    ) -> tuple[dict[str, Any], int, int]:
        """Rewrite ``ruainfer://`` URIs, inject ``multi_modal_uuids``, and enforce role policy."""
        out = copy.deepcopy(dict(body))
        out.pop("ruainfer_meta", None)
        has_caller_uuids = "multi_modal_uuids" in out

        img_uuids: list[str] = []
        vid_uuids: list[str] = []
        injections = 0
        hits = 0

        msgs = out.get("messages")
        if isinstance(msgs, list):
            for msg in msgs:
                if not isinstance(msg, dict):
                    continue
                content = msg.get("content")
                if not isinstance(content, list):
                    continue
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    btype = block.get("type")
                    if btype == "image_url" and isinstance(
                        block.get("image_url"), dict
                    ):
                        raw_u = block["image_url"].get("url")
                        if isinstance(raw_u, str) and raw_u:
                            res_u, uid, hit = self.resolve_media_and_uuid(raw_u)
                            block["image_url"]["url"] = res_u
                            img_uuids.append(uid)
                            injections += 1
                            hits += int(hit)
                    elif btype == "video_url" and isinstance(
                        block.get("video_url"), dict
                    ):
                        raw_u = block["video_url"].get("url")
                        if isinstance(raw_u, str) and raw_u:
                            res_u, uid, hit = self.resolve_media_and_uuid(raw_u)
                            block["video_url"]["url"] = res_u
                            vid_uuids.append(uid)
                            injections += 1
                            hits += int(hit)

        if not has_caller_uuids and (img_uuids or vid_uuids):
            mm_uuids: dict[str, list[str]] = {}
            if img_uuids:
                mm_uuids["image"] = img_uuids
            if vid_uuids:
                mm_uuids["video"] = vid_uuids
            out["multi_modal_uuids"] = mm_uuids
            self._metrics.record_control_plane(
                vit_uuid_injections=injections,
                vit_uuid_cache_hits=hits,
            )

        base_role = role.split(".", 1)[0].strip().lower()
        if base_role in {"observer", "decider"}:
            ctk = out.get("chat_template_kwargs")
            if isinstance(ctk, dict):
                ctk.setdefault("enable_thinking", False)
            elif ctk is None:
                out["chat_template_kwargs"] = {"enable_thinking": False}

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

            url = _chat_url(base_url)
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
            if parsed.scheme == "https":
                conn: http.client.HTTPConnection = http.client.HTTPSConnection(
                    host,
                    port,
                    timeout=eff_timeout,
                    context=ssl.create_default_context(),
                )
            else:
                conn = http.client.HTTPConnection(host, port, timeout=eff_timeout)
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
        if suffix.startswith("/v1/"):
            target = f"{_root_url(base_url)}{suffix}"
        else:
            target = f"{_root_url(base_url)}/{suffix.lstrip('/')}"
        with httpx.Client(
            timeout=min(self._timeout_s, 10.0), trust_env=False
        ) as client:
            resp = client.get(target)
            return (
                resp.status_code,
                resp.headers.get("content-type", "application/json"),
                resp.content,
            )


class FastLogprobDecider:
    """1-token ``logprobs`` multimodal classifier built over ``LocalControlShim``."""

    def __init__(
        self,
        shim: LocalControlShim,
        *,
        metrics: RequestMetrics | None = None,
        timeout_s: float = 5.0,
    ) -> None:
        self._shim = shim
        self._metrics = metrics
        self._timeout_s = float(timeout_s)

    def _build_media(
        self, payload: Mapping[str, Any]
    ) -> tuple[list[dict[str, Any]], dict[str, list[str]], int, int]:
        blocks: list[dict[str, Any]] = []
        img_uuids: list[str] = []
        vid_uuids: list[str] = []
        injections = 0
        hits = 0

        def _add_image(raw_item: Any) -> None:
            nonlocal injections, hits
            s = str(raw_item or "").strip()
            if not s:
                return
            if s.startswith(
                ("http://", "https://", "file://", "data:", "ruainfer://", "shm://")
            ):
                uri = s
            else:
                uri = f"data:image/png;base64,{s}"
            res_u, uid, hit = self._shim.resolve_media_and_uuid(uri)
            blocks.append({"type": "image_url", "image_url": {"url": res_u}})
            img_uuids.append(uid)
            injections += 1
            hits += int(hit)

        def _add_video(raw_item: Any) -> None:
            nonlocal injections, hits
            s = str(raw_item or "").strip()
            if not s:
                return
            if s.startswith(
                ("http://", "https://", "file://", "data:", "ruainfer://", "shm://")
            ):
                uri = s
            else:
                uri = f"data:video/mp4;base64,{s}"
            res_u, uid, hit = self._shim.resolve_media_and_uuid(uri)
            blocks.append({"type": "video_url", "video_url": {"url": res_u}})
            vid_uuids.append(uid)
            injections += 1
            hits += int(hit)

        for key in ("frame_refs", "images_b64", "images"):
            vals = payload.get(key)
            if isinstance(vals, Sequence) and not isinstance(vals, (str, bytes)):
                for item in vals:
                    _add_image(item)

        for key in ("video_refs", "videos_b64", "videos"):
            vals = payload.get(key)
            if isinstance(vals, Sequence) and not isinstance(vals, (str, bytes)):
                for item in vals:
                    _add_video(item)

        mm_uuids: dict[str, list[str]] = {}
        if img_uuids:
            mm_uuids["image"] = img_uuids
        if vid_uuids:
            mm_uuids["video"] = vid_uuids
        return blocks, mm_uuids, injections, hits

    @staticmethod
    def _question_prompt(
        q: Mapping[str, Any], *, text: str, state: Mapping[str, Any] | None
    ) -> str:
        kind = str(q.get("kind") or "yes_no").strip().lower()
        question_text = str(q.get("prompt") or q.get("question") or q.get("name") or "")
        parts: list[str] = []
        if text:
            parts.append(f"Context: {text}")
        if state:
            parts.append(
                f"State: {json.dumps(dict(state), ensure_ascii=False, default=str)}"
            )
        if kind == "yes_no":
            parts.append(
                f"Question: {question_text}\nReply with exactly one token: Yes or No."
            )
        elif kind == "choice":
            opts = [str(o) for o in (q.get("options") or ())]
            labeled = "\n".join(f"{chr(ord('A') + i)}. {o}" for i, o in enumerate(opts))
            parts.append(
                f"Question: {question_text}\nOptions:\n{labeled}\nReply with ONLY the single option letter."
            )
        elif kind == "score":
            levels = max(2, min(10, int(q.get("levels") or 5)))
            parts.append(
                f"Question: {question_text}\nReply with ONLY one integer from 0 to {levels - 1}."
            )
        else:
            raise ValueError(f"unsupported decide question kind: {kind!r}")
        return "\n".join(parts)

    def decide(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Evaluate typed questions via parallel 1-token ``logprobs`` VLM calls."""
        t0 = time.perf_counter()
        raw_qs = payload.get("questions")
        if not isinstance(raw_qs, list) or not raw_qs:
            raise ValueError("decide requires non-empty 'questions' list")
        questions = [q for q in raw_qs if isinstance(q, Mapping)]
        if len(questions) != len(raw_qs):
            raise ValueError("each entry in 'questions' must be a mapping")

        pref_role = str(payload.get("role") or "decider")
        base_url, model_id = self._shim.resolve_decider_upstream(pref_role)
        chat_url = _chat_url(base_url)

        text = str(payload.get("text") or "")
        raw_state = payload.get("state")
        state = raw_state if isinstance(raw_state, Mapping) else None
        media_blocks, mm_uuids, inj, hits = self._build_media(payload)
        if self._metrics is not None and inj:
            self._metrics.record_control_plane(
                vit_uuid_injections=inj,
                vit_uuid_cache_hits=hits,
            )

        def _eval_one(q: Mapping[str, Any]) -> dict[str, Any]:
            prompt_str = self._question_prompt(q, text=text, state=state)
            content: Any = (
                [{"type": "text", "text": prompt_str}, *media_blocks]
                if media_blocks
                else prompt_str
            )
            req_body: dict[str, Any] = {
                "model": model_id,
                "messages": [
                    {"role": "system", "content": _FAST_DECIDE_SYSTEM},
                    {"role": "user", "content": content},
                ],
                "temperature": 0.0,
                "max_tokens": 1,
                "logprobs": True,
                "top_logprobs": 5,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            if mm_uuids:
                req_body["multi_modal_uuids"] = mm_uuids
            with httpx.Client(timeout=self._timeout_s, trust_env=False) as client:
                resp = client.post(chat_url, json=req_body)
                resp.raise_for_status()
                data = resp.json()
            choices = data.get("choices")
            if (
                not isinstance(choices, list)
                or not choices
                or not isinstance(choices[0], Mapping)
            ):
                raise RuntimeError(f"decide upstream returned empty choices: {data}")
            return _score_question_reply(q, choices[0])

        if len(questions) == 1:
            answers = [_eval_one(questions[0])]
        else:
            with ThreadPoolExecutor(max_workers=min(4, len(questions))) as pool:
                answers = list(pool.map(_eval_one, questions))

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if self._metrics is not None:
            self._metrics.record_control_plane(decide_latency_ms=latency_ms)
            self._metrics.record(
                "decider",
                0,
                latency_ms=latency_ms,
                output_tokens=len(answers),
                ok=True,
            )
        return {
            "ok": True,
            "backend": f"ruainfer-logprob:{model_id}"
            if model_id
            else "ruainfer-logprob",
            "model": model_id,
            "latency_ms": latency_ms,
            "answers": answers,
        }


__all__ = [
    "AdmissionRejected",
    "FastLogprobDecider",
    "LocalControlShim",
]
