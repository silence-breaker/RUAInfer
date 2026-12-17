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

"""Media reference rewriting and ViT UUID deduplication helpers for ``LocalControlShim``."""

from __future__ import annotations

import copy
import hashlib
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import Any

from ruainfer.media.shm_store import (
    FRAME_REF_SCHEME,
    MEDIA_REF_SCHEME,
    SHM_URI_SCHEME,
    ShmMediaStore,
)

MAX_SEEN_MM_SHAS = 2048


class MediaUuidRewriter:
    """Resolve ``ruainfer://`` / local media URIs to ``file://`` and track SHA UUIDs."""

    def __init__(
        self,
        shm_store: ShmMediaStore,
        *,
        max_seen_shas: int = MAX_SEEN_MM_SHAS,
    ) -> None:
        self._shm = shm_store
        self._max_seen = int(max_seen_shas)
        self._lock = threading.Lock()
        self._seen_shas: OrderedDict[str, None] = OrderedDict()

    def track_sha(self, resolved_url: str, sha: str | None) -> tuple[str, bool]:
        """Record ``sha`` (or hashed URL) in a bounded LRU set and return ``(uid, hit)``."""
        uid = sha or hashlib.sha256(resolved_url.encode("utf-8")).hexdigest()
        with self._lock:
            hit = uid in self._seen_shas
            if hit:
                self._seen_shas.move_to_end(uid)
            else:
                self._seen_shas[uid] = None
                if len(self._seen_shas) > self._max_seen:
                    self._seen_shas.popitem(last=False)
        return uid, hit

    def resolve_media_and_uuid(self, url_value: str) -> tuple[str, str, bool]:
        """Resolve a ``ruainfer://`` or local URI and return ``(resolved_url, uid, hit)``."""
        raw = str(url_value or "").strip()
        if raw.startswith(
            (MEDIA_REF_SCHEME, FRAME_REF_SCHEME, SHM_URI_SCHEME, "file://")
        ):
            resolved_url, sha = self._shm.resolve_media_uri(raw)
        else:
            resolved_url = raw
            sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        uid, hit = self.track_sha(resolved_url, sha)
        return resolved_url, uid, hit

    def prepare_openai_body(
        self, role: str, body: Mapping[str, Any]
    ) -> tuple[dict[str, Any], dict[str, list[str]], int, int]:
        """Rewrite OpenAI vision blocks, inject ``multi_modal_uuids``, and disable thinking."""
        out = copy.deepcopy(dict(body))
        out.pop("ruainfer_meta", None)
        has_caller_uuids = "multi_modal_uuids" in out
        img_uuids: list[str] = []
        vid_uuids: list[str] = []
        injections = hits = 0

        msgs = out.get("messages")
        if isinstance(msgs, list):
            for msg in msgs:
                content = msg.get("content") if isinstance(msg, dict) else None
                if not isinstance(content, list):
                    continue
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    btype = block.get("type")
                    for bname, key, bucket in (
                        ("image_url", "image_url", img_uuids),
                        ("video_url", "video_url", vid_uuids),
                    ):
                        if btype == bname and isinstance(block.get(key), dict):
                            raw_u = block[key].get("url")
                            if isinstance(raw_u, str) and raw_u:
                                res_u, uid, hit = self.resolve_media_and_uuid(raw_u)
                                block[key]["url"] = res_u
                                bucket.append(uid)
                                injections += 1
                                hits += int(hit)

        mm_uuids: dict[str, list[str]] = {}
        if img_uuids:
            mm_uuids["image"] = img_uuids
        if vid_uuids:
            mm_uuids["video"] = vid_uuids
        if not has_caller_uuids and mm_uuids:
            out["multi_modal_uuids"] = mm_uuids

        base_role = role.split(".", 1)[0].strip().lower()
        if base_role in {"observer", "decider"}:
            ctk = out.get("chat_template_kwargs")
            if isinstance(ctk, dict):
                ctk.setdefault("enable_thinking", False)
            elif ctk is None:
                out["chat_template_kwargs"] = {"enable_thinking": False}

        return out, mm_uuids, injections, hits

    def build_decide_media(
        self, payload: Mapping[str, Any]
    ) -> tuple[list[dict[str, Any]], dict[str, list[str]], int, int]:
        """Build resolved multimodal blocks and ``multi_modal_uuids`` for ``decide`` calls."""
        blocks: list[dict[str, Any]] = []
        img_uuids: list[str] = []
        vid_uuids: list[str] = []
        injections = hits = 0

        def _append_block(raw_item: Any, *, is_video: bool) -> None:
            nonlocal injections, hits
            s = str(raw_item or "").strip()
            if not s:
                return
            if not is_video and not s.startswith(
                (
                    MEDIA_REF_SCHEME,
                    FRAME_REF_SCHEME,
                    SHM_URI_SCHEME,
                    "file://",
                    "http://",
                    "https://",
                    "data:",
                )
            ):
                s = f"data:image/png;base64,{s}"
            elif is_video and not s.startswith(
                (
                    MEDIA_REF_SCHEME,
                    FRAME_REF_SCHEME,
                    SHM_URI_SCHEME,
                    "file://",
                    "http://",
                    "https://",
                    "data:",
                )
            ):
                s = f"data:video/mp4;base64,{s}"
            res_u, uid, hit = self.resolve_media_and_uuid(s)
            if is_video:
                blocks.append({"type": "video_url", "video_url": {"url": res_u}})
                vid_uuids.append(uid)
            else:
                blocks.append({"type": "image_url", "image_url": {"url": res_u}})
                img_uuids.append(uid)
            injections += 1
            hits += int(hit)

        for key in ("frame_refs", "images_b64", "images"):
            vals = payload.get(key)
            if isinstance(vals, Sequence) and not isinstance(vals, (str, bytes)):
                for item in vals:
                    _append_block(item, is_video=False)

        for key in ("video_refs", "videos_b64", "videos"):
            vals = payload.get(key)
            if isinstance(vals, Sequence) and not isinstance(vals, (str, bytes)):
                for item in vals:
                    _append_block(item, is_video=True)

        mm_uuids: dict[str, list[str]] = {}
        if img_uuids:
            mm_uuids["image"] = img_uuids
        if vid_uuids:
            mm_uuids["video"] = vid_uuids
        return blocks, mm_uuids, injections, hits


__all__ = ["MAX_SEEN_MM_SHAS", "MediaUuidRewriter"]
