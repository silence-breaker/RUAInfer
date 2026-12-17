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

"""Single-host ``/dev/shm`` zero-copy media store with static-reference pinning."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.parse
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .image_io import (
    decode_bytes_to_rgb,
    decode_image_rgb,
    encode_png_stdlib,
    file_url_to_path,
    image_sha256,
    normalize_rgb_array,
    resize_rgb_array,
)
from .shm_refs import (
    DEFAULT_SHM_MEDIA_ROOT,
    EXT_BY_MEDIA_TYPE,
    FRAME_REF_SCHEME,
    MEDIA_REF_SCHEME,
    SHM_MEDIA_ROOT_ENV,
    SHM_URI_SCHEME,
    ShmFrameRef,
    ShmMediaRef,
    atomic_write_bytes,
    atomic_write_npy,
    cleanup_shm_root,
    extract_observation_items,
    is_allowed_shm_path,
    is_pinned_media,
    is_shm_media_uri,
    parse_frame_ref,
    parse_frame_uri_options,
    sanitize_media_stem,
    validate_frame_id,
)

_MAX_PINNED_MEDIA = 64


class ShmMediaStore:
    """Content-addressed single-host ``/dev/shm`` store backed by ``.npy`` mmap and ``.png``."""

    def __init__(
        self, root: str | Path | None = None, *, max_ring_items: int = 128
    ) -> None:
        if root is None:
            env_root = os.environ.get(SHM_MEDIA_ROOT_ENV)
            base = Path(env_root) if env_root else DEFAULT_SHM_MEDIA_ROOT
        else:
            base = Path(root)
        if int(max_ring_items) <= 0:
            raise ValueError("max_ring_items must be positive")
        self._root = base.resolve()
        self._max_ring_items = int(max_ring_items)
        self._lock = threading.Lock()
        self._media_ring: OrderedDict[str, ShmMediaRef] = OrderedDict()
        self._pinned_media: OrderedDict[str, ShmMediaRef] = OrderedDict()
        self._sha_by_url: dict[str, str] = {}

    @property
    def root(self) -> Path:
        """Return the resolved directory root for this shared-memory store."""
        return self._root

    def _paths_for_id(self, frame_id: str) -> tuple[Path, Path, Path]:
        fid = validate_frame_id(frame_id)
        return (
            self._root / f"{fid}.npy",
            self._root / f"{fid}.png",
            self._root / f"{fid}.json",
        )

    def put_rgb(
        self,
        rgb: np.ndarray,
        *,
        camera: str = "primary",
        frame_id: str | None = None,
        write_png: bool = True,
        max_side: int | None = None,
    ) -> ShmFrameRef:
        """Write an RGB ndarray into ``/dev/shm`` as ``.npy`` (mmap) and optional ``.png``."""
        arr = normalize_rgb_array(rgb)
        if max_side is not None:
            arr = normalize_rgb_array(resize_rgb_array(arr, max_side))
        digest = image_sha256(arr)
        fid = validate_frame_id(frame_id) if frame_id is not None else digest[:32]
        npy_path, png_path, meta_path = self._paths_for_id(fid)
        height, width = int(arr.shape[0]), int(arr.shape[1])
        shape = (height, width, 3)
        now = time.time()

        with self._lock:
            self._root.mkdir(parents=True, exist_ok=True)
            if not npy_path.is_file():
                atomic_write_npy(npy_path, arr)
            if write_png and not png_path.is_file():
                atomic_write_bytes(png_path, encode_png_stdlib(arr))
            ref = ShmFrameRef(
                frame_id=fid,
                content_sha256=digest,
                width=width,
                height=height,
                dtype="uint8",
                shape=shape,
                npy_path=npy_path,
                png_path=png_path,
                meta_path=meta_path,
                shm_uri=f"{SHM_URI_SCHEME}{fid}",
                file_url=png_path.resolve().as_uri(),
                npy_file_url=npy_path.resolve().as_uri(),
                created_at=now,
                camera=str(camera or "primary"),
            )
            if not meta_path.is_file():
                atomic_write_bytes(
                    meta_path,
                    (json.dumps(ref.to_dict(), sort_keys=True) + "\n").encode("utf-8"),
                )
            else:
                try:
                    os.utime(meta_path, None)
                except OSError:
                    pass
            return ref

    def put(
        self,
        payload: Any,
        *,
        camera: str = "primary",
        frame_id: str | None = None,
        write_png: bool = True,
        max_side: int | None = None,
    ) -> ShmFrameRef:
        """Decode ``payload`` (ndarray, bytes, data URL, base64, mapping) and store in ``/dev/shm``."""
        arr = decode_image_rgb(payload)
        return self.put_rgb(
            arr,
            camera=camera,
            frame_id=frame_id,
            write_png=write_png,
            max_side=max_side,
        )

    def _parse_ref(
        self, ref_or_uri: str | Mapping[str, Any] | ShmFrameRef
    ) -> tuple[str | None, Path | None, dict[str, Any]]:
        if isinstance(ref_or_uri, ShmFrameRef):
            return validate_frame_id(ref_or_uri.frame_id), None, {}
        if isinstance(ref_or_uri, Mapping):
            for key in (
                "shm_uri",
                "file_url",
                "frame_ref",
                "__ruainfer_frame_ref__",
                "frame_id",
            ):
                val = ref_or_uri.get(key)
                if isinstance(val, str) and val.strip():
                    fid, path, opts = self._parse_ref(val.strip())
                    for opt_k in ("max_side", "image_format", "jpeg_quality"):
                        if ref_or_uri.get(opt_k) is not None and opt_k not in opts:
                            opts[opt_k] = ref_or_uri[opt_k]
                    return fid, path, opts
            npy_raw = ref_or_uri.get("npy_path")
            if isinstance(npy_raw, str) and npy_raw.strip():
                p = Path(npy_raw.strip())
                if not is_allowed_shm_path(p, self._root):
                    raise ValueError(f"path outside allowed /dev/shm root: {p}")
                return None, p.resolve(), {}
            raise ValueError("mapping does not contain a valid frame reference")
        if not isinstance(ref_or_uri, str):
            raise TypeError(
                f"unsupported frame reference type: {type(ref_or_uri).__name__}"
            )

        raw = ref_or_uri.strip()
        if not raw:
            raise ValueError("frame reference must be non-empty")
        opts: dict[str, Any] = {}
        if "?" in raw and raw.startswith((SHM_URI_SCHEME, FRAME_REF_SCHEME)):
            raw, query_part = raw.split("?", 1)
            params = urllib.parse.parse_qs(query_part)
            if "max_side" in params and params["max_side"][0]:
                opts["max_side"] = int(params["max_side"][0])
            fmt_val = params.get("format") or params.get("image_format")
            if fmt_val and fmt_val[0]:
                opts["image_format"] = str(fmt_val[0])
            q_val = params.get("quality") or params.get("jpeg_quality")
            if q_val and q_val[0]:
                opts["jpeg_quality"] = int(q_val[0])

        if raw.startswith(FRAME_REF_SCHEME):
            return (
                validate_frame_id(raw[len(FRAME_REF_SCHEME) :].strip("/")),
                None,
                opts,
            )
        if raw.startswith(SHM_URI_SCHEME):
            rest = raw[len(SHM_URI_SCHEME) :].strip("/")
            if rest.startswith("ruainfer/media/"):
                rest = rest[len("ruainfer/media/") :]
            for suffix in (".npy", ".png", ".json"):
                if rest.endswith(suffix):
                    rest = rest[: -len(suffix)]
                    break
            return validate_frame_id(rest), None, opts
        if raw.startswith("file://"):
            path = file_url_to_path(raw).resolve()
            if not is_allowed_shm_path(path, self._root):
                raise ValueError(f"file:// URL outside allowed /dev/shm root: {raw!r}")
            if path.is_relative_to(self._root) and path.suffix in {
                ".npy",
                ".png",
                ".json",
            }:
                return validate_frame_id(path.stem), path, opts
            return None, path, opts
        return validate_frame_id(raw), None, opts

    def resolve_ref(
        self, ref_or_uri: str | Mapping[str, Any] | ShmFrameRef
    ) -> ShmFrameRef:
        """Resolve metadata ``ShmFrameRef`` for an existing shared-memory frame."""
        fid, path, _ = self._parse_ref(ref_or_uri)
        if fid is None:
            if path is None:
                raise KeyError(f"cannot resolve frame reference {ref_or_uri!r}")
            if (
                path.suffix in {".npy", ".png", ".json"}
                and path.with_suffix(".json").is_file()
            ):
                fid = validate_frame_id(path.stem)
                meta_path = path.with_suffix(".json")
            else:
                raise KeyError(f"no ShmMediaStore metadata for path {path}")
        else:
            _, _, meta_path = self._paths_for_id(fid)

        if meta_path.is_file():
            return ShmFrameRef.from_dict(
                json.loads(meta_path.read_text(encoding="utf-8"))
            )
        npy_path, png_path, meta_path = self._paths_for_id(fid)
        if not npy_path.is_file():
            raise KeyError(f"unknown shared-memory frame_ref {fid!r}")
        arr = np.load(str(npy_path), mmap_mode="r", allow_pickle=False)
        h, w = int(arr.shape[0]), int(arr.shape[1])
        return ShmFrameRef(
            frame_id=fid,
            content_sha256=fid,
            width=w,
            height=h,
            dtype=str(arr.dtype),
            shape=(h, w, int(arr.shape[2])),
            npy_path=npy_path,
            png_path=png_path,
            meta_path=meta_path,
            shm_uri=f"{SHM_URI_SCHEME}{fid}",
            file_url=png_path.resolve().as_uri(),
            npy_file_url=npy_path.resolve().as_uri(),
            created_at=npy_path.stat().st_mtime,
        )

    def resolve_mmap(
        self, ref_or_uri: str | Mapping[str, Any] | ShmFrameRef
    ) -> np.memmap:
        """Resolve ``ref_or_uri`` to a read-only zero-copy ``numpy.memmap`` RGB array."""
        fid, path, _ = self._parse_ref(ref_or_uri)
        if fid is not None:
            npy_path, _, _ = self._paths_for_id(fid)
            if npy_path.is_file():
                return np.load(str(npy_path), mmap_mode="r", allow_pickle=False)
        if path is not None and path.suffix == ".npy" and path.is_file():
            return np.load(str(path), mmap_mode="r", allow_pickle=False)
        if path is not None and path.suffix == ".png":
            sibling_npy = path.with_suffix(".npy")
            if sibling_npy.is_file():
                return np.load(str(sibling_npy), mmap_mode="r", allow_pickle=False)
        raise KeyError(f"unknown shared-memory frame {ref_or_uri!r}")

    def resolve_rgb(
        self, ref_or_uri: str | Mapping[str, Any] | ShmFrameRef
    ) -> np.ndarray:
        """Resolve ``ref_or_uri`` to an ``HxWx3`` ``uint8`` RGB array."""
        fid, path, opts = self._parse_ref(ref_or_uri)
        arr: np.ndarray | None = None
        if fid is not None:
            npy_path, png_path, _ = self._paths_for_id(fid)
            if npy_path.is_file():
                arr = np.load(str(npy_path), mmap_mode="r", allow_pickle=False)
            elif png_path.is_file():
                arr = decode_bytes_to_rgb(png_path.read_bytes())
        if arr is None and path is not None and path.is_file():
            if path.suffix == ".npy":
                arr = np.load(str(path), mmap_mode="r", allow_pickle=False)
            elif (sibling_npy := path.with_suffix(".npy")).is_file():
                arr = np.load(str(sibling_npy), mmap_mode="r", allow_pickle=False)
            else:
                arr = decode_bytes_to_rgb(path.read_bytes())
        if arr is None:
            raise KeyError(f"unknown shared-memory frame {ref_or_uri!r}")
        max_side = opts.get("max_side")
        return resize_rgb_array(arr, int(max_side)) if max_side is not None else arr

    def resolve_file_url(
        self, ref_or_uri: str | Mapping[str, Any] | ShmFrameRef
    ) -> str:
        """Return a ``file:///...png`` URL for local vLLM ``--allowed-local-media-path``."""
        fid, path, _ = self._parse_ref(ref_or_uri)
        if fid is None:
            if path is not None and path.suffix == ".png" and path.is_file():
                return path.resolve().as_uri()
            raise KeyError(f"unknown shared-memory frame {ref_or_uri!r}")
        npy_path, png_path, _ = self._paths_for_id(fid)
        if not png_path.is_file():
            if not npy_path.is_file():
                raise KeyError(f"unknown shared-memory frame_ref {fid!r}")
            arr = np.load(str(npy_path), mmap_mode="r", allow_pickle=False)
            atomic_write_bytes(png_path, encode_png_stdlib(arr))
        return png_path.resolve().as_uri()

    def exists(self, ref_or_uri: str | Mapping[str, Any] | ShmFrameRef) -> bool:
        """Return True if the referenced frame exists in ``ShmMediaStore``."""
        try:
            fid, path, _ = self._parse_ref(ref_or_uri)
        except (TypeError, ValueError):
            return False
        if fid is not None:
            npy_path, png_path, _ = self._paths_for_id(fid)
            if npy_path.is_file() or png_path.is_file():
                return True
        return path is not None and path.is_file()

    def remove(self, ref_or_uri: str | Mapping[str, Any] | ShmFrameRef) -> bool:
        """Delete the stored ``.npy``, ``.png``, and ``.json`` files for a frame."""
        fid, path, _ = self._parse_ref(ref_or_uri)
        removed = False
        with self._lock:
            if fid is not None:
                for p in self._paths_for_id(fid):
                    if p.is_file():
                        p.unlink(missing_ok=True)
                        removed = True
            elif (
                path is not None and path.is_file() and path.is_relative_to(self._root)
            ):
                path.unlink(missing_ok=True)
                removed = True
        return removed

    def cleanup(
        self,
        *,
        max_age_s: float | None = None,
        max_bytes: int | None = None,
        remove_all: bool = False,
    ) -> dict[str, int]:
        """Evict expired, over-budget, or all frames under this store root."""
        with self._lock:
            return cleanup_shm_root(
                self._root,
                max_age_s=max_age_s,
                max_bytes=max_bytes,
                remove_all=remove_all,
            )

    def stats(self) -> dict[str, Any]:
        """Return current frame count and disk occupancy under ``/dev/shm``."""
        if not self._root.is_dir():
            return {"root": str(self._root), "frame_count": 0, "total_bytes": 0}
        stems: set[str] = set()
        total_bytes = 0
        for entry in self._root.iterdir():
            if entry.is_file() and not entry.name.startswith("."):
                if entry.suffix in {".npy", ".png", ".json"}:
                    stems.add(entry.stem)
                total_bytes += entry.stat().st_size
        return {
            "root": str(self._root),
            "frame_count": len(stems),
            "total_bytes": total_bytes,
        }

    def _lookup_media_locked(self, stem: str) -> ShmMediaRef | None:
        if (cached := self._pinned_media.get(stem)) is not None:
            if cached.file_path.is_file():
                self._pinned_media.move_to_end(stem)
                return cached
        if (cached := self._media_ring.get(stem)) is not None:
            if cached.file_path.is_file():
                self._media_ring.move_to_end(stem)
                return cached
        return None

    def put_media_bytes(
        self,
        media_id: str,
        raw_bytes: bytes,
        *,
        media_type: str = "video/mp4",
        camera: str = "primary",
        seq: int | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> ShmMediaRef:
        """Write video or image bytes into ``/dev/shm``, pinning static reference items."""
        if not raw_bytes:
            raise ValueError("media payload must be non-empty")
        stem = sanitize_media_stem(media_id)
        norm_type = str(media_type or "video/mp4").lower().split(";", 1)[0].strip()
        ext = EXT_BY_MEDIA_TYPE.get(norm_type, ".bin")
        fname = stem if stem.endswith(ext) else f"{stem}{ext}"
        target = (self._root / fname).resolve()
        if not target.is_relative_to(self._root):
            raise ValueError(f"media target escapes shm root: {media_id!r}")

        data = bytes(raw_bytes)
        digest = hashlib.sha256(data).hexdigest()
        now = time.time()
        file_url = target.as_uri()
        ruainfer_uri = f"{MEDIA_REF_SCHEME}{stem}"
        pinned = is_pinned_media(camera, meta)

        with self._lock:
            self._root.mkdir(parents=True, exist_ok=True)
            store = self._pinned_media if pinned else self._media_ring
            other = self._media_ring if pinned else self._pinned_media
            cap = _MAX_PINNED_MEDIA if pinned else self._max_ring_items

            existing = store.get(stem)
            if (
                existing is not None
                and existing.content_sha256 == digest
                and existing.file_path == target
                and target.is_file()
            ):
                store.move_to_end(stem)
                return existing

            atomic_write_bytes(target, data)
            ref = ShmMediaRef(
                media_id=stem,
                content_sha256=digest,
                media_type=norm_type,
                byte_size=len(data),
                file_path=target,
                file_url=file_url,
                ruainfer_uri=ruainfer_uri,
                camera=str(camera or "primary"),
                seq=int(seq) if seq is not None else None,
                created_at=now,
                meta=dict(meta or {}),
            )
            other.pop(stem, None)
            store.pop(stem, None)
            store[stem] = ref
            self._sha_by_url[file_url] = digest
            while len(store) > cap:
                _, old_ref = store.popitem(last=False)
                if old_ref.file_path == target:
                    continue
                if any(r.file_path == old_ref.file_path for r in other.values()):
                    continue
                try:
                    old_ref.file_path.unlink(missing_ok=True)
                except OSError:
                    pass
                self._sha_by_url.pop(old_ref.file_url, None)
            return ref

    def put_observation_bundle(
        self,
        session_id: str,
        frames: Sequence[Any] | Mapping[str, Any],
        *,
        observation_id: str | None = None,
        seq: int | None = None,
        state: Mapping[str, Any] | None = None,
        timestamp_s: float | None = None,
    ) -> dict[str, Any]:
        """Stage a multi-camera observation payload once in ``/dev/shm``."""
        del state, timestamp_s
        obs_id = (
            observation_id
            or f"{session_id}-s{seq if seq is not None else int(time.time() * 1000)}"
        )
        safe_obs = sanitize_media_stem(obs_id)
        items = extract_observation_items(frames)
        frame_refs: dict[str, str] = {}
        file_urls: dict[str, str] = {}
        sha256s: dict[str, str] = {}
        for cam, raw, mt, meta in items:
            safe_cam = sanitize_media_stem(cam)
            ref = self.put_media_bytes(
                f"{safe_obs}-{safe_cam}",
                raw,
                media_type=mt,
                camera=cam,
                seq=seq,
                meta=meta,
            )
            frame_refs[cam] = f"{FRAME_REF_SCHEME}{ref.media_id}"
            file_urls[cam] = ref.file_url
            sha256s[cam] = ref.content_sha256

        return {
            "ok": True,
            "session_id": session_id,
            "observation_id": obs_id,
            "seq": seq,
            "frame_refs": frame_refs,
            "file_urls": file_urls,
            "sha256s": sha256s,
        }

    def resolve_media_uri(self, uri: str) -> tuple[str, str | None]:
        """Resolve ``ruainfer://``, ``shm://``, or local ``file://`` URI to ``(url, sha256)``."""
        raw = str(uri or "").strip()
        if not raw:
            raise ValueError("empty media URI")
        if raw.startswith("data:") or raw.startswith(("http://", "https://")):
            return raw, hashlib.sha256(raw.encode("utf-8")).hexdigest()
        if raw.startswith(MEDIA_REF_SCHEME):
            stem = sanitize_media_stem(
                raw[len(MEDIA_REF_SCHEME) :].split("?", 1)[0].strip("/")
            )
            with self._lock:
                if (cached := self._lookup_media_locked(stem)) is not None:
                    return cached.file_url, cached.content_sha256
            for ext in ("", ".mp4", ".png", ".jpg", ".jpeg", ".webp", ".bin"):
                cand = (self._root / f"{stem}{ext}").resolve()
                if cand.is_relative_to(self._root) and cand.is_file():
                    furl = cand.as_uri()
                    sha = (
                        self._sha_by_url.get(furl)
                        or hashlib.sha256(cand.read_bytes()).hexdigest()
                    )
                    with self._lock:
                        self._sha_by_url[furl] = sha
                    return furl, sha
            raise KeyError(f"unknown shared-memory media_ref {raw!r}")
        if raw.startswith((FRAME_REF_SCHEME, SHM_URI_SCHEME)):
            fid = (
                raw.split("://", 1)[1].split("/", 1)[1]
                if raw.startswith(FRAME_REF_SCHEME)
                else raw[len(SHM_URI_SCHEME) :]
            )
            stem = fid.split("?", 1)[0].strip("/")
            with self._lock:
                if (cached := self._lookup_media_locked(stem)) is not None:
                    return cached.file_url, cached.content_sha256
            furl = self.resolve_file_url(raw)
            p = file_url_to_path(furl)
            sha = (
                self._sha_by_url.get(furl) or hashlib.sha256(p.read_bytes()).hexdigest()
            )
            with self._lock:
                self._sha_by_url[furl] = sha
            return furl, sha
        if raw.startswith("file://"):
            p = file_url_to_path(raw).resolve()
            if not is_allowed_shm_path(p, self._root) or not p.is_file():
                raise KeyError(f"unknown or disallowed local media URL {raw!r}")
            furl = p.as_uri()
            with self._lock:
                sha = self._sha_by_url.get(furl)
            if sha is None:
                sha = hashlib.sha256(p.read_bytes()).hexdigest()
                with self._lock:
                    self._sha_by_url[furl] = sha
            return furl, sha
        raise ValueError(f"unsupported media URI scheme: {raw!r}")

    def evict_prefix(self, prefix: str) -> int:
        """Delete staged media files whose ``media_id`` starts with ``prefix``."""
        cleaned = sanitize_media_stem(prefix)
        removed = 0
        with self._lock:
            for mapping in (self._media_ring, self._pinned_media):
                for k in [key for key in mapping if key.startswith(cleaned)]:
                    ref = mapping.pop(k)
                    self._sha_by_url.pop(ref.file_url, None)
                    try:
                        if ref.file_path.is_file():
                            ref.file_path.unlink(missing_ok=True)
                            removed += 1
                    except OSError:
                        pass
            if self._root.is_dir():
                for entry in sorted(self._root.iterdir()):
                    if entry.is_file() and entry.name.startswith(cleaned):
                        furl = entry.resolve().as_uri()
                        self._sha_by_url.pop(furl, None)
                        try:
                            entry.unlink(missing_ok=True)
                            removed += 1
                        except OSError:
                            pass
        return removed


def get_default_shm_store() -> ShmMediaStore:
    """Return a ``ShmMediaStore`` using ``RUAINFER_SHM_MEDIA_ROOT`` or ``/dev/shm/ruainfer/media``."""
    return ShmMediaStore()


__all__ = [
    "DEFAULT_SHM_MEDIA_ROOT",
    "FRAME_REF_SCHEME",
    "MEDIA_REF_SCHEME",
    "SHM_MEDIA_ROOT_ENV",
    "SHM_URI_SCHEME",
    "ShmFrameRef",
    "ShmMediaRef",
    "ShmMediaStore",
    "get_default_shm_store",
    "is_pinned_media",
    "is_shm_media_uri",
    "parse_frame_ref",
    "parse_frame_uri_options",
    "validate_frame_id",
]
