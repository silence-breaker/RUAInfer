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

"""Reference parsing, atomic persistence, and dataclasses for ``ShmMediaStore``."""

from __future__ import annotations

import base64
import os
import re
import threading
import time
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_SHM_MEDIA_ROOT = Path("/dev/shm/ruainfer/media")
SHM_MEDIA_ROOT_ENV = "RUAINFER_SHM_MEDIA_ROOT"
SHM_URI_SCHEME = "shm://"
FRAME_REF_SCHEME = "ruainfer://frame/"
MEDIA_REF_SCHEME = "ruainfer://media/"
EXT_BY_MEDIA_TYPE: dict[str, str] = {
    "video/mp4": ".mp4",
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
}
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
ALLOWED_SHM_PREFIX = Path("/dev/shm")


def validate_frame_id(frame_id: str) -> str:
    """Validate and return a safe shared-memory frame identifier."""
    cleaned = str(frame_id).strip()
    if (
        not cleaned
        or cleaned in {".", ".."}
        or ".." in cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or not _SAFE_ID_RE.fullmatch(cleaned)
    ):
        raise ValueError(f"unsafe shared-memory frame_id: {frame_id!r}")
    return cleaned


def sanitize_media_stem(media_id: str) -> str:
    """Sanitize a media identifier stem, rejecting path traversal."""
    raw = str(media_id or "").strip()
    if not raw or raw in {".", ".."} or ".." in raw or "/" in raw or chr(92) in raw:
        raise ValueError(f"unsafe shared-memory media_id: {media_id!r}")
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._")
    if not cleaned:
        raise ValueError(f"invalid shared-memory media_id: {media_id!r}")
    return cleaned


def is_pinned_media(camera: str, meta: Mapping[str, Any] | None = None) -> bool:
    """Return ``True`` when media represents a static/reference image pinned across ring evictions."""
    if meta:
        if meta.get("static"):
            return True
        if str(meta.get("role") or "").strip().lower() in {
            "target",
            "reference",
            "static",
        }:
            return True
    return str(camera or "").strip().lower() in {"target", "reference"}


def is_allowed_shm_path(path: Path, root: Path) -> bool:
    """Return ``True`` when ``path`` stays inside ``root`` or ``/dev/shm``."""
    resolved = path.resolve()
    if resolved.is_relative_to(root):
        return True
    if ALLOWED_SHM_PREFIX.exists() and resolved.is_relative_to(
        ALLOWED_SHM_PREFIX.resolve()
    ):
        return True
    return False


def parse_frame_uri_options(
    value: Any,
) -> tuple[str | None, dict[str, Any]]:
    """Extract ``(frame_ref, render_options)`` if ``value`` encodes a frame ref."""
    if isinstance(value, str):
        raw = value.strip()
        if raw.startswith(FRAME_REF_SCHEME):
            rest = raw[len(FRAME_REF_SCHEME) :]
            if "?" in rest:
                ref_part, query_part = rest.split("?", 1)
                params = urllib.parse.parse_qs(query_part)
                opts: dict[str, Any] = {}
                if "max_side" in params and params["max_side"][0]:
                    opts["max_side"] = int(params["max_side"][0])
                fmt_val = params.get("format") or params.get("image_format")
                if fmt_val and fmt_val[0]:
                    opts["image_format"] = str(fmt_val[0])
                q_val = params.get("quality") or params.get("jpeg_quality")
                if q_val and q_val[0]:
                    opts["jpeg_quality"] = int(q_val[0])
                return ref_part.strip("/") or None, opts
            return rest.strip("/") or None, {}
        return None, {}
    if isinstance(value, Mapping):
        ref = value.get("frame_ref") or value.get("__ruainfer_frame_ref__")
        if isinstance(ref, str) and ref.strip():
            cleaned = ref.strip()
            if cleaned.startswith(FRAME_REF_SCHEME):
                return parse_frame_uri_options(cleaned)
            opts = {}
            for key in ("max_side", "image_format", "jpeg_quality"):
                if value.get(key) is not None:
                    opts[key] = value[key]
            return cleaned, opts
    return None, {}


def parse_frame_ref(value: Any) -> str | None:
    """Return bare ``frame_ref`` identifier if ``value`` references a stored frame."""
    ref, _ = parse_frame_uri_options(value)
    return ref


def is_shm_media_uri(value: Any) -> bool:
    """Return True if ``value`` looks like a ``shm://``, ``ruainfer://frame/``, or ``file://`` media reference."""
    if isinstance(value, ShmFrameRef):
        return True
    if isinstance(value, Mapping):
        return any(
            isinstance(value.get(k), str) and bool(value.get(k))
            for k in (
                "frame_ref",
                "__ruainfer_frame_ref__",
                "shm_uri",
                "file_url",
                "npy_path",
            )
        )
    if isinstance(value, str):
        text = value.strip()
        return text.startswith(
            (SHM_URI_SCHEME, FRAME_REF_SCHEME, MEDIA_REF_SCHEME, "file://")
        )
    return False


def extract_observation_items(
    frames: Sequence[Any] | Mapping[str, Any],
) -> list[tuple[str, bytes, str, Mapping[str, Any] | None]]:
    """Decode multi-camera observation entries into ``(camera, bytes, mime, meta)``."""

    def _one(val: Any) -> tuple[bytes, str, Mapping[str, Any] | None]:
        if isinstance(val, (bytes, bytearray, memoryview)):
            return bytes(val), "image/png", None
        if isinstance(val, str):
            raw_s = val.strip()
            if raw_s.startswith("data:") and "," in raw_s:
                hdr, b64 = raw_s.split(",", 1)
                return (
                    base64.b64decode(b64),
                    (hdr[5:].split(";", 1)[0] or "image/png"),
                    None,
                )
            return base64.b64decode(raw_s), "image/png", None
        if isinstance(val, Mapping):
            mt = str(val.get("media_type") or "image/png")
            meta = val.get("meta") if isinstance(val.get("meta"), Mapping) else None
            for key in ("data_b64", "png_b64", "b64"):
                if isinstance(val.get(key), str):
                    return base64.b64decode(val[key]), mt, meta
            raw = val.get("bytes")
            if isinstance(raw, (bytes, bytearray, memoryview)):
                return bytes(raw), mt, meta
            if isinstance(val.get("url"), str):
                return _one(val["url"])
        raise ValueError(f"unsupported observation frame entry: {type(val).__name__}")

    items: list[tuple[str, bytes, str, Mapping[str, Any] | None]] = []
    if isinstance(frames, Mapping):
        for cam, val in frames.items():
            raw, mt, meta = _one(val)
            items.append((str(cam), raw, mt, meta))
        return items
    for idx, entry in enumerate(frames):
        cam = (
            str(entry.get("camera") or f"cam_{idx}")
            if isinstance(entry, Mapping)
            else f"cam_{idx}"
        )
        raw, mt, meta = _one(entry)
        items.append((cam, raw, mt, meta))
    return items


def cleanup_shm_root(
    root: Path,
    *,
    max_age_s: float | None = None,
    max_bytes: int | None = None,
    remove_all: bool = False,
) -> dict[str, int]:
    """Evict expired, over-budget, or all files inside ``root``."""
    if not root.is_dir():
        return {"removed_frames": 0, "removed_files": 0, "freed_bytes": 0}
    now = time.time()
    grouped: dict[str, list[Path]] = {}
    for entry in sorted(root.iterdir()):
        if entry.is_file() and not entry.name.startswith("."):
            grouped.setdefault(entry.stem, []).append(entry)
    entries = sorted(
        (
            max(f.stat().st_mtime for f in files),
            fid,
            files,
            sum(f.stat().st_size for f in files),
        )
        for fid, files in grouped.items()
    )
    removed_frames = removed_files = freed_bytes = 0

    def _drop(files: list[Path], size: int) -> None:
        nonlocal removed_frames, removed_files, freed_bytes
        for f in files:
            try:
                f.unlink(missing_ok=True)
                removed_files += 1
            except OSError:
                pass
        removed_frames += 1
        freed_bytes += size

    if remove_all:
        for _, _, files, size in entries:
            _drop(files, size)
        return {
            "removed_frames": removed_frames,
            "removed_files": removed_files,
            "freed_bytes": freed_bytes,
        }
    kept: list[tuple[float, str, list[Path], int]] = []
    for mtime, fid, files, size in entries:
        if max_age_s is not None and (now - mtime) >= float(max_age_s):
            _drop(files, size)
        else:
            kept.append((mtime, fid, files, size))
    if max_bytes is not None:
        budget = max(0, int(max_bytes))
        total = sum(item[3] for item in kept)
        for _, _, files, size in kept:
            if total <= budget:
                break
            _drop(files, size)
            total -= size
    return {
        "removed_frames": removed_frames,
        "removed_files": removed_files,
        "freed_bytes": freed_bytes,
    }


def atomic_write_bytes(target: Path, data: bytes) -> None:
    """Atomically write ``data`` to ``target`` via a sibling temp file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, target)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def atomic_write_npy(target: Path, arr: np.ndarray) -> None:
    """Atomically write ndarray ``arr`` to ``target`` in ``.npy`` format."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp, "wb") as fh:
            np.save(fh, arr, allow_pickle=False)
        os.replace(tmp, target)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


@dataclass(frozen=True)
class ShmFrameRef:
    """Metadata handle for a frame stored in ``ShmMediaStore``."""

    frame_id: str
    content_sha256: str
    width: int
    height: int
    dtype: str
    shape: tuple[int, int, int]
    npy_path: Path
    png_path: Path
    meta_path: Path
    shm_uri: str
    file_url: str
    npy_file_url: str
    created_at: float
    camera: str = "primary"

    def to_dict(self) -> dict[str, Any]:
        """Serialize handle metadata to a JSON-compatible dictionary."""
        return {
            "frame_id": self.frame_id,
            "frame_ref": self.frame_id,
            "content_sha256": self.content_sha256,
            "width": self.width,
            "height": self.height,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "npy_path": str(self.npy_path),
            "png_path": str(self.png_path),
            "meta_path": str(self.meta_path),
            "shm_uri": self.shm_uri,
            "file_url": self.file_url,
            "npy_file_url": self.npy_file_url,
            "created_at": self.created_at,
            "camera": self.camera,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ShmFrameRef:
        """Reconstruct a ``ShmFrameRef`` from serialized metadata."""
        shape_raw = data["shape"]
        shape = (int(shape_raw[0]), int(shape_raw[1]), int(shape_raw[2]))
        npy_path = Path(str(data["npy_path"]))
        png_path = Path(str(data["png_path"]))
        meta_path = Path(str(data["meta_path"]))
        fid = str(data["frame_id"])
        return cls(
            frame_id=fid,
            content_sha256=str(data["content_sha256"]),
            width=int(data["width"]),
            height=int(data["height"]),
            dtype=str(data.get("dtype", "uint8")),
            shape=shape,
            npy_path=npy_path,
            png_path=png_path,
            meta_path=meta_path,
            shm_uri=str(data.get("shm_uri", f"{SHM_URI_SCHEME}{fid}")),
            file_url=str(data.get("file_url") or png_path.resolve().as_uri()),
            npy_file_url=str(data.get("npy_file_url") or npy_path.resolve().as_uri()),
            created_at=float(data.get("created_at", 0.0)),
            camera=str(data.get("camera", "primary")),
        )


@dataclass(frozen=True)
class ShmMediaRef:
    """Metadata handle for one media clip or encoded frame in ``ShmMediaStore``."""

    media_id: str
    content_sha256: str
    media_type: str
    byte_size: int
    file_path: Path
    file_url: str
    ruainfer_uri: str
    camera: str = "primary"
    seq: int | None = None
    created_at: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize handle metadata to a JSON-compatible dictionary."""
        return {
            "media_id": self.media_id,
            "sha256": self.content_sha256,
            "content_sha256": self.content_sha256,
            "media_type": self.media_type,
            "byte_size": self.byte_size,
            "bytes": self.byte_size,
            "path": str(self.file_path),
            "url": self.file_url,
            "file_url": self.file_url,
            "ruainfer_uri": self.ruainfer_uri,
            "camera": self.camera,
            "seq": self.seq,
            "created_at": self.created_at,
            "meta": dict(self.meta),
        }


__all__ = [
    "ALLOWED_SHM_PREFIX",
    "DEFAULT_SHM_MEDIA_ROOT",
    "EXT_BY_MEDIA_TYPE",
    "FRAME_REF_SCHEME",
    "MEDIA_REF_SCHEME",
    "SHM_MEDIA_ROOT_ENV",
    "SHM_URI_SCHEME",
    "ShmFrameRef",
    "ShmMediaRef",
    "atomic_write_bytes",
    "atomic_write_npy",
    "cleanup_shm_root",
    "extract_observation_items",
    "is_allowed_shm_path",
    "is_pinned_media",
    "is_shm_media_uri",
    "parse_frame_ref",
    "parse_frame_uri_options",
    "sanitize_media_stem",
    "validate_frame_id",
]
