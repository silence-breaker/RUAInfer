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

"""Unit and cross-process spawn tests for ``ruainfer.media`` and gateway mmap resolution."""

from __future__ import annotations

import base64
import inspect
import multiprocessing
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ruainfer.client.roles import GrounderClient
from ruainfer.core.config import ModelConfig
from ruainfer.core.roles import ModelRole
from ruainfer.gateways.base import resolve_gateway_image
from ruainfer.gateways.grounder import GrounderGateway
from ruainfer.media.image_io import (
    decode_bytes_to_rgb,
    decode_image_rgb,
    decode_png_stdlib,
    detect_media_type,
    encode_png_stdlib,
    resize_rgb_array,
)
from ruainfer.media.shm_store import (
    DEFAULT_SHM_MEDIA_ROOT,
    SHM_MEDIA_ROOT_ENV,
    ShmMediaStore,
)
from ruainfer.models.molmo import MolmoAdapter


def _spawn_resolve_worker(
    root_str: str,
    frame_id: str,
    shm_uri: str,
    file_url: str,
    out_queue: Any,
) -> None:
    """Child-process worker verifying zero-copy mmap resolution without ObservationStore."""
    os.environ[SHM_MEDIA_ROOT_ENV] = root_str
    arr_ref = resolve_gateway_image(None, frame_ref=frame_id)
    arr_shm = resolve_gateway_image(shm_uri)
    arr_file = resolve_gateway_image(file_url)
    arr_ruainfer = resolve_gateway_image(f"ruainfer://frame/{frame_id}")

    out_queue.put(
        {
            "ref_is_memmap": isinstance(arr_ref, np.memmap),
            "shm_is_memmap": isinstance(arr_shm, np.memmap),
            "file_is_memmap": isinstance(arr_file, np.memmap),
            "ruainfer_is_memmap": isinstance(arr_ruainfer, np.memmap),
            "ref_copy": np.array(arr_ref, copy=True),
            "shm_eq": bool(np.array_equal(arr_ref, arr_shm)),
            "file_eq": bool(np.array_equal(arr_ref, arr_file)),
            "ruainfer_eq": bool(np.array_equal(arr_ref, arr_ruainfer)),
        }
    )


def test_cross_process_spawn_shm_mmap_resolve(tmp_path: Path) -> None:
    """Frame stored in Process A resolves identically via mmap in spawned Process B."""
    rng = np.random.default_rng(42)
    rgb = rng.integers(0, 256, size=(24, 36, 3), dtype=np.uint8)

    store = ShmMediaStore(root=tmp_path)
    ref = store.put_rgb(rgb, camera="wrist")
    assert ref.npy_path.is_file()
    assert ref.png_path.is_file()
    assert ref.meta_path.is_file()
    assert ref.shm_uri == f"shm://{ref.frame_id}"
    assert ref.file_url.startswith("file://")

    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(
        target=_spawn_resolve_worker,
        args=(str(tmp_path), ref.frame_id, ref.shm_uri, ref.file_url, queue),
    )
    proc.start()
    proc.join(timeout=30.0)
    assert proc.exitcode == 0

    result = queue.get(timeout=5.0)
    assert result["ref_is_memmap"] is True
    assert result["shm_is_memmap"] is True
    assert result["file_is_memmap"] is True
    assert result["ruainfer_is_memmap"] is True
    assert result["shm_eq"] is True
    assert result["file_eq"] is True
    assert result["ruainfer_eq"] is True
    assert np.array_equal(result["ref_copy"], rgb)


def test_shm_store_defaults_dedup_cleanup_and_safety(tmp_path: Path) -> None:
    """Verify default /dev/shm root, content dedup, cleanup, and path safety."""
    assert DEFAULT_SHM_MEDIA_ROOT == Path("/dev/shm/ruainfer/media")

    store = ShmMediaStore(root=tmp_path)
    img1 = np.full((12, 16, 3), 77, dtype=np.uint8)
    img2 = np.full((12, 16, 3), 99, dtype=np.uint8)

    ref1a = store.put_rgb(img1, camera="front")
    ref1b = store.put_rgb(img1, camera="front")
    assert ref1a.frame_id == ref1b.frame_id
    assert store.stats()["frame_count"] == 1

    time.sleep(0.02)
    ref2 = store.put_rgb(img2, camera="wrist")
    assert ref2.frame_id != ref1a.frame_id
    assert store.stats()["frame_count"] == 2
    assert store.resolve_file_url(ref2.frame_id) == ref2.file_url

    # Path traversal and outside-root file:// URLs must be rejected
    with pytest.raises(ValueError):
        store.resolve_rgb("../etc/passwd")
    with pytest.raises(ValueError):
        store.resolve_rgb("shm://../../secret")
    with pytest.raises(ValueError):
        store.resolve_rgb("file:///etc/passwd")

    # Evict oldest via max_bytes
    one_frame_bytes = (
        ref2.npy_path.stat().st_size
        + ref2.png_path.stat().st_size
        + ref2.meta_path.stat().st_size
    )
    evicted = store.cleanup(max_bytes=one_frame_bytes)
    assert evicted["removed_frames"] == 1
    assert not store.exists(ref1a.frame_id)
    assert store.exists(ref2.frame_id)

    assert store.remove(ref2.frame_id) is True
    assert store.stats()["frame_count"] == 0


def test_image_io_roundtrip_and_decoders() -> None:
    """Consolidated image_io handles PNG stdlib roundtrip, base64, data URL, and resize."""
    rgb = np.zeros((10, 14, 3), dtype=np.uint8)
    rgb[:, :7, 0] = 255
    rgb[5:, :, 2] = 128

    png_bytes = encode_png_stdlib(rgb)
    assert detect_media_type(png_bytes) == "image/png"
    assert np.array_equal(decode_png_stdlib(png_bytes), rgb)
    assert np.array_equal(decode_bytes_to_rgb(png_bytes), rgb)

    b64 = base64.b64encode(png_bytes).decode("ascii")
    assert np.array_equal(decode_image_rgb(b64), rgb)
    data_url = f"data:image/png;base64,{b64}"
    assert np.array_equal(decode_image_rgb(data_url), rgb)
    assert np.array_equal(decode_image_rgb({"data_url": data_url}), rgb)

    resized = resize_rgb_array(rgb, max_side=7)
    assert resized.shape == (5, 7, 3)


def test_grounder_client_default_mode_is_manipulation() -> None:
    """GrounderClient.ground defaults to mode='manipulation' matching GrounderGateway."""
    sig = inspect.signature(GrounderClient.ground)
    assert sig.parameters["mode"].default == "manipulation"

    seen_modes: list[str] = []

    def fake_gen(image: object, prompt: str, max_tokens: int, skip: bool) -> str:
        del image, max_tokens, skip
        if "safe manipulation point" in prompt:
            seen_modes.append("manipulation")
        else:
            seen_modes.append("other")
        return '<points coords="1 1 500 500">obj</points>'

    cfg = ModelConfig(
        role=ModelRole.GROUNDER,
        model_id="allenai/Molmo2-8B",
        host="127.0.0.1",
        port=0,
    )
    adapter = MolmoAdapter(cfg, generate_fn=fake_gen)
    gw = GrounderGateway(adapter)
    rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    with gw, GrounderClient(gw.url, codec="json") as client:
        res = client.ground(rgb, "blue cup")
        assert res.found is True
        assert res.extra.get("mode") == "manipulation"
    assert seen_modes == ["manipulation"]


def test_shm_store_pins_static_target_across_ring_eviction(tmp_path: Path) -> None:
    """Static/reference media remains resolvable after dynamic ring eviction."""
    store = ShmMediaStore(tmp_path, max_ring_items=4)
    target_ref = store.put_media_bytes(
        "img-s1-target",
        b"STATIC_TARGET_PNG",
        media_type="image/png",
        camera="target",
        seq=1,
        meta={"static": True, "camera": "target"},
    )
    dyn_refs = [
        store.put_media_bytes(
            f"img-s{i + 2}-scene_cam",
            f"DYNAMIC_FRAME_{i}".encode(),
            media_type="image/png",
            camera="scene_cam",
            seq=i + 2,
            meta={"camera": "scene_cam"},
        )
        for i in range(12)
    ]

    assert not dyn_refs[0].file_path.is_file()
    assert dyn_refs[-1].file_path.is_file()
    assert target_ref.file_path.is_file()
    url1, sha1 = store.resolve_media_uri(target_ref.file_url)
    url2, sha2 = store.resolve_media_uri(target_ref.ruainfer_uri)
    assert url1 == target_ref.file_url
    assert url2 == target_ref.file_url
    assert sha1 == target_ref.content_sha256 == sha2
