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

"""Server-side ingress media decoding, resizing, compression, and ``/dev/shm`` store."""

from __future__ import annotations

from .image_io import (
    decode_bytes_to_rgb,
    decode_image_bytes,
    decode_image_pil,
    decode_image_rgb,
    detect_media_type,
    encode_png_stdlib,
    encode_rgb_bytes,
    image_sha256,
    normalize_rgb_array,
    resize_rgb_array,
)
from .pipeline import IngressMediaPipeline, MediaFrame
from .shm_store import (
    DEFAULT_SHM_MEDIA_ROOT,
    MEDIA_REF_SCHEME,
    SHM_MEDIA_ROOT_ENV,
    SHM_URI_SCHEME,
    ShmFrameRef,
    ShmMediaRef,
    ShmMediaStore,
    get_default_shm_store,
    is_shm_media_uri,
    parse_frame_ref,
    parse_frame_uri_options,
)

__all__ = [
    "DEFAULT_SHM_MEDIA_ROOT",
    "MEDIA_REF_SCHEME",
    "IngressMediaPipeline",
    "MediaFrame",
    "SHM_MEDIA_ROOT_ENV",
    "SHM_URI_SCHEME",
    "ShmFrameRef",
    "ShmMediaRef",
    "ShmMediaStore",
    "decode_bytes_to_rgb",
    "decode_image_bytes",
    "decode_image_pil",
    "decode_image_rgb",
    "detect_media_type",
    "encode_png_stdlib",
    "encode_rgb_bytes",
    "get_default_shm_store",
    "image_sha256",
    "is_shm_media_uri",
    "normalize_rgb_array",
    "parse_frame_ref",
    "parse_frame_uri_options",
    "resize_rgb_array",
]
