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

"""JIT CUDA extension loader for Hopper (SM90a) Qwen3.8-27B kernels (zero external deps)."""

from __future__ import annotations

import logging
import os
import shutil
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger("ruainfer.engines.kernels.sm90_hopper")

_LOCK = threading.Lock()
_LOADED_MOD: Any = None


def ensure_cuda_toolkit_on_env() -> str | None:
    """Locate nvcc / CUDA_HOME automatically when not explicitly set."""
    if (
        os.environ.get("CUDA_HOME")
        and Path(os.environ["CUDA_HOME"], "bin", "nvcc").is_file()
    ):
        cuda_home = os.environ["CUDA_HOME"]
    else:
        nvcc = shutil.which("nvcc")
        if nvcc:
            cuda_home = str(Path(nvcc).resolve().parent.parent)
        else:
            cuda_home = None
            for candidate in (
                "/usr/local/cuda-13.0",
                "/usr/local/cuda-13",
                "/usr/local/cuda-12.8",
                "/usr/local/cuda-12",
                "/usr/local/cuda",
            ):
                if Path(candidate, "bin", "nvcc").is_file():
                    cuda_home = candidate
                    break
        if cuda_home:
            os.environ["CUDA_HOME"] = cuda_home

    if cuda_home:
        bin_dir = str(Path(cuda_home) / "bin")
        path_parts = os.environ.get("PATH", "").split(os.pathsep)
        if bin_dir not in path_parts:
            os.environ["PATH"] = os.pathsep.join([bin_dir, *path_parts])
    return cuda_home


def resolve_hopper_cuda_cflags(
    cap: tuple[int, int],
    *,
    cuda_version: str | None = None,
    cuda_home: str | None = None,
    nvcc_prepend_flags: str = "",
) -> list[str]:
    """Build NVCC flags for SM90a Hopper and CUDA 13+ CCCL compatibility."""
    arch_flag = (
        "-gencode=arch=compute_90a,code=sm_90a"
        if cap[0] >= 9
        else f"-gencode=arch=compute_{cap[0]}{cap[1]},code=sm_{cap[0]}{cap[1]}"
    )
    cflags = [
        "-O3",
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        "-lineinfo",
        "-DNDEBUG",
        arch_flag,
    ]
    if cap[0] >= 9:
        cflags.append("-DHOPPER_SM90_ENABLED=1")
    is_cuda13_plus = False
    if cuda_version:
        try:
            is_cuda13_plus = int(str(cuda_version).split(".", 1)[0]) >= 13
        except ValueError:
            is_cuda13_plus = False
    if not is_cuda13_plus and cuda_home and "cuda-13" in cuda_home:
        is_cuda13_plus = True
    if (
        is_cuda13_plus
        and "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK" not in nvcc_prepend_flags
    ):
        cflags.append("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK")
    return cflags


def load_hopper_ops() -> Any:
    """Compile (once, cached in TORCH_EXTENSIONS_DIR) and load ``h100_qwen38_ops``."""
    global _LOADED_MOD
    if _LOADED_MOD is not None:
        return _LOADED_MOD
    with _LOCK:
        if _LOADED_MOD is not None:
            return _LOADED_MOD

        import torch
        from torch.utils.cpp_extension import load

        cuda_home = ensure_cuda_toolkit_on_env()
        csrc = Path(__file__).resolve().parent / "csrc" / "hopper_qwen38_ops.cu"
        if not csrc.is_file():
            raise FileNotFoundError(f"Missing Hopper CUDA source: {csrc}")

        cap = (
            torch.cuda.get_device_capability() if torch.cuda.is_available() else (9, 0)
        )
        extra_cuda_cflags = resolve_hopper_cuda_cflags(
            cap,
            cuda_version=getattr(torch.version, "cuda", None),
            cuda_home=cuda_home,
            nvcc_prepend_flags=os.environ.get("NVCC_PREPEND_FLAGS", ""),
        )
        arch_flag = next(
            (f for f in extra_cuda_cflags if f.startswith("-gencode=")),
            "-gencode=arch=compute_90a,code=sm_90a",
        )

        ext_dir = os.environ.get("TORCH_EXTENSIONS_DIR")
        if ext_dir:
            Path(ext_dir).mkdir(parents=True, exist_ok=True)

        logger.info(
            "Loading in-tree Hopper CUDA extension from %s (%s)", csrc, arch_flag
        )
        _LOADED_MOD = load(
            name="vllm_h100_qwen38_ops",
            sources=[str(csrc)],
            extra_cflags=["-O3", "-std=c++20"],
            extra_cuda_cflags=extra_cuda_cflags,
            with_cuda=True,
            verbose=False,
        )
        return _LOADED_MOD
