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

"""Native ``vllm-omni`` engine backend for streaming video and full-duplex audio."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import ClassVar

from ruainfer.core.config import HardwareConfig, ModelConfig
from ruainfer.core.errors import ConfigError
from ruainfer.engines.base import (
    EngineBackend,
    EngineLaunchSpec,
    _apply_mps_env,
)
from ruainfer.engines.registry import register_engine


@register_engine("vllm_omni")
class VllmOmniEngineBackend(EngineBackend):
    """Engine backend spawning ``vllm serve <model> --omni`` with WS video streaming."""

    name: ClassVar[str] = "vllm_omni"
    supports_kv_eviction: ClassVar[bool] = False
    supports_speculative_decoding: ClassVar[bool] = False

    @classmethod
    def is_available(cls) -> bool:
        """Return whether ``vllm_omni`` is importable in the active environment."""
        return importlib.util.find_spec("vllm_omni") is not None

    def validate_config(
        self,
        model: ModelConfig,
        hardware: HardwareConfig | None = None,
    ) -> list[str]:
        """Validate ``ModelConfig`` hardware constraints for ``vllm-omni`` endpoints."""
        warnings: list[str] = []
        if hardware is not None:
            if hardware.max_gpus == 1 and (
                len(model.gpus) > 1 or model.tensor_parallel_size > 1
            ):
                raise ConfigError(
                    f"hardware profile {hardware.profile!r} is strictly single-GPU "
                    f"(max_gpus=1), got gpus={model.gpus}, tp={model.tensor_parallel_size}"
                )
            if model.gpus and hardware.gpu_ids:
                disallowed = sorted(set(model.gpus) - set(hardware.gpu_ids))
                if disallowed:
                    warnings.append(
                        f"role {model.role.value} requests GPUs {disallowed} "
                        f"outside hardware.gpu_ids={hardware.gpu_ids}"
                    )
        return warnings

    def build_launch_spec(
        self,
        model: ModelConfig,
        hardware: HardwareConfig | None = None,
        *,
        python_executable: str | None = None,
        config_path: str | Path | None = None,
    ) -> EngineLaunchSpec:
        """Build the ``vllm serve --omni`` subprocess launch specification."""
        del config_path
        warnings = self.validate_config(model, hardware)
        py_bin = python_executable or sys.executable
        args = model.engine_args

        env: dict[str, str] = {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"}
        if model.gpus:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in model.gpus)
        _apply_mps_env(env, model, hardware)

        cmd: list[str] = [
            py_bin,
            "-m",
            "vllm.entrypoints.cli.main",
            "serve",
            model.model_id,
            "--omni",
            "--host",
            model.host,
            "--port",
            str(model.port),
            "--tensor-parallel-size",
            str(model.tensor_parallel_size),
            "--dtype",
            model.dtype,
            "--gpu-memory-utilization",
            str(model.gpu_memory_utilization),
        ]
        if model.max_model_len is not None:
            cmd.extend(["--max-model-len", str(model.max_model_len)])
        if model.max_num_seqs is not None:
            cmd.extend(["--max-num-seqs", str(model.max_num_seqs)])
        if deploy_cfg := args.get("deploy_config"):
            cmd.extend(["--deploy-config", str(deploy_cfg)])
        if args.get("trust_remote_code", True):
            cmd.append("--trust-remote-code")
        if media_path := args.get("allowed_local_media_path"):
            cmd.extend(["--allowed-local-media-path", str(media_path)])
        if args.get("enforce_eager", False):
            cmd.append("--enforce-eager")

        return EngineLaunchSpec(
            engine=self.name,
            role=model.role,
            model_id=model.model_id,
            command=cmd,
            env=env,
            host=model.host,
            port=model.port,
            unix_socket=model.unix_socket,
            supports_kv_eviction=False,
            capabilities=list(model.capabilities),
            warnings=warnings,
            metadata={
                "ws_stream_path": "/v1/video/chat/stream",
                "deploy_config": deploy_cfg,
                "tensor_parallel_size": model.tensor_parallel_size,
            },
        )


__all__ = ["VllmOmniEngineBackend"]
