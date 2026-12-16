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

"""Opt-in plugin injecting RUAInfer's vLLM Qwen3-VL video validation compat shim."""

from __future__ import annotations

import os
from pathlib import Path
from typing import ClassVar

from ruainfer.config.plan_models import EndpointLaunchSpec, PluginHookRecord
from ruainfer.config.schema import EndpointConfig, PluginConfig
from ruainfer.plugins.base import EndpointPlugin, PluginPreflightError, RuntimeProbe

VLLM_VIDEO_COMPAT_DIR = str(
    Path(__file__).resolve().parents[1] / "engines" / "vllm" / "compat"
)
VLLM_VIDEO_PACKAGE_ROOT = str(Path(__file__).resolve().parents[2])


class VllmVideoCompatPlugin(EndpointPlugin):
    """Prepend RUAInfer's ``sitecustomize.py`` shim onto ``PYTHONPATH`` for vLLM."""

    name: ClassVar[str] = "vllm_video_compat"
    description: ClassVar[str] = (
        "Injects ProcessorMixin.validate_inputs compat shim for vLLM Qwen3-VL/3.5 "
        "mixed image + video_url payloads."
    )

    def supports_endpoint(self, endpoint: EndpointConfig) -> bool:
        """Return whether ``endpoint`` launches vLLM directly or via role_worker."""
        return endpoint.backend == "vllm" or (
            endpoint.backend == "role_worker" and (endpoint.runtime or "vllm") == "vllm"
        )

    def preflight_check(
        self,
        endpoint: EndpointConfig,
        plugin_config: PluginConfig | None = None,
        *,
        probe: RuntimeProbe | None = None,
    ) -> None:
        """Verify Python availability and compat shim presence."""
        del plugin_config
        if not self.supports_endpoint(endpoint):
            raise PluginPreflightError(
                f"plugin 'vllm_video_compat' requires vLLM backend/runtime, "
                f"got backend={endpoint.backend!r} runtime={endpoint.runtime!r}"
            )
        if not (Path(VLLM_VIDEO_COMPAT_DIR) / "sitecustomize.py").is_file():
            raise PluginPreflightError(
                f"missing vllm video compat shim under {VLLM_VIDEO_COMPAT_DIR}"
            )
        active_probe = probe or RuntimeProbe()
        if not active_probe.is_python_available(endpoint.python):
            raise PluginPreflightError(
                f"configured python interpreter not found: {endpoint.python!r}"
            )

    def apply(
        self,
        endpoint_spec: EndpointLaunchSpec,
        endpoint: EndpointConfig,
        plugin_config: PluginConfig | None = None,
    ) -> EndpointLaunchSpec:
        """Prepend compat directory and package root to endpoint ``PYTHONPATH``."""
        del plugin_config
        if not self.supports_endpoint(endpoint):
            raise PluginPreflightError(
                f"plugin 'vllm_video_compat' requires vLLM backend/runtime, "
                f"got backend={endpoint.backend!r} runtime={endpoint.runtime!r}"
            )
        existing = [
            part
            for part in endpoint_spec.env.get("PYTHONPATH", "").split(os.pathsep)
            if part
        ]
        parts: list[str] = []
        for cand in (VLLM_VIDEO_COMPAT_DIR, VLLM_VIDEO_PACKAGE_ROOT, *existing):
            if cand and cand not in parts:
                parts.append(cand)
        endpoint_spec.env["PYTHONPATH"] = os.pathsep.join(parts)

        if self.name not in endpoint_spec.applied_plugins:
            endpoint_spec.applied_plugins.append(self.name)
        endpoint_spec.plugin_hooks.append(
            PluginHookRecord(
                plugin=self.name,
                env_keys=["PYTHONPATH"],
                cli_flags=[],
                notes=[f"compat_dir={VLLM_VIDEO_COMPAT_DIR}"],
            )
        )
        return endpoint_spec
