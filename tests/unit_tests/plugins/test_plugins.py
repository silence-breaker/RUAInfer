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

"""Unit tests for opt-in RUAInfer plugins and preflight checks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ruainfer.config import build_deployment_plan, load_config_dict
from ruainfer.config.schema import EndpointConfig, PluginConfig
from ruainfer.plugins import (
    PluginNotFoundError,
    PluginPreflightError,
    RuntimeProbe,
    get_plugin,
    has_plugin,
    list_plugins,
)
from ruainfer.plugins.blackwell_megakernel import (
    BLACKWELL_KERNELS_CLS,
    BLACKWELL_REQUIRED_MODULES,
    BLACKWELL_WORKER_EXT,
)
from ruainfer.plugins.hopper_fused import HOPPER_REQUIRED_MODULES, HOPPER_WORKER_EXT

REPO_ROOT = Path(__file__).resolve().parents[3]


def _blackwell_endpoint(**overrides: object) -> EndpointConfig:
    payload: dict[str, object] = {
        "backend": "vllm",
        "model": "/path/to/models/Qwen3.8-27B-PEAR-NVFP4",
        "port": 33710,
        "gpus": [0],
        "tp": 1,
        "max_num_seqs": 1,
        "enable_cuda_graph": True,
        "enforce_eager": False,
        "speculative": {
            "enabled": True,
            "method": "dflash2",
            "draft_model": "z-lab/Qwen3.8-27B-DFlash2",
            "num_tokens": 7,
            "draft_sample_method": "probabilistic",
        },
        "plugins": ["blackwell_megakernel"],
    }
    payload.update(overrides)
    return EndpointConfig.model_validate(payload)


def test_plugin_registry_builtins() -> None:
    """Built-in plugins are registered and unknown plugin lookups fail clearly."""
    names = list_plugins()
    assert names == [
        "blackwell_megakernel",
        "hopper_fused",
        "molmo_point_ngram",
        "vllm_video_compat",
    ]
    assert has_plugin("blackwell_megakernel")
    assert not has_plugin("nonexistent_plugin")
    with pytest.raises(PluginNotFoundError, match="unknown plugin"):
        get_plugin("nonexistent_plugin")


def test_blackwell_megakernel_injects_worker_ext_and_generation_override() -> None:
    """blackwell_megakernel injects both worker_extension_cls and override_generation_config."""
    cfg = load_config_dict(
        {
            "name": "bw",
            "endpoints": {
                "planner": {
                    **_blackwell_endpoint().model_dump(mode="python"),
                    "args": {
                        "override_generation_config": {
                            "temperature": 0.7,
                            "top_p": 0.9,
                            "top_k": 20,
                        }
                    },
                }
            },
            "roles": {"planner": "planner"},
        }
    )

    plan = build_deployment_plan(cfg)
    spec = plan.endpoints["planner"]
    assert spec.applied_plugins == ["blackwell_megakernel"]
    assert spec.env["RUAINFER_BLACKWELL_KERNELS"] == BLACKWELL_KERNELS_CLS
    assert spec.env["VLLM_USE_V2_MODEL_RUNNER"] == "1"
    assert spec.env["VLLM_DISABLE_COMPILE_CACHE"] == "1"
    assert spec.get_cli_option("--worker-extension-cls") == BLACKWELL_WORKER_EXT

    gen_raw = spec.get_cli_option("--override-generation-config")
    assert gen_raw is not None
    gen_cfg = json.loads(gen_raw)
    assert gen_cfg["top_k"] == 0
    assert gen_cfg["min_p"] == 0.0
    assert gen_cfg["presence_penalty"] == 0.0
    assert gen_cfg["frequency_penalty"] == 0.0
    assert gen_cfg["repetition_penalty"] == 1.0
    # Client sampling fields unrelated to SpecSampler exclusion stay intact
    assert gen_cfg["temperature"] == 0.7
    assert gen_cfg["top_p"] == 0.9


@pytest.mark.parametrize("cap", [(10, 0), (10, 3)])
def test_blackwell_megakernel_preflight_passes_on_sm100_sm103(
    cap: tuple[int, int],
) -> None:
    """Preflight succeeds on SM100 (B200) and SM103 (B300) when modules exist."""
    plugin = get_plugin("blackwell_megakernel")
    ep = _blackwell_endpoint()
    probe = RuntimeProbe(
        available_modules=set(BLACKWELL_REQUIRED_MODULES),
        gpu_capabilities=[cap],
    )
    plugin.preflight_check(ep, probe=probe)


def test_blackwell_megakernel_preflight_failures() -> None:
    """Preflight fails loudly on wrong SM, missing modules, or bad endpoint config."""
    plugin = get_plugin("blackwell_megakernel")
    ep = _blackwell_endpoint()

    # Wrong GPU architecture (SM90 Hopper / SM80 Ampere)
    with pytest.raises(
        PluginPreflightError, match="SM100 \\(10.0\\) or SM103 \\(10.3\\)"
    ):
        plugin.preflight_check(
            ep,
            probe=RuntimeProbe(
                available_modules=set(BLACKWELL_REQUIRED_MODULES),
                gpu_capabilities=[(9, 0)],
            ),
        )

    # No GPU detected
    with pytest.raises(PluginPreflightError, match="no CUDA GPU detected"):
        plugin.preflight_check(
            ep,
            probe=RuntimeProbe(
                available_modules=set(BLACKWELL_REQUIRED_MODULES),
                gpu_capabilities=[],
            ),
        )

    # Missing vllm / kernel modules
    with pytest.raises(PluginPreflightError, match="missing required modules"):
        plugin.preflight_check(
            ep,
            probe=RuntimeProbe(
                available_modules={"torch"},
                gpu_capabilities=[(10, 3)],
            ),
        )

    # Bad endpoint settings (tp != 1, max_num_seqs != 1, enforce_eager=True)
    bad_ep = _blackwell_endpoint(
        gpus=[0, 1],
        tp=2,
        max_num_seqs=4,
        enforce_eager=True,
    )
    with pytest.raises(PluginPreflightError, match="tp=1"):
        plugin.preflight_check(
            bad_ep,
            probe=RuntimeProbe(
                available_modules=set(BLACKWELL_REQUIRED_MODULES),
                gpu_capabilities=[(10, 3), (10, 3)],
            ),
        )


def test_build_deployment_plan_with_preflight_hook() -> None:
    """build_deployment_plan(..., run_preflight=True) gates on plugin preflight."""
    cfg = load_config_dict(
        {
            "name": "bw-preflight",
            "endpoints": {"planner": _blackwell_endpoint().model_dump(mode="python")},
            "roles": {"planner": "planner"},
        }
    )

    ok_plan = build_deployment_plan(
        cfg,
        run_preflight=True,
        probe=RuntimeProbe(
            available_modules=set(BLACKWELL_REQUIRED_MODULES),
            gpu_capabilities=[(10, 3)],
        ),
    )
    assert ok_plan.endpoints["planner"].applied_plugins == ["blackwell_megakernel"]

    with pytest.raises(PluginPreflightError):
        build_deployment_plan(
            cfg,
            run_preflight=True,
            probe=RuntimeProbe(
                available_modules=set(BLACKWELL_REQUIRED_MODULES),
                gpu_capabilities=[(8, 0)],
            ),
        )


def test_hopper_fused_plugin_apply_and_preflight() -> None:
    """hopper_fused injects Hopper worker extension and SM90 env flags."""
    cfg = load_config_dict(
        {
            "name": "hopper-test",
            "endpoints": {
                "planner": {
                    "backend": "vllm",
                    "model": "Qwen/Qwen3.8-27B",
                    "gpus": [0, 1],
                    "tp": 2,
                    "port": 26793,
                    "plugins": [
                        {
                            "name": "hopper_fused",
                            "options": {
                                "gdn_splitv": True,
                                "gdn_splitv_max_blocks": 128,
                            },
                        }
                    ],
                }
            },
            "roles": {"planner": "planner"},
        }
    )
    plan = build_deployment_plan(
        cfg,
        run_preflight=True,
        probe=RuntimeProbe(
            available_modules=set(HOPPER_REQUIRED_MODULES),
            gpu_capabilities=[(9, 0), (9, 0)],
        ),
    )
    spec = plan.endpoints["planner"]
    assert spec.get_cli_option("--worker-extension-cls") == HOPPER_WORKER_EXT
    assert spec.env["VLLM_H100_FUSED_GDN_MTP"] == "1"
    assert spec.env["VLLM_H100_GDN_SPLITV"] == "1"
    assert spec.env["VLLM_H100_GDN_SPLITV_MAX_BLOCKS"] == "128"

    plugin = get_plugin("hopper_fused")
    with pytest.raises(PluginPreflightError, match="SM90 \\(9.0\\)"):
        plugin.preflight_check(
            cfg.endpoints["planner"],
            probe=RuntimeProbe(
                available_modules=set(HOPPER_REQUIRED_MODULES),
                gpu_capabilities=[(10, 3), (10, 3)],
            ),
        )


def test_molmo_point_ngram_on_vllm_and_role_worker() -> None:
    """molmo_point_ngram works on both role_worker(vllm) and vllm OpenAI endpoints."""
    molmo_mod = ".".join(("ruainfer", "models", "molmo"))
    cfg = load_config_dict(
        {
            "name": "molmo-test",
            "endpoints": {
                "molmo_rw": {
                    "backend": "role_worker",
                    "api": "grounder",
                    "adapter": "molmo",
                    "runtime": "vllm",
                    "model": "allenai/Molmo2-8B",
                    "gpus": [0],
                    "port": 28320,
                    "speculative": {
                        "enabled": True,
                        "method": "point_ngram",
                        "num_tokens": 7,
                        "prompt_lookup_min": 2,
                        "prompt_lookup_max": 3,
                    },
                    "plugins": ["molmo_point_ngram"],
                },
                "molmo_vllm": {
                    "backend": "vllm",
                    "model": "allenai/Molmo2-8B",
                    "gpus": [0],
                    "port": 28321,
                    "plugins": ["molmo_point_ngram"],
                },
            },
            "roles": {"grounder": "molmo_rw"},
        }
    )

    plan = build_deployment_plan(
        cfg,
        run_preflight=True,
        probe=RuntimeProbe(
            available_modules={"vllm", molmo_mod},
            gpu_capabilities=[(8, 0)],
        ),
    )

    rw_spec = plan.endpoints["molmo_rw"]
    assert rw_spec.env["VLLM_USE_V2_MODEL_RUNNER"] == "0"
    assert rw_spec.env["RUAINFER_MOLMO_POINT_NGRAM"] == "1"
    assert "molmo_point_ngram" in rw_spec.metadata

    vllm_spec = plan.endpoints["molmo_vllm"]
    assert vllm_spec.env["VLLM_USE_V2_MODEL_RUNNER"] == "0"
    ext_cls = vllm_spec.get_cli_option("--worker-extension-cls")
    assert ext_cls is not None and ext_cls.endswith("MolmoSpecWorkerExtension")
    spec_json = vllm_spec.get_cli_option("--speculative-config")
    assert spec_json is not None and json.loads(spec_json)["method"] == "ngram"

    # Reject torch runtime on role_worker
    bad_rw = EndpointConfig.model_validate(
        {
            "backend": "role_worker",
            "api": "segmenter",
            "adapter": "sam3",
            "runtime": "torch",
            "model": "facebook/sam3",
        }
    )
    with pytest.raises(PluginPreflightError, match="adapter='molmo'"):
        get_plugin("molmo_point_ngram").preflight_check(
            bad_rw,
            PluginConfig(name="molmo_point_ngram"),
            probe=RuntimeProbe(
                available_modules={"vllm", molmo_mod}, gpu_capabilities=[(8, 0)]
            ),
        )


def test_top_level_plugins_dispatch_and_no_hardware_profile() -> None:
    """Top-level plugins apply cleanly and zero HardwareProfile/_arch_family exist."""
    cfg = load_config_dict(
        {
            "name": "top-plugin",
            "plugins": ["blackwell_megakernel"],
            "endpoints": {
                "planner": _blackwell_endpoint(plugins=[]).model_dump(mode="python"),
                "fastseg": {
                    "backend": "role_worker",
                    "api": "segmenter",
                    "adapter": "fast_perception",
                    "runtime": "torch",
                    "model": "FastSAM-x+SigLIP2",
                    "port": 29324,
                },
            },
            "roles": {"planner": "planner", "segmenter": "fastseg"},
        }
    )
    plan = build_deployment_plan(cfg)
    assert plan.endpoints["planner"].applied_plugins == ["blackwell_megakernel"]
    assert plan.endpoints["fastseg"].applied_plugins == []

    for pkg in ("config", "plugins"):
        for py_file in (REPO_ROOT / "ruainfer" / pkg).rglob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            assert "HardwareProfile" not in content
            assert "_arch_family" not in content


def test_runtime_probe_custom_python_exe_and_cuda_visible_devices(
    tmp_path: Path,
) -> None:
    """RuntimeProbe inspects custom endpoint.python and CUDA_VISIBLE_DEVICES."""
    import sys

    wrapper = tmp_path / "fake_python.sh"
    wrapper.write_text(
        f'#!/usr/bin/env sh\nexec {sys.executable} "$@"\n',
        encoding="utf-8",
    )
    wrapper.chmod(0o755)

    probe = RuntimeProbe()
    assert probe.is_python_available(str(wrapper)) is True
    assert probe.is_module_available("json", python_exe=str(wrapper)) is True
    assert (
        probe.is_module_available("definitely_missing_pkg_xyz", python_exe=str(wrapper))
        is False
    )
    assert probe.is_python_available(str(tmp_path / "no_such_python")) is False

    # CUDA_VISIBLE_DEVICES remapping: physical GPU 2 is SM103 while GPU 0 is SM80
    gpu_probe = RuntimeProbe(
        available_modules=set(BLACKWELL_REQUIRED_MODULES),
        gpu_capabilities=[(8, 0), (8, 0), (10, 3)],
    )
    assert gpu_probe.get_gpu_capabilities([0], cuda_visible_devices="2") == [(10, 3)]
    assert gpu_probe.get_gpu_capabilities([2], cuda_visible_devices="2") == [(10, 3)]

    ep_gpu2 = _blackwell_endpoint(
        gpus=[0],
        env={"CUDA_VISIBLE_DEVICES": "2"},
    )
    get_plugin("blackwell_megakernel").preflight_check(ep_gpu2, probe=gpu_probe)


def test_vllm_video_compat_and_hopper_cuda13_cflags() -> None:
    """vllm_video_compat patches validate_inputs safely and sm90 adds CUDA 13 flag."""
    from ruainfer.engines.kernels.sm90_hopper.cuda_extension import (
        resolve_hopper_cuda_cflags,
    )
    from ruainfer.engines.vllm.compat.sitecustomize import (
        install_vllm_video_compat_guard,
    )

    cfg = load_config_dict(
        {
            "name": "vcomp",
            "endpoints": {
                "planner": {
                    "backend": "vllm",
                    "model": "RLinf/Lento-1.0",
                    "port": 26793,
                    "plugins": ["vllm_video_compat"],
                }
            },
            "roles": {"planner": "planner"},
        }
    )
    plan = build_deployment_plan(cfg)
    assert plan.endpoints["planner"].applied_plugins == ["vllm_video_compat"]
    assert "compat" in plan.endpoints["planner"].env["PYTHONPATH"]

    class _FakeMod:
        class ProcessorMixin:
            video_token = "<|video_pad|>"

            def __init__(self) -> None:
                self.seen: list[object] = []

            def validate_inputs(self, images=None, text=None, videos=None, **kwargs):
                del images, kwargs
                if videos is None and "<|video_pad|>" in str(text):
                    raise ValueError("video_pad without videos")
                self.seen.append(text)
                return True

    assert install_vllm_video_compat_guard(_FakeMod) is True
    inst = _FakeMod.ProcessorMixin()
    assert inst.validate_inputs(text=["a<|video_pad|>b"], videos=None) is True
    assert inst.validate_inputs(None, "c<|video_pad|>d", None) is True
    assert inst.seen == [["ab"], "cd"]

    flags13 = resolve_hopper_cuda_cflags((9, 0), cuda_version="13.0")
    assert "-gencode=arch=compute_90a,code=sm_90a" in flags13
    assert "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK" in flags13
