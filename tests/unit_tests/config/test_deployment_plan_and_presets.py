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

"""Unit tests for pure DeploymentPlan builder and configs/lento presets."""

from __future__ import annotations

from pathlib import Path

import pytest

from ruainfer.config import (
    DeploymentPlan,
    build_deployment_plan,
    load_config,
    load_config_dict,
)
from ruainfer.core.errors import ConfigError

REPO_ROOT = Path(__file__).resolve().parents[3]
LENTO_PRESET_DIR = REPO_ROOT / "configs" / "lento"


def test_deployment_plan_is_pure_and_deterministic(tmp_path: Path) -> None:
    """build_deployment_plan produces identical output with zero side effects."""
    cfg = load_config_dict(
        {
            "name": "demo",
            "gateway": {"host": "127.0.0.1", "port": 8080},
            "endpoints": {
                "qwen27b": {
                    "backend": "vllm",
                    "python": "/opt/envs/vllm/bin/python",
                    "model": "Qwen/Qwen3.8-27B",
                    "gpus": [0, 1],
                    "tp": 2,
                    "port": 33710,
                    "args": {"tool_call_parser": "qwen3_coder"},
                },
                "qwen8b": {
                    "backend": "sglang",
                    "model": "Qwen/Qwen3.8-8B",
                    "gpus": [2],
                    "port": 33711,
                },
                "sam3": {
                    "backend": "role_worker",
                    "api": "segmenter",
                    "adapter": "sam3",
                    "runtime": "torch",
                    "model": "facebook/sam3",
                    "gpus": [3],
                    "port": 29325,
                },
            },
            "roles": {
                "planner": "qwen27b",
                "observer": "qwen8b",
                "segmenter.sam3": "sam3",
            },
        }
    )

    nonexistent_log_dir = tmp_path / "does_not_exist" / "logs"
    plan_a = build_deployment_plan(cfg, log_dir=nonexistent_log_dir)
    plan_b = build_deployment_plan(cfg, log_dir=nonexistent_log_dir)

    assert isinstance(plan_a, DeploymentPlan)
    assert plan_a.to_json() == plan_b.to_json()
    assert not nonexistent_log_dir.exists()

    # Custom per-endpoint python and split planner vs observer endpoints
    assert plan_a.endpoints["qwen27b"].argv[0] == "/opt/envs/vllm/bin/python"
    assert (
        plan_a.endpoints["qwen27b"].get_cli_option("--allowed-local-media-path")
        == "/dev/shm/ruainfer/media"
    )
    assert plan_a.roles["planner"].base_url == "http://127.0.0.1:33710"
    assert plan_a.roles["observer"].base_url == "http://127.0.0.1:33711"
    assert plan_a.roles["segmenter.sam3"].endpoint == "sam3"
    assert "sglang.launch_server" in plan_a.endpoints["qwen8b"].argv
    assert "ruainfer.endpoint.role_worker" in plan_a.endpoints["sam3"].argv


def test_shared_planner_and_observer_binding() -> None:
    """Binding planner and observer to one endpoint shares one process and URL."""
    cfg = load_config_dict(
        {
            "name": "shared",
            "endpoints": {
                "qwen27b": {
                    "backend": "vllm",
                    "model": "Qwen/Qwen3.8-27B",
                    "port": 33710,
                }
            },
            "roles": {
                "planner": "qwen27b",
                "observer": "qwen27b",
            },
        }
    )
    plan = build_deployment_plan(cfg, host="0.0.0.0", port=9090)
    assert len(plan.endpoints) == 1
    assert plan.gateway.base_url == "http://0.0.0.0:9090"
    assert plan.roles["planner"].base_url == plan.roles["observer"].base_url
    assert plan.roles["planner"].endpoint == "qwen27b"


def test_gateway_port_override_collision_rejected() -> None:
    """Overriding gateway port onto an endpoint port raises ConfigError."""
    cfg = load_config_dict(
        {
            "name": "collide",
            "endpoints": {
                "qwen": {
                    "backend": "vllm",
                    "model": "Qwen/Qwen3.8-8B",
                    "port": 33710,
                }
            },
            "roles": {"planner": "qwen"},
        }
    )
    with pytest.raises(ConfigError, match="port collision on 33710"):
        build_deployment_plan(cfg, port=33710)


@pytest.mark.parametrize(
    ("filename", "expected_qwen_plugins"),
    [
        ("b300_1gpu.yaml", ["blackwell_megakernel"]),
        ("h100_8gpu.yaml", ["hopper_fused"]),
        ("a800_8gpu.yaml", []),
        ("h20_4gpu.yaml", ["hopper_fused", "vllm_video_compat"]),
        ("h20_8gpu.yaml", ["hopper_fused", "vllm_video_compat"]),
    ],
)
def test_lento_presets_load_and_build_valid_plans(
    filename: str, expected_qwen_plugins: list[str]
) -> None:
    """All official configs/lento/*.yaml presets parse strictly and plan cleanly."""
    preset_path = LENTO_PRESET_DIR / filename
    assert preset_path.is_file()

    cfg = load_config(preset_path)
    assert cfg.name == "lento"
    assert {"planner", "observer", "grounder"}.issubset(set(cfg.roles))
    if not filename.startswith("h20_"):
        assert set(cfg.roles) == {"planner", "observer", "grounder", "segmenter"}
        assert cfg.roles["planner"].endpoint == cfg.roles["observer"].endpoint
    else:
        assert "decider" in cfg.roles and cfg.gateway.proxy_openai_roles is True

    plan = build_deployment_plan(cfg, config_path=preset_path)
    assert plan.stack_name == "lento"
    assert plan.endpoints["qwen27b"].applied_plugins == expected_qwen_plugins
    assert plan.endpoints["molmo"].applied_plugins == ["molmo_point_ngram"]

    if filename == "b300_1gpu.yaml":
        assert plan.mps is not None
        assert plan.mps.enabled is True
        qwen_spec = plan.endpoints["qwen27b"]
        assert (
            qwen_spec.get_cli_option("--worker-extension-cls")
            == "ruainfer.engines.kernels.sm103_blackwell.worker_extension.DeployWorkerExtension"
        )
        assert qwen_spec.get_cli_option("--override-generation-config") is not None
    elif filename == "h100_8gpu.yaml":
        qwen_spec = plan.endpoints["qwen27b"]
        assert (
            qwen_spec.get_cli_option("--worker-extension-cls")
            == "ruainfer.engines.kernels.sm90_hopper.worker_extension.HopperQwen38WorkerExtension"
        )
        assert qwen_spec.env["VLLM_H100_GDN_SPLITV"] == "1"
    else:
        assert plan.mps is None


@pytest.mark.parametrize(
    ("served_model_name", "expected_role_model"),
    [
        ("Qwen3.8-27B-NVFP4", "Qwen3.8-27B-NVFP4"),
        (["Qwen3.8-27B-Alias", "fallback"], "Qwen3.8-27B-Alias"),
    ],
)
def test_plan_advertises_served_model_name_and_connectable_wildcard_health(
    served_model_name: str | list[str],
    expected_role_model: str,
) -> None:
    """Role bindings advertise served_model_name and wildcard hosts get local health URLs."""
    cfg = load_config_dict(
        {
            "name": "wildcard-served",
            "gateway": {"host": "0.0.0.0", "port": 18080},
            "endpoints": {
                "qwen": {
                    "backend": "vllm",
                    "model": "/weights/qwen27b",
                    "host": "0.0.0.0",
                    "port": 33710,
                    "args": {"served_model_name": served_model_name},
                },
                "sam3": {
                    "backend": "role_worker",
                    "api": "segmenter",
                    "adapter": "sam3",
                    "runtime": "torch",
                    "model": "/weights/sam3.pt",
                    "host": "::",
                    "port": 29325,
                },
            },
            "roles": {
                "planner": "qwen",
                "segmenter.sam3": "sam3",
            },
        }
    )
    plan = build_deployment_plan(cfg)
    assert plan.gateway.health_url == "http://127.0.0.1:18080/health"
    assert plan.endpoints["qwen"].model == "/weights/qwen27b"
    assert plan.endpoints["qwen"].get_cli_option("--model") == "/weights/qwen27b"
    assert plan.endpoints["qwen"].healthcheck_url == "http://127.0.0.1:33710/health"
    assert plan.endpoints["sam3"].healthcheck_url == "http://[::1]:29325/health"
    assert plan.endpoints["sam3"].base_url == "http://[::]:29325"
    assert plan.roles["planner"].model == expected_role_model
    assert plan.roles["segmenter.sam3"].model == "/weights/sam3.pt"


@pytest.mark.parametrize("filename", ["h20_4gpu.yaml", "h20_8gpu.yaml"])
def test_rua_omni_presets_and_vllm_omni_deployment_plan(filename: str) -> None:
    """RUA H20 presets validate vllm_omni backend argv and ws_url bindings."""
    preset = REPO_ROOT / "configs" / "rua" / filename
    cfg = load_config(preset)
    plan = build_deployment_plan(cfg, config_path=preset)
    omni_ep = plan.endpoints["omni_observer"]
    assert omni_ep.backend == "vllm_omni"
    assert "--omni" in omni_ep.argv
    assert omni_ep.ws_url == "ws://127.0.0.1:26794/v1/video/chat/stream"
    assert plan.roles["observer"].ws_url == omni_ep.ws_url
    assert plan.roles["duplex"].ws_url == omni_ep.ws_url
    assert plan.roles["decider"].api == "omni_stream"
