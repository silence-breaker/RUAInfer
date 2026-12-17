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

"""Pure, deterministic ``DeploymentPlan`` builder for RUAInfer v3."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from ruainfer.config.plan_models import (
    DeploymentPlan,
    EndpointLaunchSpec,
    GatewayPlan,
    MpsPlan,
    RoleManifestBinding,
)
from ruainfer.config.schema import (
    EndpointConfig,
    PluginConfig,
    RUAInferConfig,
    validate_port_assignments,
)
from ruainfer.core.errors import ConfigError
from ruainfer.plugins.base import EndpointPlugin, PluginPreflightError, RuntimeProbe
from ruainfer.plugins.registry import get_plugin

_DEFAULT_ALLOWED_LOCAL_MEDIA_PATH = "/dev/shm/ruainfer/media"
_DEFAULT_CUDAGRAPH_SIZES: tuple[int, ...] = (
    1,
    2,
    4,
    6,
    8,
    12,
    16,
    18,
    24,
    32,
    40,
    48,
    56,
    64,
    96,
    128,
    192,
    256,
    512,
)
_VLLM_COMPILATION_ARG_KEYS = frozenset(
    {
        "compilation_config",
        "cudagraph_mode",
        "cudagraph_capture_sizes",
        "cudagraph_mm_encoder",
        "mm_encoder_cudagraph",
        "compile_mm_encoder",
        "encoder_cudagraph_token_budgets",
        "encoder_cudagraph_max_vision_items_per_batch",
    }
)
_VLLM_SPECIAL_ARG_KEYS = frozenset(
    {
        "allowed_local_media_path",
        "tool_call_parser",
        "override_generation_config",
        "use_v2_model_runner",
    }
)


def _format_http_host(host: str) -> str:
    cleaned = host.strip()
    if ":" in cleaned and not cleaned.startswith("["):
        return f"[{cleaned}]"
    return cleaned


def _connectable_local_host(host: str) -> str:
    cleaned = host.strip()
    if cleaned in ("0.0.0.0", ""):
        return "127.0.0.1"
    if cleaned == "::":
        return "[::1]"
    return _format_http_host(cleaned)


def _resolve_advertised_model(ep: EndpointConfig) -> str:
    if ep.backend in ("vllm", "vllm_omni", "sglang"):
        served = ep.args.get("served_model_name")
        if isinstance(served, str) and served.strip():
            return served.strip()
        if isinstance(served, (list, tuple)):
            for item in served:
                if isinstance(item, str) and item.strip():
                    return item.strip()
    return ep.model


def _build_vllm_speculative_config(ep: EndpointConfig) -> dict[str, Any] | None:
    spec = ep.speculative
    if spec is None or not spec.enabled:
        return None
    method = spec.method
    if method in ("dflash2", "dflash"):
        cfg: dict[str, Any] = {
            "method": "dflash",
            "num_speculative_tokens": spec.num_tokens,
        }
        if spec.draft_model:
            cfg["model"] = spec.draft_model
        if spec.draft_sample_method and spec.draft_sample_method != "auto":
            cfg["draft_sample_method"] = spec.draft_sample_method
        if spec.draft_tp is not None:
            cfg["tensor_parallel_size"] = spec.draft_tp
        return cfg
    if method == "mtp":
        return {
            "method": "mtp",
            "num_speculative_tokens": spec.num_tokens,
        }
    if method in ("point_ngram", "ngram"):
        default_max = 3 if method == "point_ngram" else 4
        return {
            "method": "ngram",
            "num_speculative_tokens": spec.num_tokens,
            "prompt_lookup_max": (
                spec.prompt_lookup_max
                if spec.prompt_lookup_max is not None
                else default_max
            ),
            "prompt_lookup_min": (
                spec.prompt_lookup_min if spec.prompt_lookup_min is not None else 2
            ),
        }
    if method == "suffix":
        return {
            "method": "suffix",
            "num_speculative_tokens": spec.num_tokens,
        }
    raise ConfigError(f"unsupported speculative method {method!r}")


def _build_vllm_compilation_config(ep: EndpointConfig) -> dict[str, Any] | None:
    args = ep.args
    explicit = args.get("compilation_config")
    has_comp_keys = any(k in args for k in _VLLM_COMPILATION_ARG_KEYS)
    if explicit is None and not has_comp_keys and not ep.enable_cuda_graph:
        return None

    cfg: dict[str, Any] = dict(explicit) if isinstance(explicit, dict) else {}
    if "cudagraph_mode" not in cfg:
        cfg["cudagraph_mode"] = str(args.get("cudagraph_mode", "FULL_AND_PIECEWISE"))
    if "cudagraph_capture_sizes" not in cfg:
        capture_sizes = args.get("cudagraph_capture_sizes")
        cfg["cudagraph_capture_sizes"] = (
            list(capture_sizes)
            if capture_sizes is not None
            else list(_DEFAULT_CUDAGRAPH_SIZES)
        )
    if args.get("compile_mm_encoder"):
        cfg["compile_mm_encoder"] = True
    if args.get("cudagraph_mm_encoder") or args.get("mm_encoder_cudagraph"):
        cfg["cudagraph_mm_encoder"] = True
        cfg.setdefault(
            "encoder_cudagraph_token_budgets",
            list(args.get("encoder_cudagraph_token_budgets", [256, 512, 1024, 2048])),
        )
        max_items = args.get("encoder_cudagraph_max_vision_items_per_batch")
        if max_items is not None:
            cfg["encoder_cudagraph_max_vision_items_per_batch"] = int(max_items)
    return cfg


def _append_passthrough_args(
    argv: list[str],
    args: dict[str, Any],
    *,
    skip_keys: frozenset[str] = frozenset(),
) -> None:
    for key in sorted(args):
        if key in skip_keys:
            continue
        val = args[key]
        if val is None or val is False:
            continue
        flag = f"--{key.replace('_', '-')}"
        if val is True:
            argv.append(flag)
        elif isinstance(val, (dict, list)):
            argv.extend([flag, json.dumps(val, sort_keys=True)])
        else:
            argv.extend([flag, str(val)])


def _build_vllm_argv(py_bin: str, ep: EndpointConfig, port: int) -> list[str]:
    args = ep.args
    argv: list[str] = [
        py_bin,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        ep.model,
        "--host",
        ep.host,
        "--port",
        str(port),
        "--tensor-parallel-size",
        str(ep.tp),
        "--dtype",
        ep.dtype,
        "--gpu-memory-utilization",
        str(ep.gpu_memory_utilization),
    ]
    if ep.dp > 1:
        argv.extend(["--data-parallel-size", str(ep.dp)])
    if ep.max_model_len is not None:
        argv.extend(["--max-model-len", str(ep.max_model_len)])
    if ep.max_num_seqs is not None:
        argv.extend(["--max-num-seqs", str(ep.max_num_seqs)])
    if ep.max_num_batched_tokens is not None:
        argv.extend(["--max-num-batched-tokens", str(ep.max_num_batched_tokens)])

    if ep.quantization is not None:
        if ep.quantization.method:
            argv.extend(["--quantization", ep.quantization.method])
        if ep.quantization.kv_cache_dtype != "auto":
            argv.extend(["--kv-cache-dtype", ep.quantization.kv_cache_dtype])
        if ep.quantization.ssm_cache_dtype:
            argv.extend(["--mamba-ssm-cache-dtype", ep.quantization.ssm_cache_dtype])

    if ep.enable_prefix_caching:
        argv.append("--enable-prefix-caching")

    media_path = args.get("allowed_local_media_path", _DEFAULT_ALLOWED_LOCAL_MEDIA_PATH)
    if media_path:
        argv.extend(["--allowed-local-media-path", str(media_path)])

    if args.get("tool_call_parser"):
        argv.extend(
            [
                "--enable-auto-tool-choice",
                "--tool-call-parser",
                str(args["tool_call_parser"]),
            ]
        )

    if "override_generation_config" in args and args["override_generation_config"]:
        gen_cfg = args["override_generation_config"]
        gen_json = (
            gen_cfg if isinstance(gen_cfg, str) else json.dumps(gen_cfg, sort_keys=True)
        )
        argv.extend(["--override-generation-config", gen_json])

    spec_cfg = _build_vllm_speculative_config(ep)
    if spec_cfg is not None:
        argv.extend(["--speculative-config", json.dumps(spec_cfg, sort_keys=True)])

    if ep.enforce_eager or not ep.enable_cuda_graph:
        argv.append("--enforce-eager")
    else:
        comp_cfg = _build_vllm_compilation_config(ep)
        if comp_cfg is not None:
            argv.extend(["--compilation-config", json.dumps(comp_cfg, sort_keys=True)])

    _append_passthrough_args(
        argv,
        args,
        skip_keys=_VLLM_COMPILATION_ARG_KEYS | _VLLM_SPECIAL_ARG_KEYS,
    )
    return argv


def _build_vllm_omni_argv(py_bin: str, ep: EndpointConfig, port: int) -> list[str]:
    args = ep.args
    argv: list[str] = [
        py_bin,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        ep.model,
        "--omni",
        "--host",
        ep.host,
        "--port",
        str(port),
        "--tensor-parallel-size",
        str(ep.tp),
        "--dtype",
        ep.dtype,
        "--gpu-memory-utilization",
        str(ep.gpu_memory_utilization),
    ]
    if ep.dp > 1:
        argv.extend(["--data-parallel-size", str(ep.dp)])
    if ep.max_model_len is not None:
        argv.extend(["--max-model-len", str(ep.max_model_len)])
    if ep.max_num_seqs is not None:
        argv.extend(["--max-num-seqs", str(ep.max_num_seqs)])
    if ep.max_num_batched_tokens is not None:
        argv.extend(["--max-num-batched-tokens", str(ep.max_num_batched_tokens)])
    if deploy_cfg := args.get("deploy_config"):
        argv.extend(["--deploy-config", str(deploy_cfg)])
    if args.get("trust_remote_code", True):
        argv.append("--trust-remote-code")
    if media_path := args.get(
        "allowed_local_media_path", _DEFAULT_ALLOWED_LOCAL_MEDIA_PATH
    ):
        argv.extend(["--allowed-local-media-path", str(media_path)])
    if ep.enforce_eager or not ep.enable_cuda_graph:
        argv.append("--enforce-eager")
    skip_keys = (
        {"deploy_config", "trust_remote_code", "allowed_local_media_path"}
        | _VLLM_COMPILATION_ARG_KEYS
        | _VLLM_SPECIAL_ARG_KEYS
    )
    _append_passthrough_args(argv, args, skip_keys=skip_keys)
    return argv


def _build_sglang_argv(py_bin: str, ep: EndpointConfig, port: int) -> list[str]:
    args = ep.args
    argv: list[str] = [
        py_bin,
        "-m",
        "sglang.launch_server",
        "--model-path",
        ep.model,
        "--host",
        ep.host,
        "--port",
        str(port),
        "--tp",
        str(ep.tp),
        "--dtype",
        ep.dtype,
        "--mem-fraction-static",
        str(ep.gpu_memory_utilization),
    ]
    if ep.dp > 1:
        argv.extend(["--dp", str(ep.dp)])
    if ep.max_model_len is not None:
        argv.extend(["--context-length", str(ep.max_model_len)])
    if ep.max_num_seqs is not None:
        argv.extend(["--max-running-requests", str(ep.max_num_seqs)])

    if ep.quantization is not None:
        if ep.quantization.method:
            argv.extend(["--quantization", ep.quantization.method])
        if ep.quantization.kv_cache_dtype not in ("auto", ep.dtype):
            argv.extend(["--kv-cache-dtype", ep.quantization.kv_cache_dtype])

    if not ep.enable_prefix_caching:
        argv.append("--disable-radix-cache")
    if ep.enforce_eager or not ep.enable_cuda_graph:
        argv.append("--disable-cuda-graph")

    if ep.speculative is not None and ep.speculative.enabled:
        argv.extend(["--speculative-algorithm", ep.speculative.method.upper()])
        if ep.speculative.draft_model:
            argv.extend(["--speculative-draft-model-path", ep.speculative.draft_model])
        argv.extend(["--speculative-num-steps", str(ep.speculative.num_tokens)])

    _append_passthrough_args(argv, args)
    return argv


def _build_role_worker_argv(
    py_bin: str,
    ep_name: str,
    ep: EndpointConfig,
    port: int,
    *,
    config_path: str | Path | None = None,
) -> list[str]:
    argv: list[str] = [
        py_bin,
        "-m",
        "ruainfer.endpoint.role_worker",
        "--endpoint",
        ep_name,
        "--api",
        str(ep.api),
        "--adapter",
        str(ep.adapter),
        "--runtime",
        str(ep.runtime or "vllm"),
        "--model",
        ep.model,
        "--host",
        ep.host,
        "--port",
        str(port),
    ]
    if ep.unix_socket:
        argv.extend(["--unix-socket", ep.unix_socket])
    if config_path is not None:
        argv.extend(["--config", str(config_path)])
    _append_passthrough_args(argv, ep.args)
    return argv


def resolve_endpoint_plugins(
    config: RUAInferConfig,
) -> dict[str, list[tuple[EndpointPlugin, PluginConfig]]]:
    """Resolve top-level and per-endpoint plugins in deterministic order."""
    resolved: dict[str, dict[str, tuple[EndpointPlugin, PluginConfig]]] = {
        ep_name: {} for ep_name in config.endpoints
    }

    for top_cfg in config.plugins:
        if not top_cfg.enabled:
            continue
        plugin = get_plugin(top_cfg.name)
        target_names = top_cfg.options.get("endpoints")
        matched = 0
        if target_names is not None:
            if not isinstance(target_names, list):
                raise ConfigError(
                    f"top-level plugin {top_cfg.name!r} option 'endpoints' must be a list"
                )
            for ep_name in target_names:
                if ep_name not in config.endpoints:
                    raise ConfigError(
                        f"top-level plugin {top_cfg.name!r} targets unknown endpoint {ep_name!r}"
                    )
                resolved[ep_name][top_cfg.name] = (plugin, top_cfg)
                matched += 1
        else:
            for ep_name, ep in config.endpoints.items():
                if plugin.supports_endpoint(ep):
                    resolved[ep_name][top_cfg.name] = (plugin, top_cfg)
                    matched += 1
        if matched == 0:
            raise PluginPreflightError(
                f"top-level plugin {top_cfg.name!r} did not match any endpoint in config"
            )

    for ep_name, ep in config.endpoints.items():
        for ep_plugin_cfg in ep.plugins:
            if not ep_plugin_cfg.enabled:
                resolved[ep_name].pop(ep_plugin_cfg.name, None)
                continue
            plugin = get_plugin(ep_plugin_cfg.name)
            resolved[ep_name][ep_plugin_cfg.name] = (plugin, ep_plugin_cfg)

    return {
        ep_name: list(plugin_map.values()) for ep_name, plugin_map in resolved.items()
    }


def _assign_ports(
    config: RUAInferConfig,
    *,
    gateway_host: str,
    gateway_port: int,
) -> dict[str, int]:
    """Resolve explicit and deterministic auto-assigned ports without collisions."""
    try:
        validate_port_assignments(
            config,
            gateway_host=gateway_host,
            gateway_port=gateway_port,
        )
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc

    used_ports: set[int] = {gateway_port}
    for ep in config.endpoints.values():
        if ep.port is not None:
            used_ports.add(ep.port)

    next_port = 30000
    assigned: dict[str, int] = {}
    for ep_name, ep in config.endpoints.items():
        if ep.port is not None:
            assigned[ep_name] = ep.port
        else:
            while next_port in used_ports:
                next_port += 1
            assigned[ep_name] = next_port
            used_ports.add(next_port)
            next_port += 1
    return assigned


def build_deployment_plan(
    config: RUAInferConfig,
    *,
    log_dir: str | Path | None = None,
    host: str | None = None,
    port: int | None = None,
    config_path: str | Path | None = None,
    default_python: str | None = None,
    run_preflight: bool = False,
    probe: RuntimeProbe | None = None,
) -> DeploymentPlan:
    """Build a pure, deterministic ``DeploymentPlan`` from a validated config.

    This function has no side effects: it does not create directories, mutate
    ``os.environ``, probe live network sockets, or spawn subprocesses.

    Args:
        config: Validated ``RUAInferConfig`` instance.
        log_dir: Optional directory path for endpoint logs.
        host: Optional override for the gateway bind host.
        port: Optional override for the gateway bind port.
        config_path: Optional YAML path forwarded to ``role_worker`` argv.
        default_python: Optional default Python interpreter for endpoints without
            an explicit ``python`` path.
        run_preflight: When ``True``, execute each enabled plugin's
            ``preflight_check`` before building the plan.
        probe: Optional ``RuntimeProbe`` passed to plugin preflight checks.

    Returns:
        Deterministic ``DeploymentPlan`` describing gateway, endpoints, plugins,
        and role bindings.

    Raises:
        ConfigError: If gateway port overrides collide or config is invalid.
    """
    gw_host = host if host is not None else config.gateway.host
    gw_port = port if port is not None else config.gateway.port
    if not (1 <= gw_port <= 65535):
        raise ConfigError(f"gateway port must be in 1..65535, got {gw_port}")

    resolved_log_dir = (
        str(Path(log_dir)) if log_dir is not None else f"logs/{config.name}"
    )
    ports = _assign_ports(config, gateway_host=gw_host, gateway_port=gw_port)
    ep_plugins = resolve_endpoint_plugins(config)

    gw_base = f"http://{_format_http_host(gw_host)}:{gw_port}"
    gw_health_host = _connectable_local_host(gw_host)
    gateway_plan = GatewayPlan(
        host=gw_host,
        port=gw_port,
        base_url=gw_base,
        cors_origins=config.gateway.resolved_cors_origins(),
        health_url=f"http://{gw_health_host}:{gw_port}/health",
        manifest_url=f"{gw_base}/v1/ruainfer/manifest",
        shutdown_url=f"{gw_base}/v1/admin/shutdown",
    )

    endpoint_specs: dict[str, EndpointLaunchSpec] = {}
    mps_endpoints: dict[str, int | None] = {}
    mps_pipe_dir: str | None = None
    mps_log_dir: str | None = None

    for ep_name, ep in config.endpoints.items():
        ep_port = ports[ep_name]
        py_bin = ep.python or default_python or sys.executable

        env: dict[str, str] = {"OMP_NUM_THREADS": "1"}
        if ep.gpus:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in ep.gpus)
        if ep.mps is not None and ep.mps.enabled:
            env["CUDA_MPS_PIPE_DIRECTORY"] = ep.mps.pipe_directory
            env["CUDA_MPS_LOG_DIRECTORY"] = ep.mps.log_directory
            if ep.mps.active_thread_percentage is not None:
                env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(
                    ep.mps.active_thread_percentage
                )
            mps_endpoints[ep_name] = ep.mps.active_thread_percentage
            mps_pipe_dir = mps_pipe_dir or ep.mps.pipe_directory
            mps_log_dir = mps_log_dir or ep.mps.log_directory

        if ep.backend == "vllm":
            env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
            if ep.args.get("use_v2_model_runner") or (
                ep.speculative is not None
                and ep.speculative.enabled
                and ep.speculative.method in ("dflash2", "dflash", "mtp")
            ):
                env["VLLM_USE_V2_MODEL_RUNNER"] = "1"
            argv = _build_vllm_argv(py_bin, ep, ep_port)
            markers = ["vllm.entrypoints.openai.api_server", f"--port {ep_port}"]
        elif ep.backend == "vllm_omni":
            env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
            argv = _build_vllm_omni_argv(py_bin, ep, ep_port)
            markers = ["vllm.entrypoints.cli.main", "--omni", f"--port {ep_port}"]
        elif ep.backend == "sglang":
            argv = _build_sglang_argv(py_bin, ep, ep_port)
            markers = ["sglang.launch_server", f"--port {ep_port}"]
        else:
            argv = _build_role_worker_argv(
                py_bin, ep_name, ep, ep_port, config_path=config_path
            )
            markers = ["ruainfer.endpoint.role_worker", f"--endpoint {ep_name}"]

        for key in sorted(ep.env):
            env[str(key)] = str(ep.env[key])

        if ep.unix_socket:
            base_url = f"unix://{ep.unix_socket}"
            health_url = f"unix://{ep.unix_socket}/health"
            ws_url: str | None = None
        else:
            base_url = f"http://{_format_http_host(ep.host)}:{ep_port}"
            health_url = f"http://{_connectable_local_host(ep.host)}:{ep_port}/health"
            ws_url = (
                f"ws://{_format_http_host(ep.host)}:{ep_port}/v1/video/chat/stream"
                if ep.backend == "vllm_omni"
                else None
            )

        metadata: dict[str, Any] = {
            "dp": ep.dp,
            "gpu_memory_utilization": ep.gpu_memory_utilization,
            "dtype": ep.dtype,
        }
        if ep.backend == "role_worker":
            metadata["options"] = dict(ep.options)
            if ep.speculative is not None:
                metadata["speculative"] = ep.speculative.model_dump(mode="json")
            if ep.quantization is not None:
                metadata["quantization"] = ep.quantization.model_dump(mode="json")

        spec = EndpointLaunchSpec(
            name=ep_name,
            model=ep.model,
            backend=ep.backend,
            api=str(ep.api),
            adapter=ep.adapter,
            runtime=ep.runtime,
            python=py_bin,
            host=ep.host,
            port=ep_port,
            unix_socket=ep.unix_socket,
            base_url=base_url,
            healthcheck_url=health_url,
            ws_url=ws_url,
            gpus=list(ep.gpus),
            tp=ep.tp,
            argv=argv,
            env=env,
            log_file=f"{resolved_log_dir}/{ep_name}.log",
            cmdline_markers=markers,
            metadata=metadata,
        )

        for plugin, plugin_cfg in ep_plugins[ep_name]:
            if run_preflight:
                plugin.preflight_check(ep, plugin_cfg, probe=probe)
            spec = plugin.apply(spec, ep, plugin_cfg)

        spec.env = dict(sorted(spec.env.items()))
        endpoint_specs[ep_name] = spec

    role_bindings: dict[str, RoleManifestBinding] = {}
    for role_name, binding in config.roles.items():
        ep_spec = endpoint_specs[binding.endpoint]
        ep_cfg = config.endpoints[binding.endpoint]
        caps = (
            list(binding.capabilities)
            if binding.capabilities is not None
            else list(ep_cfg.capabilities)
        )
        merged_overrides = dict(binding.overrides)
        if binding.options:
            merged_overrides["options"] = dict(binding.options)
        role_bindings[role_name] = RoleManifestBinding(
            role=role_name,
            endpoint=binding.endpoint,
            api=ep_spec.api,
            adapter=ep_spec.adapter,
            base_url=ep_spec.base_url,
            healthcheck_url=ep_spec.healthcheck_url,
            ws_url=ep_spec.ws_url,
            model=_resolve_advertised_model(ep_cfg),
            capabilities=caps,
            overrides=merged_overrides,
        )

    mps_plan = (
        MpsPlan(
            enabled=True,
            pipe_directory=mps_pipe_dir or "/tmp/nvidia-mps",
            log_directory=mps_log_dir or "/tmp/nvidia-mps-log",
            endpoints=mps_endpoints,
        )
        if mps_endpoints
        else None
    )

    return DeploymentPlan(
        stack_name=config.name,
        log_dir=resolved_log_dir,
        gateway=gateway_plan,
        endpoints=endpoint_specs,
        roles=role_bindings,
        mps=mps_plan,
    )
