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

"""Orchestration utilities: launcher, supervisor, state, MPS, and metrics."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ruainfer.orchestrator.control_shim import (
        AdmissionRejected,
        LocalControlShim,
    )
    from ruainfer.orchestrator.fast_decider import FastLogprobDecider
    from ruainfer.orchestrator.launcher import (
        ManifestHttpServer,
        StackLauncher,
        launch_stack,
        resolve_manifest_for_host,
        serve_from_args,
    )
    from ruainfer.orchestrator.media_rewriter import MediaUuidRewriter
    from ruainfer.orchestrator.metrics import (
        RequestMetrics,
        find_scheduler_log,
        parse_scheduler_stats_line,
    )
    from ruainfer.orchestrator.mps import CudaMpsController, CudaMpsManager
    from ruainfer.orchestrator.state import (
        EndpointProcessState,
        StackRuntimeState,
        get_log_dir,
        get_state_dir,
        list_stack_states,
        load_stack_state,
        remove_stack_state,
        stack_state_path,
        write_stack_state,
    )
    from ruainfer.orchestrator.supervisor import (
        ProcessSpec,
        ProcessSupervisor,
        SupervisedProcess,
        create_short_ipc_dir,
        is_owned_process,
        list_pgid_pids,
        pick_free_port,
        process_identity,
        stop_owned_processes,
        watch_parent_death,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AdmissionRejected": ("ruainfer.orchestrator.control_shim", "AdmissionRejected"),
    "CudaMpsController": ("ruainfer.orchestrator.mps", "CudaMpsController"),
    "CudaMpsManager": ("ruainfer.orchestrator.mps", "CudaMpsManager"),
    "EndpointProcessState": ("ruainfer.orchestrator.state", "EndpointProcessState"),
    "FastLogprobDecider": ("ruainfer.orchestrator.fast_decider", "FastLogprobDecider"),
    "LocalControlShim": ("ruainfer.orchestrator.control_shim", "LocalControlShim"),
    "MediaUuidRewriter": ("ruainfer.orchestrator.media_rewriter", "MediaUuidRewriter"),
    "ManifestHttpServer": ("ruainfer.orchestrator.launcher", "ManifestHttpServer"),
    "ProcessSpec": ("ruainfer.orchestrator.supervisor", "ProcessSpec"),
    "ProcessSupervisor": ("ruainfer.orchestrator.supervisor", "ProcessSupervisor"),
    "RequestMetrics": ("ruainfer.orchestrator.metrics", "RequestMetrics"),
    "StackLauncher": ("ruainfer.orchestrator.launcher", "StackLauncher"),
    "StackRuntimeState": ("ruainfer.orchestrator.state", "StackRuntimeState"),
    "SupervisedProcess": ("ruainfer.orchestrator.supervisor", "SupervisedProcess"),
    "create_short_ipc_dir": (
        "ruainfer.orchestrator.supervisor",
        "create_short_ipc_dir",
    ),
    "find_scheduler_log": ("ruainfer.orchestrator.metrics", "find_scheduler_log"),
    "get_log_dir": ("ruainfer.orchestrator.state", "get_log_dir"),
    "get_state_dir": ("ruainfer.orchestrator.state", "get_state_dir"),
    "is_owned_process": ("ruainfer.orchestrator.supervisor", "is_owned_process"),
    "launch_stack": ("ruainfer.orchestrator.launcher", "launch_stack"),
    "list_pgid_pids": ("ruainfer.orchestrator.supervisor", "list_pgid_pids"),
    "list_stack_states": ("ruainfer.orchestrator.state", "list_stack_states"),
    "load_stack_state": ("ruainfer.orchestrator.state", "load_stack_state"),
    "parse_scheduler_stats_line": (
        "ruainfer.orchestrator.metrics",
        "parse_scheduler_stats_line",
    ),
    "pick_free_port": ("ruainfer.orchestrator.supervisor", "pick_free_port"),
    "process_identity": ("ruainfer.orchestrator.supervisor", "process_identity"),
    "remove_stack_state": ("ruainfer.orchestrator.state", "remove_stack_state"),
    "resolve_manifest_for_host": (
        "ruainfer.orchestrator.launcher",
        "resolve_manifest_for_host",
    ),
    "serve_from_args": ("ruainfer.orchestrator.launcher", "serve_from_args"),
    "stack_state_path": ("ruainfer.orchestrator.state", "stack_state_path"),
    "stop_owned_processes": (
        "ruainfer.orchestrator.supervisor",
        "stop_owned_processes",
    ),
    "watch_parent_death": ("ruainfer.orchestrator.supervisor", "watch_parent_death"),
    "write_stack_state": ("ruainfer.orchestrator.state", "write_stack_state"),
}

__all__ = [
    "AdmissionRejected",
    "CudaMpsController",
    "CudaMpsManager",
    "EndpointProcessState",
    "FastLogprobDecider",
    "LocalControlShim",
    "MediaUuidRewriter",
    "ManifestHttpServer",
    "ProcessSpec",
    "ProcessSupervisor",
    "RequestMetrics",
    "StackLauncher",
    "StackRuntimeState",
    "SupervisedProcess",
    "create_short_ipc_dir",
    "find_scheduler_log",
    "get_log_dir",
    "get_state_dir",
    "is_owned_process",
    "launch_stack",
    "list_pgid_pids",
    "list_stack_states",
    "load_stack_state",
    "parse_scheduler_stats_line",
    "pick_free_port",
    "process_identity",
    "remove_stack_state",
    "resolve_manifest_for_host",
    "serve_from_args",
    "stack_state_path",
    "stop_owned_processes",
    "watch_parent_death",
    "write_stack_state",
]


def __getattr__(name: str) -> Any:
    """Resolve orchestrator exports lazily."""
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    from importlib import import_module

    module = import_module(module_name)
    return getattr(module, attr_name)
