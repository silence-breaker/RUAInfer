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

"""Pure-CPU unit tests for ``ruainfer.orchestrator``."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import httpx
import pytest

from ruainfer.client import RUAInferClient
from ruainfer.config import MpsConfig, MpsPlan, load_config, load_config_dict
from ruainfer.orchestrator import (
    CudaMpsManager,
    EndpointProcessState,
    ManifestHttpServer,
    ProcessSpec,
    ProcessSupervisor,
    RequestMetrics,
    StackLauncher,
    StackRuntimeState,
    create_short_ipc_dir,
    is_owned_process,
    list_pgid_pids,
    list_stack_states,
    load_stack_state,
    parse_scheduler_stats_line,
    pick_free_port,
    process_identity,
    remove_stack_state,
    stop_owned_processes,
    write_stack_state,
)
from ruainfer.orchestrator.supervisor import (
    UNIX_SOCKET_MAX_PATH_BYTES,
    apply_short_ipc_env,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_mps_manager_commands_and_env() -> None:
    assert CudaMpsManager.build_start_command() == ["nvidia-cuda-mps-control", "-d"]
    assert CudaMpsManager.build_stop_command() == ["nvidia-cuda-mps-control"]

    plan_on = MpsPlan(
        enabled=True,
        pipe_directory="/tmp/test-mps-pipe",
        log_directory="/tmp/test-mps-log",
        endpoints={"qwen27b": 100},
    )
    mgr = CudaMpsManager.from_plan(plan_on, cuda_visible_devices="0")
    dry = mgr.start(dry_run=True)
    assert dry["enabled"] is True
    assert dry["command"] == ["nvidia-cuda-mps-control", "-d"]

    env_role = mgr.env_for_role(
        active_thread_percentage=40,
        base_env={"PATH": "/usr/bin"},
    )
    assert env_role["CUDA_VISIBLE_DEVICES"] == "0"
    assert env_role["CUDA_MPS_PIPE_DIRECTORY"] == "/tmp/test-mps-pipe"
    assert env_role["CUDA_MPS_LOG_DIRECTORY"] == "/tmp/test-mps-log"
    assert env_role["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] == "40"

    with pytest.raises(ValueError):
        mgr.env_for_role(active_thread_percentage=120)

    mgr_off = CudaMpsManager(MpsConfig(enabled=False), cuda_visible_devices="0")
    env_off = mgr_off.env_for_role(
        base_env={
            "CUDA_MPS_PIPE_DIRECTORY": "/old",
            "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": "50",
        }
    )
    assert "CUDA_MPS_PIPE_DIRECTORY" not in env_off
    assert "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE" not in env_off


def test_supervisor_short_ipc_and_ownership(monkeypatch: pytest.MonkeyPatch) -> None:
    with create_short_ipc_dir() as ipc_path:
        assert len(ipc_path.encode("utf-8")) < UNIX_SOCKET_MAX_PATH_BYTES - 20
        env = apply_short_ipc_env({"FOO": "bar"}, ipc_path)
        assert env["TMPDIR"] == ipc_path
        assert env["VLLM_RPC_BASE_PATH"] == ipc_path

    ident = process_identity(os.getpid())
    assert ident is not None
    assert ident["pid"] == os.getpid()
    assert ident["pgid"] == os.getpgrp()
    assert str(ident["start_ticks"]).isdigit()

    fake_procs = {
        123: {
            "pid": 123,
            "pgid": 123,
            "start_ticks": "42",
            "cmdline": "python -m vllm.entrypoints.openai.api_server --port 28320",
        },
        456: {
            "pid": 456,
            "pgid": 456,
            "start_ticks": "77",
            "cmdline": "python -m ruainfer.endpoint.role_worker --endpoint molmo --api grounder",
        },
    }
    monkeypatch.setattr(
        "ruainfer.orchestrator.supervisor.process_identity",
        lambda pid: fake_procs.get(pid),
    )
    assert is_owned_process(
        {
            "pid": 123,
            "pgid": 123,
            "start_ticks": "42",
            "match_token": "vllm.entrypoints.openai.api_server",
            "port": 28320,
        }
    )
    assert is_owned_process(
        {
            "pid": 456,
            "pgid": 456,
            "start_ticks": "77",
            "cmdline_markers": [
                "ruainfer.endpoint.role_worker",
                "--endpoint molmo",
            ],
            "port": 28320,
        }
    )
    assert not is_owned_process({"pid": 123, "start_ticks": "42", "port": 28320})
    assert not is_owned_process(
        {"pid": 123, "pgid": 999, "start_ticks": "42", "port": 28320}
    )
    assert not is_owned_process(
        {"pid": 123, "pgid": 123, "start_ticks": "99", "port": 28320}
    )
    assert not is_owned_process({"pid": 123, "pgid": 123, "start_ticks": "42"})

    def fail_kill(*args: object) -> None:
        raise AssertionError("must not signal unowned PID")

    monkeypatch.setattr("ruainfer.orchestrator.supervisor.os.kill", fail_kill)
    monkeypatch.setattr("ruainfer.orchestrator.supervisor.os.killpg", fail_kill)
    stop_res = stop_owned_processes(
        [{"pid": 999999, "pgid": 999999, "start_ticks": "1"}]
    )
    assert stop_res["stopped_owned_pids"] == []
    assert stop_res["absent_or_identity_mismatch_pids"] == [999999]


def test_supervisor_launches_and_stops_real_subprocess() -> None:
    port = pick_free_port()
    script = (
        "import http.server, json, signal, sys;"
        "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
        "class H(http.server.BaseHTTPRequestHandler):\n"
        "  def log_message(self, *a): pass\n"
        "  def do_GET(self):\n"
        "    b = json.dumps({'ok': True}).encode()\n"
        "    self.send_response(200); self.send_header('Content-Length', len(b)); self.end_headers(); self.wfile.write(b)\n"
        f"http.server.ThreadingHTTPServer(('127.0.0.1', {port}), H).serve_forever()"
    )
    sup = ProcessSupervisor(use_short_ipc=True)
    sup.add(
        ProcessSpec(
            name="tiny-http",
            command=[sys.executable, "-c", script],
            env=dict(os.environ),
            healthcheck_url=f"http://127.0.0.1:{port}/health",
            port=port,
        )
    )
    with sup:
        sup.start_all(wait_ready=True, timeout_s=10.0)
        assert sup.processes[0].pid is not None
        assert sup.processes[0].poll() is None
    assert sup.processes[0].pid is None


def test_manifest_http_server_v3_routes_only() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "lento" / "b300_1gpu.yaml")
    launcher = StackLauncher(cfg, port=0, run_preflight=False)
    with launcher.start_manifest_only(auto_stop_on_shutdown=False) as srv:
        assert (
            httpx.get(f"{srv.url}/v1/ruainfer/manifest", trust_env=False).status_code
            == 200
        )
        assert httpx.get(f"{srv.url}/health", trust_env=False).status_code == 200
        assert (
            httpx.get(f"{srv.url}/v1/ruainfer/metrics", trust_env=False).status_code
            == 200
        )
        # Stateless Skydive control-plane routes are live; legacy Option-A chat root is 404
        assert (
            httpx.post(
                f"{srv.url}/v1/ruainfer/evict", json={}, trust_env=False
            ).status_code
            == 200
        )
        assert (
            httpx.post(
                f"{srv.url}/v1/ruainfer/sessions/s1/abort", json={}, trust_env=False
            ).status_code
            == 200
        )
        assert (
            httpx.post(
                f"{srv.url}/v1/ruainfer/observations", json={}, trust_env=False
            ).status_code
            == 400
        )
        assert (
            httpx.post(
                f"{srv.url}/v1/chat/completions", json={}, trust_env=False
            ).status_code
            == 404
        )
        assert (
            httpx.post(f"{srv.url}/v1/responses", json={}, trust_env=False).status_code
            == 404
        )


def test_request_metrics_and_scheduler_span_join(tmp_path: Path) -> None:
    sched_log = tmp_path / "sched.log"
    sched_log.write_text(
        "ReqTimeStats(rid=req-1, input_len=500, cached_input_len=400, "
        "output_len=32, foo=1, prefill_ms=11.5, decode_ms=22.25)\n",
        encoding="utf-8",
    )
    parsed = parse_scheduler_stats_line(sched_log.read_text())
    assert parsed is not None and parsed["cached"] == 400

    metrics = RequestMetrics(output_dir=tmp_path, scheduler_log=sched_log)
    row = metrics.record("planner", 1, request_id="req-1", latency_ms=34.0)
    assert row["prompt_tokens"] == 500
    assert row["cached_tokens"] == 400
    assert row["prefill_ms"] == 11.5
    metrics.record("grounder", 1, latency_ms=12.0)
    summary = metrics.summary()
    assert summary["total_requests"] == 2
    assert summary["roles"]["planner"]["cached_tokens"] == 400
    metrics.close()

    jsonl = (tmp_path / "inference_requests.jsonl").read_text().splitlines()
    assert len(jsonl) == 2
    assert json.loads(jsonl[0])["role"] == "planner"


@pytest.mark.parametrize(
    ("preset_name", "expect_mps"),
    [
        ("b300_1gpu.yaml", True),
        ("h100_8gpu.yaml", False),
        ("a800_8gpu.yaml", False),
    ],
)
def test_stack_launcher_dry_run_and_manifest_discovery(
    preset_name: str, expect_mps: bool
) -> None:
    cfg_path = REPO_ROOT / "configs" / "lento" / preset_name
    cfg = load_config(cfg_path)
    launcher = StackLauncher(cfg, config_path=cfg_path, port=0, run_preflight=False)
    plan = launcher.build_plan(run_preflight=False)

    assert plan["stack_name"] == "lento"
    assert plan["mps_dry_run"]["enabled"] is expect_mps
    assert len(plan["endpoints"]) == 3
    assert set(plan["manifest"]["roles"]) == {
        "planner",
        "observer",
        "grounder",
        "segmenter",
    }

    with launcher.start_manifest_only() as srv:
        assert isinstance(srv, ManifestHttpServer)
        resp = httpx.get(srv.manifest_url, trust_env=False)
        assert resp.status_code == 200
        with RUAInferClient.from_url(srv.url) as client:
            assert client.manifest.stack == "lento"
            assert client.manifest.require_role("observer").url == (
                client.manifest.require_role("planner").url
            )
            assert client.manifest.require_role("planner").endpoint_id == "qwen27b"


def test_stack_launcher_variant_roles_manifest() -> None:
    cfg = load_config_dict(
        {
            "name": "variant-test",
            "endpoints": {
                "qwen27b": {
                    "backend": "vllm",
                    "model": "Qwen/Qwen3.8-27B",
                    "port": 33710,
                },
                "sam3": {
                    "backend": "role_worker",
                    "api": "segmenter",
                    "adapter": "sam3",
                    "runtime": "torch",
                    "model": "facebook/sam3",
                    "port": 29325,
                    "capabilities": ["segment", "point_prompt"],
                },
            },
            "roles": {
                "planner": "qwen27b",
                "segmenter.sam3": "sam3",
            },
        }
    )
    launcher = StackLauncher(cfg, port=0, run_preflight=False)
    with launcher.start_manifest_only() as srv:
        with RUAInferClient.from_url(srv.url) as client:
            sam3_ep = client.manifest.require_role("segmenter.sam3")
            assert sam3_ep.endpoint_id == "sam3"
            assert sam3_ep.api == "segmenter"
            assert sam3_ep.url == "http://127.0.0.1:29325"


def test_stop_owned_processes_reverse_pgid_sigterm_then_sigkill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import signal

    calls: list[tuple[int, int]] = []
    alive = {100, 200}

    def fake_identity(pid: int) -> dict[str, object] | None:
        if pid not in alive:
            return None
        return {
            "pid": pid,
            "pgid": pid,
            "start_ticks": f"t-{pid}",
            "cmdline": f"python worker_{pid}",
        }

    def fake_killpg(pgid: int, sig: int) -> None:
        calls.append((pgid, sig))
        if sig == signal.SIGKILL:
            alive.discard(pgid)

    monkeypatch.setattr(
        "ruainfer.orchestrator.supervisor.process_identity", fake_identity
    )
    monkeypatch.setattr(
        "ruainfer.orchestrator.supervisor.list_pgid_pids",
        lambda pgid: [pgid] if pgid in alive else [],
    )
    monkeypatch.setattr("ruainfer.orchestrator.supervisor.os.killpg", fake_killpg)

    entries = [
        {
            "pid": 100,
            "pgid": 100,
            "start_ticks": "t-100",
            "cmdline_markers": ["worker_100"],
        },
        {
            "pid": 200,
            "pgid": 200,
            "start_ticks": "t-200",
            "cmdline_markers": ["worker_200"],
        },
    ]
    res = stop_owned_processes(entries, timeout_s=0.15)
    assert res["stopped_owned_pids"] == [200, 100]
    assert res["absent_or_identity_mismatch_pids"] == []
    assert calls[:2] == [(200, signal.SIGTERM), (100, signal.SIGTERM)]
    assert (200, signal.SIGKILL) in calls
    assert (100, signal.SIGKILL) in calls


def test_supervised_process_stop_kills_entire_process_group(tmp_path: Path) -> None:
    import time

    child_pid_file = tmp_path / "child.pid"
    script = (
        "import pathlib, signal, subprocess, sys, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'])\n"
        f"pathlib.Path({str(child_pid_file)!r}).write_text(str(child.pid))\n"
        "time.sleep(60)\n"
    )
    sup = ProcessSupervisor(use_short_ipc=False)
    proc = sup.add(
        ProcessSpec(
            name="pgid-test",
            command=[sys.executable, "-c", script],
            env=dict(os.environ),
        )
    )
    sup.start_all(wait_ready=False)
    deadline = time.monotonic() + 5.0
    while not child_pid_file.is_file() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert child_pid_file.is_file()
    child_pid = int(child_pid_file.read_text().strip())
    pgid = proc.pgid
    assert pgid is not None and pgid == proc.pid
    assert child_pid in list_pgid_pids(pgid)

    sup.stop_all(timeout_s=0.2)
    assert proc.pid is None
    assert list_pgid_pids(pgid) == []
    assert not Path(f"/proc/{child_pid}").exists()


def test_state_persistence_roundtrip_and_admin_shutdown(tmp_path: Path) -> None:
    state_dir = tmp_path / "stacks"
    st = StackRuntimeState(
        name="unit-stack",
        gateway_url="http://127.0.0.1:18080",
        gateway_pid=101,
        gateway_pgid=101,
        gateway_start_ticks="555",
        gateway_cmdline_markers=["ruainfer"],
        endpoints=[
            EndpointProcessState(
                name="molmo",
                pid=202,
                pgid=202,
                start_ticks="666",
                cmdline_markers=[
                    "ruainfer.endpoint.role_worker",
                    "--endpoint molmo",
                ],
                port=28320,
                url="http://127.0.0.1:28320",
            )
        ],
        log_dir=str(tmp_path / "logs"),
        mps={"enabled": False},
        shm={"root": "/dev/shm/ruainfer/media"},
    )
    path = write_stack_state(st, state_dir=state_dir)
    assert path.is_file()
    loaded = load_stack_state("unit-stack", state_dir=state_dir)
    assert loaded is not None
    assert loaded.gateway_url == "http://127.0.0.1:18080"
    assert loaded.endpoints[0].cmdline_markers == [
        "ruainfer.endpoint.role_worker",
        "--endpoint molmo",
    ]
    assert [s.name for s in list_stack_states(state_dir=state_dir)] == ["unit-stack"]
    assert remove_stack_state("unit-stack", state_dir=state_dir) is True
    assert load_stack_state("unit-stack", state_dir=state_dir) is None
    with pytest.raises(ValueError):
        write_stack_state(
            StackRuntimeState(name="../bad", gateway_url="http://127.0.0.1:1"),
            state_dir=state_dir,
        )

    cfg = load_config(REPO_ROOT / "configs" / "lento" / "b300_1gpu.yaml")
    launcher = StackLauncher(cfg, port=0, state_dir=state_dir, run_preflight=False)
    shutdown_events: list[dict[str, object]] = []
    with launcher.start_manifest_only(
        on_shutdown=lambda req: shutdown_events.append(req) or {"ok": True},
        auto_stop_on_shutdown=False,
    ) as srv:
        resp = httpx.post(f"{srv.url}/v1/admin/shutdown", json={}, trust_env=False)
        assert resp.status_code == 200
        assert resp.json()["shutting_down"] is True
        assert len(shutdown_events) == 1


def test_preflight_and_bench_segment_single_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from benchmarks.inference import bench_perception
    from scripts.preflight import preflight_stack

    calls: list[dict[str, object]] = []

    class _FakeSegmenterClient:
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs

        def __enter__(self) -> _FakeSegmenterClient:
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def health(self) -> dict[str, object]:
            return {"ok": True}

        def describe(self) -> dict[str, object]:
            return {"role": "segmenter"}

        def perceive(self, observation_id: str, frames: object) -> object:
            del frames
            return type(
                "P",
                (),
                {"observation_id": observation_id, "masks": [], "boxes_xyxy": []},
            )()

        def segment(
            self,
            image: object,
            *,
            text_prompt: str | None = None,
            point_xy: list[float] | None = None,
        ) -> object:
            del image
            assert (text_prompt is not None) != (point_xy is not None)
            calls.append({"text_prompt": text_prompt, "point_xy": point_xy})
            return type("S", (), {"found": True, "masks": []})()

    monkeypatch.setattr(preflight_stack, "SegmenterClient", _FakeSegmenterClient)
    monkeypatch.setattr(bench_perception, "SegmenterClient", _FakeSegmenterClient)

    pf_res = preflight_stack.check_segmenter("http://127.0.0.1:1")
    assert pf_res["status"] == "passed"
    bp_res = bench_perception.bench_segmenter("http://127.0.0.1:1", runs=1, warmup=1)
    assert "segment_prompt" in bp_res and "segment_point" in bp_res
    assert len(calls) == 4


def test_manifest_server_rewrites_wildcard_hosts_from_request_header() -> None:
    cfg = load_config_dict(
        {
            "name": "wildcard-manifest",
            "gateway": {"host": "127.0.0.1", "port": 8080},
            "endpoints": {
                "qwen27b": {
                    "backend": "vllm",
                    "model": "/weights/qwen27b",
                    "host": "0.0.0.0",
                    "port": 33710,
                    "args": {"served_model_name": "Qwen3.8-27B"},
                },
                "sam3": {
                    "backend": "role_worker",
                    "api": "segmenter",
                    "adapter": "sam3",
                    "runtime": "torch",
                    "model": "facebook/sam3",
                    "host": "127.0.0.1",
                    "port": 29325,
                },
            },
            "roles": {
                "planner": "qwen27b",
                "segmenter.sam3": "sam3",
            },
        }
    )
    launcher = StackLauncher(cfg, port=0, run_preflight=False)
    with launcher.start_manifest_only() as srv:
        resp_remote = httpx.get(
            srv.manifest_url,
            headers={"Host": "10.20.30.40:8080"},
            trust_env=False,
        )
        assert resp_remote.status_code == 200
        roles_remote = resp_remote.json()["roles"]
        assert roles_remote["planner"]["url"] == "http://10.20.30.40:33710/v1"
        assert roles_remote["planner"]["model_id"] == "Qwen3.8-27B"
        assert roles_remote["segmenter.sam3"]["url"] == "http://127.0.0.1:29325"

        resp_wildcard = httpx.get(
            srv.manifest_url,
            headers={"Host": "0.0.0.0:8080"},
            trust_env=False,
        )
        assert resp_wildcard.status_code == 200
        assert (
            resp_wildcard.json()["roles"]["planner"]["url"]
            == "http://127.0.0.1:33710/v1"
        )


def test_supervised_process_wait_ready_supports_tcp_and_unix_sockets(
    tmp_path: Path,
) -> None:
    from ruainfer.orchestrator import SupervisedProcess
    from ruainfer.utils.rpc import RpcServer

    with RpcServer(role="custom", host="127.0.0.1", port=0) as tcp_srv:
        tcp_proc = SupervisedProcess(
            ProcessSpec(
                name="tcp-health",
                command=[sys.executable, "-c", "pass"],
                env={},
                healthcheck_url=f"{tcp_srv.url}/health",
            ),
            use_short_ipc=False,
        )
        assert tcp_proc.wait_ready(timeout_s=3.0, poll_interval_s=0.05) is True

    sock_path = tmp_path / "worker.sock"
    with RpcServer(role="segmenter", unix_socket=sock_path):
        unix_proc = SupervisedProcess(
            ProcessSpec(
                name="unix-health",
                command=[sys.executable, "-c", "pass"],
                env={},
                healthcheck_url=f"unix://{sock_path}/health",
            ),
            use_short_ipc=False,
        )
        assert unix_proc.wait_ready(timeout_s=3.0, poll_interval_s=0.05) is True
