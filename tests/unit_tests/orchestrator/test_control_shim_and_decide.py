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

"""Unit tests for `/v1/ruainfer/{media,observations,decide,sessions,proxy}` and SDK."""

from __future__ import annotations

import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest

import ruainfer
from ruainfer.core.manifest import RoleEndpoint, StackManifest
from ruainfer.media import MEDIA_REF_SCHEME, ShmMediaStore
from ruainfer.orchestrator import ManifestHttpServer, RequestMetrics


class _FakeOpenAIServer:
    def __init__(self, *, slow_stream_delay_s: float = 0.0) -> None:
        self.slow_delay = slow_stream_delay_s
        self.requests: list[dict[str, Any]] = []
        self.lock = threading.Lock()
        self.release_slow = threading.Event()
        srv = self

        class _H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:
                if self.path == "/health":
                    raw = b'{"ok":true}'
                elif self.path == "/v1/models":
                    raw = b'{"data":[{"id":"fake-model"}]}'
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                with srv.lock:
                    srv.requests.append(body)

                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.close_connection = True
                    self.end_headers()
                    first = {"choices": [{"delta": {"content": "x = 1\n"}}]}
                    self.wfile.write(f"data: {json.dumps(first)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    if srv.slow_delay > 0 and not srv.release_slow.is_set():
                        srv.release_slow.wait(timeout=srv.slow_delay)
                    second = {"choices": [{"delta": {"content": "y = 2\n"}}]}
                    try:
                        self.wfile.write(
                            f"data: {json.dumps(second)}\n\n".encode("utf-8")
                        )
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    return

                prompt_txt = str(body["messages"][-1]["content"])
                if "Yes or No" in prompt_txt:
                    top_lp = [
                        {"token": "Yes", "logprob": math.log(0.9)},
                        {"token": "No", "logprob": math.log(0.1)},
                    ]
                    tok_txt = "Yes"
                elif "option letter" in prompt_txt:
                    top_lp = [
                        {"token": "B", "logprob": math.log(0.8)},
                        {"token": "A", "logprob": math.log(0.2)},
                    ]
                    tok_txt = "B"
                elif "integer from 0" in prompt_txt:
                    top_lp = [
                        {"token": "3", "logprob": math.log(0.75)},
                        {"token": "4", "logprob": math.log(0.25)},
                    ]
                    tok_txt = "3"
                else:
                    top_lp = []
                    tok_txt = "ok"

                resp = {
                    "id": "cmpl-test",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": tok_txt},
                            "logprobs": {
                                "content": [
                                    {
                                        "token": tok_txt,
                                        "logprob": top_lp[0]["logprob"]
                                        if top_lp
                                        else 0.0,
                                        "top_logprobs": top_lp,
                                    }
                                ]
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 1},
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _H)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def base_v1(self) -> str:
        _, port = self._httpd.server_address[:2]
        return f"http://127.0.0.1:{port}/v1"

    def __enter__(self) -> _FakeOpenAIServer:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.release_slow.set()
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=3.0)


def test_shm_media_ring_bounds_observations_and_eviction(tmp_path: Path) -> None:
    """ShmMediaStore bounds ring capacity, resolves URIs, and evicts session prefixes."""
    store = ShmMediaStore(tmp_path / "shm", max_ring_items=3)
    refs = [
        store.put_media_bytes(f"sessA-clip{i}", b"MP4-" + bytes([65 + i]), seq=i)
        for i in range(4)
    ]
    assert not refs[0].file_path.is_file()
    assert refs[-1].file_path.is_file()
    assert refs[-1].ruainfer_uri == f"{MEDIA_REF_SCHEME}sessA-clip3"

    furl, sha = store.resolve_media_uri(refs[-1].ruainfer_uri)
    assert furl == refs[-1].file_url and sha == refs[-1].content_sha256

    obs = store.put_observation_bundle(
        "sessB",
        {"canvas": b"\x89PNG\r\n\x1a\n1234", "scene": b"\x89PNG\r\n\x1a\n5678"},
        seq=7,
    )
    assert set(obs["frame_refs"]) == {"canvas", "scene"}
    rf_url, rf_sha = store.resolve_media_uri(obs["frame_refs"]["canvas"])
    assert rf_url.endswith(".png") and rf_sha == obs["sha256s"]["canvas"]

    assert store.evict_prefix("sessB") >= 2
    with pytest.raises(KeyError):
        store.resolve_media_uri(obs["frame_refs"]["canvas"])


def test_gateway_media_decide_vit_uuid_and_sdk_flow(tmp_path: Path) -> None:
    """ManifestHttpServer serves media, observations, 1-token decide, and ViT UUID proxy."""
    store = ShmMediaStore(tmp_path / "gw-shm", max_ring_items=16)
    metrics = RequestMetrics()
    with _FakeOpenAIServer() as planner_srv, _FakeOpenAIServer() as decider_srv:
        manifest = StackManifest(
            stack="lento",
            hardware="h20",
            roles={
                "planner": RoleEndpoint(
                    url=planner_srv.base_v1,
                    protocol="openai_http",
                    model_id="RLinf/Lento-1.0",
                ),
                "decider": RoleEndpoint(
                    url=decider_srv.base_v1,
                    protocol="openai_http",
                    model_id="Qwen/Qwen3-VL-4B-Instruct",
                ),
                "observer": RoleEndpoint(
                    url=decider_srv.base_v1,
                    protocol="openai_http",
                    model_id="Qwen/Qwen3-VL-4B-Instruct",
                ),
            },
        )
        with ManifestHttpServer(
            manifest,
            host="127.0.0.1",
            port=0,
            metrics=metrics,
            shm_store=store,
            proxy_openai_roles=True,
        ) as srv:
            with ruainfer.connect(srv.url) as client:
                assert "/v1/ruainfer/proxy/planner/v1" == client.planner_url.replace(
                    srv.url, ""
                )
                assert "/v1/ruainfer/proxy/decider/v1" == client.decider_url.replace(
                    srv.url, ""
                )

                up = client.put_media("clip1", b"fake-mp4-bytes", camera="canvas_cam")
                assert up["ok"] is True
                assert up["url"].startswith("file://")
                assert up["ruainfer_uri"] == "ruainfer://media/clip1"

                obs = client.put_observation(
                    "ep1",
                    {"canvas_cam": b"fake-png-bytes"},
                    seq=1,
                )
                frame_uri = obs["frame_refs"]["canvas_cam"]

                dec = client.decide(
                    [
                        {"name": "done", "kind": "yes_no", "prompt": "Is stroke done?"},
                        {
                            "name": "mode",
                            "kind": "choice",
                            "prompt": "Pick mode",
                            "options": ["fast", "careful"],
                        },
                        {
                            "name": "risk",
                            "kind": "score",
                            "prompt": "Risk level?",
                            "levels": 5,
                        },
                    ],
                    text="hovering",
                    frame_refs=[frame_uri],
                    video_refs=[up["ruainfer_uri"]],
                )
                assert dec["ok"] is True
                a0, a1, a2 = dec["answers"]
                assert a0["answer"] is True and math.isclose(
                    a0["probability"], 0.9, rel_tol=1e-4
                )
                assert a1["choice"] == "careful"
                assert math.isclose(a2["score"], 3.25, rel_tol=1e-4)

                # Forwarded decide calls reused exact resolved file:// URL + matching multi_modal_uuids
                req0 = decider_srv.requests[0]
                assert req0["multi_modal_uuids"] == {
                    "image": [obs["sha256s"]["canvas_cam"]],
                    "video": [up["sha256"]],
                }
                assert req0["chat_template_kwargs"]["enable_thinking"] is False

                # Proxy planner streaming call using the SAME staged media triggers ViT cache hit!
                with httpx.Client(timeout=5.0, trust_env=False) as hc:
                    chat_res = hc.post(
                        f"{client.planner_url}/chat/completions",
                        json={
                            "model": "RLinf/Lento-1.0",
                            "messages": [
                                {
                                    "role": "user",
                                    "content": [
                                        {"type": "text", "text": "Paint stroke"},
                                        {
                                            "type": "image_url",
                                            "image_url": {"url": frame_uri},
                                        },
                                        {
                                            "type": "video_url",
                                            "video_url": {"url": up["ruainfer_uri"]},
                                        },
                                    ],
                                }
                            ],
                        },
                    )
                    assert chat_res.status_code == 200
                    assert planner_srv.requests[-1]["multi_modal_uuids"] == {
                        "image": [obs["sha256s"]["canvas_cam"]],
                        "video": [up["sha256"]],
                    }

                m = client.metrics()
                assert m["media_uploads"] == 1
                assert m["observation_uploads"] == 1
                assert m["vit_uuid_cache_hits"] >= 2
                assert m["control_plane"]["decide"]["count"] == 1

                proxied_ev = httpx.post(
                    f"{srv.url}/v1/ruainfer/proxy/planner/v1/ruainfer/evict",
                    json={"session_id": "ep1"},
                    trust_env=False,
                )
                assert (
                    proxied_ev.status_code == 200
                    and proxied_ev.json()["evicted_files"] >= 1
                )
                ev = client.evict_session("ep1")
                assert ev["ok"] is True and ev["evicted_files"] == 0


def test_latest_wins_supersede_and_epoch_abort(tmp_path: Path) -> None:
    """LocalControlShim drops stale obs_seq with 409 and aborts stale-epoch streams."""
    store = ShmMediaStore(tmp_path / "shim-shm")
    metrics = RequestMetrics()
    with _FakeOpenAIServer(slow_stream_delay_s=5.0) as slow_srv:
        manifest = StackManifest(
            stack="lento",
            hardware="h20",
            roles={
                "planner": RoleEndpoint(
                    url=slow_srv.base_v1,
                    protocol="openai_http",
                    model_id="RLinf/Lento-1.0",
                ),
                "observer": RoleEndpoint(
                    url=slow_srv.base_v1,
                    protocol="openai_http",
                    model_id="Qwen/Qwen3-VL-4B-Instruct",
                ),
            },
        )
        with ManifestHttpServer(
            manifest,
            host="127.0.0.1",
            port=0,
            metrics=metrics,
            shm_store=store,
            proxy_openai_roles=True,
        ) as srv:
            proxy_obs = f"{srv.url}/v1/ruainfer/proxy/observer/v1/chat/completions"

            first_done = threading.Event()
            first_chunks: list[bytes] = []

            def _run_seq(obs_seq: int) -> None:
                try:
                    with httpx.Client(timeout=10.0, trust_env=False) as hc:
                        with hc.stream(
                            "POST",
                            proxy_obs,
                            headers={
                                "X-RUAInfer-Session": "s1",
                                "X-RUAInfer-Epoch": "1",
                                "X-RUAInfer-Supersede": "watch",
                                "X-RUAInfer-Obs-Seq": str(obs_seq),
                            },
                            json={
                                "model": "Qwen/Qwen3-VL-4B-Instruct",
                                "stream": True,
                                "messages": [{"role": "user", "content": "watch"}],
                            },
                        ) as resp:
                            for ch in resp.iter_bytes():
                                first_chunks.append(ch)
                except httpx.HTTPError:
                    pass
                finally:
                    first_done.set()

            th = threading.Thread(target=_run_seq, args=(10,), daemon=True)
            th.start()
            deadline = time.monotonic() + 3.0
            while not first_chunks and time.monotonic() < deadline:
                time.sleep(0.01)
            assert first_chunks

            # Newer obs_seq immediately preempts and aborts blocked stream obs_seq=10
            with httpx.Client(timeout=5.0, trust_env=False) as hc:
                newer = hc.post(
                    proxy_obs,
                    headers={
                        "X-RUAInfer-Session": "s1",
                        "X-RUAInfer-Epoch": "1",
                        "X-RUAInfer-Supersede": "watch",
                        "X-RUAInfer-Obs-Seq": "11",
                    },
                    json={
                        "model": "Qwen/Qwen3-VL-4B-Instruct",
                        "stream": False,
                        "messages": [{"role": "user", "content": "newer"}],
                    },
                )
                assert newer.status_code == 200
                assert first_done.wait(timeout=2.0)
                slow_srv.release_slow.set()
                th.join(timeout=2.0)

                # Delayed seq 9 is rejected immediately with 409 stale_dropped
                stale = hc.post(
                    proxy_obs,
                    headers={
                        "X-RUAInfer-Session": "s1",
                        "X-RUAInfer-Epoch": "1",
                        "X-RUAInfer-Supersede": "watch",
                        "X-RUAInfer-Obs-Seq": "9",
                    },
                    json={
                        "model": "Qwen/Qwen3-VL-4B-Instruct",
                        "messages": [{"role": "user", "content": "stale"}],
                    },
                )
                assert stale.status_code == 409
                assert stale.json()["error"]["code"] == "stale_dropped"

                # Epoch abort advances min_epoch and rejects old epochs
                with ruainfer.connect(srv.url) as client:
                    ab = client.abort_session("s1", min_epoch=2)
                    assert ab["ok"] is True and ab["min_epoch"] == 2
                old_ep = hc.post(
                    proxy_obs,
                    headers={"X-RUAInfer-Session": "s1", "X-RUAInfer-Epoch": "1"},
                    json={
                        "model": "Qwen/Qwen3-VL-4B-Instruct",
                        "messages": [{"role": "user", "content": "old"}],
                    },
                )
                assert old_ep.status_code == 409
                assert old_ep.json()["error"]["code"] == "stale_epoch"


def test_vllm_omni_engine_and_manifest_ws_url_host_rewrite() -> None:
    """VllmOmniEngineBackend and manifest host rewriting handle ws_url cleanly."""
    from ruainfer.config import build_deployment_plan, load_config_dict
    from ruainfer.core.config import ModelConfig
    from ruainfer.core.roles import ModelRole
    from ruainfer.engines import get_engine, list_engines
    from ruainfer.orchestrator import resolve_manifest_for_host
    from ruainfer.orchestrator.launcher import manifest_from_deployment_plan

    assert "vllm_omni" in list_engines()
    backend = get_engine("vllm_omni")
    spec = backend.build_launch_spec(
        ModelConfig(
            role=ModelRole.OBSERVER,
            model_id="Qwen/Qwen2.5-Omni-7B",
            host="0.0.0.0",
            port=26794,
            engine_args={"deploy_config": "/tmp/qwen_omni.yaml"},
        )
    )
    assert "--omni" in spec.command
    assert "--deploy-config" in spec.command
    assert spec.metadata["ws_stream_path"] == "/v1/video/chat/stream"

    cfg = load_config_dict(
        {
            "name": "omni-host-rewrite",
            "gateway": {"host": "0.0.0.0", "port": 18080},
            "endpoints": {
                "omni": {
                    "backend": "vllm_omni",
                    "model": "Qwen/Qwen2.5-Omni-7B",
                    "host": "0.0.0.0",
                    "port": 26794,
                }
            },
            "roles": {"observer": "omni", "duplex": "omni"},
        }
    )
    manifest = manifest_from_deployment_plan(build_deployment_plan(cfg))
    resolved = resolve_manifest_for_host(manifest, "10.20.30.40:18080")
    assert resolved["roles"]["observer"]["protocol"] == "omni_stream"
    assert (
        resolved["roles"]["observer"]["ws_url"]
        == "ws://10.20.30.40:26794/v1/video/chat/stream"
    )
    assert (
        resolved["roles"]["duplex"]["extra"]["ws_url"]
        == "ws://10.20.30.40:26794/v1/video/chat/stream"
    )
