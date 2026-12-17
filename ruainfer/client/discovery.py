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

"""Service manifest discovery, ``ruainfer.connect()``, and ``RUAInferClient``."""

from __future__ import annotations

import base64
import urllib.parse
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import httpx

from ruainfer.client.roles import (
    AMActorClient,
    CustomRoleClient,
    GrounderClient,
    SegmenterClient,
)
from ruainfer.core.errors import ConfigError, ManifestError, RoleNotFoundError
from ruainfer.core.manifest import MANIFEST_PATH, RoleEndpoint, StackManifest
from ruainfer.core.roles import (
    OPENAI_HTTP_ROLES,
    ModelRole,
    RoleProtocol,
    default_protocol_for_role,
    normalize_role_name,
    parse_role,
)
from ruainfer.media.shm_store import ShmFrameRef, ShmMediaRef, ShmMediaStore
from ruainfer.utils.rpc.rpc import DEFAULT_TIMEOUT_S, RpcClient, is_same_host_url


def _normalize_openai_urls(url: str) -> tuple[str, str, str]:
    raw = url.rstrip("/")
    if raw.endswith("/v1"):
        root_url = raw[:-3]
        base_url = raw
    else:
        root_url = raw
        base_url = f"{raw}/v1"
    health_url = f"{root_url}/health"
    return base_url, root_url, health_url


def fetch_manifest(url: str, *, timeout_s: float = 10.0) -> StackManifest:
    """Fetch and parse ``GET /v1/ruainfer/manifest`` from a RUAInfer gateway.

    Args:
        url: Base gateway URL (e.g. ``http://127.0.0.1:8080``) or full manifest URL.
        timeout_s: Request timeout in seconds.

    Returns:
        Parsed StackManifest.

    Raises:
        ManifestError: If fetching or parsing the manifest fails.
    """
    base = url.rstrip("/")
    target = base if base.endswith(MANIFEST_PATH) else f"{base}{MANIFEST_PATH}"
    same_host = is_same_host_url(target)
    try:
        with httpx.Client(timeout=timeout_s, trust_env=not same_host) as client:
            resp = client.get(target)
            resp.raise_for_status()
            return StackManifest.from_dict(resp.json())
    except ManifestError:
        raise
    except Exception as exc:
        raise ManifestError(f"failed to fetch manifest from {target}: {exc}") from exc


class OpenAIEndpointHandle:
    """Lightweight handle for a native OpenAI-compatible HTTP endpoint."""

    def __init__(
        self,
        endpoint: RoleEndpoint,
        *,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ) -> None:
        self._endpoint = endpoint
        self._timeout_s = float(timeout_s)
        base_url, root_url, health_url = _normalize_openai_urls(endpoint.url)
        self._base_url = base_url
        self._root_url = root_url
        self._health_url = health_url

    @property
    def base_url(self) -> str:
        """Return the OpenAI SDK base URL normalized with ``/v1``."""
        return self._base_url

    @property
    def url(self) -> str:
        """Return the normalized OpenAI base URL."""
        return self._base_url

    @property
    def root_url(self) -> str:
        """Return the endpoint root URL without ``/v1``."""
        return self._root_url

    @property
    def health_url(self) -> str:
        """Return the ``/health`` endpoint URL."""
        return self._health_url

    @property
    def model_id(self) -> str:
        """Return the configured model identifier."""
        return self._endpoint.model_id

    @property
    def ws_url(self) -> str | None:
        """Return the streaming WebSocket URL when served via ``vllm_omni``."""
        return self._endpoint.ws_url or self._endpoint.extra.get("ws_url")

    @property
    def endpoint_id(self) -> str:
        """Return the logical endpoint name from the manifest."""
        return self._endpoint.endpoint_id

    @property
    def capabilities(self) -> tuple[str, ...]:
        """Return declared capabilities for this endpoint."""
        return self._endpoint.capabilities

    def health(self, *, timeout_s: float | None = None) -> dict[str, Any]:
        """Check ``GET /health`` on the native OpenAI HTTP server."""
        eff_timeout = (
            min(self._timeout_s, 5.0) if timeout_s is None else float(timeout_s)
        )
        same_host = is_same_host_url(self._health_url)
        with httpx.Client(timeout=eff_timeout, trust_env=not same_host) as client:
            resp = client.get(self._health_url)
            payload: dict[str, Any] = {
                "ok": resp.status_code == 200,
                "status_code": resp.status_code,
            }
            if resp.headers.get("content-type", "").startswith("application/json"):
                try:
                    data = resp.json()
                    if isinstance(data, Mapping):
                        payload.update(data)
                        payload["ok"] = resp.status_code == 200 and bool(
                            data.get("ok", True)
                        )
                except Exception:
                    pass
            return payload


class EndpointCatalog(Mapping[str, Any]):
    """Mapping and attribute catalog resolving roles to OpenAI handles or RPC clients."""

    def __init__(self, client: RUAInferClient) -> None:
        self._client = client

    def _resolve(self, role: ModelRole | str) -> Any:
        key = role.value if isinstance(role, ModelRole) else str(role).strip().lower()
        endpoint = self._client.manifest.require_role(key)
        return self._client._get_endpoint_handle(key, endpoint)

    def __getitem__(self, key: ModelRole | str) -> Any:
        return self._resolve(key)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute {name!r}"
            )
        return self._resolve(name)

    def __iter__(self) -> Iterator[str]:
        return iter(self._client.manifest.roles)

    def __len__(self) -> int:
        return len(self._client.manifest.roles)

    def __contains__(self, key: object) -> bool:
        if isinstance(key, ModelRole):
            norm = key.value
        elif isinstance(key, str):
            norm = key.strip().lower()
        else:
            return False
        return norm in self._client.manifest.roles

    def get(self, key: ModelRole | str, default: Any = None) -> Any:
        """Return endpoint handle for ``key`` if present, else ``default``."""
        try:
            return self[key]
        except RoleNotFoundError:
            return default


class RUAInferClient:
    """High-level zero-GPU client for interacting with all roles in a v3 stack."""

    def __init__(
        self,
        manifest: StackManifest,
        *,
        gateway_url: str | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        codec: Literal["auto", "msgpack", "json"] = "auto",
        enable_shm: bool | None = None,
        shm_root: str | Path | None = None,
    ) -> None:
        self._manifest = manifest
        self._gateway_url = gateway_url.rstrip("/") if gateway_url else None
        self._timeout_s = float(timeout_s)
        self._codec = codec
        self._enable_shm = enable_shm
        self._shm_root = shm_root
        self._shm_store: ShmMediaStore | None = None
        self._rpc_clients: dict[str, RpcClient] = {}
        self._endpoint_handles: dict[str, Any] = {}
        self._endpoints = EndpointCatalog(self)

    @classmethod
    def from_manifest(
        cls,
        manifest: StackManifest,
        *,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        codec: Literal["auto", "msgpack", "json"] = "auto",
        enable_shm: bool | None = None,
        shm_root: str | Path | None = None,
    ) -> RUAInferClient:
        """Create a client directly from an in-memory ``StackManifest``."""
        return cls(
            manifest,
            timeout_s=timeout_s,
            codec=codec,
            enable_shm=enable_shm,
            shm_root=shm_root,
        )

    @classmethod
    def from_url(
        cls,
        url: str,
        *,
        role_overrides: Mapping[str, str | RoleEndpoint] | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        codec: Literal["auto", "msgpack", "json"] = "auto",
        enable_shm: bool | None = None,
        shm_root: str | Path | None = None,
    ) -> RUAInferClient:
        """Discover endpoints via ``GET /v1/ruainfer/manifest`` and build a client."""
        manifest = fetch_manifest(url, timeout_s=min(timeout_s, 10.0))
        if role_overrides:
            roles = dict(manifest.roles)
            for role_name, override in role_overrides.items():
                role_key = normalize_role_name(role_name)
                base_role = parse_role(role_key)
                if isinstance(override, RoleEndpoint):
                    roles[role_key] = override
                else:
                    roles[role_key] = RoleEndpoint(
                        url=override,
                        protocol=default_protocol_for_role(base_role).value,
                    )
            manifest = StackManifest(
                protocol_version=manifest.protocol_version,
                stack=manifest.stack,
                hardware=manifest.hardware,
                roles=roles,
                extra=dict(manifest.extra),
            )
        parsed = urllib.parse.urlsplit(url)
        gw_base = (
            f"{parsed.scheme}://{parsed.netloc}"
            if parsed.scheme and parsed.netloc
            else url
        )
        return cls(
            manifest,
            gateway_url=gw_base,
            timeout_s=timeout_s,
            codec=codec,
            enable_shm=enable_shm,
            shm_root=shm_root,
        )

    @classmethod
    def from_urls(
        cls,
        *,
        planner_url: str | None = None,
        observer_url: str | None = None,
        grounder_url: str | None = None,
        segmenter_url: str | None = None,
        am_actor_url: str | None = None,
        custom_url: str | None = None,
        stack: str = "direct",
        hardware: str = "unknown",
        timeout_s: float = DEFAULT_TIMEOUT_S,
        codec: Literal["auto", "msgpack", "json"] = "auto",
        enable_shm: bool | None = None,
        shm_root: str | Path | None = None,
    ) -> RUAInferClient:
        """Create a client from explicit per-role URLs without a manifest server."""
        mapping = {
            ModelRole.PLANNER: planner_url,
            ModelRole.OBSERVER: observer_url,
            ModelRole.GROUNDER: grounder_url,
            ModelRole.SEGMENTER: segmenter_url,
            ModelRole.AM_ACTOR: am_actor_url,
            ModelRole.CUSTOM: custom_url,
        }
        roles: dict[str, RoleEndpoint] = {}
        for role, url in mapping.items():
            if url:
                roles[role.value] = RoleEndpoint(
                    url=url,
                    protocol=default_protocol_for_role(role).value,
                )
        return cls(
            StackManifest(stack=stack, hardware=hardware, roles=roles),
            timeout_s=timeout_s,
            codec=codec,
            enable_shm=enable_shm,
            shm_root=shm_root,
        )

    @property
    def manifest(self) -> StackManifest:
        """Return the resolved ``StackManifest``."""
        return self._manifest

    @property
    def gateway_url(self) -> str | None:
        """Return the gateway base URL if connected to a manifest server."""
        return self._gateway_url

    @property
    def endpoints(self) -> EndpointCatalog:
        """Return the ``EndpointCatalog`` supporting attribute and subscript role access."""
        return self._endpoints

    @property
    def shm(self) -> ShmMediaStore:
        """Return the local ``/dev/shm`` zero-copy media store."""
        if self._shm_store is None:
            self._shm_store = ShmMediaStore(root=self._shm_root)
        return self._shm_store

    def has_role(self, role: ModelRole | str) -> bool:
        """Return True if ``role`` is configured in the manifest."""
        return self._manifest.get_role(role) is not None

    def get_endpoint(self, role: ModelRole | str) -> RoleEndpoint | None:
        """Return the ``RoleEndpoint`` for ``role`` if configured."""
        return self._manifest.get_role(role)

    def _get_rpc_client(self, role_key: str, endpoint: RoleEndpoint) -> RpcClient:
        cached = self._rpc_clients.get(role_key)
        if cached is None:
            cached = RpcClient(
                endpoint.url,
                timeout_s=self._timeout_s,
                codec=self._codec,
                enable_shm=self._enable_shm,
            )
            self._rpc_clients[role_key] = cached
        return cached

    def _get_endpoint_handle(self, role_key: str, endpoint: RoleEndpoint) -> Any:
        cached = self._endpoint_handles.get(role_key)
        if cached is not None:
            return cached

        base_role = parse_role(role_key)
        if (
            endpoint.protocol
            in (RoleProtocol.OPENAI_HTTP.value, RoleProtocol.OMNI_STREAM.value)
            or endpoint.api in ("openai", "omni_stream")
            or base_role in OPENAI_HTTP_ROLES
        ):
            handle: Any = OpenAIEndpointHandle(endpoint, timeout_s=self._timeout_s)
        else:
            rpc = self._get_rpc_client(role_key, endpoint)
            role_cls_map: dict[ModelRole, type[Any]] = {
                ModelRole.GROUNDER: GrounderClient,
                ModelRole.SEGMENTER: SegmenterClient,
                ModelRole.AM_ACTOR: AMActorClient,
                ModelRole.CUSTOM: CustomRoleClient,
            }
            client_cls = role_cls_map.get(base_role)
            if client_cls is None:
                raise ConfigError(
                    f"unsupported role {role_key!r} for client endpoint handle"
                )
            handle = client_cls(
                rpc,
                model_id=endpoint.model_id,
                endpoint_id=endpoint.endpoint_id,
                capabilities=endpoint.capabilities,
            )

        self._endpoint_handles[role_key] = handle
        return handle

    def openai_base_url(self, role: ModelRole | str = ModelRole.PLANNER) -> str:
        """Return the normalized ``/v1`` base URL for an OpenAI HTTP role."""
        handle = self._endpoints[role]
        if not isinstance(handle, OpenAIEndpointHandle):
            raise ConfigError(f"role {role!r} is not an OpenAI HTTP endpoint")
        return handle.base_url

    @property
    def planner_url(self) -> str | None:
        """Return the OpenAI HTTP base URL for the ``planner`` role if configured."""
        if not self.has_role(ModelRole.PLANNER):
            return None
        return self.openai_base_url(ModelRole.PLANNER)

    @property
    def decider_url(self) -> str | None:
        """Return the OpenAI HTTP base URL for the ``decider`` role if configured."""
        if not self.has_role(ModelRole.DECIDER):
            return None
        return self.openai_base_url(ModelRole.DECIDER)

    @property
    def observer_url(self) -> str | None:
        """Return the OpenAI HTTP base URL for the ``observer`` role if configured."""
        if not self.has_role(ModelRole.OBSERVER):
            return None
        return self.openai_base_url(ModelRole.OBSERVER)

    @property
    def grounder(self) -> GrounderClient:
        """Return the ``GrounderClient`` for this stack."""
        return self._endpoints[ModelRole.GROUNDER.value]

    @property
    def segmenter(self) -> SegmenterClient:
        """Return the ``SegmenterClient`` for this stack."""
        return self._endpoints[ModelRole.SEGMENTER.value]

    @property
    def am_actor(self) -> AMActorClient:
        """Return the ``AMActorClient`` for this stack."""
        return self._endpoints[ModelRole.AM_ACTOR.value]

    @property
    def custom(self) -> CustomRoleClient:
        """Return the ``CustomRoleClient`` for this stack."""
        return self._endpoints[ModelRole.CUSTOM.value]

    def _require_gateway_url(self, method: str) -> str:
        if not self._gateway_url:
            raise ManifestError(
                f"{method}() requires a gateway URL (connect via ruainfer.connect(...) or RUAInferClient.from_url(...))"
            )
        return self._gateway_url

    def _cp_post(
        self, path: str, payload: Mapping[str, Any], *, timeout_s: float
    ) -> dict[str, Any]:
        gw = self._require_gateway_url(path)
        url = f"{gw}{path}"
        same_host = is_same_host_url(url)
        with httpx.Client(timeout=float(timeout_s), trust_env=not same_host) as client:
            resp = client.post(url, json=dict(payload))
            resp.raise_for_status()
            data = resp.json()
            return dict(data) if isinstance(data, Mapping) else {"ok": True}

    def put_media(
        self,
        media_id: str,
        raw_bytes: bytes,
        *,
        media_type: str = "video/mp4",
        camera: str = "primary",
        seq: int | None = None,
        meta: Mapping[str, Any] | None = None,
        timeout_s: float = 10.0,
    ) -> dict[str, Any]:
        """Upload raw video/image bytes to ``POST /v1/ruainfer/media``."""
        pl: dict[str, Any] = {
            "media_id": str(media_id),
            "media_type": str(media_type),
            "camera": str(camera),
            "data_b64": base64.b64encode(bytes(raw_bytes)).decode("ascii"),
        }
        if seq is not None:
            pl["seq"] = int(seq)
        if meta:
            pl["meta"] = dict(meta)
        return self._cp_post("/v1/ruainfer/media", pl, timeout_s=timeout_s)

    def put_observation(
        self,
        session_id: str,
        frames: Sequence[Any] | Mapping[str, Any],
        *,
        observation_id: str | None = None,
        seq: int | None = None,
        state: Mapping[str, Any] | None = None,
        timestamp_s: float | None = None,
        timeout_s: float = 10.0,
    ) -> dict[str, Any]:
        """Stage a multi-camera observation payload via ``POST /v1/ruainfer/observations``."""

        def _enc(val: Any) -> Any:
            if isinstance(val, (bytes, bytearray, memoryview)):
                return base64.b64encode(bytes(val)).decode("ascii")
            return val

        encoded_frames: Any
        if isinstance(frames, Mapping):
            encoded_frames = {str(k): _enc(v) for k, v in frames.items()}
        else:
            encoded_frames = [_enc(item) for item in frames]
        pl: dict[str, Any] = {"session_id": str(session_id), "frames": encoded_frames}
        if observation_id is not None:
            pl["observation_id"] = str(observation_id)
        if seq is not None:
            pl["seq"] = int(seq)
        if state is not None:
            pl["state"] = dict(state)
        if timestamp_s is not None:
            pl["timestamp_s"] = float(timestamp_s)
        return self._cp_post("/v1/ruainfer/observations", pl, timeout_s=timeout_s)

    def decide(
        self,
        questions: Sequence[Mapping[str, Any]],
        *,
        text: str = "",
        frame_refs: Sequence[str] = (),
        video_refs: Sequence[str] = (),
        images: Sequence[Any] = (),
        videos: Sequence[Any] = (),
        state: Mapping[str, Any] | None = None,
        role: str = "decider",
        timeout_s: float = 10.0,
    ) -> dict[str, Any]:
        """Run 1-token ``logprobs`` classification via ``POST /v1/ruainfer/decide``."""
        frefs = [str(r) for r in frame_refs if r]
        vrefs = [str(r) for r in video_refs if r]
        imgs_b64: list[str] = []
        vids_b64: list[str] = []
        for item in images:
            if isinstance(item, ShmFrameRef):
                frefs.append(item.shm_uri)
            elif isinstance(item, ShmMediaRef):
                frefs.append(item.ruainfer_uri)
            elif isinstance(item, (bytes, bytearray, memoryview)):
                imgs_b64.append(base64.b64encode(bytes(item)).decode("ascii"))
            elif isinstance(item, str) and item:
                imgs_b64.append(item)
        for item in videos:
            if isinstance(item, ShmMediaRef):
                vrefs.append(item.ruainfer_uri)
            elif isinstance(item, (bytes, bytearray, memoryview)):
                vids_b64.append(base64.b64encode(bytes(item)).decode("ascii"))
            elif isinstance(item, str) and item:
                vids_b64.append(item)
        pl: dict[str, Any] = {
            "questions": [dict(q) for q in questions],
            "text": str(text),
            "role": str(role),
        }
        if frefs:
            pl["frame_refs"] = frefs
        if vrefs:
            pl["video_refs"] = vrefs
        if imgs_b64:
            pl["images_b64"] = imgs_b64
        if vids_b64:
            pl["videos_b64"] = vids_b64
        if state is not None:
            pl["state"] = dict(state)
        return self._cp_post("/v1/ruainfer/decide", pl, timeout_s=timeout_s)

    def abort_session(
        self,
        session_id: str,
        *,
        min_epoch: int | None = None,
        roles: Sequence[str] | None = None,
        timeout_s: float = 5.0,
    ) -> dict[str, Any]:
        """Advance control epoch fence and abort stale streams via ``POST /v1/ruainfer/sessions/{sid}/abort``."""
        pl: dict[str, Any] = {}
        if min_epoch is not None:
            pl["min_epoch"] = int(min_epoch)
        if roles is not None:
            pl["roles"] = [str(r) for r in roles]
        sid_q = urllib.parse.quote(str(session_id), safe="")
        return self._cp_post(
            f"/v1/ruainfer/sessions/{sid_q}/abort", pl, timeout_s=timeout_s
        )

    def evict_session(
        self,
        session_id: str | None = None,
        *,
        mode: str = "soft",
        timeout_s: float = 5.0,
    ) -> dict[str, Any]:
        """Evict staged media and emit KV eviction telemetry on the gateway."""
        pl: dict[str, Any] = {"mode": str(mode)}
        if session_id:
            pl["session_id"] = str(session_id)
            sid_q = urllib.parse.quote(str(session_id), safe="")
            return self._cp_post(
                f"/v1/ruainfer/sessions/{sid_q}/evict", pl, timeout_s=timeout_s
            )
        return self._cp_post("/v1/ruainfer/evict", pl, timeout_s=timeout_s)

    def metrics(self, *, timeout_s: float = 5.0) -> dict[str, Any]:
        """Fetch live counters and latency summary from ``GET /v1/ruainfer/metrics``."""
        gw = self._require_gateway_url("metrics")
        url = f"{gw}/v1/ruainfer/metrics"
        same_host = is_same_host_url(url)
        with httpx.Client(timeout=float(timeout_s), trust_env=not same_host) as client:
            resp = client.get(url)
            resp.raise_for_status()
            data = resp.json()
            return dict(data) if isinstance(data, Mapping) else {}

    def stop(
        self,
        *,
        force: bool = False,
        timeout_s: float = 15.0,
    ) -> dict[str, Any]:
        """Trigger stack shutdown via ``POST /v1/admin/shutdown`` on the gateway."""
        if not self._gateway_url:
            raise ManifestError(
                "stop() requires a gateway URL (connect via ruainfer.connect(...) or RUAInferClient.from_url(...))"
            )
        shutdown_url = f"{self._gateway_url}/v1/admin/shutdown"
        same_host = is_same_host_url(shutdown_url)
        with httpx.Client(timeout=float(timeout_s), trust_env=not same_host) as client:
            resp = client.post(
                shutdown_url,
                json={"force": bool(force), "timeout_s": float(timeout_s)},
            )
            resp.raise_for_status()
            data = resp.json()
            return dict(data) if isinstance(data, Mapping) else {"ok": True}

    def health(self) -> dict[str, Any]:
        """Check ``/health`` across all configured role endpoints."""
        results: dict[str, Any] = {}
        for role_name in self._manifest.roles:
            try:
                handle = self._endpoints[role_name]
                results[role_name] = handle.health(timeout_s=min(self._timeout_s, 5.0))
            except RoleNotFoundError:
                results[role_name] = {"ok": False, "error": "missing"}
            except Exception as exc:
                results[role_name] = {"ok": False, "error": str(exc)}
        return results

    def close(self) -> None:
        """Close all cached RPC transports."""
        for rpc in self._rpc_clients.values():
            rpc.close()
        self._rpc_clients.clear()
        self._endpoint_handles.clear()

    def __enter__(self) -> RUAInferClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def connect(
    url: str = "http://127.0.0.1:8080",
    *,
    timeout_s: float = 30.0,
    codec: Literal["auto", "msgpack", "json"] = "auto",
    shm_root: str | Path | None = None,
) -> RUAInferClient:
    """Connect to a running RUAInfer v3 gateway and discover all role endpoints."""
    return RUAInferClient.from_url(
        url,
        timeout_s=timeout_s,
        codec=codec,
        shm_root=shm_root,
    )
