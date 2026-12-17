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

"""Plugin registry for inference engine backends."""

from __future__ import annotations

import importlib
from collections.abc import Callable

from ruainfer.core.errors import ConfigError
from ruainfer.engines.base import EngineBackend

_ENGINE_REGISTRY: dict[str, type[EngineBackend]] = {}
_BUILTIN_MODULES: dict[str, str] = {
    "vllm": "ruainfer.engines.vllm.backend",
    "vllm_omni": "ruainfer.engines.vllm_omni.backend",
    "sglang": "ruainfer.engines.sglang.backend",
    "pytorch": "ruainfer.engines.pytorch.backend",
    "strata9": "ruainfer.engines.strata9.backend",
}
_BUILTINS_LOADED = False


def _ensure_builtins() -> None:
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    _BUILTINS_LOADED = True
    for mod_path in _BUILTIN_MODULES.values():
        importlib.import_module(mod_path)


def register_engine(
    name: str | None = None,
) -> Callable[[type[EngineBackend]], type[EngineBackend]]:
    """Register an ``EngineBackend`` subclass under ``name`` (or ``cls.name``)."""

    def _decorator(cls: type[EngineBackend]) -> type[EngineBackend]:
        if not issubclass(cls, EngineBackend):
            raise TypeError(f"{cls!r} must subclass EngineBackend")
        key = (name or cls.name).strip().lower()
        if not key:
            raise ValueError("engine name cannot be empty")
        _ENGINE_REGISTRY[key] = cls
        return cls

    return _decorator


def get_engine_cls(name: str) -> type[EngineBackend]:
    """Look up a registered ``EngineBackend`` class by name."""
    _ensure_builtins()
    key = name.strip().lower()
    if key not in _ENGINE_REGISTRY:
        available = ", ".join(sorted(_ENGINE_REGISTRY))
        raise ConfigError(
            f"unknown engine backend {name!r}; registered engines: [{available}]"
        )
    return _ENGINE_REGISTRY[key]


def get_engine(name: str) -> EngineBackend:
    """Instantiate a registered ``EngineBackend`` by name."""
    return get_engine_cls(name)()


def list_engines() -> list[str]:
    """Return sorted names of all registered engine backends."""
    _ensure_builtins()
    return sorted(_ENGINE_REGISTRY)
