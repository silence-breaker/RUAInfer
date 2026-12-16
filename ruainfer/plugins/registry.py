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

"""Registry for opt-in RUAInfer plugins."""

from __future__ import annotations

from ruainfer.plugins.base import EndpointPlugin, PluginNotFoundError
from ruainfer.plugins.blackwell_megakernel import BlackwellMegakernelPlugin
from ruainfer.plugins.hopper_fused import HopperFusedPlugin
from ruainfer.plugins.molmo_point_ngram import MolmoPointNgramPlugin
from ruainfer.plugins.vllm_video_compat import VllmVideoCompatPlugin

_PLUGIN_REGISTRY: dict[str, EndpointPlugin] = {}


def register_plugin(plugin: EndpointPlugin) -> EndpointPlugin:
    """Register an ``EndpointPlugin`` instance under its ``name``.

    Args:
        plugin: Plugin instance to register.

    Returns:
        The registered plugin instance.
    """
    _PLUGIN_REGISTRY[plugin.name] = plugin
    return plugin


def get_plugin(name: str) -> EndpointPlugin:
    """Look up a registered plugin by name.

    Args:
        name: Registered plugin identifier.

    Returns:
        Registered ``EndpointPlugin`` instance.

    Raises:
        PluginNotFoundError: If ``name`` is not registered.
    """
    plugin = _PLUGIN_REGISTRY.get(name)
    if plugin is None:
        available = ", ".join(sorted(_PLUGIN_REGISTRY))
        raise PluginNotFoundError(
            f"unknown plugin {name!r}; registered plugins: [{available}]"
        )
    return plugin


def has_plugin(name: str) -> bool:
    """Return whether a plugin is registered under ``name``."""
    return name in _PLUGIN_REGISTRY


def list_plugins() -> list[str]:
    """Return the sorted list of registered plugin names."""
    return sorted(_PLUGIN_REGISTRY)


register_plugin(BlackwellMegakernelPlugin())
register_plugin(HopperFusedPlugin())
register_plugin(MolmoPointNgramPlugin())
register_plugin(VllmVideoCompatPlugin())
