# Copyright 2026 LayerEvo Contributors
# SPDX-License-Identifier: MIT
from __future__ import annotations


def register_layerevo_configs() -> None:
    """Register all LayerEvo structured configs into the Hydra ConfigStore.

    Call once at CLI / API entry points. Safe to call multiple times (idempotent).
    Not called automatically to avoid side-effects in non-Hydra applications.
    """
    from hydra.core.config_store import ConfigStore

    from .config_schema import (
        NullTracerConfig,
        PluginConfig,
        SandboxConfig,
        ToolRegistryConfig,
        TracerConfig,
        WorkspaceConfig,
    )
    from .runtime import RuntimeConfig

    cs = ConfigStore.instance()
    cs.store(name="journal", node=TracerConfig, group="runtime/tracer")
    cs.store(name="null", node=NullTracerConfig, group="runtime/tracer")
    cs.store(name="default", node=WorkspaceConfig, group="runtime/workspace")
    cs.store(name="default", node=ToolRegistryConfig, group="runtime/tool_registry")
    cs.store(name="local", node=SandboxConfig, group="runtime/sandbox")
    cs.store(name="base", node=PluginConfig, group="runtime/plugin")
    cs.store(name="base", node=RuntimeConfig, group="runtime")
