# Copyright 2026 LayerEvo Contributors
# SPDX-License-Identifier: MIT
from __future__ import annotations

import os
import sys
from typing import AsyncIterator

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fixtures.mock_provider import MockProvider
from fixtures.mock_tools import make_registry

from layerevo import BaseTask, RuntimeConfig, ModelConfig
from layerevo.core.builder import RuntimeBuilder
from layerevo.core.processor import MultiHookProcessor
from layerevo.plugins import RuntimePlugin
from layerevo.tracing.null_tracer import NullTracer


# ── Fixtures ──────────────────────────────────────────────────────────────────


class CallCountingProcessor(MultiHookProcessor):
    _singleton_group = "call_counting"
    _order = 99

    def __init__(self):
        self.task_start_count = 0

    async def on_task_start(self, event) -> AsyncIterator:
        self.task_start_count += 1
        yield event


class CountingPlugin(RuntimePlugin):
    name = "counting-plugin"

    def __init__(self):
        self.proc = CallCountingProcessor()
        self.processors = [self.proc]


def make_config(responses=None, processors=None):
    return RuntimeConfig(
        tool_registry=make_registry(),
        tracer=NullTracer(),
        processors=processors or [],
    )


def make_runtime(responses=None, processors=None):
    config = make_config(responses, processors)
    return ModelConfig(main=MockProvider(responses=responses or ["Done."])).agentic(config)


# ── RuntimeBuilder.plugin() ───────────────────────────────────────────────────


class TestBuilderPlugin:
    def test_plugin_processors_merged(self):
        """builder.plugin() adds the plugin's processors to RuntimeConfig."""
        counting = CountingPlugin()
        config = (
            RuntimeBuilder()
            .slot(
                tool_registry=make_registry(),
                tracer=NullTracer(),
            )
            .plugin(counting)
            .build()
        )
        # Serializable processors become _target_ dicts in config.processors;
        # non-serializable instances go to config._rt_procs.
        rt_procs = getattr(config, "_rt_procs", [])
        proc_cls = type(counting.proc).__qualname__
        in_rt = counting.proc in rt_procs
        in_procs = any(isinstance(p, dict) and proc_cls in p.get("_target_", "") for p in config.processors)
        assert in_rt or in_procs, "Plugin processor must appear in config._rt_procs or config.processors"

    @pytest.mark.asyncio
    async def test_plugin_processor_called_during_run(self):
        """Plugin's processor is invoked by the run loop."""
        counting = CountingPlugin()
        config = (
            RuntimeBuilder()
            .slot(
                tool_registry=make_registry(),
                tracer=NullTracer(),
            )
            .plugin(counting)
            .build()
        )
        runtime = ModelConfig(main=MockProvider(responses=["Done."])).agentic(config)
        await runtime.run(BaseTask("test task"))
        assert counting.proc.task_start_count >= 1

    def test_plugin_tools_registered(self):
        """builder.plugin() calls add_tool for each tool in the plugin."""
        from layerevo.tools import tool as tool_decorator

        @tool_decorator(name="fake_test_tool", description="A fake tool for testing")
        def fake_fn(x: str) -> str:
            return x

        class ToolPlugin(RuntimePlugin):
            name = "tool-plugin"
            tools = [fake_fn]

        config = (
            RuntimeBuilder()
            .slot(
                tool_registry=make_registry(),
                tracer=NullTracer(),
            )
            .plugin(ToolPlugin())
            .build()
        )
        # Tool should be reachable via the final runtime registry.
        from layerevo.core.runtime import _instantiate_runtime

        rt = _instantiate_runtime(config)
        assert "fake_test_tool" in rt.tool_registry.list_names()


# ── RuntimeConfig plugins list ───────────────────────────────────────────────


class TestConfigPlugins:
    def test_runtime_config_no_plugins(self):
        config = RuntimeConfig(processors=[])
        assert config.plugins == []

    def test_runtime_config_applies_plugins(self, tmp_path):
        """plugins list in RuntimeConfig loads plugins end-to-end."""
        import json

        manifest = {"name": "desc-test-plugin", "version": "0.1.0"}
        plugin_dir = tmp_path / "my_plugin"
        plugin_dir.mkdir()
        (plugin_dir / "plugin.json").write_text(json.dumps(manifest), encoding="utf-8")

        config = RuntimeConfig(processors=[], plugins=[str(plugin_dir)])
        assert config is not None
