# Copyright 2026 LayerEvo Contributors
# SPDX-License-Identifier: MIT
from __future__ import annotations

from layerevo.core.builder import RuntimeBuilder
from layerevo.core.runtime import RuntimeConfig
from layerevo.core.model_config import ModelConfig
from layerevo.plugins.builtins.slash_processor import SlashCommandProcessor
from layerevo.providers.unconfigured import UnConfiguredProvider


def _flatten_processors(cfg) -> list[object]:
    from layerevo.core.runtime import _instantiate_runtime

    rt = _instantiate_runtime(cfg)
    out: list[object] = []
    for proc_list in rt.processors.values():
        out.extend(proc_list)
    return out


class TestBuilderMetadataAndRuntimeFields:
    def test_runtime_config_ignores_metadata_keys(self) -> None:
        cfg = RuntimeConfig(
            processors=[
                {
                    "_target_": "layerevo.plugins.builtins.slash_processor.SlashCommandProcessor",
                    "_code_hash": "sha256:deadbeefdeadbeef",
                }
            ]
        )

        assert any(isinstance(p, SlashCommandProcessor) for p in _flatten_processors(cfg))

    def test_exported_runtime_config_does_not_embed_model_config(self) -> None:
        mc = ModelConfig(main=UnConfiguredProvider("main"))
        cfg = RuntimeBuilder().add(SlashCommandProcessor(model_config=mc)).build()

        processors = [p for p in cfg.processors if isinstance(p, dict)]
        slash = next(p for p in processors if p.get("_target_", "").endswith(".SlashCommandProcessor"))

        assert "model_config" not in slash

    def test_serialize_processor_skips_local_classes(self) -> None:
        from layerevo.core.runtime import _serialize_processor

        class _LocalProc:
            def __init__(self, x: int = 1):
                self.x = x

        assert _serialize_processor(_LocalProc()) is None
