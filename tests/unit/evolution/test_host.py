"""LocalHost tests (paper §6.1): snapshot, patch application, run, activate/restore."""

from __future__ import annotations

from pathlib import Path

import pytest

from layerevo.core.model_config import ModelConfig
from layerevo.core.runtime import BaseTask, RuntimeConfig
from layerevo.evolution.host import LocalHost
from layerevo.evolution.patch import EvolutionPatch
from layerevo.evolution.types import ComponentRef, EvolutionLayer
from tests.fixtures.mock_provider import MockProvider


def _model() -> ModelConfig:
    return ModelConfig(main=MockProvider(["ok"]))


def _host(tmp_path, cfg: RuntimeConfig | None = None) -> LocalHost:
    return LocalHost(
        _model(),
        cfg or RuntimeConfig(),
        archive_root=tmp_path / "archive",
    )


class TestSnapshot:
    def test_snapshot_is_initial_and_archived(self, tmp_path):
        host = _host(tmp_path)
        root = host.snapshot()
        assert root.is_initial
        assert host.archive.exists(root.version)
        assert host.root_version() == root.version
        assert host.active_version() == root.version

    def test_capabilities_declare_only_runnable_layers(self, tmp_path):
        caps = _host(tmp_path).capabilities()
        assert set(caps.layers) == {EvolutionLayer.L1_COMPONENT, EvolutionLayer.L2_ORGANIZATION}
        assert caps.supports_training is False
        assert "prompt_revision" in caps.operator_families
        assert "grpo" not in caps.operator_families


class TestMaterialize:
    def test_round_trip_config(self, tmp_path):
        cfg = RuntimeConfig()
        host = _host(tmp_path, cfg)
        cfg2, model2 = host.materialize(host.snapshot())
        assert cfg2.to_yaml() == cfg.canonicalize().to_yaml()
        assert model2 is host.model_config

    def test_snapshotted_template_is_immune_to_source_edits(self, tmp_path):
        template = tmp_path / "prompt.j2"
        template.write_text("original prompt", encoding="utf-8")
        cfg = RuntimeConfig(processors=[{
            "_target_": "layerevo.processors.context.system_prompt.SystemPromptProcessor",
            "system_builder": {"template_path": str(template)},
        }])
        host = _host(tmp_path, cfg)
        bundle = host.snapshot()
        template.write_text("changed prompt", encoding="utf-8")
        restored, _ = host.materialize(bundle)
        saved_path = restored.processors[0]["system_builder"]["template_path"]
        assert saved_path != str(template)
        assert Path(saved_path).read_text(encoding="utf-8") == "original prompt"


class TestValidatePatch:
    def test_default_contract_wired(self, tmp_path):
        host = _host(tmp_path)
        bad = EvolutionPatch()  # no targets, no artifact
        report = host.validate_patch(bad, host.snapshot())
        assert not report.ok

        good = EvolutionPatch(targets=(ComponentRef(kind="prompt_revision", key="sys"),))
        assert host.validate_patch(good, host.snapshot()).ok

    def test_l1_cannot_add_organization_processor(self, tmp_path):
        host = _host(tmp_path)
        patch = EvolutionPatch(
            layer=EvolutionLayer.L1_COMPONENT,
            targets=(ComponentRef(kind="prompt_revision", key="sys"),),
            diff={"processors": [{"action": "add", "_target_":
                "layerevo.processors.control.loop_detection.LoopDetectionProcessor"}]},
        )
        assert not host.validate_patch(patch, host.snapshot()).ok


class TestApplyToSnapshot:
    def test_noop_patch_cannot_overwrite_parent_lineage(self, tmp_path):
        host = _host(tmp_path)
        parent = host.snapshot()
        patch = EvolutionPatch(
            targets=(ComponentRef(kind="prompt_revision", key="system"),),
        )
        with pytest.raises(ValueError, match="no runnable change"):
            host.apply_to_snapshot(parent, patch)
        assert host.archive.get(parent.version).parent_version == ""

    def test_l1_patch_produces_child_version(self, tmp_path):
        # L1 prompt revision = modify the system-prompt processor's kwargs.
        target = "layerevo.processors.context.system_prompt.SystemPromptProcessor"
        cfg = RuntimeConfig(processors=[{"_target_": target, "kwargs": {"system_prompt": "old"}}])
        host = _host(tmp_path, cfg)
        parent = host.snapshot()
        patch = EvolutionPatch(
            layer=EvolutionLayer.L1_COMPONENT,
            operator_family="prompt_revision",
            targets=(ComponentRef(kind="prompt_revision", key="system"),),
            diff={"processors": [{"action": "modify", "target": target, "kwargs": {"system_prompt": "new"}}]},
        )
        child = host.apply_to_snapshot(parent, patch)
        assert child.parent_version == parent.version
        assert child.version != parent.version
        assert "new" in child.runtime_config_yaml
        assert patch.patch_id in child.patches
        assert host.archive.exists(child.version)

    def test_l2_processor_add(self, tmp_path):
        host = _host(tmp_path)
        parent = host.snapshot()
        patch = EvolutionPatch(
            layer=EvolutionLayer.L2_ORGANIZATION,
            operator_family="processor_pipeline",
            targets=(ComponentRef(kind="processor_pipeline", key="loop_detection"),),
            diff={
                "processors": [
                    {
                        "action": "add",
                        "_target_": "layerevo.processors.control.loop_detection.LoopDetectionProcessor",
                    }
                ]
            },
        )
        child = host.apply_to_snapshot(parent, patch)
        assert "LoopDetectionProcessor" in child.runtime_config_yaml
        # child config still deserializes
        RuntimeConfig.from_yaml(child.runtime_config_yaml)

    def test_l3_patch_is_rejected_without_adapter_loader(self, tmp_path):
        host = _host(tmp_path)
        parent = host.snapshot()
        patch = EvolutionPatch(
            layer=EvolutionLayer.L3_MODEL,
            operator_family="lora_sft",
            artifact_path="adapters/abc.safetensors",
        )
        assert not host.validate_patch(patch, parent).ok
        with pytest.raises(NotImplementedError, match="trained adapters"):
            host.apply_to_snapshot(parent, patch)

    def test_reapplying_same_patch_is_idempotent(self, tmp_path):
        host = _host(tmp_path)
        parent = host.snapshot()
        patch = EvolutionPatch(
            layer=EvolutionLayer.L2_ORGANIZATION,
            diff={"processors": [{"action": "add", "_target_": "layerevo.processors.control.loop_detection.LoopDetectionProcessor"}]},
        )
        c1 = host.apply_to_snapshot(parent, patch)
        c2 = host.apply_to_snapshot(parent, patch)
        assert c1.version == c2.version  # content-addressed


class TestActivateRestore:
    def test_activate_marks_deployable(self, tmp_path):
        host = _host(tmp_path)
        parent = host.snapshot()
        child = host.apply_to_snapshot(
            parent,
            EvolutionPatch(layer=EvolutionLayer.L2_ORGANIZATION,
                           diff={"processors": [{"action": "add", "_target_":
                               "layerevo.processors.control.loop_detection.LoopDetectionProcessor"}]}),
        )
        host.activate(child)
        assert host.active_version() == child.version
        assert child.version in host.archive.deployable_versions()

    def test_restore_rolls_back(self, tmp_path):
        host = _host(tmp_path)
        parent = host.snapshot()
        child = host.apply_to_snapshot(
            parent,
            EvolutionPatch(layer=EvolutionLayer.L2_ORGANIZATION,
                           diff={"processors": [{"action": "add", "_target_":
                               "layerevo.processors.control.loop_detection.LoopDetectionProcessor"}]}),
        )
        host.activate(child)
        restored = host.restore(parent.version)
        assert restored.version == parent.version
        assert host.active_version() == parent.version

    def test_restore_unknown_version_raises(self, tmp_path):
        with pytest.raises(KeyError):
            _host(tmp_path).restore("nope")


class TestRun:
    async def test_run_produces_traces(self, tmp_path):
        cfg = RuntimeConfig()
        host = _host(tmp_path, cfg)
        root = host.snapshot()
        tasks = [
            BaseTask(description=f"task {i}", max_steps=3, metadata={"task_id": f"t{i}"})
            for i in range(2)
        ]
        traces = await host.run(root, tasks, split="evolve", seeds=[1, 2])
        assert len(traces) == 2
        assert traces[0].parent_version == root.version
        assert traces[0].split == "evolve"
        assert traces[0].seed == 1
        assert traces[0].task_id == "t0"
        assert traces[0].exit_reason in ("done", "error", "budget_exceeded")
        assert traces[0].model_versions == dict(root.model_binding)
