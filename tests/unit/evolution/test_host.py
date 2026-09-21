"""LocalHost tests (paper §6.1): snapshot, patch application, run, activate/restore."""

from __future__ import annotations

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

    def test_capabilities_only_declare_executable_layers(self, tmp_path):
        caps = _host(tmp_path).capabilities()
        assert set(caps.layers) == {EvolutionLayer.L1_COMPONENT, EvolutionLayer.L2_ORGANIZATION}
        assert caps.supports_training is False
        assert "prompt_revision" in caps.operator_families
        assert "grpo" not in caps.operator_families

    def test_adapter_binder_enables_l3(self, tmp_path):
        host = LocalHost(
            _model(), RuntimeConfig(), archive_root=tmp_path / "archive",
            adapter_binder=lambda model, bundle: model,
        )
        caps = host.capabilities()
        assert EvolutionLayer.L3_MODEL in caps.layers
        assert caps.supports_training is True
        assert "grpo" in caps.operator_families


class TestMaterialize:
    def test_round_trip_config(self, tmp_path):
        cfg = RuntimeConfig()
        host = _host(tmp_path, cfg)
        cfg2, model2 = host.materialize(host.snapshot())
        assert cfg2.to_yaml() == cfg.canonicalize().to_yaml()
        assert model2 is host.model_config


class TestValidatePatch:
    def test_default_contract_wired(self, tmp_path):
        host = _host(tmp_path)
        bad = EvolutionPatch()  # no targets, no artifact
        report = host.validate_patch(bad, host.snapshot())
        assert not report.ok

        good = EvolutionPatch(targets=(ComponentRef(kind="prompt_revision", key="sys"),))
        assert host.validate_patch(good, host.snapshot()).ok


class TestApplyToSnapshot:
    def test_config_path_materializes_full_l1_l2_candidate(self, tmp_path):
        target = "layerevo.processors.control.loop_detection.LoopDetectionProcessor"
        config_path = tmp_path / "candidate.yaml"
        RuntimeConfig(processors=[{"_target_": target}]).to_yaml_file(config_path)
        host = _host(tmp_path)
        child = host.apply_to_snapshot(
            host.snapshot(),
            EvolutionPatch(
                layer=EvolutionLayer.L2_ORGANIZATION,
                operator_family="processor_pipeline",
                targets=(ComponentRef(kind="processor_pipeline", key="runtime_config"),),
                diff={"config_path": str(config_path)},
            ),
        )
        assert target in child.runtime_config_yaml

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

    def test_l3_patch_attaches_artifact(self, tmp_path):
        host = _host(tmp_path)
        parent = host.snapshot()
        patch = EvolutionPatch(
            layer=EvolutionLayer.L3_MODEL,
            operator_family="lora_sft",
            artifact_path="adapters/abc.safetensors",
        )
        child = host.apply_to_snapshot(parent, patch)
        assert "adapters/abc.safetensors" in child.adapter_paths
        assert child.version != parent.version

    def test_l3_patch_is_rejected_without_executable_binder(self, tmp_path):
        host = _host(tmp_path)
        report = host.validate_patch(
            EvolutionPatch(
                layer=EvolutionLayer.L3_MODEL,
                operator_family="lora_sft",
                artifact_path="adapters/abc.safetensors",
            ),
            host.snapshot(),
        )
        assert not report.ok
        assert "host does not support L3" in report.describe()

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
            EvolutionPatch(layer=EvolutionLayer.L1_COMPONENT, diff={"templates": {"s": "x"}}),
        )
        host.activate(child)
        assert host.active_version() == child.version
        assert child.version in host.archive.deployable_versions()

    def test_restore_rolls_back(self, tmp_path):
        host = _host(tmp_path)
        parent = host.snapshot()
        child = host.apply_to_snapshot(
            parent,
            EvolutionPatch(layer=EvolutionLayer.L1_COMPONENT, diff={"templates": {"s": "x"}}),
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
