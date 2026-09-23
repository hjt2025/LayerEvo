"""L3 training bridge tests (paper §6.3)."""

from __future__ import annotations

import pytest

from layerevo.evolution.bundle import AgentBundle
from layerevo.evolution.ledger import BudgetItem, BudgetLedger, BudgetQuota
from layerevo.evolution.trace import EpisodeTrace
from layerevo.evolution.training import (
    NullTrainingBridge,
    SlimeGRPOBridge,
    TrainingResult,
    TrainingSpec,
    VerlGRPOBridge,
    select_sft_trajectories,
    training_patch,
)
from layerevo.evolution.types import EvolutionLayer


class _FakeTrajectory:
    def __init__(self, run_id: str):
        self.run_id = run_id


class TestSelectSftTrajectories:
    def test_only_verified_trajectories_qualify(self):
        trajs = [_FakeTrajectory(f"r{i}") for i in range(4)]
        traces = [
            EpisodeTrace(trace_id=f"t{i}", task_id=str(i), task_source="f", score=score,
                         passed=score >= 0.999,
                         trajectory_ref=f"r{i}")
            for i, score in enumerate([1.0, 0.0, 0.5, 0.999])
        ]
        picked = select_sft_trajectories(trajs, traces, min_score=0.999)
        # r0 passed (1.0); r1/r2 failed; r3 sits exactly at the threshold
        assert [t.run_id for t in picked] == ["r0", "r3"]

    def test_unmatched_trajectories_excluded(self):
        # Training requires verified evidence from the evolution split.
        trajs = [_FakeTrajectory("unknown")]
        picked = select_sft_trajectories(trajs, [])
        assert picked == []


class TestBridges:
    async def test_null_bridge_no_artifact(self):
        result = await NullTrainingBridge().fit(TrainingSpec(), AgentBundle(version="v"))
        assert result.artifact_path == ""
        assert result.log == {"backend": "null"}

    async def test_slime_bridge_emits_command(self):
        bridge = SlimeGRPOBridge(task_type="math", workdir="runs/slime")
        spec = TrainingSpec(backend="grpo", base_model="qwen-9b", grpo_num_rollouts=8)
        result = await bridge.fit(spec, AgentBundle(version="v"))
        cmd = result.log["command"]
        assert "recipe.slime.runtime_rollout" in cmd
        assert "--model qwen-9b" in cmd
        assert "--rollouts 8" in cmd

    async def test_verl_bridge_emits_command(self):
        bridge = VerlGRPOBridge(config_yaml="recipe/verl_layerevo/config.yaml")
        result = await bridge.fit(TrainingSpec(base_model="qwen-9b"), AgentBundle(version="v"))
        cmd = result.log["command"]
        assert "recipe/verl_layerevo/run_train.sh" in cmd
        assert "--model qwen-9b" in cmd

    async def test_bridge_charges_ledger_when_costly(self):
        # bridges that report cost still integrate with the ledger accounting
        class _CostlyBridge:
            async def fit(self, spec, bundle, ledger=None):
                result = TrainingResult(artifact_path="adapters/x", cost_usd=0.5)
                if ledger is not None:
                    ledger.charge("train/x", BudgetItem(usd=0.5, gpu_seconds=1800.0))
                return result

        ledger = BudgetLedger(quota=BudgetQuota(total_usd=10.0))
        result = await _CostlyBridge().fit(TrainingSpec(), AgentBundle(version="v"), ledger=ledger)
        assert result.artifact_path
        assert ledger.spent.usd == pytest.approx(0.5)


class TestTrainingPatch:
    def test_wraps_result_as_l3_patch(self):
        result = TrainingResult(
            artifact_path="adapters/run1",
            train_steps=120,
            train_tokens=50_000,
            heldout_score=0.61,
            cost_usd=1.2,
        )
        patch = training_patch(result, hypothesis="SFT on verified episodes")
        assert patch.layer is EvolutionLayer.L3_MODEL
        assert patch.artifact_path == "adapters/run1"
        assert patch.diff["train_steps"] == 120
        assert patch.diff["status"] == "trained"
        assert patch.resource_cap_usd == pytest.approx(1.2)
        # the default contract accepts it (L3 + artifact present)
        from layerevo.evolution.gates import default_contract

        assert default_contract(patch, AgentBundle(version="v")).ok


class TestTrainingSpec:
    def test_defaults(self):
        spec = TrainingSpec()
        assert spec.backend == "lora_sft"
        assert spec.lora_rank == 16
        assert spec.grpo_num_rollouts == 8
        assert str(spec.adapter_output_dir()) == "adapters"
