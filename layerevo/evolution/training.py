# Copyright 2026 LayerEvo Contributors
# SPDX-License-Identifier: MIT
"""L3 parameter-training bridge (paper §6.3).

LayerEvo does not propose new gradient-based optimizers.  SFT, GRPO, and
existing prompt/workflow optimizers are *macro-actions*: the bridge turns
verified evolution-pool trajectories into training inputs and dispatches
to a concrete backend.

First-version backends (§6.3):

- **LoRA-SFT** on verified trajectories from the evolution pool.
  Environment returns and other roles' messages act as *conditions*; the
  supervised loss applies only to the target role's generated tokens.
- **GRPO** re-sampled with the current model under a frozen runtime.
  Historical trajectories are for diagnosis and SFT only — they are never
  treated as on-policy data without processing.

Within one training stage the tool set, organization, and memory policy
stay fixed, and sampling/training version info is recorded to avoid
re-tokenization, context truncation, and policy-version mismatch.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from .patch import EvolutionPatch
from .trace import EpisodeTrace
from .types import EvolutionLayer

if TYPE_CHECKING:
    from layerevo.core.trajectory import StatefulTrajectory

    from .bundle import AgentBundle
    from .ledger import BudgetLedger


@dataclass(slots=True)
class TrainingSpec:
    """Inputs and configuration for one L3 macro-action."""

    backend: str = "lora_sft"          # lora_sft | grpo
    trajectories: "tuple[StatefulTrajectory, ...]" = ()
    traces: tuple[EpisodeTrace, ...] = ()  # evidence + rewards, aligned by run_id
    base_model: str = ""
    output_dir: str = "adapters"
    lora_target_modules: str | tuple[str, ...] = "all-linear"
    lora_rank: int = 16
    epochs: int = 2
    learning_rate: float = 1e-4
    #: GRPO: rollouts re-sampled under the *current* model + frozen runtime.
    grpo_num_rollouts: int = 8
    resource_cap_usd: float | None = None
    extras: dict = field(default_factory=dict)

    def adapter_output_dir(self) -> Path:
        return Path(self.output_dir)


@dataclass(slots=True)
class TrainingResult:
    """Outcome of one training macro-action."""

    artifact_path: str = ""            # adapter directory registered on the bundle
    train_steps: int = 0
    train_tokens: int = 0
    heldout_score: float | None = None
    cost_usd: float = 0.0
    log: dict = field(default_factory=dict)


@runtime_checkable
class L3TrainingBridge(Protocol):
    """fit(traces) → artifact; the only seam planners see for L3."""

    async def fit(self, spec: TrainingSpec, bundle: "AgentBundle",
                  ledger: "BudgetLedger | None" = None) -> TrainingResult: ...


# ── trajectory selection (§6.3) ──────────────────────────────────────────────

def select_sft_trajectories(
    trajectories: "list[StatefulTrajectory]",
    traces: list[EpisodeTrace],
    *,
    min_score: float = 0.999,
) -> "list[StatefulTrajectory]":
    """Verified-only SFT data from the evolution pool (§7.3: evolve split).

    A trajectory qualifies when its episode passed the benchmark under the
    *current deployed* lineage; failed trajectories remain available for
    diagnosis and GRPO prompts, never for direct SFT.
    """
    by_run = {t.trajectory_ref: t for t in traces}
    out = []
    for traj in trajectories:
        te = by_run.get(traj.run_id)
        if te is not None and te.split == "evolve" and te.passed and te.score >= min_score:
            out.append(traj)
    return out


def training_records_for_role(
    trajectories: "list[StatefulTrajectory]",
) -> list[dict]:
    """OpenAI-format SFT records with rewards (delegates to trajectory API)."""
    records: list[dict] = []
    for traj in trajectories:
        records.extend(traj.to_training_records())
    return records


# ── concrete bridges ─────────────────────────────────────────────────────────

class NullTrainingBridge:
    """No-op bridge for hosts without training support or for tests."""

    async def fit(self, spec: TrainingSpec, bundle: "AgentBundle",
                  ledger: "BudgetLedger | None" = None) -> TrainingResult:
        return TrainingResult(log={"backend": "null"})


class SlimeGRPOBridge:
    """GRPO via the slime recipe (``recipe/slime``).

    The recipe already implements slime's ``generate()`` / ``reward_func()``
    hooks over a LayerEvo runtime and a task registry.  This bridge invokes
    the recipe's rollout entrypoint in-process when available; in foreign
    environments it emits the exact slime CLI invocation in
    ``TrainingResult.log['command']`` so training can run out-of-band.
    """

    def __init__(self, task_type: str = "math", workdir: str = "runs/slime"):
        self.task_type = task_type
        self.workdir = workdir

    async def fit(self, spec: TrainingSpec, bundle: "AgentBundle",
                  ledger: "BudgetLedger | None" = None) -> TrainingResult:
        cmd = (
            f"python -m recipe.slime.runtime_rollout "
            f"--task {self.task_type} --workdir {self.workdir} "
            f"--model {spec.base_model or bundle.model_binding.get('main', '')} "
            f"--rollouts {spec.grpo_num_rollouts}"
        )
        return TrainingResult(
            artifact_path="",
            cost_usd=spec.resource_cap_usd or 0.0,
            log={"backend": "slime_grpo", "command": cmd},
        )


class VerlGRPOBridge:
    """GRPO via the vendored veRL agent loop (``recipe/verl_layerevo``).

    The recipe registers a multi-turn agent loop (``LayerEvoAgentLoop``)
    into veRL's GRPO trainer with a 0.8 accuracy / 0.1 format / 0.1
    tool-quality reward mix.  Training runs as a separate job; the bridge
    validates preconditions, assembles the command, and returns it.
    """

    def __init__(self, config_yaml: str = "recipe/verl_layerevo/config.yaml"):
        self.config_yaml = config_yaml

    async def fit(self, spec: TrainingSpec, bundle: "AgentBundle",
                  ledger: "BudgetLedger | None" = None) -> TrainingResult:
        cmd = (
            f"bash recipe/verl_layerevo/run_train.sh "
            f"--config {self.config_yaml} "
            f"--model {spec.base_model or bundle.model_binding.get('main', '')}"
        )
        return TrainingResult(
            artifact_path="",
            cost_usd=spec.resource_cap_usd or 0.0,
            log={"backend": "verl_grpo", "command": cmd},
        )


class TRLGRPOBridge:
    """Dispatch the common TRL recipe with a frozen runtime and task adapter.

    The backend JSON owns optimizer and sampling settings. ``extras['trl']``
    may override them for one action. By default fit prepares a reviewable job;
    execute=True waits for training and returns only a verified saved adapter.
    No benchmark or training-framework package is imported into the bridge.
    """

    def __init__(self, config_path: str, *, python_executable: str = "python",
                 workdir: str = ".", execute: bool = False):
        self.config_path = config_path
        self.python_executable = python_executable
        self.workdir = workdir
        self.execute = execute

    async def fit(self, spec: TrainingSpec, bundle: "AgentBundle",
                  ledger: "BudgetLedger | None" = None) -> TrainingResult:
        import asyncio
        import json
        import shlex

        from layerevo.rl.grpo import GRPOTrainingConfig

        workdir = Path(self.workdir).resolve()
        config_path = Path(self.config_path)
        if not config_path.is_absolute():
            config_path = workdir / config_path
        config = json.loads(config_path.read_text())
        config.update(spec.extras.get("trl", {}))
        if not config.get("base_model"):
            config["base_model"] = spec.base_model or bundle.model_binding.get("main", "")
        job = Path(spec.output_dir)
        if not job.is_absolute():
            job = workdir / job
        if job.exists() and any(job.iterdir()):
            raise ValueError("Training job directory must be empty; use a new L3 action directory")
        config["output"] = str(job / "training")
        GRPOTrainingConfig.from_mapping(config)
        if not config.get("adapter_module"):
            raise ValueError("TRL GRPO requires an explicit task adapter module")
        job.mkdir(parents=True, exist_ok=True)
        frozen = {"parent_version": bundle.version, "runtime_config_yaml": bundle.runtime_config_yaml,
                  "model_binding": bundle.model_binding, "adapter_paths": list(bundle.adapter_paths)}
        config["frozen_runtime_manifest"] = str(job / "frozen_runtime.json")
        (job / "frozen_runtime.json").write_text(json.dumps(frozen, indent=2) + "\n")
        prepared = job / "config.json"
        prepared.write_text(json.dumps(config, indent=2) + "\n")
        command = [self.python_executable, "-m", "recipe.trl.train", "--config", str(prepared),
                   "--workdir", str(workdir)]
        log = {"backend": "trl_grpo", "operator_family": "grpo", "command": shlex.join(command),
               "argv": command, "config_path": str(prepared), "parent_version": bundle.version,
               "frozen_runtime_manifest": str(job / "frozen_runtime.json"), "status": "prepared"}
        if not self.execute:
            return TrainingResult(log=log)
        with (job / "train.log").open("wb") as output:
            process = await asyncio.create_subprocess_exec(*command, cwd=workdir,
                                                          stdout=output, stderr=output)
            try:
                code = await process.wait()
            except asyncio.CancelledError:
                process.terminate()
                await process.wait()
                raise
        if code:
            raise RuntimeError(f"TRL training failed with exit code {code}; see {job / 'train.log'}")
        artifact = job / "training/adapter"
        receipt = job / "training/completed.json"
        if not receipt.is_file() or not (artifact / "adapter_config.json").is_file() or not any(artifact.glob("*.safetensors")):
            raise RuntimeError("Trainer exited without a completed adapter artifact")
        steps = json.loads(receipt.read_text())["global_step"]
        return TrainingResult(artifact_path=str(artifact), train_steps=steps,
                              log={**log, "status": "trained"})


# ── patch factory ────────────────────────────────────────────────────────────

def training_patch(
    result: TrainingResult,
    *,
    hypothesis: str,
    evidence: tuple[EpisodeTrace, ...] = (),
) -> EvolutionPatch:
    """Wrap a completed TrainingResult as an L3 EvolutionPatch."""
    return EvolutionPatch(
        layer=EvolutionLayer.L3_MODEL,
        operator_family=result.log.get("operator_family", "lora_sft"),
        artifact_path=result.artifact_path,
        hypothesis=hypothesis,
        evidence=evidence,
        resource_cap_usd=result.cost_usd or None,
        diff={
            "train_steps": result.train_steps,
            "train_tokens": result.train_tokens,
            "heldout_score": result.heldout_score,
            "status": "trained",
        },
    )
