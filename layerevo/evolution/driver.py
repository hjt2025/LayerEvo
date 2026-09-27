# Copyright 2026 LayerEvo Contributors
# SPDX-License-Identifier: MIT
"""EvolutionDriver — Algorithm 1 of the paper (§4.7).

小样本初始化与主动试探驱动的跨层演化::

    1  建立 A0 的完整快照、版本档案和全局成本账本
    2  从 Devolve 采样代表性小批次,运行 A0,初始化画像与不确定性
    3  将冷启动的全部实际成本记账,设置剩余预算
    4  while 预算允许至少一次完整的候选构建与必要验证:
    5      根据状态、宿主能力与预算生成有限候选动作
    6      比较直接演化、主动试探、追加评估与停止的预期价值
    7      若停止最合适,则退出
    8      预留资源上限,在隔离版本上执行选中动作
    9      无论成功、失败或超时,记录全部实际成本与反馈
    10     更新版本档案、证据、代理估计和搜索统计
    11     若候选适合晋级且验证预算已预留:
    12         在独立协议下验证,只有通过才更新可发布版本
    13     依据新的真实状态重新规划
    14 冻结可发布版本,导出完整快照和祖先路径
    15 最终测试由独立作业执行,结果不回流至本轮搜索

Line 15 lives outside this driver: ``EvolutionReport`` carries the frozen
configuration for an independent test job; its result never re-enters the
search state.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .bundle import AgentBundle
from .evaluator import TaskEvaluator, TaskGroup
from .gates import PromotionGate, PromotionRule
from .host import HostProtocol, LocalHost
from .ledger import BudgetExceededError, BudgetItem, BudgetLedger, BudgetQuota
from .patch import EvolutionPatch, PatchOutcome
from .planner import BeamPlanner, MCTSPlanner, MacroAction, SearchNode, should_stop
from .probe import ActiveProber, Fidelity
from .profile import InitialProfile, InitialProfileBuilder
from .trace import EpisodeTrace, SPLIT_EVOLVE, SPLIT_GATE
from .training import L3TrainingBridge, NullTrainingBridge, TrainingSpec
from .types import ComponentRef, EvolutionLayer

if TYPE_CHECKING:
    from layerevo.core.model_config import ModelConfig
    from layerevo.core.runtime import BaseTask, RuntimeConfig
    from layerevo.evolver.agent import MetaAgent

    from .planner import CandidateProposer, ValueEstimator


# ── report ───────────────────────────────────────────────────────────────────

@dataclass(slots=True)
class EvolutionReport:
    """Everything Algorithm 1 line 14 exports (plus the audit trail)."""

    root_version: str = ""
    returned_version: str = ""
    lineage: dict[str, Any] = field(default_factory=dict)
    profile: InitialProfile | None = None
    outcomes: list[PatchOutcome] = field(default_factory=list)
    ledger_snapshot: dict = field(default_factory=dict)
    archive_stats: dict = field(default_factory=dict)
    exit_reason: str = "done"          # done | budget_exceeded | no_feasible_actions | error
    rounds: int = 0

    @property
    def total_cost(self) -> BudgetItem:
        return BudgetItem(**self.ledger_snapshot.get("spent", {})) if self.ledger_snapshot else BudgetItem()


# ── MetaAgent-backed candidate proposer (L1/L2) ──────────────────────────────

class MetaAgentProposer:
    """Adapts ``layerevo.evolver.agent.MetaAgent`` to the CandidateProposer
    protocol: one ``evolve()`` call yields a candidate RuntimeConfig whose
    changeset becomes the EvolutionPatch."""

    def __init__(
        self,
        meta_agent: "MetaAgent",
        *,
        trajectories_dir: Path,
        scratch_root: Path,
    ):
        self.meta_agent = meta_agent
        self.trajectories_dir = Path(trajectories_dir)
        self.scratch_root = Path(scratch_root)
        self.scratch_root.mkdir(parents=True, exist_ok=True)
        self._round = 0
        self._feedback_traces: tuple[EpisodeTrace, ...] = ()
        self._feedback_outcomes: tuple[PatchOutcome, ...] = ()

    def set_evolution_feedback(
        self, traces: list[EpisodeTrace], outcomes: list[PatchOutcome],
    ) -> None:
        """Supply only search-split evidence for the next proposal."""
        self._feedback_traces = tuple(t for t in traces if t.split == SPLIT_EVOLVE)
        self._feedback_outcomes = tuple(outcomes)

    async def propose(
        self,
        bundle: "AgentBundle",
        layers: "tuple[EvolutionLayer, ...]",
        *,
        max_candidates: int = 4,
    ) -> "list[EvolutionPatch]":
        from layerevo.core.runtime import RuntimeConfig
        from layerevo.evolver.agent import compute_changeset

        self._round += 1
        out_dir = self.scratch_root / f"round{self._round}"
        feedback_dir = out_dir / "trajectories"
        feedback_dir.mkdir(parents=True, exist_ok=True)
        feedback = {
            "source_trajectories_dir": str(self.trajectories_dir.resolve()),
            "evolve_traces": [
                {
                    "task_id": t.task_id,
                    "agent_version": t.parent_version,
                    "score": t.score,
                    "passed": t.passed,
                    "exit_reason": t.exit_reason,
                    "error": t.error,
                    "failure_tags": list(t.failure_tags),
                    "trajectory_ref": t.trajectory_ref,
                }
                for t in self._feedback_traces
            ],
            "candidate_outcomes": [
                {
                    "patch_id": o.patch.patch_id,
                    "layer": o.patch.layer.value,
                    "hypothesis": o.patch.hypothesis,
                    "child_version": o.child_version,
                    "applied": o.applied,
                    "probe_delta": o.score_delta,
                    "probe_half_width": o.score_half_width,
                    "reason": o.reason,
                }
                for o in self._feedback_outcomes
            ],
        }
        (feedback_dir / "EVOLUTION_FEEDBACK.json").write_text(
            json.dumps(feedback, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (feedback_dir / "ROUND_FEEDBACK.md").write_text(
            "# Evolution round feedback\n\n"
            "Read `EVOLUTION_FEEDBACK.json` for evolve-split task results and "
            "paired-probe outcomes from earlier rounds. Gate scores and gate "
            "trajectories are withheld.\n\n"
            f"Full original trajectories: `{self.trajectories_dir.resolve()}`. "
            "Use those files for detailed behavior when available; "
            "`trajectory_ref` identifies the corresponding run.\n",
            encoding="utf-8",
        )
        for index, trace in enumerate(self._feedback_traces):
            (feedback_dir / f"trace_{index:04d}.md").write_text(
                "# Evolve trace\n\n"
                f"- task_id: {trace.task_id}\n"
                f"- agent_version: {trace.parent_version}\n"
                f"- score: {trace.score}\n"
                f"- passed: {trace.passed}\n"
                f"- exit_reason: {trace.exit_reason}\n"
                f"- failure_tags: {', '.join(trace.failure_tags)}\n"
                f"- trajectory_ref: {trace.trajectory_ref}\n\n"
                f"Error or feedback: {trace.error}\n",
                encoding="utf-8",
            )
        parent_cfg = RuntimeConfig.from_yaml(bundle.runtime_config_yaml)
        try:
            evolved_path = await self.meta_agent.evolve(
                current_config=parent_cfg,
                trajectories_dir=feedback_dir,
                output_dir=out_dir,
            )
        except Exception as e:  # proposer failure is a recorded outcome, not a crash
            return [
                EvolutionPatch(
                    layer=layers[0] if layers else EvolutionLayer.L1_COMPONENT,
                    hypothesis=f"<proposer failed: {e}>",
                ).with_status("failed")
            ]
        if not Path(evolved_path).exists():
            return []
        child_cfg = RuntimeConfig.from_yaml_file(Path(evolved_path))
        changeset = compute_changeset(parent_cfg.canonicalize(), child_cfg.canonicalize())
        if not changeset:
            return []
        l2_keys = {
            "tools_added", "tools_removed", "processors_added",
            "processors_removed", "processors_config_changed",
        }
        layer = (
            EvolutionLayer.L2_ORGANIZATION
            if any(changeset.get(key) for key in l2_keys)
            else EvolutionLayer.L1_COMPONENT
        )
        target_kind = "processor_pipeline" if layer is EvolutionLayer.L2_ORGANIZATION else "prompt_revision"
        patch = EvolutionPatch(
            layer=layer,
            operator_family=target_kind,
            targets=(ComponentRef(kind=target_kind, key="runtime_config"),),
            # Store an immutable config snapshot in the patch.  A scratch
            # path is merely a transport detail and may disappear before a
            # retained branch is revisited.
            diff={"runtime_config_yaml": child_cfg.canonicalize().to_yaml(), "changeset": changeset},
            hypothesis=str(changeset.get("hypothesis", "meta-agent candidate")),
        )
        return [patch]


# ── driver ───────────────────────────────────────────────────────────────────

@dataclass(slots=True)
class _FrontierEntry:
    """One retained branch waiting to be expanded (§4.6).

    ``score`` is the surrogate best-score estimate (deployable score +
    measured probe delta); ``depth``/``layer_history`` carry the search-path
    context so planners see real depth and layer sequences.
    """

    version: str
    score: float
    depth: int = 0
    layer_history: tuple[EvolutionLayer, ...] = ()
    seq: int = 0                 # FIFO tiebreak


def _pop_best_frontier(entries: list[_FrontierEntry]) -> _FrontierEntry:
    """Best-first expansion: highest surrogate score wins, ties resolve FIFO."""
    best = min(range(len(entries)), key=lambda i: (-entries[i].score, entries[i].seq))
    return entries.pop(best)

@dataclass(slots=True)
class EvolutionConfig:
    """Knobs of Algorithm 1; presets follow §7.6 (32 cold-start tasks,
    depth 2–3 search as the development starting point)."""

    max_rounds: int = 8
    planner: str = "beam"              # beam | mcts
    beam_width: int = 2
    search_depth: int = 2
    kappa: float = 1.41
    probe_fidelity: Fidelity = Fidelity.LIGHT
    probe_tasks: int = 3
    gate_tasks: int = 4
    min_improvement: float = 0.0
    regression_tolerance: float = 0.02
    max_gate_checks: int = 3
    allow_retained_branches: bool = True   # 暂时降分分支 (§4.6 ablation)
    #: Marginal-gain stop (Algorithm 1 line 6–7): stop once the realized
    #: score gain per dollar of the last applied action falls below this.
    #: Score units per USD; ``0.0`` disables the rule.
    min_gain_per_usd: float = 0.0
    archive_root: str = ".layerevo_evolutions"


class EvolutionDriver:
    """Orchestrates Algorithm 1 against a HostProtocol."""

    def __init__(
        self,
        host: HostProtocol,
        evaluator: TaskEvaluator,
        *,
        groups: list[TaskGroup],
        evolve_tasks: "list[BaseTask]",
        gate_tasks: "list[BaseTask]",
        quota: BudgetQuota | None = None,
        config: EvolutionConfig | None = None,
        training_bridge: L3TrainingBridge | None = None,
        proposer: "CandidateProposer | None" = None,
        value_estimator: "ValueEstimator | None" = None,
    ):
        self.host = host
        self.evaluator = evaluator
        self.groups = groups
        # Candidate construction and screening share the evolution pool.
        # Only ``gate_tasks`` is held back from adaptive search decisions.
        self.evolve_tasks = evolve_tasks
        self.gate_tasks = gate_tasks
        self.config = config or EvolutionConfig()
        self.ledger = BudgetLedger(quota=quota or BudgetQuota())
        self.prober = ActiveProber(evaluator)
        self.value_estimator = value_estimator
        # LLM value calls are real model calls, so they must be charged to the
        # same ledger as probes, gates, and training.  Keep this duck-typed so
        # lightweight third-party ValueEstimator implementations remain valid.
        if self.value_estimator is not None and hasattr(self.value_estimator, "ledger"):
            setattr(self.value_estimator, "ledger", self.ledger)
        self.gate = PromotionGate(
            PromotionRule(
                min_improvement=self.config.min_improvement,
                regression_tolerance=self.config.regression_tolerance,
                max_checks_per_lineage=self.config.max_gate_checks,
            )
        )
        self.training_bridge = training_bridge or NullTrainingBridge()
        self.proposer = proposer
        self.evidence: list[EpisodeTrace] = []
        self.gate_evidence: list[EpisodeTrace] = []
        self.outcomes: list[PatchOutcome] = []
        self._version_scores: dict[str, float] = {}
        self._deployable_version: str | None = None
        self._deployable_score: float = 0.0
        self._deployable_depth: int = 0
        self._deployable_history: tuple[EvolutionLayer, ...] = ()
        self._root_version: str = ""
        # Search candidates are distinct from the deployed lineage.  A child
        # may be explored further before it is safe to promote (§4.6).
        self._frontier: list[_FrontierEntry] = []
        self._frontier_seq = 0
        # Reusable gate-split incumbent runs (§4.3): keyed by
        # (version, task ids, seeds) — re-runs are charged, replays are not.
        self._gate_cache: dict[tuple, list[EpisodeTrace]] = {}
        self._last_gain_per_usd: float | None = None

    # ── Algorithm 1 ─────────────────────────────────────────────────────────

    async def evolve(
        self, *, cold_start: bool = True, initial_profile: InitialProfile | None = None,
    ) -> EvolutionReport:
        t0 = time.time()
        # 1: full snapshot + archive + global ledger
        root = self.host.snapshot()
        self._root_version = root.version
        self._deployable_version = root.version
        self._deployable_depth = 0
        self._deployable_history = ()
        self._frontier_seq = 0
        self._frontier = []
        self._version_scores = {}
        exit_reason = "done"
        rounds = 0
        profile = initial_profile
        try:
            # 2–3: cold start on a representative small batch
            if profile is not None:
                if profile.root_version != root.version:
                    raise ValueError("initial profile does not match the root bundle")
                if any(trace.split != SPLIT_EVOLVE for trace in profile.traces):
                    raise ValueError("initial profile may contain only evolve-split traces")
                self.evidence.extend(profile.traces)
                self._deployable_score = profile.overall_mean
            elif cold_start and self.groups:
                builder = InitialProfileBuilder(self.evaluator)
                profile = await builder.build(root, self.groups, ledger=self.ledger)
                self.evidence.extend(profile.traces)
                self._deployable_score = profile.overall_mean
            self._version_scores[root.version] = self._deployable_score
            self._frontier = [_FrontierEntry(root.version, self._deployable_score)]

            planner = (
                MCTSPlanner(
                    kappa=self.config.kappa,
                    max_depth=self.config.search_depth,
                    estimator=self.value_estimator,
                )
                if self.config.planner == "mcts"
                else BeamPlanner(
                    beam_width=self.config.beam_width,
                    max_depth=self.config.search_depth,
                    estimator=self.value_estimator,
                )
            )

            # 4: while budget allows at least one full candidate build + validation
            while rounds < self.config.max_rounds and self.ledger.has_budget():
                rounds += 1
                # Prefer the most promising retained branch (best-first by
                # surrogate score); fall back to the deployable incumbent when
                # the frontier is exhausted.  This permits L1→L3, L2→L1,
                # skips, and delayed-benefit branches (§4.6).
                if self._frontier:
                    entry = _pop_best_frontier(self._frontier)
                    parent_version = entry.version
                    parent_depth = entry.depth
                    parent_history = entry.layer_history
                else:
                    parent_version = self._deployable_version
                    parent_depth = self._deployable_depth
                    parent_history = self._deployable_history
                current = self.host.restore(parent_version)
                node = SearchNode(
                    bundle=current,
                    depth=parent_depth,
                    remaining_usd=self.ledger.remaining_usd,
                    best_score=self._deployable_score,
                    profile=profile,
                    features={
                        "evidence_summary": self._evidence_summary(),
                        "round": rounds,
                    },
                    layer_history=parent_history,
                )
                # 5: finite candidate actions from state, capabilities, budget
                actions = await self._candidate_actions(node)
                if actions and self.value_estimator is not None:
                    warm = getattr(self.value_estimator, "awarm", None)
                    if warm is not None:
                        await warm(node, actions)
                # 6: compare direct evolution / probe / extra eval / stop
                stop, reason = should_stop(
                    self.ledger,
                    last_gain_per_usd=self._last_gain_per_usd,
                    min_gain_per_usd=self.config.min_gain_per_usd,
                    planner_has_actions=bool(actions),
                )
                if stop and (reason == "marginal_gain_below_floor" or not actions):
                    exit_reason = reason or "no_feasible_actions"
                    break
                chosen = self._choose(node, actions, planner)
                if chosen is None:
                    exit_reason = "no_feasible_actions"
                    break
                # 8–9: execute on an isolated version with a reserved cap; record
                # all actual cost and feedback whatever the outcome
                try:
                    outcome = await self._execute(current, chosen)
                except BudgetExceededError:
                    raise  # a hard quota is a clean stop, handled below
                except Exception as e:
                    self.ledger.charge(
                        f"round{rounds}/error", BudgetItem(wall_seconds=time.time() - t0)
                    )
                    outcome = PatchOutcome(patch=chosen.patch or EvolutionPatch(), applied=False,
                                           cost_usd=0.0, reason=f"error: {e}")
                    outcome.reason = f"error: {e}"
                self.outcomes.append(outcome)
                if (
                    outcome.applied
                    and outcome.child_version
                    and outcome.retained
                    and self.config.allow_retained_branches
                    and outcome.child_version not in {e.version for e in self._frontier}
                ):
                    self._frontier_seq += 1
                    self._frontier.append(
                        _FrontierEntry(
                            version=outcome.child_version,
                            score=self._version_scores[outcome.child_version],
                            depth=parent_depth + 1,
                            layer_history=parent_history
                            + ((outcome.patch.layer,) if outcome.patch.layer else ()),
                            seq=self._frontier_seq,
                        )
                    )
                # marginal-gain bookkeeping for the stop rule (line 6–7)
                if outcome.applied and outcome.score_delta is not None and outcome.cost_usd > 0:
                    self._last_gain_per_usd = outcome.score_delta / outcome.cost_usd
                # 10: update archive, evidence, surrogate estimates, search stats
                if isinstance(planner, MCTSPlanner):
                    planner.record(node, chosen, self._outcome_value(outcome))
                # 11–12: promotion gate on the independent split
                if outcome.applied and outcome.child_version:
                    await self._maybe_promote(
                        outcome,
                        depth=parent_depth + 1,
                        history=parent_history
                        + ((outcome.patch.layer,) if outcome.patch.layer else ()),
                    )
                # 13: re-plan from the new real state
        except BudgetExceededError:
            # 4/7: an exhausted quota ends the search cleanly, not with a crash
            exit_reason = "budget_exceeded"
        # 14: freeze deployable, export snapshot + true lineage
        returned = self.host.restore(self._deployable_version)
        report = EvolutionReport(
            root_version=root.version,
            returned_version=returned.version,
            lineage=self.host.archive.export_lineage(returned.version),
            profile=profile,
            outcomes=self.outcomes,
            ledger_snapshot=self.ledger.snapshot(),
            archive_stats=self.host.archive.stats(),
            exit_reason=exit_reason,
            rounds=rounds,
        )
        return report

    # ── pieces ──────────────────────────────────────────────────────────────

    async def _candidate_actions(self, node: SearchNode) -> list[MacroAction]:
        caps = self.host.capabilities()
        actions: list[MacroAction] = []
        if self.proposer is not None:
            update_feedback = getattr(self.proposer, "set_evolution_feedback", None)
            if update_feedback is not None:
                update_feedback(self.evidence, self.outcomes)
            patches = await self.proposer.propose(
                node.bundle, caps.layers, max_candidates=self.config.beam_width + 1
            )
            for p in patches[: self.config.beam_width + 1]:
                actions.append(
                    MacroAction(
                        kind="evolve",
                        layer=p.layer,
                        operator_family=p.operator_family,
                        patch=p,
                        resource_cap_usd=p.resource_cap_usd,
                        label=p.patch_id,
                    )
                )
        # L3 needs a *real* training bridge: the null bridge trains nothing,
        # so proposing it would only burn a round.
        if (
            self.training_bridge is not None
            and not isinstance(self.training_bridge, NullTrainingBridge)
            and caps.supports_training
        ):
            actions.append(
                MacroAction(
                    kind="evolve",
                    layer=EvolutionLayer.L3_MODEL,
                    operator_family="lora_sft",
                    patch=EvolutionPatch(
                        layer=EvolutionLayer.L3_MODEL,
                        operator_family="lora_sft",
                        hypothesis="SFT on verified trajectories",
                    ),
                    label="l3_sft",
                )
            )
        return actions

    def _choose(
        self,
        node: SearchNode,
        actions: list[MacroAction],
        planner: BeamPlanner | MCTSPlanner,
    ) -> MacroAction | None:
        if not actions:
            return None
        if isinstance(planner, MCTSPlanner):
            pick = planner.select(node, actions)
            return pick[0] if pick else None
        ranked = planner.select(node, {node.bundle.version: actions})
        return ranked[0][1] if ranked else None

    async def _probe_pair(self, parent: AgentBundle, child: AgentBundle, patch_id: str):
        """Paired probe on the evolution pool via ActiveProber (§4.3).

        The prober pins seeds, charges the ledger, and returns the delta
        *with its confidence half-width* — uncertainty enters the record,
        not just the mean.
        """
        probe_tasks = list(self.evolve_tasks[: self.config.probe_tasks])
        return await self.prober.paired_runs(
            parent,
            child,
            probe_tasks,
            fidelity=self.config.probe_fidelity,
            ledger=self.ledger,
            probe_id=patch_id,
            split=SPLIT_EVOLVE,
        )

    async def _execute(self, parent: AgentBundle, action: MacroAction) -> PatchOutcome:
        patch = action.patch or EvolutionPatch(layer=action.layer or EvolutionLayer.L1_COMPONENT)
        if action.layer is EvolutionLayer.L3_MODEL:
            # the proposal is a training *spec* without an artifact yet; the
            # boundary contract validates the materialized patch after fit
            return await self._execute_l3(parent, action, patch)
        # 8: validate the patch boundary first (cheap)
        contract = self.host.validate_patch(patch, parent)
        if not contract.ok:
            return PatchOutcome(patch=patch, applied=False, reason=contract.describe())
        # apply on an isolated child bundle
        child = self.host.apply_to_snapshot(parent, patch)
        # paired probe on a small evolution-pool batch (§4.3)
        probe = await self._probe_pair(parent, child, patch.patch_id)
        self.evidence.extend(probe.traces)
        child_score = self._version_scores[parent.version] + probe.delta_mean
        self._version_scores[child.version] = child_score
        if probe.n_tasks:
            self.host.archive.mark(
                child.version, best_score=child_score
            )
        return PatchOutcome(
            patch=patch,
            child_version=child.version,
            applied=True,
            score_delta=probe.delta_mean if probe.n_tasks else None,
            score_half_width=probe.delta_half_width if probe.n_tasks else None,
            cost_usd=probe.cost.usd,
            retained=True,
            reason="probed",
        )

    async def _execute_l3(self, parent: AgentBundle, action: MacroAction, patch: EvolutionPatch) -> PatchOutcome:
        spec = TrainingSpec(
            backend=patch.operator_family or "lora_sft",
            base_model=parent.model_binding.get("main", ""),
            resource_cap_usd=action.resource_cap_usd,
            traces=tuple(t for t in self.evidence if t.split == SPLIT_EVOLVE),
            extras={
                "parent_version": parent.version,
                "runtime_config_yaml": parent.runtime_config_yaml,
                "frozen_runtime": True,
            },
        )
        result = await self.training_bridge.fit(spec, parent, ledger=self.ledger)
        if not result.artifact_path:
            return PatchOutcome(patch=patch, applied=False, cost_usd=result.cost_usd,
                                reason="training bridge returned no artifact")
        from .training import training_patch

        l3_patch = training_patch(result, hypothesis=patch.hypothesis)
        # 8: the contract validates the *materialized* patch — with its
        # trained artifact — not the pre-training spec
        contract = self.host.validate_patch(l3_patch, parent)
        if not contract.ok:
            return PatchOutcome(patch=l3_patch, applied=False, cost_usd=result.cost_usd,
                                reason=contract.describe())
        child = self.host.apply_to_snapshot(parent, l3_patch)
        self.ledger.charge(f"train/{l3_patch.patch_id}", BudgetItem(usd=result.cost_usd, gpu_seconds=result.cost_usd * 3600))
        # a trained adapter is measured like any other candidate: paired probe
        # on the evolution pool, so the planner sees a real L3 value (§4.5)
        probe = await self._probe_pair(parent, child, l3_patch.patch_id)
        self.evidence.extend(probe.traces)
        child_score = self._version_scores[parent.version] + probe.delta_mean
        self._version_scores[child.version] = child_score
        if probe.n_tasks:
            self.host.archive.mark(
                child.version, best_score=child_score
            )
        return PatchOutcome(
            patch=l3_patch,
            child_version=child.version,
            applied=True,
            score_delta=probe.delta_mean if probe.n_tasks else None,
            score_half_width=probe.delta_half_width if probe.n_tasks else None,
            cost_usd=result.cost_usd + probe.cost.usd,
            retained=True,
            reason="trained+probed",
        )

    async def _maybe_promote(
        self,
        outcome: PatchOutcome,
        *,
        depth: int,
        history: tuple[EvolutionLayer, ...],
    ) -> None:
        child = self.host.archive.get(outcome.child_version)
        if child is None:
            return
        # 11: gate checks are capped per search lineage — every promotion
        # descends from the root snapshot, so the cap counts from there and
        # bounds adaptive selection over the whole run (§4.6).
        if self.gate.checks_remaining(self._root_version) <= 0:
            return  # 11: validation budget must be reserved
        gate_count = min(self.config.gate_tasks, len(self.gate_tasks))
        # A gate check consumes a fresh held-out batch when one is available.
        # This reduces repeated adaptive exposure while retaining paired
        # incumbent/candidate execution within each check.
        gate_index = self.gate.checks_used(self._root_version)
        offset = gate_index * gate_count
        gate_tasks = self.gate_tasks[offset:offset + gate_count]
        if len(gate_tasks) < gate_count:
            gate_tasks = self.gate_tasks[:gate_count]
        seeds = [31 + i for i in range(len(gate_tasks))]
        # Gate measurements must be paired: evaluate the incumbent and the
        # candidate on the exact same held-out tasks.  Using a cold-start
        # profile mean here can promote a regression merely because the two
        # samples differ in difficulty.
        incumbent = self.host.archive.get(self._deployable_version)
        if incumbent is None:
            return
        # Reusable incumbent runs are replayed, not repeated (§4.3); an
        # actual re-run would be charged as usual.
        cache_key = (
            incumbent.version,
            tuple(t.metadata.get("task_id", i) for i, t in enumerate(gate_tasks)),
            tuple(seeds),
        )
        incumbent_traces = self._gate_cache.get(cache_key)
        if incumbent_traces is None:
            incumbent_traces = await self.evaluator.evaluate(
                incumbent, gate_tasks, split=SPLIT_GATE, seeds=seeds
            )
            self._gate_cache[cache_key] = incumbent_traces
            self.gate_evidence.extend(incumbent_traces)
        candidate_traces = await self.evaluator.evaluate(
            child, gate_tasks, split=SPLIT_GATE, seeds=seeds
        )
        self.gate_evidence.extend(candidate_traces)
        if not candidate_traces:
            return
        incumbent_mean = (
            sum(trace.score for trace in incumbent_traces) / len(incumbent_traces)
            if incumbent_traces
            else self._deployable_score
        )
        decision = self.gate.evaluate(
            outcome.patch,
            child,
            incumbent=incumbent,
            incumbent_mean=incumbent_mean,
            candidate_traces=candidate_traces,
            incumbent_traces=incumbent_traces,
            lineage_root=self._root_version,
        )
        # 12: only a passed gate updates the deployable version
        if decision.promote:
            self.host.archive.mark(child.version, deployable=True, best_score=decision.candidate)
            self._deployable_version = child.version
            self._deployable_score = decision.candidate
            self._deployable_depth = depth
            self._deployable_history = history
            outcome.accepted = True
        else:
            self.host.archive.mark(child.version, retained=self.config.allow_retained_branches)

    def _evidence_summary(self) -> dict[str, dict]:
        """Running paired-delta statistics per (layer, operator) for Q̂ prompts."""
        agg: dict[str, dict] = {}
        for oc in self.outcomes:
            if not oc.applied or oc.score_delta is None:
                continue
            key = f"{oc.patch.layer.value}/{oc.patch.operator_family}"
            slot = agg.setdefault(key, {"n": 0, "mean_delta": 0.0})
            slot["n"] += 1
            slot["mean_delta"] += (oc.score_delta - slot["mean_delta"]) / slot["n"]
        return agg

    @staticmethod
    def _outcome_value(outcome: PatchOutcome) -> float:
        if outcome.score_delta is None:
            return 0.0
        return outcome.score_delta
