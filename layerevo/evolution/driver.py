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
from .trace import EpisodeTrace, SPLIT_EVOLVE, SPLIT_GATE, SPLIT_SELECT
from .training import L3TrainingBridge, NullTrainingBridge, TrainingSpec
from .types import ComponentRef, EvolutionLayer

if TYPE_CHECKING:
    from layerevo.core.model_config import ModelConfig
    from layerevo.core.runtime import BaseTask, RuntimeConfig
    from layerevo.evolver.agent import MetaAgent

    from .planner import CandidateProposer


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
        self.last_cost = BudgetItem()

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
        self.last_cost = BudgetItem()
        out_dir = self.scratch_root / f"round{self._round}"
        parent_cfg = RuntimeConfig.from_yaml(bundle.runtime_config_yaml)
        try:
            evolved_path = await self.meta_agent.evolve(
                current_config=parent_cfg,
                trajectories_dir=self.trajectories_dir,
                output_dir=out_dir,
            )
        except Exception as e:  # proposer failure is a recorded outcome, not a crash
            return [
                EvolutionPatch(
                    layer=layers[0] if layers else EvolutionLayer.L1_COMPONENT,
                    hypothesis=f"<proposer failed: {e}>",
                ).with_status("failed")
            ]
        finally:
            result = getattr(self.meta_agent, "last_evolve_result", None)
            if result is not None:
                self.last_cost = BudgetItem(
                    input_tokens=result.total_input_tokens,
                    output_tokens=result.total_output_tokens,
                    usd=result.total_cost_usd,
                )
        if not Path(evolved_path).exists():
            return []
        child_cfg = RuntimeConfig.from_yaml_file(Path(evolved_path))
        changeset = compute_changeset(parent_cfg.canonicalize(), child_cfg.canonicalize())
        child_yaml = child_cfg.canonicalize().to_yaml()
        if not changeset:
            if parent_cfg.canonicalize().to_yaml() == child_yaml:
                return []
            changeset = {"runtime_config_changed": True}
        organization_change = any(
            changeset.get(key)
            for key in ("tools_added", "tools_removed", "processors_added", "processors_removed",
                        "runtime_config_changed")
        ) or any(
            label != "SystemPromptProcessor"
            for label in changeset.get("processors_config_changed", ())
        )
        layer = EvolutionLayer.L2_ORGANIZATION if organization_change else EvolutionLayer.L1_COMPONENT
        family = "processor_pipeline" if layer is EvolutionLayer.L2_ORGANIZATION else "prompt_revision"
        patch = EvolutionPatch(
            layer=layer,
            operator_family=family,
            targets=(ComponentRef(kind=family, key="runtime_config"),),
            diff={"runtime_config_yaml": child_yaml, "changeset": changeset},
            hypothesis=str(changeset.get("hypothesis", "meta-agent candidate")),
        )
        return [patch]


# ── driver ───────────────────────────────────────────────────────────────────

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
    archive_root: str = ".layerevo_evolutions"


class EvolutionDriver:
    """Orchestrates Algorithm 1 against a HostProtocol."""

    def __init__(
        self,
        host: HostProtocol,
        evaluator: TaskEvaluator,
        *,
        groups: list[TaskGroup],
        select_tasks: "list[BaseTask]",
        gate_tasks: "list[BaseTask]",
        quota: BudgetQuota | None = None,
        config: EvolutionConfig | None = None,
        training_bridge: L3TrainingBridge | None = None,
        proposer: "CandidateProposer | None" = None,
    ):
        self.host = host
        self.evaluator = evaluator
        self.groups = groups
        self.select_tasks = select_tasks
        self.gate_tasks = gate_tasks
        self.config = config or EvolutionConfig()
        self.ledger = BudgetLedger(quota=quota or BudgetQuota())
        self.prober = ActiveProber(evaluator)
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
        self.outcomes: list[PatchOutcome] = []
        self._deployable_version: str | None = None
        self._deployable_score: float = 0.0
        self._root_version: str | None = None
        self._tried_actions: set[tuple[str, str]] = set()

    # ── Algorithm 1 ─────────────────────────────────────────────────────────

    async def evolve(self, *, cold_start: bool = True) -> EvolutionReport:
        t0 = time.time()
        # 1: full snapshot + archive + global ledger
        root = self.host.snapshot()
        self._root_version = root.version
        self._deployable_version = root.version
        exit_reason = "done"
        rounds = 0
        profile = None
        try:
            # 2–3: cold start on a representative small batch
            if cold_start and self.groups:
                builder = InitialProfileBuilder(self.evaluator)
                profile = await builder.build(root, self.groups, ledger=self.ledger)
                self.evidence.extend(profile.traces)
                self._deployable_score = profile.overall_mean

            planner = (
                MCTSPlanner(kappa=self.config.kappa, max_depth=self.config.search_depth)
                if self.config.planner == "mcts"
                else BeamPlanner(beam_width=self.config.beam_width, max_depth=self.config.search_depth)
            )

            # 4: while budget allows at least one full candidate build + validation
            while rounds < self.config.max_rounds and self.ledger.has_budget():
                rounds += 1
                frontier: dict[str, SearchNode] = {}
                candidates: dict[str, list[MacroAction]] = {}
                versions = [self._deployable_version]
                if self.config.allow_retained_branches:
                    versions.extend(self.host.archive.all_versions())
                for version in dict.fromkeys(v for v in versions if v):
                    entry = self.host.archive.entry(version)
                    if entry is None or not entry.retained_branch:
                        continue
                    depth = len(self.host.archive.ancestors(version))
                    if depth >= self.config.search_depth:
                        continue
                    node = SearchNode(
                        bundle=entry.bundle,
                        depth=depth,
                        remaining_usd=self.ledger.remaining_usd,
                        best_score=entry.best_score,
                        profile=profile,
                    )
                    actions = await self._candidate_actions(node)
                    if actions:
                        frontier[version] = node
                        candidates[version] = actions
                # 6: compare direct evolution / probe / extra eval / stop
                stop, reason = should_stop(self.ledger, planner_has_actions=bool(candidates))
                if stop:
                    exit_reason = reason or "no_feasible_actions"
                    break
                pick = self._choose(frontier, candidates, planner)
                if pick is None:
                    exit_reason = "no_feasible_actions"
                    break
                node, chosen = pick
                current = node.bundle
                self._tried_actions.add((current.version, self._action_signature(chosen)))
                # 8–9: execute on an isolated version with a reserved cap; record
                # all actual cost and feedback whatever the outcome
                try:
                    outcome = await self._execute(current, chosen)
                except BudgetExceededError:
                    raise  # a hard quota is a clean stop, handled below
                except Exception as e:
                    self.ledger.record_actual(
                        f"round{rounds}/error", BudgetItem(wall_seconds=time.time() - t0)
                    )
                    outcome = PatchOutcome(patch=chosen.patch or EvolutionPatch(), applied=False,
                                           cost_usd=0.0, reason=f"error: {e}")
                    outcome.reason = f"error: {e}"
                self.outcomes.append(outcome)
                # 10: update archive, evidence, surrogate estimates, search stats
                if isinstance(planner, MCTSPlanner):
                    planner.record(node, chosen, self._outcome_value(outcome))
                # 11–12: promotion gate on the independent split
                if outcome.applied and outcome.child_version:
                    await self._maybe_promote(outcome)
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
            if isinstance(self.proposer, MetaAgentProposer):
                cap = self.proposer.meta_agent.max_cost_usd
                if cap is not None:
                    self.ledger.require_capacity(BudgetItem(usd=cap))
            started = time.monotonic()
            try:
                patches = await self.proposer.propose(
                    node.bundle, caps.layers, max_candidates=self.config.beam_width + 1
                )
            finally:
                cost = getattr(self.proposer, "last_cost", BudgetItem())
                self.ledger.record_actual(
                    f"propose/{node.bundle.version}",
                    cost + BudgetItem(wall_seconds=time.monotonic() - started),
                )
            for p in patches[: self.config.beam_width + 1]:
                if p.status() != "proposed":
                    self.outcomes.append(PatchOutcome(
                        patch=p, applied=False, reason=p.hypothesis or p.status()
                    ))
                    continue
                action = MacroAction(
                        kind="evolve",
                        layer=p.layer,
                        operator_family=p.operator_family,
                        patch=p,
                        resource_cap_usd=p.resource_cap_usd,
                        label=p.patch_id,
                    )
                if (node.bundle.version, self._action_signature(action)) not in self._tried_actions:
                    actions.append(action)
        # L3 needs a *real* training bridge: the null bridge trains nothing,
        # so proposing it would only burn a round.
        if (
            self.training_bridge is not None
            and not isinstance(self.training_bridge, NullTrainingBridge)
            and caps.supports_training
        ):
            action = MacroAction(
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
            if (node.bundle.version, self._action_signature(action)) not in self._tried_actions:
                actions.append(action)
        return actions

    @staticmethod
    def _action_signature(action: MacroAction) -> str:
        patch = action.patch
        payload = {
            "kind": action.kind,
            "layer": action.layer.value if action.layer else None,
            "family": action.operator_family,
            "diff": patch.diff if patch else {},
            "artifact": patch.artifact_path if patch else "",
        }
        return json.dumps(payload, sort_keys=True, default=str)

    def _choose(
        self,
        frontier: dict[str, SearchNode],
        candidates: dict[str, list[MacroAction]],
        planner: BeamPlanner | MCTSPlanner,
    ) -> tuple[SearchNode, MacroAction] | None:
        if not candidates:
            return None
        if isinstance(planner, MCTSPlanner):
            picks = [(node, result) for version, node in frontier.items()
                     if (result := planner.select(node, candidates[version])) is not None]
            if not picks:
                return None
            node, (action, _) = max(picks, key=lambda pair: pair[1][1])
            return node, action
        root = next(iter(frontier.values()))
        root.features["frontier"] = frontier
        ranked = planner.select(root, candidates)
        return (ranked[0][0], ranked[0][1]) if ranked else None

    async def _execute(self, parent: AgentBundle, action: MacroAction) -> PatchOutcome:
        patch = action.patch or EvolutionPatch(layer=action.layer or EvolutionLayer.L1_COMPONENT)
        if action.layer is EvolutionLayer.L3_MODEL:
            return await self._execute_l3(parent, action, patch)
        # 8: validate the patch boundary first (cheap)
        contract = self.host.validate_patch(patch, parent)
        if not contract.ok:
            return PatchOutcome(patch=patch, applied=False, reason=contract.describe())
        # apply on an isolated child bundle
        child = self.host.apply_to_snapshot(parent, patch)
        if not child.patches or child.patches[-1] != patch.patch_id:
            return PatchOutcome(patch=patch, child_version=child.version, applied=False,
                                reason="candidate already exists in archive")
        # Probe on the evolution pool; screen on a disjoint selection split.
        evolve_tasks = [task for group in self.groups for task in group.tasks]
        probe = await self.prober.paired_runs(
            parent, child, evolve_tasks[: self.config.probe_tasks],
            fidelity=self.config.probe_fidelity, ledger=self.ledger,
            probe_id=patch.patch_id, split=SPLIT_EVOLVE,
        )
        self.evidence.extend(probe.traces)
        select_tasks = self.select_tasks[: self.config.probe_tasks]
        bound = getattr(self.evaluator, "cost_upper_bound", None)
        if callable(bound):
            self.ledger.require_capacity(bound(select_tasks) + bound(select_tasks))
        seeds = [7 + i for i in range(len(select_tasks))]
        parent_traces = await self.evaluator.evaluate(parent, select_tasks, split=SPLIT_SELECT, seeds=seeds)
        child_traces = await self.evaluator.evaluate(child, select_tasks, split=SPLIT_SELECT, seeds=seeds)
        select_cost = BudgetItem()
        for trace in parent_traces + child_traces:
            select_cost = select_cost + trace.cost
        if not select_cost.is_zero:
            self.ledger.record_actual(f"select/{patch.patch_id}", select_cost)
        self.evidence.extend(parent_traces + child_traces)
        deltas = [b.score - a.score for a, b in zip(parent_traces, child_traces)]
        delta = sum(deltas) / len(deltas) if deltas else 0.0
        self.host.archive.mark(child.version, best_score=(
            (self._deployable_score + delta) if deltas else None
        ))
        return PatchOutcome(
            patch=patch,
            child_version=child.version,
            applied=True,
            score_delta=delta,
            score_delta_half_width=probe.delta_half_width,
            probe_id=probe.probe_id,
            cost_usd=probe.cost.usd + select_cost.usd,
            retained=self.config.allow_retained_branches,
            reason="probed",
        )

    async def _execute_l3(self, parent: AgentBundle, action: MacroAction, patch: EvolutionPatch) -> PatchOutcome:
        spec = TrainingSpec(
            backend="lora_sft",
            base_model=parent.model_binding.get("main", ""),
            resource_cap_usd=action.resource_cap_usd,
        )
        spent_before = self.ledger.spent.usd
        result = await self.training_bridge.fit(spec, parent, ledger=self.ledger)
        uncharged = max(0.0, result.cost_usd - (self.ledger.spent.usd - spent_before))
        if uncharged:
            self.ledger.record_actual(f"train/{patch.patch_id}", BudgetItem(usd=uncharged))
        if not result.artifact_path:
            return PatchOutcome(patch=patch, applied=False, cost_usd=result.cost_usd,
                                reason="training bridge returned no artifact")
        from .training import training_patch

        l3_patch = training_patch(result, hypothesis=patch.hypothesis)
        contract = self.host.validate_patch(l3_patch, parent)
        if not contract.ok:
            return PatchOutcome(patch=l3_patch, applied=False, cost_usd=result.cost_usd,
                                reason=contract.describe())
        child = self.host.apply_to_snapshot(parent, l3_patch)
        return PatchOutcome(
            patch=l3_patch,
            child_version=child.version,
            applied=True,
            cost_usd=result.cost_usd,
            retained=True,
            reason="trained",
        )

    async def _maybe_promote(self, outcome: PatchOutcome) -> None:
        child = self.host.archive.get(outcome.child_version)
        if child is None:
            return
        lineage = self._root_version or ""
        if self.gate.checks_remaining(lineage) <= 0:
            return  # 11: validation budget must be reserved
        batch_size = min(self.config.gate_tasks, len(self.gate_tasks))
        if batch_size == 0:
            return
        offset = self.gate.checks_used(lineage) * batch_size
        gate_tasks = self.gate_tasks[offset: offset + batch_size]
        if len(gate_tasks) < batch_size:
            return
        bound = getattr(self.evaluator, "cost_upper_bound", None)
        if callable(bound):
            self.ledger.require_capacity(bound(gate_tasks) + bound(gate_tasks))
        seeds = [31 + i for i in range(len(gate_tasks))]
        incumbent = self.host.archive.get(self._deployable_version)
        if incumbent is None or not gate_tasks:
            return
        incumbent_traces = await self.evaluator.evaluate(incumbent, gate_tasks, split=SPLIT_GATE, seeds=seeds)
        traces = await self.evaluator.evaluate(child, gate_tasks, split=SPLIT_GATE, seeds=seeds)
        cost = BudgetItem()
        for trace in incumbent_traces + traces:
            cost = cost + trace.cost
        if not cost.is_zero:
            self.ledger.record_actual(f"gate/{outcome.patch.patch_id}", cost)
        self.evidence.extend(incumbent_traces)
        self.evidence.extend(traces)
        if not traces:
            return
        decision = self.gate.evaluate(
            outcome.patch,
            child,
            incumbent=incumbent,
            incumbent_mean=self._deployable_score,
            candidate_traces=traces,
            incumbent_traces=incumbent_traces,
            lineage_root=lineage or child.version,
        )
        # 12: only a passed gate updates the deployable version
        if decision.promote:
            self.host.archive.mark(child.version, deployable=True, best_score=decision.candidate)
            self.host.activate(child)
            self._deployable_version = child.version
            self._deployable_score = decision.candidate
            outcome.accepted = True
        else:
            self.host.archive.mark(child.version, retained=self.config.allow_retained_branches)

    @staticmethod
    def _outcome_value(outcome: PatchOutcome) -> float:
        if outcome.score_delta is None:
            return 0.0
        return outcome.score_delta
