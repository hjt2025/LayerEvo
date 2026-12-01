# Copyright 2026 LayerEvo Contributors
# SPDX-License-Identifier: MIT
"""LayerEvo evolution — hierarchical agent self-evolution (paper §4–§6).

Four interlocking parts:

1. **Cold start** (:mod:`.profile`) — small stratified batch builds the
   initial capability/failure/uncertainty picture (B₀).
2. **Active probing** (:mod:`.probe`) — low-budget paired runs verify
   critical modification hypotheses; VOI ranking decides which probe wins.
3. **Cross-layer path search** (:mod:`.planner`) — beam search and
   UCT-MCTS plan intervention sequences under budget; skipping layers,
   revisiting versions, and stopping are all legal moves.
4. **Independent validation** (:mod:`.gates`) — archive branches and the
   deployable lineage stay separate; promotion needs a functional contract
   plus a non-inferiority rule on a gate split.

:mod:`.host` defines the adaptation protocol; :mod:`.driver` is
Algorithm 1; :mod:`.bundle`, :mod:`.patch`, :mod:`.trace`, :mod:`.ledger`
are the data objects of §6.2 and the cost accounting of §7.5.
"""

from .bundle import AgentBundle, ArchiveEntry, BundleArchive, bundle_version_id
from .driver import (
    EvolutionConfig,
    EvolutionDriver,
    EvolutionReport,
    MetaAgentProposer,
)
from .evaluator import (
    TaskEvaluator,
    TaskGroup,
    get_evaluator,
    make_task_groups,
    register_evaluator,
    registered_evaluators,
)
from .gates import (
    ContractReport,
    GateDecision,
    PromotionGate,
    PromotionRule,
    default_contract,
)
from .host import HostProtocol, LocalHost
from .ledger import BudgetItem, BudgetLedger, BudgetQuota
from .llm_estimator import LLMValueEstimator
from .reflection import ModelSelfReflector, QwenSelfReflector, ReflectionTrace, select_four_traces, write_reflection_artifact
from .patch import EvolutionPatch, PatchOutcome
from .planner import (
    BeamPlanner,
    MacroAction,
    MCTSPlanner,
    SearchNode,
    should_stop,
    uct_score,
)
from .probe import ActiveProber, Fidelity, ProbeResult, ProbeSpec, probe_priority, voi_net
from .profile import GroupProfile, InitialProfile, InitialProfileBuilder
from .trace import (
    SPLIT_EVOLVE,
    SPLIT_GATE,
    SPLIT_TEST,
    EpisodeTrace,
    episode_trace_from_result,
)
from .training import (
    L3TrainingBridge,
    NullTrainingBridge,
    SlimeGRPOBridge,
    TrainingResult,
    TrainingSpec,
    TRLGRPOBridge,
    VerlGRPOBridge,
    select_sft_trajectories,
    training_patch,
    training_records_for_role,
)
from .types import (
    LAYER_PRIOR_WEIGHTS,
    OPERATOR_FAMILIES,
    ComponentRef,
    EvolutionLayer,
    HostCapabilities,
)

__all__ = [
    "AgentBundle",
    "ArchiveEntry",
    "BundleArchive",
    "bundle_version_id",
    "EvolutionConfig",
    "EvolutionDriver",
    "EvolutionReport",
    "MetaAgentProposer",
    "TaskEvaluator",
    "TaskGroup",
    "get_evaluator",
    "make_task_groups",
    "register_evaluator",
    "registered_evaluators",
    "ContractReport",
    "GateDecision",
    "PromotionGate",
    "PromotionRule",
    "default_contract",
    "HostProtocol",
    "LocalHost",
    "BudgetItem",
    "BudgetLedger",
    "BudgetQuota",
    "LLMValueEstimator",
    "QwenSelfReflector",
    "ModelSelfReflector",
    "ReflectionTrace",
    "select_four_traces",
    "write_reflection_artifact",
    "EvolutionPatch",
    "PatchOutcome",
    "BeamPlanner",
    "MacroAction",
    "MCTSPlanner",
    "SearchNode",
    "should_stop",
    "uct_score",
    "ActiveProber",
    "Fidelity",
    "ProbeResult",
    "ProbeSpec",
    "probe_priority",
    "voi_net",
    "GroupProfile",
    "InitialProfile",
    "InitialProfileBuilder",
    "SPLIT_EVOLVE",
    "SPLIT_GATE",
    "SPLIT_TEST",
    "EpisodeTrace",
    "episode_trace_from_result",
    "L3TrainingBridge",
    "NullTrainingBridge",
    "SlimeGRPOBridge",
    "TrainingResult",
    "TrainingSpec",
    "TRLGRPOBridge",
    "VerlGRPOBridge",
    "select_sft_trajectories",
    "training_patch",
    "training_records_for_role",
    "LAYER_PRIOR_WEIGHTS",
    "OPERATOR_FAMILIES",
    "ComponentRef",
    "EvolutionLayer",
    "HostCapabilities",
]
