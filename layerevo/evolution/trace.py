# Copyright 2026 LayerEvo Contributors
# SPDX-License-Identifier: MIT
"""EpisodeTrace — the evidence unit of evolution (paper §6.2).

An EpisodeTrace records *where a run came from and what it cost*, beyond
the raw steps that :class:`StatefulTrajectory` already captures: task
source and data split, parent version, model/environment versions, reward,
exit reason, and an itemized cost breakdown.  Evolution decisions consume
EpisodeTraces; training consumes the underlying trajectories.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from layerevo.core.runtime import RunResult
    from layerevo.core.trajectory import StatefulTrajectory

from .ledger import BudgetItem

#: Role of a task inside the data-isolation protocol (§7.3).
SPLIT_EVOLVE = "evolve"    # cold start, patch generation, probes, training
SPLIT_SELECT = "select"    # candidate screening
SPLIT_GATE = "gate"        # promotion validation (access-restricted)
SPLIT_TEST = "test"        # final frozen test — never feeds back into search


@dataclass(slots=True)
class EpisodeTrace:
    """One benchmark episode executed under a specific agent version."""

    trace_id: str
    task_id: str
    task_source: str                    # e.g. "tau2:retail", "alfworld:eval"
    split: str = SPLIT_EVOLVE           # one of SPLIT_* above
    parent_version: str = ""            # AgentBundle version id (sha256)
    score: float = 0.0                  # benchmark reward in [0, 1]
    passed: bool = False
    exit_reason: str = "done"           # done/budget_exceeded/loop_detected/error
    error: str = ""
    steps: int = 0
    model_versions: dict = field(default_factory=dict)   # role -> model id
    env_version: str = ""               # benchmark commit / data hash
    seed: int | None = None
    cost: BudgetItem = field(default_factory=BudgetItem)
    failure_tags: tuple[str, ...] = ()  # cluster labels from the profiler
    extras: dict[str, Any] = field(default_factory=dict)
    trajectory_ref: str = ""            # path or run_id of the full trajectory

    @property
    def success(self) -> bool:
        return self.passed


def episode_trace_from_result(
    result: "RunResult",
    *,
    trace_id: str,
    task_id: str,
    task_source: str,
    split: str = SPLIT_EVOLVE,
    parent_version: str = "",
    model_versions: dict | None = None,
    env_version: str = "",
    seed: int | None = None,
    trajectory_ref: str = "",
) -> EpisodeTrace:
    """Build an EpisodeTrace from a completed :class:`RunResult`.

    Costs come from the task-end accounting (tokens + usd); tool-call and
    environment-step counts are derived from the trajectory steps when
    present.
    """
    te = result.task_end
    traj: "StatefulTrajectory | None" = getattr(result, "trajectory", None)
    tool_calls = 0
    for step in getattr(traj, "steps", []) or []:
        tool_calls += len(step.observation or ())
    return EpisodeTrace(
        trace_id=trace_id,
        task_id=task_id,
        task_source=task_source,
        split=split,
        parent_version=parent_version,
        score=te.eval_result.score if te.eval_result else 0.0,
        passed=bool(te.eval_result.passed) if te.eval_result else False,
        exit_reason=te.exit_reason,
        error=te.error,
        steps=te.total_steps,
        model_versions=dict(model_versions or {}),
        env_version=env_version,
        seed=seed,
        cost=BudgetItem(
            input_tokens=te.total_input_tokens,
            output_tokens=te.total_output_tokens,
            tool_calls=tool_calls,
            usd=te.total_cost_usd,
        ),
        trajectory_ref=trajectory_ref or te.run_id,
    )
