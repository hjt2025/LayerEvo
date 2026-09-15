"""ALFWorld evaluators.

Two layers, mirroring the other benchmark adapters:

- :class:`AlfWorldEvaluator` — maps a finished episode to an
  :class:`EvalResult` (success rate metric, paper §7).
- :class:`AlfWorldEvolutionEvaluator` — implements the evolution
  :class:`~layerevo.evolution.evaluator.TaskEvaluator` protocol: runs a
  bundle over tasks through the host, binding a fresh isolated session per
  episode so paired comparisons between versions are fair (§4.3).
"""

from __future__ import annotations

import logging

from layerevo.core.events import EvalResult
from layerevo.evolution.evaluator import register_evaluator

from .env import AlfWorldSession
from .tools import bind_session

logger = logging.getLogger(__name__)


class AlfWorldEvaluator:
    """Post-run scorer: reads the episode outcome from the bound session."""

    async def evaluate(self, task, state) -> EvalResult:  # noqa: ARG002
        from .tools import get_active_session

        session = get_active_session()
        if session is None:
            session = task.metadata.get("session")
        if session is None:
            return EvalResult(
                passed=False,
                score=0.0,
                reason="no active ALFWorld session; wrap the run in bind_session()",
                reward=0.0,
            )

        outcome = session.outcome()
        passed = bool(outcome["won"])
        return EvalResult(
            passed=passed,
            score=outcome["score"],
            reason=(
                f"{'success' if passed else 'failure'}: "
                f"steps={outcome['n_steps']} type={outcome['task_type']}"
            ),
            reward=outcome["score"],
        )


@register_evaluator("alfworld")
class AlfWorldEvolutionEvaluator:
    """TaskEvaluator over ALFWorld for the evolution driver.

    Each call runs every task under ``bundle`` through the host's run loop
    with a fresh single-game session, then overrides the trace score with
    the environment's success signal (the runtime's own EvalResult is not
    wired in — the environment is the ground truth).
    """

    def __init__(self, host, max_episode_steps: int = 40):
        """
        Args:
            host: A :class:`~layerevo.evolution.host.HostProtocol` instance
                (e.g. ``LocalHost``) that executes bundles.
            max_episode_steps: Environment-step cap per episode.
        """
        self.host = host
        self.max_episode_steps = max_episode_steps

    async def evaluate(self, bundle, tasks, *, split: str = "evolve", seeds=None):
        traces = []
        for i, task in enumerate(tasks):
            session = AlfWorldSession(task.game_file, max_episode_steps=self.max_episode_steps)
            try:
                initial_obs = session.reset()
            except Exception as e:  # env unavailable / bad game file
                logger.warning("ALFWorld reset failed for %s: %s", task.game_file, e)
                from layerevo.evolution.trace import EpisodeTrace

                traces.append(
                    EpisodeTrace(
                        trace_id=f"{bundle.version[:8]}-{i}",
                        task_id=str(task.metadata.get("task_id", i)),
                        task_source=str(task.metadata.get("task_source", "alfworld")),
                        split=split,
                        parent_version=bundle.version,
                        exit_reason="error",
                        error=f"env reset failed: {e}",
                        seed=seeds[i] if seeds else None,
                    )
                )
                continue

            # Feed the initial observation to the agent as the task text.
            task.description = initial_obs
            task.metadata = {
                **task.metadata,
                "initial_obs": initial_obs,
                "session_outcome": None,  # filled after the run
            }

            with bind_session(session):
                run_traces = await self.host.run(
                    bundle,
                    [task],
                    split=split,
                    seeds=[seeds[i]] if seeds else None,
                )

            trace = run_traces[0]
            outcome = session.outcome()
            trace.score = outcome["score"]
            trace.passed = bool(outcome["won"])
            trace.extras["env_steps"] = outcome["n_steps"]
            trace.extras["task_type"] = outcome["task_type"]
            traces.append(trace)
        return traces