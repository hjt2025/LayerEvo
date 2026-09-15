"""WebShop evaluators.

Same two layers as the ALFWorld adapter:

- :class:`WebShopEvaluator` — maps a finished episode to an
  :class:`EvalResult` using WebShop's official reward (paper §7).
- :class:`WebShopEvolutionEvaluator` — implements the evolution
  :class:`~layerevo.evolution.evaluator.TaskEvaluator` protocol with
  session-pinned paired runs (§4.3).
"""

from __future__ import annotations

import logging

from layerevo.core.events import EvalResult
from layerevo.evolution.evaluator import register_evaluator

from .env import WebShopSession
from .tools import bind_session

logger = logging.getLogger(__name__)


class WebShopEvaluator:
    """Post-run scorer: reads the episode outcome from the bound session."""

    async def evaluate(self, task, state) -> EvalResult:  # noqa: ARG002
        from .tools import get_active_session

        session = get_active_session()
        if session is None:
            return EvalResult(
                passed=False,
                score=0.0,
                reason="no active WebShop session; wrap the run in bind_session()",
                reward=0.0,
            )

        outcome = session.outcome()
        passed = bool(outcome["won"])
        return EvalResult(
            passed=passed,
            score=outcome["score"],
            reason=(
                f"reward={outcome['reward']:.3f} steps={outcome['n_steps']} "
                f"session={outcome['session_id']}"
            ),
            reward=outcome["score"],
        )


@register_evaluator("webshop")
class WebShopEvolutionEvaluator:
    """TaskEvaluator over WebShop for the evolution driver.

    Every task is pinned to its ``session_id``, so the same environment
    state replays under every candidate version — paired comparisons are
    exact rather than sampled.
    """

    def __init__(self, host, max_episode_steps: int = 15):
        """
        Args:
            host: A :class:`~layerevo.evolution.host.HostProtocol` instance
                (e.g. ``LocalHost``) that executes bundles.
            max_episode_steps: Environment-step cap per episode (searches +
                clicks).
        """
        self.host = host
        self.max_episode_steps = max_episode_steps

    async def evaluate(self, bundle, tasks, *, split: str = "evolve", seeds=None):
        traces = []
        for i, task in enumerate(tasks):
            session = WebShopSession(task.session_id, max_episode_steps=self.max_episode_steps)
            try:
                initial_obs = session.reset()
            except Exception as e:  # webshop / gym not installed, bad session
                logger.warning("WebShop reset failed for %s: %s", task.session_id, e)
                from layerevo.evolution.trace import EpisodeTrace

                traces.append(
                    EpisodeTrace(
                        trace_id=f"{bundle.version[:8]}-{i}",
                        task_id=str(task.metadata.get("task_id", i)),
                        task_source=str(task.metadata.get("task_source", "webshop")),
                        split=split,
                        parent_version=bundle.version,
                        exit_reason="error",
                        error=f"env reset failed: {e}",
                        seed=seeds[i] if seeds else None,
                    )
                )
                continue

            task.bind_observation(initial_obs, instruction=session.instruction)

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
            trace.extras["reward"] = outcome["reward"]
            traces.append(trace)
        return traces