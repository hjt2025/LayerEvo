# Copyright 2026 LayerEvo Contributors
# SPDX-License-Identifier: MIT
"""LLM-backed one-step value proxy for cross-layer search (paper §4.5).

A judge model scores each candidate macro-action with an *expected immediate
score delta* — the same quantity the driver measures as a paired probe delta.
This is deliberately a one-step proxy, not a claim that a 4B judge can
accurately predict the terminal value of an unexecuted multi-step branch.
MCTS replaces the proxy with the measured mean once a (state, action) has
real visits.

Endpoint defaults target a local vLLM serving ``qwen3.5-4b``; thinking is
disabled via ``chat_template_kwargs`` because a 4B reasoner burns the whole
completion budget on reasoning tokens before emitting JSON.  Any failure
(API down, non-JSON reply, out-of-range value) abstains to the same static
layer-prior heuristic the planners use without an estimator — never a
fabricated number — and is counted in ``stats``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .types import LAYER_PRIOR_WEIGHTS, EvolutionLayer

if TYPE_CHECKING:
    from .ledger import BudgetLedger
    from .planner import MacroAction, SearchNode

#: Defaults match ``vllm serve .models/Qwen3.5-4B --served-model-name qwen3.5-4b``.
_DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
_DEFAULT_MODEL = "qwen3.5-4b"

_LAYER_MEANING = {
    EvolutionLayer.L1_COMPONENT: "component content: prompts, tool descriptions, skills, memory entries",
    EvolutionLayer.L2_ORGANIZATION: "organization: processor pipeline, memory policy, tool set, roles, workflow",
    EvolutionLayer.L3_MODEL: "learnable parameters: LoRA-SFT or GRPO training",
}

_VALUE_PROMPT = """\
You are estimating the expected value of one agent-evolution action for a
search planner. Given the agent's current state and the measured history of
similar actions, estimate the expected *immediate* change in mean task score
from executing this candidate, before any future evolution actions.

Current agent state:
- best validated (deployable) score: {best_score}
- cold-start overall mean: {overall}
- weakest task groups (mean, 95% CI half-width):
{groups}
- remaining budget (USD): {budget}
- layers applied so far in this search: {history}

Candidate action:
- kind: {kind}
- layer: {layer} — {layer_meaning}
- operator family: {family}
- hypothesis: {hypothesis}
- change summary: {changes}

Measured evidence from this search (real paired deltas per operator):
{evidence}

Respond with a JSON object only — no markdown, no explanation outside JSON:
{{"expected_delta": <float -0.3..0.3>, "confidence": <float 0-1>, "reason": "<one sentence>"}}

Scoring guide for expected_delta (paired mean-score delta on the evolution pool):
- +0.10 or more: directly addresses an observed stable failure mode
- +0.03..+0.10: plausible targeted improvement
- ~0.0: neutral or unclear effect
- negative: likely regression, added friction, or wasted budget
Set confidence by how directly the measured evidence supports the hypothesis,
not by how plausible the hypothesis sounds.
"""

_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


@dataclass(slots=True)
class LLMValueEstimator:
    """Calibrated one-step Q̂ proxy scored by an OpenAI-compatible judge.

    Implements the :class:`layerevo.evolution.planner.ValueEstimator`
    protocol (sync ``estimate``); ``awarm`` pre-computes scores for a batch
    of actions off the event loop so the sync path is a cache hit.

    Args:
        base_url: OpenAI-compatible endpoint; env ``LAYEREVO_VALUE_BASE_URL``.
        model: served model name; env ``LAYEREVO_VALUE_MODEL``.
        api_key: env ``LAYEREVO_VALUE_API_KEY`` (``"EMPTY"`` for local vLLM).
        enable_thinking: send ``chat_template_kwargs.enable_thinking=false``
            (Qwen3.5 via vLLM).  ``None`` omits the parameter entirely.
        ledger: when set, judge tokens are charged like any other cost.
        client: pre-built client (tests); overrides base_url/api_key.
    """

    base_url: str = ""
    model: str = ""
    api_key: str = ""
    temperature: float = 0.0
    max_tokens: int = 512
    timeout: float = 30.0
    delta_limit: float = 0.30
    fallback_delta: float = 0.03
    enable_thinking: bool | None = False
    ledger: "BudgetLedger | None" = None
    client: Any = None
    _cache: dict[str, float] = field(default_factory=dict)
    stats: dict[str, float] = field(default_factory=dict)
    last: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.base_url = self.base_url or os.environ.get("LAYEREVO_VALUE_BASE_URL", _DEFAULT_BASE_URL)
        self.model = self.model or os.environ.get("LAYEREVO_VALUE_MODEL", _DEFAULT_MODEL)
        self.api_key = self.api_key or os.environ.get("LAYEREVO_VALUE_API_KEY", "EMPTY")
        self.stats = {"calls": 0, "errors": 0, "cache_hits": 0,
                      "prompt_tokens": 0, "completion_tokens": 0}

    # ── ValueEstimator protocol ────────────────────────────────────────────

    def estimate(self, node: "SearchNode", action: "MacroAction") -> float:
        prompt = self._prompt(node, action)
        key = hashlib.sha1(prompt.encode("utf-8")).hexdigest()
        if key in self._cache:
            self.stats["cache_hits"] += 1
            return self._cache[key]
        estimate, detail = self._ask(prompt, node)
        self.last = {"action": action.describe(), "model": self.model, **detail}
        if estimate is None:
            self.stats["errors"] += 1
            return _prior_fallback(node, action, fallback_delta=self.fallback_delta)
        value, confidence = estimate
        # Confidence is not merely logged: shrink uncertain LLM judgements
        # toward a small, calibrated prior in the same paired-delta units.
        prior = _prior_fallback(node, action, fallback_delta=self.fallback_delta)
        value = confidence * value + (1.0 - confidence) * prior
        self._cache[key] = value
        if len(self._cache) > 512:  # bound memory on long searches
            self._cache.pop(next(iter(self._cache)))
        return value

    async def awarm(self, node: "SearchNode", actions: "list[MacroAction]") -> None:
        """Pre-compute scores sequentially in a worker thread.

        Sequential keeps ledger charges single-threaded; with a local
        endpoint each call is well under a second.
        """
        for action in actions:
            if action.kind == "stop":
                continue
            prompt = self._prompt(node, action)
            key = hashlib.sha1(prompt.encode("utf-8")).hexdigest()
            if key in self._cache:
                continue
            estimate, detail = await asyncio.to_thread(self._ask, prompt, node)
            self.last = {"action": action.describe(), "model": self.model, **detail}
            if estimate is None:
                self.stats["errors"] += 1
            else:
                value, confidence = estimate
                prior = _prior_fallback(node, action, fallback_delta=self.fallback_delta)
                value = confidence * value + (1.0 - confidence) * prior
                self._cache[key] = value

    # ── prompt assembly ────────────────────────────────────────────────────

    def _prompt(self, node: "SearchNode", action: "MacroAction") -> str:
        profile = node.profile
        if profile is not None and profile.groups:
            worst = sorted(profile.groups.values(), key=lambda g: g.mean_score)[:5]
            groups = "\n".join(
                f"  - {g.group_id}: {g.mean_score:.3f} ±{g.ci_half_width:.3f}"
                f" (stable failures: {len(g.stable_failures)})"
                for g in worst
            )
            overall = f"{profile.overall_mean:.3f}"
        else:
            groups = "  - (no cold-start profile)"
            overall = "unknown"
        history = ", ".join(l.value for l in node.layer_history) or "none"
        budget = "unbounded" if node.remaining_usd is None else f"{node.remaining_usd:.2f}"
        patch = action.patch
        hypothesis = (patch.hypothesis if patch is not None else "") or "(none)"
        changes = _render_changes(patch)
        evidence = _render_evidence(node.features.get("evidence_summary"))
        return _VALUE_PROMPT.format(
            best_score="unknown" if node.best_score is None else f"{node.best_score:.3f}",
            overall=overall,
            groups=groups,
            budget=budget,
            history=history,
            kind=action.kind,
            layer=(action.layer or EvolutionLayer.L1_COMPONENT).value,
            layer_meaning=_LAYER_MEANING.get(action.layer or EvolutionLayer.L1_COMPONENT, ""),
            family=action.operator_family or "(none)",
            hypothesis=hypothesis[:600],
            changes=changes,
            evidence=evidence,
        )

    # ── judge call ─────────────────────────────────────────────────────────

    def _client(self):
        if self.client is None:
            from openai import OpenAI

            self.client = OpenAI(
                base_url=self.base_url, api_key=self.api_key, timeout=self.timeout
            )
        return self.client

    def _ask(self, prompt: str, node: "SearchNode") -> tuple[tuple[float, float] | None, dict]:
        self.stats["calls"] += 1
        t0 = time.time()
        kwargs: dict[str, Any] = dict(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a strict, calibrated value estimator for an agent-evolution "
                        "search. Reply with ONLY a JSON object."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        if self.enable_thinking is not None:
            kwargs["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": self.enable_thinking}
            }
        try:
            response = self._client().chat.completions.create(**kwargs)
        except Exception as e:  # endpoint down / timeout → abstain
            return None, {"error": f"{type(e).__name__}: {e}", "latency": time.time() - t0}
        usage = getattr(response, "usage", None)
        ptoks = getattr(usage, "prompt_tokens", 0) or 0
        ctoks = getattr(usage, "completion_tokens", 0) or 0
        self.stats["prompt_tokens"] += ptoks
        self.stats["completion_tokens"] += ctoks
        if self.ledger is not None and (ptoks or ctoks):
            from .ledger import BudgetItem

            self.ledger.charge(
                "value/judge",
                BudgetItem(input_tokens=ptoks, output_tokens=ctoks),
            )
        text = ""
        choices = getattr(response, "choices", None)
        if choices:
            text = (getattr(choices[0].message, "content", None) or "").strip()
        parsed = _parse_estimate(text, delta_limit=self.delta_limit)
        detail = {
            "raw": text[:200],
            "latency": time.time() - t0,
            "depth": node.depth,
        }
        if parsed is None:
            detail["error"] = "unparseable reply"
        return parsed, detail


def _parse_estimate(text: str, *, delta_limit: float = 0.30) -> tuple[float, float] | None:
    """Extract a bounded delta and confidence; reject malformed overclaims."""
    if not text:
        return None
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = _JSON_OBJECT_RE.search(text)
        if match is None:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    try:
        delta = float(data.get("expected_delta"))
    except (TypeError, ValueError):
        return None
    if not (-delta_limit <= delta <= delta_limit):
        return None
    try:
        confidence = float(data.get("confidence", 0.5))
    except (TypeError, ValueError):
        return None
    if confidence != confidence or not (0.0 <= confidence <= 1.0):
        return None
    return delta, confidence


def _parse_delta(text: str) -> float | None:
    """Compatibility helper returning only the validated expected delta."""
    parsed = _parse_estimate(text)
    return parsed[0] if parsed is not None else None


def _prior_fallback(
    node: "SearchNode", action: "MacroAction", *, fallback_delta: float = 0.03
) -> float:
    """Small, paired-delta-scale prior; use direct matching evidence first."""
    key = f"{(action.layer or EvolutionLayer.L1_COMPONENT).value}/{action.operator_family}"
    evidence = node.features.get("evidence_summary", {})
    slot = evidence.get(key) if isinstance(evidence, dict) else None
    if isinstance(slot, dict) and slot.get("n", 0):
        try:
            return max(-0.30, min(0.30, float(slot["mean_delta"])))
        except (KeyError, TypeError, ValueError):
            pass
    # Layer weights retain their role as an ordering preference, but are
    # rescaled to realistic observed score-delta magnitudes.
    prior = LAYER_PRIOR_WEIGHTS.get(action.layer or EvolutionLayer.L1_COMPONENT, 0.5)
    return fallback_delta * prior * (1.0 / (1.0 + node.depth))


def _render_changes(patch: Any) -> str:
    if patch is None or not getattr(patch, "diff", None):
        return "(no diff)"
    diff = patch.diff
    parts: list[str] = []
    changeset = diff.get("changeset")
    if isinstance(changeset, dict):
        for key, value in changeset.items():
            if isinstance(value, (list, dict)):
                parts.append(f"{key}: {len(value)} entr{'y' if len(value) == 1 else 'ies'}")
            else:
                parts.append(f"{key}: {str(value)[:80]}")
    for key in ("config_path",):
        if diff.get(key):
            parts.append(f"{key}: {diff[key]}")
    rendered = "; ".join(parts) or str(diff)[:300]
    return rendered[:400]


def _render_evidence(summary: Any) -> str:
    if not isinstance(summary, dict) or not summary:
        return "  - (no actions measured yet)"
    lines = []
    for key in sorted(summary):
        slot = summary[key]
        if isinstance(slot, dict):
            lines.append(
                f"  - {key}: n={slot.get('n', 0)}, "
                f"mean paired delta={slot.get('mean_delta', 0.0):+.3f}"
            )
    return "\n".join(lines) or "  - (no actions measured yet)"
