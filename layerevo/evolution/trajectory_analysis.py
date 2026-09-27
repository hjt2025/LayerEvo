# Copyright 2026 LayerEvo Contributors
# SPDX-License-Identifier: MIT
"""Per-trajectory analysis and batched rule synthesis.

The four-trajectory reflector of :mod:`layerevo.evolution.reflection` reads four
scored trajectories and writes one patch.  This protocol instead reads a whole
baseline run: every trajectory is analysed on its own by the served model --
successes for the behaviour worth repeating, failures for the concrete cause --
and a synthesiser then consumes random batches of those analyses and edits a
*rule set*.

Rules carry ids and are addressed one at a time, which is what lets a batch
contain independent edits: an edit can only touch the rule it names, the
mechanical checks in :func:`apply_edits` reject collisions and duplicates, and
the surviving rule set is what the host materialises (L1 content as prompt
text, L2 organisation as declarative steps).  Nothing here is benchmark
specific, and no stage ever sees a hidden answer or evaluator internals -- an
analysis receives the same bounded trajectory the reflector could see, plus the
evaluator's ``passed``/``score``.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from .reflection import ModelSelfReflector, ReflectionTrace, _bounded_prompt_record

#: A trajectory longer than this is compressed by the served model before it is
#: analysed, matching the reflection path's treatment of long traces.
_ANALYSIS_COMPRESS_THRESHOLD = 6_000
_ANALYSIS_INPUT_CHARS = 16_000

ANALYSIS_PROMPT = """You are the per-trajectory analysis stage of an LLM
agent's self-evolution system. Read one scored agent trajectory and report what
it teaches. This protocol is benchmark-agnostic: do not assume a dataset, tool,
file format, or hidden answer, and never state an answer the trajectory does
not contain.

Classify a failure before explaining it. A failure whose program crashed is a
"crash" and is usually shallow. A failure whose program ran to completion and
still produced the wrong result is a "wrong_answer": the agent misread what the
task required. Semantic failures are the ones worth fixing, so for them give an
explicit contrast -- what the task required, what the agent actually produced,
and the exact point where the two diverge (a range, a column, a mapping
direction, a grouping, an order, a type). Do not restate the instruction as the
cause. "incomplete" is for a run that stopped without producing an answer.

Every trajectory also supports one conservative rule for reading this class of
task correctly, phrased so another run could follow it. Prefer a rule about
understanding the task over a rule about guarding an API call.

Return JSON only, matching this schema exactly:
{
  "task_id": "the trajectory's task id",
  "outcome": "pass" | "fail",
  "failure_class": "none" | "crash" | "wrong_answer" | "incomplete",
  "summary": "what the agent did, in order, in at most three sentences",
  "required_vs_actual": "failures only: what the task required, what the agent produced, and where exactly they diverge",
  "reusable_rule": "one task-understanding rule this trajectory supports, for either outcome",
  "reusable_pattern": "for pass; empty string for fail",
  "failure_cause": "for fail; empty string for pass",
  "evidence": "the exact error text, tool output, or value mismatch this rests on"
}

Do not put prose before or after JSON.

scored trajectory:
{trajectory}
"""

SYNTHESIS_PROMPT = """You are the rule-synthesis stage of an LLM agent's
self-evolution system. You receive independently analysed trajectories from one
baseline run, the rule set that is currently active, and the host's executable
capabilities. Propose one batch of edits to the rule set: additions,
replacements, or removals.

Rules are addressed by id. Each edit names exactly one rule id and touches no
other rule, so the edits in one batch must be mutually independent, must not
contradict each other, and must not contradict the rules they leave untouched.
Propose the smallest set of rules the analyses actually support, and cite the
task ids that justify each edit. A rule that only guards a crash is worth less
than a rule that fixes a misreading of the task: prefer edits whose
required_vs_actual contrast shows what the agent systematically misunderstood,
and do not spend a batch on guards when the analyses report wrong_answer. Never invent evidence that is not in the
analyses you were given. A rule must be executable as written inside the
declared layer.

An L1 rule carries "kind": "skill" or "kind": "tool".
* A skill rule's text is prose the agent reads as instructions, and it is added
  to the prompt for every later run.
* A tool rule installs a Python helper in the execution environment: "doc" is
  the one-line usage note the agent sees, and "text" is the module body --
  valid Python, no leading indentation and no markdown fences. The host writes
  it to tools/<rule_id>.py and tells the agent it can import it after adding
  that directory to sys.path.

An L2 rule's text is not prose: it must be a JSON object in the host's
l2_policy_format, for example
{"add_step": "pre_execution_logic_check", "only_instruction_types": ["Cell-Level Manipulation"]},
so the host can execute it verbatim. A prose L2 rule is refused.

Return JSON only, matching this schema exactly:
{
  "layer": "L1" | "L2",
  "batch_task_ids": ["task ids of the analyses you used"],
  "edits": [
    {
      "op": "add" | "replace" | "remove",
      "rule_id": "existing id for replace/remove, new id for add",
      "kind": "skill" | "tool" (L1 only),
      "layer": "L1" | "L2",
      "operator_family": "an allowed family for that layer",
      "text": "the rule itself; for remove, the reason and empty text",
      "hypothesis": "falsifiable, cites task ids",
      "evidence_task_ids": ["ids from the analyses"],
      "conflicts_with": [],
      "depends_on": []
    }
  ],
  "notes": "why this batch is independent"
}

Declare the one layer this batch commits to, and keep every edit inside it: a
round iterates a single layer, and the next round decides again which layer to
touch. An edit whose conflicts_with or depends_on is non-empty is not
independent: either drop it or make it standalone before returning. Do not put
prose before or after JSON.

Each analysed trajectory carries failure_class and required_vs_actual. A rule
that only guards an API call cannot fix a "wrong_answer" failure: when the batch
is dominated by wrong_answer, encode the task understanding those runs missed
(the range, mapping, grouping or order they read wrongly) rather than another
guard.

previous_rounds lists earlier batches of this run with their measured validation
outcome. A batch whose verdict is "rejected" is counterevidence: do not repeat
it or a semantically equivalent edit, even under a new rule id. Prefer a
different mechanism, and say in the hypothesis why this one should behave
differently.

host_capabilities:
{capabilities}

active_rule_set:
{rules}

previous_rounds:
{previous_rounds}

analysed_trajectories:
{insights}
"""


#: Bumped whenever the analysis protocol changes, so a cached analysis written
#: by an older protocol is not silently reused by a newer run.  The semantic
#: classification (failure_class / required_vs_actual / reusable_rule) is
#: version 3.
ANALYSIS_VERSION = 3


@dataclass(frozen=True, slots=True)
class TrajectoryInsight:
    """One analysed trajectory, as returned by the analysis stage."""

    task_id: str
    outcome: str
    summary: str
    reusable_pattern: str = ""
    failure_cause: str = ""
    evidence: str = ""
    failure_class: str = "none"
    required_vs_actual: str = ""
    reusable_rule: str = ""

    def to_record(self) -> dict[str, Any]:
        return {
            "analysis_version": ANALYSIS_VERSION,
            "task_id": self.task_id,
            "outcome": self.outcome,
            "failure_class": self.failure_class,
            "summary": self.summary,
            "required_vs_actual": self.required_vs_actual,
            "reusable_rule": self.reusable_rule,
            "reusable_pattern": self.reusable_pattern,
            "failure_cause": self.failure_cause,
            "evidence": self.evidence,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any], fallback_task_id: str) -> "TrajectoryInsight":
        outcome = str(payload.get("outcome", "")).strip().lower()
        if outcome not in {"pass", "fail"}:
            raise ValueError(f"analysis reported an unusable outcome: {outcome!r}")
        summary = str(payload.get("summary", "")).strip()
        if not summary:
            raise ValueError("analysis is missing a summary")
        failure_class = str(payload.get("failure_class", "") or "").strip().lower()
        if failure_class not in {"none", "crash", "wrong_answer", "incomplete"}:
            failure_class = "crash" if outcome == "fail" else "none"
        return cls(
            task_id=str(payload.get("task_id") or fallback_task_id),
            outcome=outcome,
            summary=summary,
            reusable_pattern=str(payload.get("reusable_pattern", "") or "").strip(),
            failure_cause=str(payload.get("failure_cause", "") or "").strip(),
            evidence=str(payload.get("evidence", "") or "").strip(),
            failure_class=failure_class,
            required_vs_actual=str(payload.get("required_vs_actual", "") or "").strip(),
            reusable_rule=str(payload.get("reusable_rule", "") or "").strip(),
        )


def analyze_trajectory(
    reflector: ModelSelfReflector, trace: ReflectionTrace
) -> tuple[TrajectoryInsight, dict[str, Any]]:
    """Analyse one trajectory with the served model.

    Long trajectories are compressed by the model first, so a single analysis
    call still sees what mattered rather than a mechanical cut.  Returns the
    insight and the auditable call record.
    """

    record = _bounded_prompt_record(trace)
    # Threshold on the untouched trajectory: the bounded record is already
    # capped at the mechanical limit, so comparing that would never trigger.
    rendered = len(json.dumps(trace.to_prompt_record(), ensure_ascii=False))
    step: dict[str, Any] = {"prompt": "", "raw_response": "", "usage": {}, "compression": {}}
    if rendered > _ANALYSIS_COMPRESS_THRESHOLD:
        bounded = _bounded_prompt_record(trace, _ANALYSIS_INPUT_CHARS)
        try:
            summaries, compression = reflector.compress_records({str(trace.task_id): bounded})
        except Exception:
            summaries, compression = {}, {}
        step["compression"] = compression
        summary = summaries.get(str(trace.task_id))
        record = {
            "task_id": trace.task_id,
            "task_type": trace.task_type or None,
            "evaluation": {"passed": trace.passed, "score": trace.score},
            ("trajectory_summary" if summary else "trajectory_excerpt"): summary or bounded.get("trajectory_excerpt"),
            "compression": "model" if summary else "mechanical_fallback",
        }
    prompt = ANALYSIS_PROMPT.replace("{trajectory}", json.dumps(record, ensure_ascii=False, indent=2))
    step["prompt"] = prompt
    payload, raw, response = reflector._ask_json(prompt)
    step["raw_response"] = raw
    usage = getattr(response, "usage", None)
    step["usage"] = {
        "prompt_tokens": getattr(usage, "prompt_tokens", getattr(usage, "input_tokens", None)),
        "completion_tokens": getattr(usage, "completion_tokens", getattr(usage, "output_tokens", None)),
    }
    return TrajectoryInsight.from_payload(payload, str(trace.task_id)), step


async def analyze_trajectories(
    reflector: ModelSelfReflector,
    traces: Iterable[ReflectionTrace],
    *,
    concurrency: int = 8,
) -> tuple[list[TrajectoryInsight], list[dict[str, Any]]]:
    """Analyse every trace concurrently; failures are recorded, never invented."""

    pending = list(traces)
    semaphore = asyncio.Semaphore(max(1, concurrency))
    results: dict[str, tuple[TrajectoryInsight, dict[str, Any]]] = {}
    errors: list[dict[str, Any]] = []

    async def one(trace: ReflectionTrace) -> None:
        async with semaphore:
            try:
                insight, step = await asyncio.to_thread(analyze_trajectory, reflector, trace)
            except Exception as exc:
                errors.append({"task_id": str(trace.task_id), "error": f"{type(exc).__name__}: {exc}"})
                return
            results[str(trace.task_id)] = (insight, step)

    await asyncio.gather(*(one(trace) for trace in pending))
    ordered = [results[str(trace.task_id)][0] for trace in pending if str(trace.task_id) in results]
    return ordered, errors


def sample_insights(
    insights: list[dict[str, Any]], *, batch_size: int, seed: int
) -> list[dict[str, Any]]:
    """Random batch of analyses for one synthesis call.

    Sampling is seeded so a round can be reproduced, and the caller is expected
    to use a different seed per round: re-reading the same sixteen analyses is
    how a synthesised rule set stops being informed by the whole run.
    """

    pool = list(insights)
    if batch_size >= len(pool):
        rng = random.Random(seed)
        batch = list(pool)
        rng.shuffle(batch)
        return batch
    return random.Random(seed).sample(pool, batch_size)


def _is_policy_object(text: Any) -> bool:
    """True when an L2 rule's text is a host-executable policy object.

    A model may hand the object over already parsed or as a JSON string; both
    are the same rule, and ``normalise_rule_text`` stores it in one shape.
    """

    if isinstance(text, dict):
        parsed: Any = text
    else:
        try:
            parsed = json.loads(str(text))
        except (json.JSONDecodeError, TypeError):
            return False
    return isinstance(parsed, dict) and bool(parsed.get("add_step") or parsed.get("steps"))


def normalise_rule_text(text: Any) -> str:
    """Rule text as the host stores it: prose for L1, JSON for a policy dict."""

    if isinstance(text, dict):
        return json.dumps(text, ensure_ascii=False)
    return str(text).strip()


def apply_edits(
    rules: list[dict[str, Any]],
    edits: list[dict[str, Any]],
    *,
    allowed_layers: Iterable[str] = ("L1", "L2"),
    operator_families: dict[str, list[str]] | None = None,
    batch_layer: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Apply id-addressed edits, rejecting any that are not independent.

    Every rejection carries a reason so a round can report what the synthesiser
    proposed and why it was refused.  Rules the batch does not name are kept
    verbatim, which is what makes the surviving rules a cumulative rule set
    rather than a rewrite.  ``batch_layer`` locks the round to one layer: edits
    outside it are refused, because a round iterates a single layer and the next
    round decides the layer again.
    """

    allowed = {str(layer).upper() for layer in allowed_layers}
    families = operator_families or {}
    current = {str(rule["id"]): dict(rule) for rule in rules}
    original_rules = {rule_id: dict(rule) for rule_id, rule in current.items()}
    original_ids = set(current)
    rejected: list[dict[str, Any]] = []
    touched: set[str] = set()

    for edit in edits:
        rule_id = str(edit.get("rule_id", "")).strip()
        op = str(edit.get("op", "")).strip().lower()
        layer = str(edit.get("layer", "")).strip().upper()
        reason = ""
        if op not in {"add", "replace", "remove"}:
            reason = f"unknown op {op!r}"
        elif not rule_id:
            reason = "edit names no rule id"
        elif rule_id in touched:
            reason = f"another edit in this batch already touches {rule_id}"
        elif op in {"replace", "remove"} and rule_id not in current:
            reason = f"{op} names unknown rule {rule_id}"
        elif op == "add" and rule_id in original_ids:
            reason = f"add reuses the existing id {rule_id}"
        elif edit.get("conflicts_with") or edit.get("depends_on"):
            reason = "edit is declared dependent on or conflicting with another rule"
        elif (
            op == "replace"
            and rule_id in current
            and normalise_rule_text(edit.get("text", "")) == str(current[rule_id].get("text", "")).strip()
        ):
            # A replace that rewrites a rule with its own text changes nothing;
            # counting it as a fresh accepted edit would report progress that the
            # rule set never made.
            reason = f"replace leaves rule {rule_id} unchanged"
        elif layer not in allowed:
            reason = f"layer {layer!r} is not executable here"
        elif batch_layer and layer != batch_layer:
            reason = f"layer {layer!r} is outside the layer this batch committed to ({batch_layer})"
        elif families and layer in families and edit.get("operator_family") not in families[layer]:
            reason = f"operator_family {edit.get('operator_family')!r} is not executable in {layer}"
        elif layer == "L2" and not _is_policy_object(edit.get("text", "")):
            # An L2 rule the host cannot execute is worse than no rule: it would
            # look applied while the runtime ignores it.
            reason = "L2 rule text is not a JSON policy object the host can execute"
        if reason:
            rejected.append({"edit": edit, "reason": reason})
            continue

        touched.add(rule_id)
        if op == "remove":
            current.pop(rule_id, None)
        else:
            text = normalise_rule_text(edit.get("text", ""))
            if not text:
                rejected.append({"edit": edit, "reason": "edit carries no rule text"})
                touched.discard(rule_id)
                continue
            kind = str(edit.get("kind", "skill")).strip().lower() or "skill"
            if layer == "L1" and kind not in {"skill", "tool"}:
                rejected.append({"edit": edit, "reason": f"unknown L1 kind {kind!r}"})
                touched.discard(rule_id)
                continue
            if layer == "L1" and kind == "skill" and isinstance(edit.get("text"), dict):
                rejected.append({"edit": edit, "reason": "L1 skill text must be prose the agent reads"})
                touched.discard(rule_id)
                continue
            if layer == "L1" and kind == "tool":
                doc = str(edit.get("doc", "")).strip()
                if not doc:
                    rejected.append({"edit": edit, "reason": "L1 tool needs a one-line doc for the agent"})
                    touched.discard(rule_id)
                    continue
                # A tool is code the environment imports; prose here would install
                # a module that cannot run.
                if not any(token in text for token in ("def ", "import ", "class ", "=")):
                    rejected.append({"edit": edit, "reason": "L1 tool text does not look like Python"})
                    touched.discard(rule_id)
                    continue
            current[rule_id] = {
                "id": rule_id,
                "layer": layer,
                "kind": kind if layer == "L1" else "",
                "operator_family": str(edit.get("operator_family", "")).strip(),
                "doc": str(edit.get("doc", "")).strip(),
                "text": text,
                "hypothesis": str(edit.get("hypothesis", "")).strip(),
                "evidence_task_ids": [str(value) for value in edit.get("evidence_task_ids", []) or []],
            }

    # Two rules that say the same thing are not independent edits, even when
    # they arrive under different ids -- including a rule that reinstates the
    # text of one the same batch removes.
    def normalise(text: str) -> str:
        return re.sub(r"\s+", " ", str(text).strip().lower())

    dropped = {
        normalise(rule["text"]) for rule_id, rule in original_rules.items() if rule_id not in current
    }
    counts: dict[str, int] = {}
    for rule in current.values():
        key = normalise(rule["text"])
        counts[key] = counts.get(key, 0) + 1
    deduped: list[dict[str, Any]] = []
    for rule_id, rule in current.items():
        key = normalise(rule["text"])
        if rule_id not in original_ids and (key in dropped or counts[key] > 1):
            rejected.append({
                "edit": {"op": "add", "rule_id": rule_id},
                "reason": "duplicates the text of another rule in the resulting set",
            })
            continue
        deduped.append(rule)
    return deduped, rejected


def l1_rules_by_kind(rules: Iterable[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    """L1 rules of one kind; a rule without a kind is a skill."""

    return [
        rule for rule in rules
        if str(rule.get("layer", "")).upper() == "L1"
        and (str(rule.get("kind", "")).strip().lower() or "skill") == kind
    ]


def render_l1_rules(rules: Iterable[dict[str, Any]]) -> str:
    """Render L1 rules as the prose the host appends to its prompt.

    Skills are instructions the agent reads; tools are announced by the module
    the host installs, so the agent knows where to import it from.
    """

    skills = l1_rules_by_kind(rules, "skill")
    tools = l1_rules_by_kind(rules, "tool")
    if not skills and not tools:
        return ""
    lines: list[str] = []
    if skills:
        lines.append("### Accumulated skills from analysed trajectories")
        for index, rule in enumerate(skills, start=1):
            lines.append(f"{index}. {str(rule['text']).strip()}")
    if tools:
        lines.append("")
        lines.append("### Helper modules installed for this run")
        lines.append(
            "These modules are already available in the execution environment. "
            "Add /mnt/data/tools to sys.path to import them."
        )
        for index, rule in enumerate(tools, start=1):
            module = f"{rule['id']}.py"
            purpose = str(rule.get("doc", "")).strip() or "helper module"
            lines.append(
                f"{index}. /mnt/data/tools/{module} -- {purpose} "
                f"(import {str(rule['id'])} after sys.path.insert(0, '/mnt/data/tools'))"
            )
    return "\n".join(lines)


def render_l1_tools(rules: Iterable[dict[str, Any]]) -> dict[str, str]:
    """L1 tool rules as {module name: source} for the host to install."""

    return {str(rule["id"]): str(rule["text"]) for rule in l1_rules_by_kind(rules, "tool")}


def render_l2_policy(rules: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Render L2 rules as the declarative policy the host executes.

    ``steps`` is the multi-step form: each entry is one independent rule, so a
    batch that adds a step leaves the others running.
    """

    steps = []
    for rule in rules:
        if str(rule.get("layer", "")).upper() != "L2":
            continue
        text = str(rule.get("text", "")).strip()
        try:
            step = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(step, dict) and step:
            step.setdefault("id", str(rule.get("id", "")))
            steps.append(step)
    return {"steps": steps} if steps else {}


def hint_batch_size(insights: list[dict[str, Any]], batch_size: int) -> int:
    """Never ask for more analyses than exist."""

    return max(1, min(batch_size, len(insights)))


def synthesize_rules(
    reflector: ModelSelfReflector,
    insights: list[dict[str, Any]],
    rules: list[dict[str, Any]],
    *,
    host_capabilities: dict[str, Any],
    previous_rounds: list[dict[str, Any]] | None = None,
    locked_layer: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """One batched synthesis call over the sampled analyses.

    ``previous_rounds`` carries the measured outcome of earlier batches, so a
    rejected mechanism is not proposed again under a new id.  ``locked_layer``
    pins the batch to the layer its big epoch committed to, so later small
    epochs inside one big epoch iterate that layer instead of re-deciding.
    """

    prompt = SYNTHESIS_PROMPT.replace(
        "{capabilities}", json.dumps(host_capabilities, ensure_ascii=False, indent=2)
    ).replace(
        "{rules}", json.dumps(rules, ensure_ascii=False, indent=2)
    ).replace(
        "{previous_rounds}", json.dumps(previous_rounds or [], ensure_ascii=False, indent=2)
    ).replace(
        "{insights}", json.dumps(insights, ensure_ascii=False, indent=2)
    )
    if locked_layer:
        prompt += (
            f"\n\nSYSTEM CONSTRAINT: this big epoch is committed to {locked_layer}. "
            f"Every edit must be in {locked_layer}; the other layer is out of scope "
            "until the next big epoch."
        )
    step: dict[str, Any] = {"prompt": prompt, "raw_response": "", "usage": {}}
    payload, raw, response = reflector._ask_json(prompt)
    if not isinstance(payload.get("edits"), list):
        raise ValueError("synthesiser returned no edit list")
    step["raw_response"] = raw
    usage = getattr(response, "usage", None)
    step["usage"] = {
        "prompt_tokens": getattr(usage, "prompt_tokens", getattr(usage, "input_tokens", None)),
        "completion_tokens": getattr(usage, "completion_tokens", getattr(usage, "output_tokens", None)),
    }
    return payload, step


@dataclass
class RuleLedger:
    """Cumulative rule set plus the history of batches that shaped it."""

    rules: list[dict[str, Any]] = field(default_factory=list)
    batches: list[dict[str, Any]] = field(default_factory=list)

    def add_batch(
        self,
        batch: dict[str, Any],
        *,
        applied: list[dict[str, Any]],
        rejected: list[dict[str, Any]],
        sampling: dict[str, Any],
    ) -> None:
        self.batches.append({
            "batch_task_ids": batch.get("batch_task_ids", []),
            "notes": batch.get("notes", ""),
            "sampling": sampling,
            "applied": applied,
            "rejected": rejected,
        })
