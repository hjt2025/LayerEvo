# Copyright 2026 LayerEvo Contributors
# SPDX-License-Identifier: MIT
"""Four-trajectory, model-authored self-reflection.

This module deliberately does *not* contain benchmark tactics.  A benchmark
adapter supplies scored trajectories in :class:`ReflectionTrace` form; the
served agent model receives exactly four of them (two successful and two
unsuccessful whenever both are available) and writes the next L1/L2/L3
candidate plan.  The host remains responsible only for capability checks,
materialising an executable candidate, paired probes, and promotion gates.

The separation matters: a hand-authored prompt change is not an evolution
result.  ``QwenSelfReflector`` records the raw model response alongside the
normalised plan so every proposed change has an auditable model origin.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


_DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
_DEFAULT_MODEL = "qwen3.5-4b"
_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)
_MAX_TRACE_CHARS = 6_000
#: A trajectory whose rendered record exceeds this is compressed by the served
#: model instead of being cut mechanically.  The compression input is bounded
#: separately, so one task's long tool output cannot dominate that call.
_COMPRESS_THRESHOLD_CHARS = 4_000
_COMPRESS_INPUT_CHARS = 12_000
_COMPRESS_MAX_CHARS = 1_800


@dataclass(frozen=True, slots=True)
class ReflectionTrace:
    """A benchmark-neutral trajectory plus its evaluator outcome.

    ``trajectory`` may hold a conversation, tool trace, or compact event log.
    The evaluator's ``score``/``passed`` fields are authoritative.

    ``ground_truth`` is optional and belongs to evolution data only: when the
    trajectory comes from the split the rules are allowed to learn from, the
    answer key turns "this run failed" into "it wrote X where the task wanted
    Y".  Held-out trajectories never carry it, and the agent never sees it -
    the dataset directory its container mounts holds inputs only.
    """

    task_id: str
    score: float
    passed: bool
    trajectory: dict[str, Any]
    task_type: str = ""
    ground_truth: dict[str, Any] | None = None

    def to_prompt_record(self) -> dict[str, Any]:
        record = {
            "task_id": self.task_id,
            "task_type": self.task_type or None,
            "evaluation": {"passed": self.passed, "score": self.score},
            "trajectory": self.trajectory,
        }
        if self.ground_truth:
            record["ground_truth"] = self.ground_truth
        return record


def select_four_traces(
    traces: Iterable[ReflectionTrace],
    *,
    seed: int | None = None,
    exclude_task_ids: Iterable[str] = (),
) -> list[ReflectionTrace]:
    """Choose exactly four outcome-balanced traces when possible.

    This function never silently increases the sample size.  Two positive and
    two negative traces are used when available; otherwise it fills from the
    remaining scored traces and raises if fewer than four are supplied.

    ``seed`` replaces score order inside each outcome group with a seeded random
    draw.  Score order is not informative inside a group -- every failure scores
    the same, so the tie-break falls through to the task id and successive
    rounds re-read the same two failures.  ``exclude_task_ids`` (usually the ids
    sampled by earlier rounds) is honoured while its group still has
    alternatives, so a long evolution line keeps meeting new evidence.
    """

    unique: dict[str, ReflectionTrace] = {}
    for trace in traces:
        unique.setdefault(str(trace.task_id), trace)
    pool = list(unique.values())
    if len(pool) < 4:
        raise ValueError(f"four trajectories are required, received {len(pool)}")

    excluded = {str(value) for value in exclude_task_ids}
    rng = random.Random(seed) if seed is not None else None

    def pick(group: list[ReflectionTrace], count: int) -> list[ReflectionTrace]:
        fresh = [t for t in group if str(t.task_id) not in excluded]
        # Previously sampled traces stay available as a last resort: reading a
        # known failure again is better than returning fewer than four examples.
        candidates = fresh if len(fresh) >= count else fresh + [t for t in group if str(t.task_id) in excluded]
        if count >= len(candidates):
            return list(candidates)
        return rng.sample(candidates, count) if rng is not None else candidates[:count]

    good = sorted((t for t in pool if t.passed), key=lambda t: (-t.score, t.task_id))
    bad = sorted((t for t in pool if not t.passed), key=lambda t: (t.score, t.task_id))
    selected = pick(good, min(2, len(good))) + pick(bad, min(2, len(bad)))
    selected = selected[:4]
    chosen = {t.task_id for t in selected}
    if len(selected) < 4:
        rest = sorted((t for t in pool if t.task_id not in chosen), key=lambda t: (-t.score, t.task_id))
        fresh = [t for t in rest if str(t.task_id) not in excluded]
        needed = 4 - len(selected)
        fill = fresh if len(fresh) >= needed else rest
        selected.extend(rng.sample(fill, needed) if rng is not None and len(fill) >= needed else fill[:needed])
    if len(selected) != 4:
        raise ValueError("unable to select exactly four trajectories")
    return selected


_LAYER_ROUTER_PROMPT = """You are the layer-routing stage of an LLM agent's
self-evolution system. Decide which single evolution boundary should be tried
next from exactly four scored agent trajectories. This protocol is
benchmark-agnostic: do not assume a dataset, tool, file format, or hidden
answer. You do not write a patch in this stage.

The four records include evaluator outcomes. A passing trace is evidence of a
habit to preserve or transfer; a failing trace is evidence of a concrete
blocker. Do not invent facts missing from the traces. Do not edit task answers
or evaluation rules. The host, not you, will validate, probe, and gate any
later candidate.

Available evolution boundaries:
* L1: content inside an existing component (prompt, tool description, skill,
  memory entry). It must not reorganize the workflow.
* L2: organization/state (processor pipeline, memory policy, tool routing,
  role topology, workflow graph). It must not change model weights.
* L3: model parameters (LoRA-SFT or GRPO) trained only on verified traces;
  specify a training plan, never pretend an adapter already exists.

Return JSON only, matching this schema exactly:
{
  "selected_layer": "L1" | "L2" | "L3" | "STOP",
  "success_pattern": "grounded in passing task ids",
  "failure_pattern": "grounded in failing task ids",
  "rationale": "why this is the smallest adequate available boundary",
  "evidence_task_ids": ["ids used for the decision"]
}

Select only a layer listed in host_capabilities, or STOP when the four traces
do not justify an intervention. Do not put prose before or after JSON.

host_capabilities:
{capabilities}

current_agent_state:
{agent_state}

four_scored_trajectories:
{traces}
"""


_LAYER_EDITOR_PROMPT = """You are the layer-specific editing stage of an LLM
agent's self-evolution system. The routing stage has selected {selected_layer}.
Use exactly the four scored trajectories below to write one narrow, executable
patch only inside that layer. This protocol is benchmark-agnostic: do not
assume a dataset, tool, file format, or hidden answer.

L1 modifies atomic component content only: a prompt, tool description, skill,
or memory entry. It must not reorganize the workflow.
L2 modifies organization/state only: a processor pipeline, memory policy,
tool routing, role topology, or workflow graph. It must not modify weights.
L3 specifies only a LoRA-SFT or GRPO training plan over verified traces; it
must not claim an adapter already exists.

Return JSON only, matching this schema exactly:
{
  "layer": "{selected_layer}",
  "operator_family": "an allowed family for that layer",
  "hypothesis": "falsifiable and cites task ids",
  "target": "existing component or capability",
  "patch": {
    "prompt_append": "required only for L1",
    "runtime_changes": {"required only for L2": "declarative change"},
    "training": {"required only for L3": "backend, verified-data rule, objective"}
  },
  "predicted_help": ["task ids"],
  "regression_risk": "short concrete risk"
}

If current_agent_state contains previous_round_feedback whose paired_probe
decision is "rejected", that prior model-authored plan is measured
counterevidence. You MUST NOT repeat it or a semantically equivalent patch.
Choose a materially different operator/target hypothesis grounded in the four
trajectories. Do not put prose before or after JSON.

host_capabilities:
{capabilities}

current_agent_state:
{agent_state}

four_scored_trajectories:
{traces}
"""


_COMPRESSION_PROMPT = """You are compressing agent trajectories for a
self-evolution system. For every trajectory below, keep in compact form: the
task instruction (verbatim when it is short), what the agent tried in order,
the exact error messages or tool outputs that determined the outcome, and the
final program when it is short. Drop filler, repeated code, and intermediate
prints. Never propose fixes, never add facts that are not present in the
trajectory, and never state a task answer the trajectory does not contain.

Return JSON only, mapping every task id below to its summary:
{"<task_id>": "<summary>", ...}
Each summary must be at most {max_chars} characters. Do not put prose before
or after JSON.

trajectories:
{traces}
"""


class ModelSelfReflector:
    """Provider-switchable model caller for the two-stage reflection loop.

    ``provider='openai'`` targets vLLM and other OpenAI-compatible servers;
    ``provider='anthropic'`` targets an Anthropic-compatible endpoint. API
    credentials are read only from the process environment unless explicitly
    injected by an embedding application, and are never written to artifacts.
    """

    def __init__(
        self,
        *,
        base_url: str = "",
        model: str = "",
        api_key: str = "",
        provider: str = "openai",
        max_tokens: int = 4096,
        temperature: float = 0.2,
        timeout: float = 120.0,
        client: Any = None,
    ) -> None:
        self.provider = provider.lower()
        # Every analysis, synthesis, compression and routing call goes through
        # this one knob: the experiments that compared rule sets were all run at
        # one temperature, and the sampling noise at that setting already
        # exceeded the effects being claimed.
        self.temperature = float(temperature)
        if self.provider not in {"openai", "anthropic"}:
            raise ValueError("provider must be 'openai' or 'anthropic'")
        if self.provider == "anthropic":
            self.base_url = base_url or os.environ.get("ANTHROPIC_BASE_URL", "")
            self.model = model or os.environ.get("ANTHROPIC_MODEL", "")
            self.api_key = api_key or os.environ.get("ANTHROPIC_AUTH_TOKEN", os.environ.get("ANTHROPIC_API_KEY", ""))
        else:
            self.base_url = base_url or os.environ.get("LAYEREVO_REFLECTION_BASE_URL", _DEFAULT_BASE_URL)
            self.model = model or os.environ.get("LAYEREVO_REFLECTION_MODEL", _DEFAULT_MODEL)
            self.api_key = api_key or os.environ.get("LAYEREVO_REFLECTION_API_KEY", "EMPTY")
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.client = client
        # Both prompts of one round serve the same four traces; compressing them
        # twice would pay twice and could give the two stages different text.
        self._compression_cache: dict[tuple[str, ...], tuple[dict[str, str], dict[str, Any]]] = {}

    def _client(self):
        if self.client is None:
            if self.provider == "anthropic":
                from anthropic import Anthropic

                self.client = Anthropic(base_url=self.base_url or None, api_key=self.api_key, timeout=self.timeout)
            else:
                from openai import OpenAI

                self.client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=self.timeout)
        return self.client

    def _build_prompt(
        self,
        traces: Iterable[ReflectionTrace],
        *,
        host_capabilities: dict[str, Any],
        current_agent_state: dict[str, Any],
        template: str,
        selected_layer: str = "",
        sampling_seed: int | None = None,
        exclude_task_ids: Iterable[str] = (),
        compress_trajectories: bool = True,
    ) -> tuple[str, list[ReflectionTrace], dict[str, Any]]:
        selected = select_four_traces(
            traces, seed=sampling_seed, exclude_task_ids=exclude_task_ids
        )
        prompt_records, compression = self._prompt_records(
            selected, enabled=compress_trajectories
        )
        # ``str.replace`` intentionally avoids interpreting JSON braces in
        # the output schema as ``str.format`` placeholders.
        prompt = template.replace(
            "{capabilities}", json.dumps(host_capabilities, ensure_ascii=False, indent=2)
        ).replace(
            "{agent_state}", json.dumps(current_agent_state, ensure_ascii=False, indent=2)
        ).replace(
            "{traces}", json.dumps(prompt_records, ensure_ascii=False, indent=2)
        )
        if selected_layer:
            prompt = prompt.replace("{selected_layer}", selected_layer)
        return prompt, selected, compression

    def _prompt_records(
        self,
        selected: list[ReflectionTrace],
        *,
        enabled: bool,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Render the four records, compressing long trajectories with the model.

        Mechanical truncation keeps a head and a tail but drops the middle,
        which is exactly where the agent's failed attempts live.  The served
        model sees the same bounded trajectory the reflector could see and says
        what mattered; if it cannot answer, the mechanical excerpt is used
        rather than inventing content.
        """

        bounded = [_bounded_prompt_record(t) for t in selected]
        meta: dict[str, Any] = {
            "enabled": enabled, "compressed_task_ids": [], "fallback_task_ids": [],
            "prompt": "", "raw_response": "", "usage": {},
        }
        if not enabled:
            return bounded, meta

        oversized = [
            (index, trace)
            for index, trace in enumerate(selected)
            if len(json.dumps(bounded[index], ensure_ascii=False)) > _COMPRESS_THRESHOLD_CHARS
        ]
        if not oversized:
            return bounded, meta

        cache_key = tuple(sorted(str(t.task_id) for _, t in oversized))
        summaries, step = self._compression_cache.get(cache_key, ({}, None))
        if step is None:
            inputs = {
                str(trace.task_id): _bounded_prompt_record(trace, _COMPRESS_INPUT_CHARS)
                for _, trace in oversized
            }
            summaries, step = self.compress_records(inputs)
            self._compression_cache[cache_key] = (summaries, step)
        meta.update(step)

        records = list(bounded)
        for index, trace in oversized:
            summary = summaries.get(str(trace.task_id))
            if summary is None:
                meta["fallback_task_ids"].append(str(trace.task_id))
                continue
            meta["compressed_task_ids"].append(str(trace.task_id))
            records[index] = {
                "task_id": trace.task_id,
                "task_type": trace.task_type or None,
                "evaluation": {"passed": trace.passed, "score": trace.score},
                "trajectory_summary": summary,
                "compression": "model",
            }
        return records, meta

    def compress_records(
        self, records: dict[str, dict[str, Any]]
    ) -> tuple[dict[str, str], dict[str, Any]]:
        """Ask the served model to compress trajectories; never invent on failure.

        Returns the summaries and the auditable call record.  Any unusable reply
        (endpoint down, prose instead of JSON, empty values) yields no summaries
        so the caller falls back to mechanical excerpts.
        """

        step: dict[str, Any] = {"prompt": "", "raw_response": "", "usage": {}}
        if not records:
            return {}, step
        prompt = _COMPRESSION_PROMPT.replace(
            "{max_chars}", str(_COMPRESS_MAX_CHARS)
        ).replace("{traces}", json.dumps(records, ensure_ascii=False, indent=2))
        step["prompt"] = prompt
        try:
            parsed, raw, response = self._ask_json(prompt)
        except Exception:
            # Compression is an optimisation of the prompt, not evidence: a
            # failed call must not abort the reflection round.
            return {}, step
        step["raw_response"] = raw
        usage = getattr(response, "usage", None)
        step["usage"] = {
            "prompt_tokens": getattr(usage, "prompt_tokens", getattr(usage, "input_tokens", None)),
            "completion_tokens": getattr(usage, "completion_tokens", getattr(usage, "output_tokens", None)),
        }
        summaries = {
            str(key): value.strip()[:_COMPRESS_MAX_CHARS]
            for key, value in parsed.items()
            if isinstance(value, str) and value.strip()
        }
        return summaries, step

    def build_router_prompt(self, traces: Iterable[ReflectionTrace], *, host_capabilities: dict[str, Any], current_agent_state: dict[str, Any], sampling_seed: int | None = None, exclude_task_ids: Iterable[str] = (), compress_trajectories: bool = True) -> tuple[str, list[ReflectionTrace], dict[str, Any]]:
        return self._build_prompt(traces, host_capabilities=host_capabilities,
                                  current_agent_state=current_agent_state, template=_LAYER_ROUTER_PROMPT,
                                  sampling_seed=sampling_seed, exclude_task_ids=exclude_task_ids,
                                  compress_trajectories=compress_trajectories)

    def build_layer_prompt(self, traces: Iterable[ReflectionTrace], *, selected_layer: str, host_capabilities: dict[str, Any], current_agent_state: dict[str, Any], sampling_seed: int | None = None, exclude_task_ids: Iterable[str] = (), compress_trajectories: bool = True) -> tuple[str, list[ReflectionTrace], dict[str, Any]]:
        return self._build_prompt(traces, host_capabilities=host_capabilities,
                                  current_agent_state=current_agent_state,
                                  template=_LAYER_EDITOR_PROMPT, selected_layer=selected_layer,
                                  sampling_seed=sampling_seed, exclude_task_ids=exclude_task_ids,
                                  compress_trajectories=compress_trajectories)

    def _ask_text(self, prompt: str) -> tuple[str, Any]:
        """One free-text reply, for stages that summarise rather than emit JSON."""

        if self.provider == "anthropic":
            response = self._client().messages.create(
                model=self.model, max_tokens=self.max_tokens,
                system="Answer with the requested text only.",
                messages=[{"role": "user", "content": prompt}],
            )
            return "".join(
                getattr(block, "text", "") for block in response.content
            ).strip(), response
        budget = self.max_tokens
        while True:
            try:
                response = self._client().chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "Answer with the requested text only."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=self.temperature,
                    max_tokens=budget,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                )
                break
            except Exception as exc:
                if 'maximum context length' not in str(exc) or budget <= 512:
                    raise
                budget //= 2
        return (response.choices[0].message.content or "").strip(), response

    def _ask_json(self, prompt: str) -> tuple[dict[str, Any], str, Any]:
        """One parseable JSON object, asking again if the reply came back broken.

        A run synthesises dozens of batches, and a served model eventually
        answers one of them with truncated or malformed JSON.  One bad reply
        used to end a run that had already spent hours on earlier batches, so it
        is retried once with a blunter instruction before the failure is raised.
        """

        try:
            return self._ask_json_once(prompt)
        except (json.JSONDecodeError, ValueError) as exc:
            retry_prompt = prompt + (
                "\n\nYour previous reply was not a single valid JSON object. Reply with the "
                "JSON object only: no prose, no markdown fences, no text after it."
            )
            try:
                return self._ask_json_once(retry_prompt)
            except (json.JSONDecodeError, ValueError):
                raise ValueError(f"reflection model returned no parseable JSON: {exc}") from exc

    def _ask_json_once(self, prompt: str) -> tuple[dict[str, Any], str, Any]:
        if self.provider == "anthropic":
            # A reasoning endpoint spends most of its budget on hidden thinking
            # tokens, and the SDK rejects a non-streaming request whose budget
            # may exceed ten minutes.  Streaming keeps long budgets usable.
            if self.max_tokens > 8192:
                with self._client().messages.stream(
                    model=self.model, max_tokens=self.max_tokens,
                    system="Reply with only the requested JSON object.",
                    messages=[{"role": "user", "content": prompt}],
                ) as stream:
                    response = stream.get_final_message()
            else:
                response = self._client().messages.create(
                    model=self.model, max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    system="Reply with only the requested JSON object.",
                    messages=[{"role": "user", "content": prompt}],
                )
            content = "".join(getattr(block, "text", "") for block in response.content).strip()
            # Some reasoning endpoints place their entire answer in a
            # ``thinking`` block and leave the text block empty.  Reflection
            # requires structured output, so consume that public model output
            # only as a fallback; normal Anthropic text responses are unchanged.
            if not content:
                content = "".join(getattr(block, "thinking", "") for block in response.content).strip()
        else:
            # A synthesis prompt can outgrow the served window; shrink the
            # output budget until it fits rather than losing the whole round.
            budget = self.max_tokens
            while True:
                try:
                    response = self._client().chat.completions.create(
                        model=self.model,
                        messages=[
                            {"role": "system", "content": "Reply with only the requested JSON object."},
                            {"role": "user", "content": prompt},
                        ],
                        temperature=self.temperature,
                        max_tokens=budget,
                        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                    )
                    break
                except Exception as exc:
                    if 'maximum context length' not in str(exc) or budget <= 512:
                        raise
                    budget //= 2
            content = (response.choices[0].message.content or "").strip()
        match = _JSON_RE.search(content)
        if match is None:
            block_types = []
            if self.provider == "anthropic":
                block_types = [getattr(block, "type", type(block).__name__) for block in response.content]
            raise ValueError(
                "reflection model did not return a JSON object; "
                f"content={content[:500]!r}, blocks={block_types}"
            )
        parsed = json.loads(match.group(0))
        if not isinstance(parsed, dict):
            raise ValueError("reflection model response is not a JSON object")
        return parsed, content, response

    @staticmethod
    def _rejected_fingerprints(state: dict[str, Any]) -> set[str]:
        """Canonical identities of model patches that a paired probe rejected."""
        feedback = state.get("previous_round_feedback", {})
        if feedback.get("paired_probe", {}).get("decision") != "rejected":
            return set()
        plans = feedback.get("previous_model_authored_plan", {})
        return {
            json.dumps(
                {"layer": item.get("layer"), "operator_family": item.get("operator_family"),
                 "target": item.get("target"), "patch": item.get("patch")},
                ensure_ascii=False, sort_keys=True,
            )
            for item in plans.get("candidates", []) if isinstance(item, dict)
        }

    @staticmethod
    def _candidate_fingerprint(candidate: dict[str, Any]) -> str:
        return json.dumps(
            {"layer": candidate.get("layer"), "operator_family": candidate.get("operator_family"),
             "target": candidate.get("target"), "patch": candidate.get("patch")},
            ensure_ascii=False, sort_keys=True,
        )

    def reflect(
        self,
        traces: Iterable[ReflectionTrace],
        *,
        host_capabilities: dict[str, Any],
        current_agent_state: dict[str, Any],
        sampling_seed: int | None = None,
        exclude_task_ids: Iterable[str] = (),
        compress_trajectories: bool = True,
    ) -> dict[str, Any]:
        self._compression_cache = {}
        excluded = sorted({str(value) for value in exclude_task_ids})
        router_prompt, selected, compression = self.build_router_prompt(
            traces,
            host_capabilities=host_capabilities,
            current_agent_state=current_agent_state,
            sampling_seed=sampling_seed,
            exclude_task_ids=excluded,
            compress_trajectories=compress_trajectories,
        )
        started = time.time()
        allowed = set(host_capabilities.get("layers", ()))
        routing, router_raw, router_response = self._ask_json(router_prompt)
        layer = routing.get("selected_layer")
        if layer == "STOP":
            plan = {"routing": routing, "candidates": []}
            editor_prompt = ""
            editor_raw = ""
            editor_response = None
        else:
            if layer not in allowed:
                raise ValueError("router selected an unavailable or malformed layer")
            editor_prompt, editor_selected, _ = self.build_layer_prompt(
                selected, selected_layer=layer, host_capabilities=host_capabilities,
                current_agent_state=current_agent_state,
                sampling_seed=sampling_seed, exclude_task_ids=(),
                compress_trajectories=compress_trajectories,
            )
            # Sampled order is not a contract; the same four traces are.
            if sorted(str(t.task_id) for t in editor_selected) != sorted(str(t.task_id) for t in selected):
                raise RuntimeError("layer editor must receive the router's exact four trajectories")
            candidate, editor_raw, editor_response = self._ask_json(editor_prompt)
            if candidate.get("layer") != layer:
                raise ValueError("layer editor changed the router's selected layer")
            attempts = [{"raw_response": editor_raw, "candidate": candidate}]
            if self._candidate_fingerprint(candidate) in self._rejected_fingerprints(current_agent_state):
                retry_prompt = editor_prompt + (
                    "\n\nSYSTEM FEEDBACK: Your immediately preceding patch is an exact patch "
                    "that paired evaluation already rejected. Do not repeat it. Return one "
                    "materially different patch in the same selected layer, JSON only."
                )
                candidate, editor_raw, editor_response = self._ask_json(retry_prompt)
                attempts.append({"raw_response": editor_raw, "candidate": candidate})
                if candidate.get("layer") != layer:
                    raise ValueError("layer editor changed the router's selected layer on retry")
                editor_prompt = retry_prompt
            if self._candidate_fingerprint(candidate) in self._rejected_fingerprints(current_agent_state):
                # A model may refuse to move away from a measured regression.
                # Record that fact and stop rather than execute the same patch.
                plan = {"routing": routing, "candidates": [], "editor_attempts": attempts,
                        "status": "duplicate_rejected"}
            else:
                plan = {"routing": routing, "candidates": [candidate], "editor_attempts": attempts}
        router_usage = getattr(router_response, "usage", None)
        editor_usage = getattr(editor_response, "usage", None) if editor_response is not None else None
        return {
            "protocol": "four_trajectory_two_prompt_v2",
            "model": self.model,
            "provider": self.provider,
            "base_url": self.base_url,
            "sample_size": 4,
            "sampled_task_ids": [t.task_id for t in selected],
            "sampled_outcomes": [{"task_id": t.task_id, "passed": t.passed, "score": t.score} for t in selected],
            "sampling": {
                "mode": "random" if sampling_seed is not None else "deterministic",
                "seed": sampling_seed,
                "excluded_task_ids": excluded,
                "exhausted": sorted(
                    str(t.task_id) for t in selected if str(t.task_id) in set(excluded)
                ),
            },
            "compression": compression,
            "router_prompt": router_prompt,
            "router_raw_response": router_raw,
            "layer_editor_prompt": editor_prompt,
            "layer_editor_raw_response": editor_raw,
            "plan": plan,
            "usage": {
                "router_prompt_tokens": getattr(router_usage, "prompt_tokens", getattr(router_usage, "input_tokens", None)),
                "router_completion_tokens": getattr(router_usage, "completion_tokens", getattr(router_usage, "output_tokens", None)),
                "editor_prompt_tokens": getattr(editor_usage, "prompt_tokens", getattr(editor_usage, "input_tokens", None)),
                "editor_completion_tokens": getattr(editor_usage, "completion_tokens", getattr(editor_usage, "output_tokens", None)),
            },
            "latency_s": time.time() - started,
        }

    async def areflect(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self.reflect, *args, **kwargs)


# Backwards-compatible public name; existing Qwen callers remain valid.
QwenSelfReflector = ModelSelfReflector


def write_reflection_artifact(path: str | Path, artifact: dict[str, Any]) -> Path:
    """Write a model-produced reflection result for audit/replay."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output


def _bounded_prompt_record(trace: ReflectionTrace, max_chars: int = _MAX_TRACE_CHARS) -> dict[str, Any]:
    """Bound one raw trace without changing the four-example protocol.

    Long tool outputs are common across benchmarks.  Giving one such trace
    almost all of the context would make the effective sample size less than
    four, so each example has the same fixed character ceiling and retains
    both its initial context and terminal feedback.
    """

    record = trace.to_prompt_record()
    rendered = json.dumps(record, ensure_ascii=False)
    if len(rendered) <= max_chars:
        return record
    reserve = max(800, max_chars // 3)
    trajectory = json.dumps(trace.trajectory, ensure_ascii=False)
    excerpt = trajectory[:reserve] + "\n...[middle trajectory events omitted]...\n" + trajectory[-reserve:]
    bounded = {
        "task_id": trace.task_id,
        "task_type": trace.task_type or None,
        "evaluation": {"passed": trace.passed, "score": trace.score},
        "trajectory_excerpt": excerpt,
        "trajectory_truncated": True,
    }
    # The answer key is small and survives bounding: it is what makes the
    # required-vs-actual contrast checkable instead of guessed.
    if trace.ground_truth:
        bounded["ground_truth"] = trace.ground_truth
    return bounded
