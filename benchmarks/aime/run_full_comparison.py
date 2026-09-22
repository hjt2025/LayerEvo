"""Baseline, evolution, and frozen evaluation on a disjoint AIME holdout."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path

from benchmarks.aime import load_aime_tasks, make_aime_runtime
from benchmarks.aime.evolution import AIMEBatchEvaluator
from layerevo.core.events import Message
from layerevo.core.model_config import ModelConfig
from layerevo.core.runtime import RuntimeConfig
from layerevo.evolution.driver import EvolutionConfig, EvolutionDriver, MetaAgentProposer
from layerevo.evolution.evaluator import TaskGroup
from layerevo.evolution.host import LocalHost
from layerevo.evolution.ledger import BudgetItem, BudgetQuota
from layerevo.evolution.patch import EvolutionPatch
from layerevo.evolution.types import ComponentRef, EvolutionLayer
from layerevo.evolver.agent import MetaAgent
from layerevo.home import agent_home

DEFAULT_OUTPUT = Path("/tmp/layerevo-aime-full-20260922-v2")
MAX_TASK_COST = 0.20


class _AIMEMetaAgent(MetaAgent):
    prior_spec: Path | None = None

    def _render_task_brief(self, **kwargs) -> str:
        brief = super()._render_task_brief(**kwargs)
        brief += (
            "\nAIME grading is computed outside the runtime. Read `scores.json` in "
            "`trajectories_dir` for pass/fail labels; it contains no gold answers. "
            "The final test problems (21–30) are unavailable during evolution.\n"
        )
        if self.prior_spec is not None:
            brief += (
                f"\nA prior analysis of these same trajectories is at `{self.prior_spec}`. "
                "Read it first, then verify its premise: `AnthropicProvider` already "
                "replays `Message.thinking_blocks` verbatim, so do not assume the "
                "reasoning is dropped. Prefer a small prompt/config change that "
                "encourages a timely best-effort answer under the fixed cost budget. "
                "Write config.yaml, candidates.md, and the journal entry early; "
                "validate after the deliverables exist. Do not inspect the final "
                "test split.\n"
            )
        return brief


class _ScoredProposer(MetaAgentProposer):
    evidence = None

    async def propose(self, bundle, layers, *, max_candidates=4):
        traces = self.evidence or []
        if traces:
            _write(self.trajectories_dir / "scores.json", {
                "traces": [{
                    "task_id": t.task_id, "score": t.score,
                    "prediction": t.extras.get("prediction", ""),
                    "exit_reason": t.exit_reason,
                    "trajectory_ref": t.trajectory_ref,
                } for t in traces if t.split == "evolve"],
            })
        return await super().propose(bundle, layers, max_candidates=max_candidates)


class _LightPromptProposer:
    """One model-generated prompt candidate from evolution-only score evidence."""

    def __init__(self, root: Path):
        self.root = root
        self.last_cost = BudgetItem()

    async def propose(self, bundle, layers, *, max_candidates=4):
        scores = json.loads((self.root / "evolution" / "logs" / "aime_runs" / "scores.json").read_text())
        config = RuntimeConfig.from_yaml(bundle.runtime_config_yaml)
        provider = _model().main
        summary = [{"task_id": t["task_id"], "score": t["score"],
                    "exit_reason": t["exit_reason"]} for t in scores["traces"]]
        current_path = next(
            p["system_builder"]["template_path"] for p in config.processors
            if (p.get("system_builder") or {}).get("template_path")
        )
        original = Path(current_path).read_text(encoding="utf-8")
        response = await provider.complete(messages=[
            Message(role="system", content=(
                "You improve a generic math-solving agent. Return only the complete "
                "revised Jinja system prompt, with no explanation or code fence. "
                "Use only generic strategies; include no problem-specific numbers or answers. "
                "Preserve the required final line format."
            )),
            Message(role="user", content=(
                "The agent solves AIME integer-answer problems under a fixed task budget. "
                "Successful tasks must stay successful. Some harder tasks use the whole "
                "budget before producing a final answer. Revise the prompt to encourage "
                "a timely best-effort final answer while preserving mathematical rigor.\n\n"
                f"Current prompt:\n{original}\n\nEvolution-only results:\n"
                f"{json.dumps(summary, ensure_ascii=False)}"
            )),
        ], tools=[])
        self.last_cost = BudgetItem(
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            usd=(3 * response.usage.input_tokens + 15 * response.usage.output_tokens) / 1_000_000,
        )
        prompt = (response.content or "").strip()
        if prompt.startswith("```"):
            prompt = "\n".join(prompt.splitlines()[1:-1]).strip()
        if not prompt or len(prompt) > 3000 or "FINAL ANSWER:" not in prompt:
            return []
        from jinja2 import Template
        Template(prompt)
        candidate_path = self.root / "evolution_light" / "proposals" / "aime_agent_v2.j2"
        candidate_path.parent.mkdir(parents=True, exist_ok=True)
        candidate_path.write_text(prompt + "\n", encoding="utf-8")
        for processor in config.processors:
            builder = processor.get("system_builder") or {}
            if builder.get("template_path"):
                builder["template_path"] = str(candidate_path)
                break
        return [EvolutionPatch(
            layer=EvolutionLayer.L1_COMPONENT, operator_family="prompt_revision",
            targets=(ComponentRef(kind="prompt_revision", key="aime_system_prompt"),),
            diff={"runtime_config_yaml": config.to_yaml()},
            hypothesis="Encourage a checked best-effort answer within the task budget",
        )]


def _model() -> ModelConfig:
    model = ModelConfig.from_yaml_file(agent_home() / "model_config.yaml")
    model.main.max_tokens = 4096
    return model


def _host(root: Path, phase: str) -> LocalHost:
    return LocalHost(
        _model(),
        make_aime_runtime(logs_dir=str(root / phase / "logs"), max_cost_usd=MAX_TASK_COST),
        archive_root=root / phase / "archive",
    )


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _trace_record(trace) -> dict:
    return {
        "task_id": trace.task_id,
        "version": trace.parent_version,
        "score": trace.score,
        "prediction": trace.extras.get("prediction", ""),
        "exit_reason": trace.exit_reason,
        "input_tokens": trace.cost.input_tokens,
        "output_tokens": trace.cost.output_tokens,
        "usd": trace.cost.usd,
    }


async def _evaluate_holdout(root: Path, phase: str, tasks, *, frozen_version: str | None = None) -> None:
    host = _host(root, phase)
    bundle = host.snapshot() if frozen_version is None else host.restore(frozen_version)
    evaluator = AIMEBatchEvaluator(host, timeout_seconds=240, max_cost_usd=MAX_TASK_COST)
    output = root / phase / "results.json"
    data = {"phase": phase, "version": bundle.version, "tasks": [], "complete": False}
    if output.exists():
        data = json.loads(output.read_text(encoding="utf-8"))
        if data["version"] != bundle.version:
            raise ValueError("Existing results belong to another bundle version")
    finished = {row["task_id"] for row in data["tasks"]}
    for index, task in enumerate(tasks, start=1):
        if task.task_id in finished:
            continue
        trace, = await evaluator.evaluate(bundle, [task], split="test", seeds=[1000 + task.problem_id])
        data["tasks"].append(_trace_record(trace))
        _write(output, data)
        print(f"{phase} {index}/{len(tasks)} {task.task_id} score={trace.score:g} usd={trace.cost.usd:.4f}", flush=True)
    data["tasks"].sort(key=lambda row: row["task_id"])
    data["complete"] = len(data["tasks"]) == len(tasks)
    data["correct"] = sum(row["score"] for row in data["tasks"])
    data["usd"] = sum(row["usd"] for row in data["tasks"])
    _write(output, data)
    print(json.dumps({k: v for k, v in data.items() if k != "tasks"}, indent=2), flush=True)


async def _evolve(root: Path, tasks, *, retry: bool = False, light: bool = False) -> None:
    baseline = json.loads((root / "baseline" / "results.json").read_text(encoding="utf-8"))
    if not baseline.get("complete"):
        raise ValueError("Baseline must complete before evolution")
    phase = "evolution_light" if light else "evolution"
    host = _host(root, phase)
    evaluator = AIMEBatchEvaluator(
        host, timeout_seconds=240, max_cost_usd=MAX_TASK_COST,
        reservation_usd=0.40, max_concurrency=3,
    )
    if light:
        proposer = _LightPromptProposer(root)
    else:
        trajectories = root / "evolution" / "logs" / "aime_runs"
        trajectories.mkdir(parents=True, exist_ok=True)
        memo = root / "evolution" / "learnings.md"
        memo.touch(exist_ok=True)
        meta_agent = _AIMEMetaAgent(
            inner_model=_model(), memo_path=memo,
            max_cost_usd=1.50 if retry else 0.75, wall_clock_s=900 if retry else 600,
            max_steps=80 if retry else 40,
            step_deadline_reminder_step=55 if retry else 25,
            step_deadline_output_within=8,
            extra_runtime_kws={
                "read_scope_blocked_roots": (
                    root / "baseline", Path("data/slime/retool/aime-2026.jsonl").resolve(),
                ),
            },
        )
        if retry:
            prior_spec = root / "evolution" / "proposals" / "round1" / "_meta_scratch" / "PROCESSOR_SPEC.md"
            if not prior_spec.is_file():
                raise FileNotFoundError(prior_spec)
            meta_agent.prior_spec = prior_spec
        proposer = _ScoredProposer(
            meta_agent, trajectories_dir=trajectories,
            scratch_root=root / "evolution" / ("proposals_retry" if retry else "proposals"),
        )
    driver = EvolutionDriver(
        host, evaluator,
        groups=[TaskGroup(group_id="aime", tasks=tasks[8:10] + tasks[:8])],
        select_tasks=tasks[10:15],
        gate_tasks=tasks[15:20],
        quota=BudgetQuota(total_usd=12.0, total_tokens=500_000, max_actions=40),
        config=EvolutionConfig(
            max_rounds=1, planner="beam", beam_width=1,
            probe_tasks=3, gate_tasks=5, min_improvement=0.01,
            regression_tolerance=0.0,
        ),
        proposer=proposer,
    )
    if isinstance(proposer, _ScoredProposer):
        proposer.evidence = driver.evidence
    report = await driver.evolve(cold_start=not (retry or light))
    summary = {
        "root_version": report.root_version,
        "returned_version": report.returned_version,
        "exit_reason": report.exit_reason,
        "rounds": report.rounds,
        "spent": report.ledger_snapshot.get("spent"),
        "outcomes": [{
            "applied": o.applied, "accepted": o.accepted,
            "score_delta": o.score_delta, "reason": o.reason,
            "child_version": o.child_version,
        } for o in report.outcomes],
        "gate_records": [{
            "candidate_version": r.candidate_version,
            "incumbent_version": r.incumbent_version,
            "n_tasks": r.n_tasks,
            "incumbent_mean": r.incumbent_mean,
            "candidate_mean": r.candidate_mean,
            "half_width": r.half_width,
            "verdict": r.verdict,
        } for r in driver.gate.records],
    }
    summary_name = "summary_light.json" if light else ("summary_retry.json" if retry else "summary.json")
    _write(root / "evolution" / summary_name, summary)
    print(json.dumps(summary, indent=2), flush=True)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("baseline", "evolution", "evolution_light", "frozen", "frozen_light"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--retry", action="store_true", help="Reuse evolution trajectories after a failed proposal")
    args = parser.parse_args()
    tasks = load_aime_tasks()
    if len(tasks) != 30:
        raise ValueError(f"Expected 30 pinned AIME tasks; got {len(tasks)}")
    root = args.output.resolve()
    data_digest = hashlib.sha256(Path("data/slime/retool/aime-2026.jsonl").read_bytes()).hexdigest()
    manifest = root / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8"))["data_sha256"] != data_digest:
            raise ValueError("Dataset changed during comparison")
    else:
        _write(manifest, {"data_sha256": data_digest,
                          "evolution_ids": [t.task_id for t in tasks[:20]],
                          "holdout_ids": [t.task_id for t in tasks[20:]]})
    if args.phase == "baseline":
        await _evaluate_holdout(root, "baseline", tasks[20:])
    elif args.phase == "evolution":
        await _evolve(root, tasks, retry=args.retry)
    elif args.phase == "evolution_light":
        await _evolve(root, tasks, light=True)
    else:
        light = args.phase == "frozen_light"
        summary_name = "summary_light.json" if light else ("summary_retry.json" if args.retry else "summary.json")
        summary_path = root / "evolution" / summary_name
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary["exit_reason"] == "error":
            raise RuntimeError("Evolution ended in error")
        await _evaluate_holdout(root, "evolution_light" if light else "evolution", tasks[20:],
                                frozen_version=summary["returned_version"])


if __name__ == "__main__":
    asyncio.run(main())
