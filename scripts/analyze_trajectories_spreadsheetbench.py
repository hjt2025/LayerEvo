#!/usr/bin/env python3
"""Analyse a baseline run's trajectories and synthesise a validated rule set.

Stage 1 analyses every baseline trajectory on its own: passing traces for the
behaviour worth repeating, failing traces for the concrete root cause.
Stage 2 samples a random batch of those analyses and asks the served model for
independent, id-addressed edits to a rule set.  Stage 3 executes that rule set
on the validation split; a round that does not clear the incumbent's validation
score is discarded, and the next round samples a different batch (at most
``--max-rounds``).  Stage 4 runs the accepted rule set once on the frozen test
half, next to a frozen baseline on the same half.

Only the analysis and synthesis stages call models here: every execution stage
goes through ``scripts/run_spreadsheetbench_agent.sh`` so runs keep its
completeness gate, kernel-service check and container cleanup.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from reflect_spreadsheetbench import HOST_CAPABILITIES, load_traces  # noqa: E402

from layerevo.evolution.trajectory_analysis import (  # noqa: E402
    ANALYSIS_VERSION,
    RuleLedger,
    TrajectoryInsight,
    analyze_trajectories,
    apply_edits,
    hint_batch_size,
    render_l1_rules,
    render_l1_tools,
    render_l2_policy,
    sample_insights,
    synthesize_rules,
)
from layerevo.evolution.reflection import ModelSelfReflector, write_reflection_artifact  # noqa: E402

REPO = Path("/home/tsinghua/LayerEvo")
DEFAULT_RUNNER = REPO / "scripts/run_spreadsheetbench_agent.sh"
DEFAULT_SPLITS = REPO / "runs/spreadsheetbench_deepseek_v3_verified/splits.json"
DEFAULT_OUTDIR = REPO / "runs/spreadsheetbench_deepseek_v3_verified/trajectory_analysis"


def _load(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write(path: Path, payload: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _metrics(eval_path: Path, task_ids: list[str]) -> dict[str, Any]:
    wanted = {str(value) for value in task_ids}
    rows = [row for row in _load(eval_path) if str(row["id"]) in wanted]
    hard = sum(int(row.get("hard_restriction", 0)) for row in rows)
    soft = sum(sum(row.get("test_case_results", [])) for row in rows)
    return {
        "tasks": len(rows),
        "hard_passes": hard,
        "soft_passes": soft,
        "hard_rate": round(hard / len(rows), 4) if rows else 0.0,
        "passed_task_ids": sorted(str(row["id"]) for row in rows if int(row.get("hard_restriction", 0))),
    }


def stage_analyze(args: argparse.Namespace, splits: dict[str, Any]) -> dict[str, Any]:
    outdir = Path(args.outdir)
    traces = load_traces(
        Path(args.conversations), Path(args.evaluation), args.max_events,
        {str(value) for value in splits["analysis"]},
    )
    if not traces:
        raise SystemExit("no baseline trajectories matched the analysis split")
    # Analysis is per trajectory and model-authored, so a re-run can reuse what
    # an earlier pass already wrote instead of paying for it twice.
    cached: dict[str, dict[str, Any]] = {}
    for path in (outdir / "analysis").glob("*.json") if (outdir / "analysis").exists() else []:
        try:
            record = _load(path)
        except json.JSONDecodeError:
            continue
        # Only analyses written by the current protocol are reusable: an older
        # one lacks the fields the synthesiser now reasons over.
        if record.get("analysis_version") != ANALYSIS_VERSION:
            continue
        cached[path.stem] = record
    reused = [trace for trace in traces if str(trace.task_id) in cached]
    pending = [trace for trace in traces if str(trace.task_id) not in cached]
    reflector = ModelSelfReflector(
        model=args.model, base_url=args.base_url, provider=args.provider, max_tokens=args.max_tokens
    )
    fresh, errors = asyncio.run(
        analyze_trajectories(reflector, pending, concurrency=args.analysis_concurrency)
    ) if pending else ([], [])
    # A served model can be briefly unavailable (a restart, a cold start).  One
    # retry of the failures keeps a whole stage from being thrown away; the gate
    # below still refuses to plan on a picture that stayed incomplete.
    for attempt in (1, 2):
        if not errors or len(fresh) >= 0.8 * len(pending):
            break
        failed_ids = {error["task_id"] for error in errors}
        failed = [trace for trace in pending if str(trace.task_id) in failed_ids]
        print(json.dumps({"stage": "analyze", "retry": attempt, "failed": len(failed)}))
        time.sleep(60)
        again, errors = asyncio.run(
            analyze_trajectories(reflector, failed, concurrency=args.analysis_concurrency)
        )
        fresh.extend(again)
    insights = [
        TrajectoryInsight.from_payload(cached[str(trace.task_id)], str(trace.task_id))
        for trace in reused if cached.get(str(trace.task_id))
    ] + fresh
    for insight in fresh:
        _write(outdir / "analysis" / f"{insight.task_id}.json", insight.to_record())
    summary = {
        "analysis_task_ids": [insight.task_id for insight in insights],
        "outcomes": {insight.task_id: insight.outcome for insight in insights},
        "insights": [insight.to_record() for insight in insights],
        "errors": errors,
        "model": args.model,
    }
    _write(outdir / "insights.json", summary)
    if not traces or len(insights) < 0.8 * len(traces):
        raise SystemExit(
            f"analysis produced {len(insights)}/{len(traces)} insights "
            f"({len(errors)} errors); refusing to plan on an empty picture"
        )
    passed = sum(1 for insight in insights if insight.outcome == "pass")
    print(json.dumps({
        "stage": "analyze",
        "reused": len(reused),
        "analysed": len(insights),
        "passed": passed,
        "failed": len(insights) - passed,
        "errors": len(errors),
        "output": str(outdir / "insights.json"),
    }, ensure_ascii=False, indent=2))
    return summary


def _small_epoch_dir(outdir: Path, big: int, small: int) -> Path:
    """One small epoch lives at epoch<big>/small<small>."""

    return outdir / f"epoch{big}" / f"small{small}"


def _usable_pool(summary: dict[str, Any]) -> bool:
    """Whether a stored analysis pool may be reused without re-running analysis.

    Only analyses written by the current protocol are usable: an older one lacks
    the fields the synthesiser reasons over.
    """

    rows = [row for row in summary.get("insights", []) if isinstance(row, dict)]
    return bool(rows) and all(row.get("analysis_version") == ANALYSIS_VERSION for row in rows)


def _previous_rounds(outdir: Path, big: int, small: int) -> list[dict[str, Any]]:
    """Measured outcome of every earlier small epoch, as counterevidence.

    Completing a big epoch does not erase its evidence: a later big epoch sees
    every batch of every earlier big epoch, so a mechanism that was measured and
    rejected is not proposed again.
    """

    history: list[dict[str, Any]] = []
    for epoch in range(1, big + 1):
        last_small = small - 1 if epoch == big else 99
        for round_number in range(1, last_small + 1):
            edits_path = _small_epoch_dir(outdir, epoch, round_number) / "edits.json"
            validation_path = _small_epoch_dir(outdir, epoch, round_number) / "validation.json"
            if not edits_path.exists():
                break
            edits = _load(edits_path)
            record: dict[str, Any] = {
            "round": f"epoch{epoch}_small{round_number}",
            "layer": edits.get("layer"),
            "proposed_edits": [
                {"op": edit.get("op"), "rule_id": edit.get("rule_id"),
                 "layer": edit.get("layer"), "text": edit.get("text")}
                for edit in edits.get("edits", [])
            ],
            "rejected_edits": [item.get("reason") for item in edits.get("rejected", [])],
        }
            if validation_path.exists():
                validation = _load(validation_path)
                record["verdict"] = validation.get("verdict")
                record["validation_hard_passes"] = validation["candidate"]["hard_passes"]
                record["incumbent_hard_passes"] = validation["incumbent"]["hard_passes"]
            history.append(record)
    return history


def stage_synthesize(
    args: argparse.Namespace, splits: dict[str, Any], *,
    big: int = 1, small: int | None = None, locked_layer: str | None = None,
) -> dict[str, Any]:
    """One small epoch: sample analyses, synthesise edits, materialise them.

    The first small epoch of a big epoch lets the model pick the layer; every
    later small epoch of that big epoch inherits it, so a big epoch iterates one
    layer and the next big epoch decides again.
    """

    small = small or args.round
    outdir = Path(args.outdir)
    summary = _load(outdir / "insights.json")
    # A round builds on the rule set that is currently deployed, so a rejected
    # batch never enters the next round's starting point.
    base_rules = _load(outdir / "rules.json") if (outdir / "rules.json").exists() else []
    batch = sample_insights(
        summary["insights"], batch_size=args.batch_size,
        seed=args.seed_base + big * 100 + small,
    )
    if not batch:
        # An empty batch still produces a well-formed "no edits" reply, so a
        # broken analysis pool used to look like an evolution that found nothing
        # to change instead of a stage that never had anything to read.
        raise SystemExit(
            f"big epoch {big} small epoch {small}: analysis pool is empty; "
            "not synthesising rules from nothing"
        )
    reflector = ModelSelfReflector(
        model=args.model, base_url=args.base_url, provider=args.provider, max_tokens=args.max_tokens
    )
    previous_rounds = _previous_rounds(outdir, big, small)
    payload, step = synthesize_rules(
        reflector, batch, base_rules,
        host_capabilities=HOST_CAPABILITIES, previous_rounds=previous_rounds,
        locked_layer=locked_layer,
    )
    declared_layer = str(payload.get("layer", "")).strip().upper() or None
    batch_layer = locked_layer or declared_layer
    rules, rejected = apply_edits(
        base_rules, payload.get("edits", []),
        allowed_layers=HOST_CAPABILITIES["layers"],
        operator_families=HOST_CAPABILITIES["operator_families"],
        batch_layer=batch_layer,
    )
    round_dir = _small_epoch_dir(outdir, big, small)
    _write(round_dir / "edits.json", {
        "big_epoch": big,
        "small_epoch": small,
        "layer": batch_layer,
        "declared_layer": declared_layer,
        "locked_layer": locked_layer,
        "batch_task_ids": payload.get("batch_task_ids", []),
        "sampled_task_ids": [item["task_id"] for item in batch],
        "notes": payload.get("notes", ""),
        "edits": payload.get("edits", []),
        "rejected": rejected,
        "call": step,
    })
    _write(round_dir / "rules.json", rules)
    # Without a validation stage the cumulative set is the live version, so it
    # is persisted here rather than only when a round is accepted.
    _write(outdir / "rules.json", rules)
    strategy = render_l1_rules(rules)
    policy = render_l2_policy(rules)
    if strategy:
        (round_dir / "strategy.md").write_text(strategy + "\n", encoding="utf-8")
    if policy:
        _write(round_dir / "policy.json", policy)
    for module_name, source in render_l1_tools(rules).items():
        tools_dir = round_dir / "tools"
        tools_dir.mkdir(parents=True, exist_ok=True)
        (tools_dir / f"{module_name}.py").write_text(source, encoding="utf-8")
    applied = len(rules) - len(base_rules)
    print(json.dumps({
        "stage": "synthesize",
        "big_epoch": big,
        "small_epoch": small,
        "batch_layer": batch_layer,
        "sampled": [item["task_id"] for item in batch],
        "edits_proposed": len(payload.get("edits", [])),
        "edits_rejected": len(rejected),
        "rules_before": len(base_rules),
        "rules_after": len(rules),
        "net_rules": applied,
        "strategy_written": bool(strategy),
        "policy_written": bool(policy),
    }, ensure_ascii=False, indent=2))
    return {"rules": rules, "rejected": rejected, "batch": payload, "layer": batch_layer}


def _write_stage_splits(outdir: Path, splits: dict[str, Any], key: str) -> Path:
    stage_splits = dict(splits)
    stage_splits["evolve"] = list(splits[key])
    stage_splits["stage_role"] = key
    path = outdir / f"{key}_splits.json"
    _write(path, stage_splits)
    return path


def _run_agent(args: argparse.Namespace, tag: str, splits_path: Path, artifacts: dict[str, Path]) -> Path:
    # The runner changes into the benchmark's inference directory, so every
    # path handed to it must be absolute.
    command = [str(args.runner.resolve()), tag]
    if artifacts.get("strategy"):
        command += ["--strategy-file", str(artifacts["strategy"].resolve())]
    if artifacts.get("policy"):
        command += ["--runtime-policy-file", str(artifacts["policy"].resolve())]
    if artifacts.get("tools"):
        command += ["--tools-dir", str(artifacts["tools"].resolve())]
    env = dict(os.environ, SPLITS=str(splits_path.resolve()))
    subprocess.run(command, env=env, check=False)
    return REPO / f".external/SpreadsheetBench/outputs/eval_react_exec_{tag}.json"


def stage_validate(
    args: argparse.Namespace, splits: dict[str, Any], *, big: int = 1, small: int | None = None,
) -> dict[str, Any]:
    small = small or args.round
    outdir = Path(args.outdir)
    round_dir = _small_epoch_dir(outdir, big, small)
    stage_splits = _write_stage_splits(outdir, splits, "validation")
    artifacts = {}
    if (round_dir / "strategy.md").exists():
        artifacts["strategy"] = round_dir / "strategy.md"
    if (round_dir / "policy.json").exists():
        artifacts["policy"] = round_dir / "policy.json"
    tag = f"v-traj-e{big}s{small}"
    eval_path = _run_agent(args, tag, stage_splits, artifacts)
    if not eval_path.exists():
        raise SystemExit(f"validation run produced no evaluation: {eval_path}")
    candidate = _metrics(eval_path, splits["validation"])
    incumbent = _metrics(Path(args.evaluation), splits["validation"])
    gained = [task_id for task_id in candidate["passed_task_ids"] if task_id not in set(incumbent["passed_task_ids"])]
    lost = [task_id for task_id in incumbent["passed_task_ids"] if task_id not in set(candidate["passed_task_ids"])]
    verdict = "accepted" if candidate["hard_passes"] - incumbent["hard_passes"] >= args.min_gain else "rejected"
    record = {
        "big_epoch": big,
        "small_epoch": small,
        "tag": tag,
        "validation_tasks": len(splits["validation"]),
        "incumbent": incumbent,
        "candidate": candidate,
        "gauged_gain": candidate["hard_passes"] - incumbent["hard_passes"],
        "min_gain": args.min_gain,
        "gained_task_ids": sorted(gained),
        "lost_task_ids": sorted(lost),
        "verdict": verdict,
    }
    _write(round_dir / "validation.json", record)
    if verdict == "accepted":
        _write(outdir / "rules.json", _load(round_dir / "rules.json"))
        _write(outdir / "accepted.json", {
            "big_epoch": big, "small_epoch": small,
            "layer": _load(round_dir / "edits.json").get("layer"),
            "rule_count": len(_load(round_dir / "rules.json")),
        })
    print(json.dumps({
        "stage": "validate",
        "big_epoch": big,
        "small_epoch": small,
        "incumbent_hard": incumbent["hard_passes"],
        "candidate_hard": candidate["hard_passes"],
        "gained": len(gained),
        "lost": len(lost),
        "verdict": verdict,
    }, ensure_ascii=False, indent=2))
    return record


def _latest_small_epoch(outdir: Path) -> Path | None:
    """The most recent small epoch, which carries the cumulative rule set."""

    candidates = sorted(
        (path.parent for path in outdir.glob("epoch*/small*/rules.json")),
        key=lambda path: (int(path.parent.name[5:]), int(path.name[5:])),
    )
    return candidates[-1] if candidates else None


def stage_test(args: argparse.Namespace, splits: dict[str, Any]) -> dict[str, Any]:
    """Run the frozen baseline and the final version on the held-out half."""

    outdir = Path(args.outdir)
    final_round = _latest_small_epoch(outdir)
    stage_splits = _write_stage_splits(outdir, splits, "test")
    baseline_eval = REPO / f".external/SpreadsheetBench/outputs/eval_react_exec_{args.tag_prefix}frozen-base.json"
    if not baseline_eval.exists():
        baseline_eval = _run_agent(args, f"{args.tag_prefix}frozen-base", stage_splits, {})
    reference = _metrics(baseline_eval, splits["test"])
    result: dict[str, Any] = {"baseline": reference}
    if final_round is not None:
        round_dir = final_round
        artifacts = {}
        if (round_dir / "strategy.md").exists():
            artifacts["strategy"] = round_dir / "strategy.md"
        if (round_dir / "policy.json").exists():
            artifacts["policy"] = round_dir / "policy.json"
        if (round_dir / "tools").is_dir():
            artifacts["tools"] = round_dir / "tools"
        candidate_eval = _run_agent(args, f"{args.tag_prefix}frozen-candidate", stage_splits, artifacts)
        result["candidate"] = _metrics(candidate_eval, splits["test"])
        result["final_epoch"] = str(round_dir.relative_to(outdir))
    else:
        result["candidate"] = None
        result["note"] = "no rules were synthesised; the test half only ran the frozen baseline"
    _write(outdir / "test_result.json", result)
    print(json.dumps({"stage": "test", **result}, ensure_ascii=False, indent=2))
    return result


def stage_epochs(args: argparse.Namespace, splits: dict[str, Any]) -> None:
    """The whole run: big epochs, each with up to ``max_rounds`` small epochs.

    A big epoch commits to one layer (chosen by its first small epoch) and its
    small epochs iterate that layer; the next big epoch decides the layer again.
    An accepted rule set carries forward, so big epochs stack evidence instead
    of starting over.
    """

    outdir = Path(args.outdir)
    # A reused pool has to clear the same bar a fresh one does.  Trusting the
    # file's existence let a pool of nothing but failed analyses (a server
    # restart during the analysis stage) plan three big epochs that proposed no
    # rules, which reads as an evolution that learned nothing.
    pool = _load(outdir / "insights.json") if (outdir / "insights.json").exists() else None
    if not pool or not _usable_pool(pool):
        if pool is not None:
            print(json.dumps({"stage": "analyze", "note": "reusing no stale pool"}))
        stage_analyze(args, splits)
    accepted: list[dict[str, Any]] = []
    ledger = RuleLedger(rules=_load(outdir / "rules.json") if (outdir / "rules.json").exists() else [])
    for big in range(1, args.max_big_epochs + 1):
        locked_layer: str | None = None
        for small in range(1, args.max_rounds + 1):
            outcome = stage_synthesize(args, splits, big=big, small=small, locked_layer=locked_layer)
            if locked_layer is None and outcome["layer"]:
                locked_layer = outcome["layer"]
                print(f"big epoch {big} commits to {locked_layer}")
            ledger.add_batch(
                outcome["batch"], applied=outcome["rules"], rejected=outcome["rejected"],
                sampling={"big_epoch": big, "small_epoch": small,
                          "batch_size": hint_batch_size(_load(outdir / "insights.json")["insights"], args.batch_size),
                          "seed": args.seed_base + big * 100 + small},
            )
            ledger.rules = _load(outdir / "rules.json") if (outdir / "rules.json").exists() else ledger.rules
            _write(outdir / "rule_ledger.json", {"rules": ledger.rules, "batches": ledger.batches})
            if not outcome["rules"]:
                print(f"big epoch {big} small epoch {small}: no executable rules; next small epoch")
                continue
            accepted.append({
                "big_epoch": big, "small_epoch": small, "layer": locked_layer,
                "rule_count": len(outcome["rules"]),
            })
            print(f"big epoch {big} small epoch {small}: {len(outcome['rules'])} rules live")
        print(f"big epoch {big} closed with {len(ledger.rules)} rules")
    _write(outdir / "accepted_epochs.json", accepted)
    if args.test_at_end:
        stage_test(args, splits)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("analyze", "synthesize", "validate", "test", "epochs"), required=True)
    parser.add_argument("--round", type=int, default=1, help="small epoch index for single-stage calls")
    parser.add_argument("--big-epoch", type=int, default=1, help="big epoch index for single-stage calls")
    parser.add_argument("--max-rounds", type=int, default=3, help="small epochs per big epoch")
    parser.add_argument("--max-big-epochs", type=int, default=3)
    parser.add_argument("--test-at-end", action="store_true",
                        help="after the last big epoch, run the frozen test half")
    parser.add_argument("--tag-prefix", default="v-",
                        help="run-tag prefix for the frozen test runs; two lines sharing "
                             "a tag would make the runner resume the other line's log")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--min-gain", type=int, default=1,
                        help="validation hard-pass gain over the incumbent required to accept a round")
    parser.add_argument("--seed-base", type=int, default=1000,
                        help="round r samples with seed seed_base + r, so rounds see different analyses")
    parser.add_argument("--conversations", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--runner", type=Path, default=DEFAULT_RUNNER)
    parser.add_argument("--model", default="DeepSeek-V4.1-Flash")
    parser.add_argument("--base-url", default="https://llmapi.paratera.com")
    parser.add_argument("--provider", choices=("openai", "anthropic"), default="anthropic")
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--max-events", type=int, default=10)
    parser.add_argument("--analysis-concurrency", type=int, default=8)
    args = parser.parse_args()

    splits = _load(args.splits)
    if args.stage == "analyze":
        stage_analyze(args, splits)
    elif args.stage == "synthesize":
        stage_synthesize(args, splits, big=args.big_epoch)
    elif args.stage == "validate":
        stage_validate(args, splits, big=args.big_epoch)
    elif args.stage == "test":
        stage_test(args, splits)
    else:
        stage_epochs(args, splits)


if __name__ == "__main__":
    main()
