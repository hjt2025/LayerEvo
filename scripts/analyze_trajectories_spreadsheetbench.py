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
import hashlib
import asyncio
import json
import time
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from reflect_spreadsheetbench import (  # noqa: E402
    HOST_CAPABILITIES,
    load_traces,
    make_ground_truth_reader,
)

from layerevo.evolution.trajectory_analysis import (  # noqa: E402
    ANALYSIS_VERSION,
    RuleLedger,
    TrajectoryInsight,
    analyze_trajectories,
    route_layer,
    summarise_pool,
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
        ground_truth=_ground_truth_reader(args),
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
    reflector = _reflector(args)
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


def _ground_truth_reader(args: argparse.Namespace):
    """The answer key for the evolution split, when the host keeps one.

    The analysis stage may use it because the trajectories it reads come from
    the split the rules are allowed to learn from; the agent never can, because
    the answer files live outside the directory its container mounts.
    """

    root = Path(args.ground_truth_root) if args.ground_truth_root else None
    if root is None or not root.is_dir():
        return None
    dataset_path = Path(args.ground_truth_dataset) if args.ground_truth_dataset else root.parent / root.name.removesuffix("_gt")
    if not (dataset_path / "dataset.json").exists():
        return None
    return make_ground_truth_reader(
        dataset_path, root, tuple(args.ground_truth_name.split(",")),
    )


def _router_pool(outdir: Path) -> list[dict[str, Any]]:
    """Everything this run has analysed, as the router's evidence.

    Epoch 1 has the frozen baseline pool; later epochs also have the analyses of
    whatever the rolls produced, and those describe the policy under
    construction, so they win when a task appears twice.
    """

    merged: dict[str, dict[str, Any]] = {}
    base = outdir / "insights.json"
    if base.exists():
        for row in _load(base).get("insights", []):
            merged[str(row.get("task_id"))] = row
    for path in sorted(outdir.glob("epoch*/pool/insights.json")):
        # A roll taken before an epoch describes the policy as it stands now, so
        # it supersedes the frozen baseline pool.
        for row in _load(path).get("insights", []):
            merged[str(row.get("task_id"))] = row
    for path in sorted(outdir.glob("epoch*/batch*/analysis/*.json")):
        try:
            row = _load(path)
        except json.JSONDecodeError:
            continue
        merged[str(row.get("task_id"))] = row
    return list(merged.values())


def _global_summary(args: argparse.Namespace, outdir: Path,
                    insights: list[dict[str, Any]]) -> str:
    """One picture of the pool, cached until the pool's contents change."""

    key = hashlib.sha1(
        ",".join(sorted(str(row.get("task_id")) for row in insights)).encode()
    ).hexdigest()[:12]
    path = outdir / "global_summary.json"
    if path.exists():
        cached = _load(path)
        if cached.get("pool_key") == key and cached.get("summary"):
            return cached["summary"]
    reflector = _reflector(args)
    summary, step = summarise_pool(reflector, insights)
    _write(path, {"pool_key": key, "summary": summary, "call": step})
    print(json.dumps({"stage": "global-summary", "pool_key": key,
                      "analysed": len(insights), "chars": len(summary)},
                     ensure_ascii=False))
    return summary


def _route_epoch(args: argparse.Namespace, outdir: Path, epoch: int,
                 rules: list[dict[str, Any]]) -> str:
    """The layer this epoch commits to, chosen from the global picture."""

    insights = _router_pool(outdir)
    if not insights:
        raise SystemExit("no analyses available to route on")
    summary = _global_summary(args, outdir, insights)
    reflector = _reflector(args)
    layer, step = route_layer(
        reflector, global_summary=summary,
        host_capabilities=HOST_CAPABILITIES, rules=rules,
    )
    _write(outdir / f"epoch{epoch}" / "router.json", step)
    print(json.dumps({"stage": "route", "epoch": epoch, "layer": layer,
                      "rationale": step.get("rationale", "")}, ensure_ascii=False, indent=2))
    return layer


def _roll_epoch(args: argparse.Namespace, splits: dict[str, Any], epoch: int,
                outdir: Path) -> list[dict[str, Any]]:
    """Run the agent under the current rules on the whole evolution split.

    Taken once, before the epoch's routing decision: the router and every batch
    of that epoch then look at trajectories the current policy actually
    produced, and the evidence stays fixed inside the epoch so the batches
    iterate one picture instead of chasing a moving one.
    """

    pool_dir = outdir / f"epoch{epoch}" / "pool"
    existing = pool_dir / "insights.json"
    if existing.exists() and _usable_pool(_load(existing)):
        # A resumed run reuses the roll it already took instead of paying for
        # the same 200 trajectories twice.
        print(json.dumps({"stage": "roll", "epoch": epoch, "reused": str(existing)},
                         ensure_ascii=False))
        return _load(existing)["insights"]
    stage_splits = _write_stage_splits(outdir, splits, "analysis")
    tag = f"{args.tag_prefix}roll-e{epoch}"
    conversations = _conversation_log(tag)
    eval_path = _run_agent(args, tag, stage_splits, _current_artifacts(outdir))
    if not conversations.exists() or not eval_path.exists():
        # A roll the runner refused to score (an incomplete pool, a kernel
        # outage) must not throw away the epochs behind it: fall back to the
        # newest pool the run already has and keep going.
        fallback = outdir / "insights.json"
        if fallback.exists():
            print(json.dumps({"stage": "roll", "epoch": epoch, "failed": str(eval_path),
                              "fallback": str(fallback)}, ensure_ascii=False))
            return _load(fallback)["insights"]
        raise SystemExit(
            f"roll {tag} produced no evaluation and no pool to fall back on: {eval_path}"
        )
    stage_analyze(
        argparse.Namespace(**{**vars(args), "conversations": conversations,
                              "evaluation": eval_path, "outdir": pool_dir}),
        splits,
    )
    pool = _load(pool_dir / "insights.json")
    passed = sum(1 for row in pool["insights"] if row.get("outcome") == "pass")
    print(json.dumps({
        "stage": "roll", "epoch": epoch, "tag": tag,
        "analysed": len(pool["insights"]), "passed": passed,
        "pool": str(pool_dir),
    }, ensure_ascii=False, indent=2))
    return pool["insights"]


def _batch_dir(outdir: Path, epoch: int, batch: int) -> Path:
    """Where one batch's artifacts live: ``epoch<E>/batch<B>``.

    Runs written before the terminology change kept them in ``epoch<E>/small<B>``
    and those are still read, so an old outdir stays resumable and analysable.
    """

    current = outdir / f"epoch{epoch}" / f"batch{batch}"
    legacy = outdir / f"epoch{epoch}" / f"small{batch}"
    return legacy if legacy.exists() and not current.exists() else current


def _next_batch_index(outdir: Path, epoch: int) -> int:
    """The first batch number this epoch has not written yet."""

    numbers = []
    for pattern in ("batch*", "small*"):
        for path in (outdir / f"epoch{epoch}").glob(pattern):
            suffix = path.name[5:]
            if suffix.isdigit():
                numbers.append(int(suffix))
    return max(numbers, default=0) + 1


def _read_sampled(outdir: Path, epoch: int) -> set[str]:
    """Analyses the batches of one epoch have already read."""

    used: set[str] = set()
    for pattern in ("batch*/edits.json", "small*/edits.json"):
        for path in sorted((outdir / f"epoch{epoch}").glob(pattern)):
            try:
                payload = _load(path)
            except json.JSONDecodeError:
                continue
            used.update(str(task_id) for task_id in payload.get("sampled_task_ids", []))
    return used


def _usable_pool(summary: dict[str, Any]) -> bool:
    """Whether a stored analysis pool may be reused without re-running analysis.

    Only analyses written by the current protocol are usable: an older one lacks
    the fields the synthesiser reasons over.
    """

    rows = [row for row in summary.get("insights", []) if isinstance(row, dict)]
    return bool(rows) and all(row.get("analysis_version") == ANALYSIS_VERSION for row in rows)


def _previous_batches(outdir: Path, epoch: int, batch: int) -> list[dict[str, Any]]:
    """Measured outcome of every earlier batch, as counterevidence.

    Completing an epoch does not erase its evidence: a later epoch sees every
    batch of every earlier epoch, so a mechanism that was measured and rejected
    is not proposed again.
    """

    history: list[dict[str, Any]] = []
    for earlier_epoch in range(1, epoch + 1):
        last_batch = batch - 1 if earlier_epoch == epoch else 99
        for earlier_batch in range(1, last_batch + 1):
            round_dir = _batch_dir(outdir, earlier_epoch, earlier_batch)
            edits_path = round_dir / "edits.json"
            validation_path = round_dir / "validation.json"
            if not edits_path.exists():
                break
            edits = _load(edits_path)
            record: dict[str, Any] = {
                "batch": f"epoch{earlier_epoch}_batch{earlier_batch}",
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
    epoch: int = 1, batch: int | None = None, locked_layer: str | None = None,
    exclude: set[str] | None = None, insights: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """One batch: sample analyses, synthesise edits, materialise them.

    The first batch of an epoch lets the model pick the layer; every later batch
    of that epoch inherits it, so an epoch iterates one layer and the next epoch
    decides again.
    """

    batch = batch or args.batch
    outdir = Path(args.outdir)
    # An epoch may carry its own pool (a roll taken before its routing); the
    # run-wide pool is the fallback.
    epoch_pool = outdir / f"epoch{epoch}" / "pool" / "insights.json"
    pool_path = epoch_pool if epoch_pool.exists() else outdir / "insights.json"
    summary = _load(pool_path) if pool_path.exists() else {"insights": []}
    # A batch builds on the rule set that is currently deployed, so a rejected
    # batch never enters the next batch's starting point.
    base_rules = _load(outdir / "rules.json") if (outdir / "rules.json").exists() else []
    if insights is not None:
        # A batch that rolled its own trajectories analyses exactly those; there
        # is no pool to sample from and nothing to exclude.
        sample = list(insights)
    else:
        sample = sample_insights(
            summary["insights"], batch_size=args.batch_size,
            seed=args.seed_base + args.roll * 10000 + epoch * 100 + batch, exclude=exclude,
        )
    if not sample:
        # An empty sample still produces a well-formed "no edits" reply, so a
        # broken analysis pool used to look like an evolution that found nothing
        # to change instead of a stage that never had anything to read.
        raise SystemExit(
            f"epoch {epoch} batch {batch}: analysis pool is empty; "
            "not synthesising rules from nothing"
        )
    reflector = _reflector(args)
    previous_batches = _previous_batches(outdir, epoch, batch)
    try:
        payload, step = synthesize_rules(
            reflector, sample, base_rules,
            host_capabilities=HOST_CAPABILITIES, previous_batches=previous_batches,
            locked_layer=locked_layer,
        )
    except ValueError as exc:
        # A served model eventually answers a batch with something unparseable
        # even after the retry.  Recording it as a batch that proposed nothing
        # keeps a long run alive instead of discarding the epochs behind it.
        print(json.dumps({"stage": "synthesize", "epoch": epoch, "batch": batch,
                          "error": str(exc)[:300]}, ensure_ascii=False))
        payload = {"layer": locked_layer or "", "edits": [], "notes": f"synthesis failed: {exc}"}
        step = {"prompt": "", "raw_response": "", "error": str(exc)[:300]}
    declared_layer = str(payload.get("layer", "")).strip().upper() or None
    batch_layer = locked_layer or declared_layer
    rules, rejected = apply_edits(
        base_rules, payload.get("edits", []),
        allowed_layers=HOST_CAPABILITIES["layers"],
        operator_families=HOST_CAPABILITIES["operator_families"],
        batch_layer=batch_layer,
    )
    round_dir = _batch_dir(outdir, epoch, batch)
    _write(round_dir / "edits.json", {
        "epoch": epoch,
        "batch": batch,
        "layer": batch_layer,
        "declared_layer": declared_layer,
        "locked_layer": locked_layer,
        "batch_task_ids": payload.get("batch_task_ids", []),
        "sampled_task_ids": [item["task_id"] for item in sample],
        "notes": payload.get("notes", ""),
        "edits": payload.get("edits", []),
        "rejected": rejected,
        "call": step,
    })
    _write(round_dir / "rules.json", rules)
    # Without a validation stage the cumulative set is the live version, so it
    # is persisted here rather than only when a batch is accepted.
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
        "epoch": epoch,
        "batch": batch,
        "batch_layer": batch_layer,
        "sampled": [item["task_id"] for item in sample],
        "edits_proposed": len(payload.get("edits", [])),
        "edits_rejected": len(rejected),
        "rules_before": len(base_rules),
        "rules_after": len(rules),
        "net_rules": applied,
        "strategy_written": bool(strategy),
        "policy_written": bool(policy),
    }, ensure_ascii=False, indent=2))
    return {"rules": rules, "rejected": rejected, "batch": payload, "layer": batch_layer,
            "sampled": [item["task_id"] for item in sample]}


def _reflector(args: argparse.Namespace) -> ModelSelfReflector:
    """One place to build the reflector, so every stage samples at one setting."""

    return ModelSelfReflector(
        model=args.model, base_url=args.base_url, provider=args.provider,
        max_tokens=args.max_tokens, temperature=args.temperature,
    )


def _conversation_log(tag: str) -> Path:
    return REPO / f".external/SpreadsheetBench/inference/outputs/conv_multi_react_exec_{tag}.jsonl"


def _current_artifacts(outdir: Path) -> dict[str, Path]:
    """The rule set as materialised by the latest batch."""

    latest = _latest_batch(outdir) or outdir
    artifacts: dict[str, Path] = {}
    if (latest / "strategy.md").exists():
        artifacts["strategy"] = latest / "strategy.md"
    if (latest / "policy.json").exists():
        artifacts["policy"] = latest / "policy.json"
    if (latest / "tools").is_dir():
        artifacts["tools"] = latest / "tools"
    return artifacts


def _baseline_block(pool_rows: list[dict[str, Any]], block: list[str]) -> list[dict[str, Any]] | None:
    """The baseline analyses of one block, or ``None`` when too few survive.

    Epoch 1's first batch reads the frozen baseline trajectories of its own
    block, so the block grid is the same for every batch of the run; if that
    block's analyses are missing (a few tasks can fail analysis) the caller
    falls back to sampling the pool.
    """

    wanted = {str(value) for value in block}
    rows = [row for row in pool_rows if str(row.get("task_id")) in wanted]
    return rows if len(rows) >= max(4, len(block) // 2) else None


def _write_batch_splits(outdir: Path, splits: dict[str, Any], epoch: int, batch: int,
                        block: list[str]) -> Path:
    """A splits file holding exactly the problems this batch rolls."""

    stage_splits = dict(splits)
    stage_splits["evolve"] = [str(value) for value in block]
    stage_splits["stage_role"] = "roll"
    path = outdir / f"roll_e{epoch}b{batch}_splits.json"
    _write(path, stage_splits)
    return path


def _roll_batch(args: argparse.Namespace, splits: dict[str, Any], epoch: int, batch: int,
                block: list[str], outdir: Path) -> list[dict[str, Any]]:
    """Run the agent on one block of evolution problems, then analyse it.

    Every batch rolls its own trajectories: the rules changed when the previous
    batch was applied, so trajectories produced under the old ones no longer
    describe the policy being edited.  Epoch 1 is the exception - the frozen
    baseline trajectories already exist and are used as they stand.  The roll is
    scored like any other run because each trajectory's outcome is part of its
    analysis, and its analyses are cached under the batch that produced them.
    """

    stage_splits = _write_batch_splits(outdir, splits, epoch, batch, block)
    tag = f"{args.tag_prefix}roll-e{epoch}b{batch}"
    conversations = _conversation_log(tag)
    eval_path = _run_agent(args, tag, stage_splits, _current_artifacts(outdir))
    if not conversations.exists() or not eval_path.exists():
        raise SystemExit(
            f"roll {tag} produced no conversations or evaluation: {conversations}, {eval_path}"
        )
    traces = load_traces(conversations, eval_path, args.max_events, {str(value) for value in block},
                         ground_truth=_ground_truth_reader(args))
    if not traces:
        raise SystemExit(f"roll {tag} produced no scored trajectories for {len(block)} problems")
    reflector = _reflector(args)
    insights, errors = asyncio.run(
        analyze_trajectories(reflector, traces, concurrency=args.analysis_concurrency)
    )
    for attempt in (1, 2):
        if not errors or len(insights) >= 0.8 * len(traces):
            break
        failed = {error["task_id"] for error in errors}
        print(json.dumps({"stage": "roll-analysis", "tag": tag, "retry": attempt,
                          "failed": len(failed)}))
        time.sleep(60)
        again, errors = asyncio.run(analyze_trajectories(
            reflector, [trace for trace in traces if str(trace.task_id) in failed],
            concurrency=args.analysis_concurrency,
        ))
        insights.extend(again)
    if len(insights) < 0.8 * len(traces):
        raise SystemExit(
            f"roll {tag}: analysed {len(insights)}/{len(traces)} trajectories; refusing to synthesise"
        )
    batch_dir = _batch_dir(outdir, epoch, batch)
    for insight in insights:
        _write(batch_dir / "analysis" / f"{insight.task_id}.json", insight.to_record())
    summary = {
        "stage": "roll",
        "tag": tag,
        "epoch": epoch,
        "batch": batch,
        "problems": len(block),
        "trajectories": len(traces),
        "analysed": len(insights),
        "errors": len(errors),
        "passed": sum(1 for insight in insights if insight.outcome == "pass"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    _write(batch_dir / "roll.json", summary)
    return [insight.to_record() for insight in insights]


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
    args: argparse.Namespace, splits: dict[str, Any], *, epoch: int = 1, batch: int | None = None,
) -> dict[str, Any]:
    batch = batch or args.batch
    outdir = Path(args.outdir)
    round_dir = _batch_dir(outdir, epoch, batch)
    stage_splits = _write_stage_splits(outdir, splits, "validation")
    artifacts = {}
    if (round_dir / "strategy.md").exists():
        artifacts["strategy"] = round_dir / "strategy.md"
    if (round_dir / "policy.json").exists():
        artifacts["policy"] = round_dir / "policy.json"
    tag = f"v-traj-e{epoch}b{batch}"
    eval_path = _run_agent(args, tag, stage_splits, artifacts)
    if not eval_path.exists():
        raise SystemExit(f"validation run produced no evaluation: {eval_path}")
    candidate = _metrics(eval_path, splits["validation"])
    incumbent = _metrics(Path(args.evaluation), splits["validation"])
    gained = [task_id for task_id in candidate["passed_task_ids"] if task_id not in set(incumbent["passed_task_ids"])]
    lost = [task_id for task_id in incumbent["passed_task_ids"] if task_id not in set(candidate["passed_task_ids"])]
    verdict = "accepted" if candidate["hard_passes"] - incumbent["hard_passes"] >= args.min_gain else "rejected"
    record = {
        "epoch": epoch,
        "batch": batch,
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
            "epoch": epoch, "batch": batch,
            "layer": _load(round_dir / "edits.json").get("layer"),
            "rule_count": len(_load(round_dir / "rules.json")),
        })
    print(json.dumps({
        "stage": "validate",
        "epoch": epoch,
        "batch": batch,
        "incumbent_hard": incumbent["hard_passes"],
        "candidate_hard": candidate["hard_passes"],
        "gained": len(gained),
        "lost": len(lost),
        "verdict": verdict,
    }, ensure_ascii=False, indent=2))
    return record


def _latest_batch(outdir: Path) -> Path | None:
    """The most recent batch, which carries the cumulative rule set."""

    def order(path: Path) -> tuple[int, int]:
        return int(path.parent.name[5:]), int(path.name[5:])

    candidates = sorted(
        (path.parent for path in outdir.glob("epoch*/batch*/rules.json")),
        key=order,
    ) + sorted(
        (path.parent for path in outdir.glob("epoch*/small*/rules.json")),
        key=order,
    )
    return candidates[-1] if candidates else None


def stage_test(args: argparse.Namespace, splits: dict[str, Any]) -> dict[str, Any]:
    """Run the frozen baseline and the final version on the held-out half."""

    outdir = Path(args.outdir)
    final_batch = _latest_batch(outdir)
    stage_splits = _write_stage_splits(outdir, splits, "test")
    baseline_eval = REPO / f".external/SpreadsheetBench/outputs/eval_react_exec_{args.tag_prefix}frozen-base.json"
    if not baseline_eval.exists():
        baseline_eval = _run_agent(args, f"{args.tag_prefix}frozen-base", stage_splits, {})
    reference = _metrics(baseline_eval, splits["test"])
    result: dict[str, Any] = {"baseline": reference}
    if final_batch is not None:
        round_dir = final_batch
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
    """The whole run: epochs, each with a run of batches.

    An epoch commits to one layer (chosen by its first batch) and its batches
    iterate that layer; the next epoch decides the layer again.  An accepted
    rule set carries forward, so epochs stack evidence instead of starting over.
    """

    outdir = Path(args.outdir)
    # A reused pool has to clear the same bar a fresh one does.  Trusting the
    # file's existence let a pool of nothing but failed analyses (a server
    # restart during the analysis stage) plan three epochs that proposed no
    # rules, which reads as an evolution that learned nothing.
    pool = _load(outdir / "insights.json") if (outdir / "insights.json").exists() else None
    if not pool or not _usable_pool(pool):
        if pool is not None:
            print(json.dumps({"stage": "analyze", "note": "reusing no stale pool"}))
        stage_analyze(args, splits)
    accepted: list[dict[str, Any]] = []
    ledger = RuleLedger(rules=_load(outdir / "rules.json") if (outdir / "rules.json").exists() else [])
    # A schedule pins each epoch to one layer up front ("L1,L1,L2,L2"), so a
    # line can iterate prompt rules before it touches the runtime's organisation
    # instead of letting the first batch of every epoch re-decide.
    schedule = [part.strip().upper() for part in args.layer_schedule.split(",") if part.strip()]
    pool_rows = _load(outdir / "insights.json")["insights"]
    # ``--start-epoch`` continues a line whose earlier epochs are already on
    # disk (their rules are the starting rule set); ``--roll`` re-draws every
    # batch, so the same epoch can be rolled again on the same rule set.
    # With --roll-per-batch every batch after the first epoch rolls its own
    # sixteen trajectories, so an epoch covers the evolution split once, in
    # blocks, re-running each block under the rules the previous batch left.
    blocks: list[list[str]] = []
    if args.roll_per_batch:
        evolution_ids = [str(value) for value in splits.get("analysis", splits["evolve"])]
        blocks = [evolution_ids[i:i + args.batch_size]
                  for i in range(0, len(evolution_ids), args.batch_size)]
    for epoch in range(args.start_epoch, args.max_epochs + 1):
        if args.roll_per_epoch and epoch > 1:
            # Epoch 1 needs no roll: with no rules behind it, the frozen
            # baseline trajectories already describe the policy in force.
            pool_rows = _roll_epoch(args, splits, epoch, outdir)
        locked_layer: str | None = schedule[epoch - 1] if epoch <= len(schedule) else None
        if locked_layer:
            print(f"epoch {epoch} is scheduled for {locked_layer}")
        else:
            # The layer is a routing question, not a synthesis one: it is
            # answered from the whole pool's failure picture before any batch
            # runs, and the batches then work inside that layer.
            locked_layer = _route_epoch(args, outdir, epoch, ledger.rules)
        # An epoch reads each analysis at most once: its batches walk through the
        # pool rather than resampling it, and the epoch closes when nothing is
        # left to read.  A resumed run rebuilds that set from the batches the
        # earlier pass already wrote, so it never re-reads them either.
        used = _read_sampled(outdir, epoch)
        # Numbering continues where the earlier pass stopped: restarting at 1
        # overwrites the batches on disk, which erases the record of what an
        # interrupted run had already read.
        start_batch = _next_batch_index(outdir, epoch)
        batches_cap = args.max_batches if args.max_batches > 0 else len(pool_rows) + 1
        for batch in range(start_batch, start_batch + batches_cap):
            if args.max_batches > 0 and batch > args.max_batches:
                # The cap counts an epoch's batches in total, not per
                # invocation: a resumed epoch must not run its allowance twice.
                print(f"epoch {epoch}: reached {args.max_batches} batches; closing")
                break
            rolled: list[dict[str, Any]] | None = None
            if args.roll_per_batch:
                if batch > len(blocks):
                    print(f"epoch {epoch}: every evolution problem rolled once "
                          f"({len(blocks)} batches); closing")
                    break
                if epoch == 1 and batch == 1:
                    # The baseline trajectories are the only evidence that
                    # describes the unruled policy, so exactly this one batch
                    # reads them.  Every later batch has rules behind it and
                    # rolls its own block instead.
                    rolled = _baseline_block(pool_rows, blocks[batch - 1])
                else:
                    rolled = _roll_batch(args, splits, epoch, batch, blocks[batch - 1], outdir)
            elif not [row for row in pool_rows if str(row.get("task_id")) not in used]:
                print(
                    f"epoch {epoch}: all {len(pool_rows)} analyses read; "
                    f"closing after {batch - 1} batches"
                )
                break
            outcome = stage_synthesize(
                args, splits, epoch=epoch, batch=batch, locked_layer=locked_layer,
                exclude=used, insights=rolled,
            )
            used.update(str(task_id) for task_id in outcome["sampled"])
            if locked_layer is None and outcome["layer"]:
                locked_layer = outcome["layer"]
                print(f"epoch {epoch} commits to {locked_layer}")
            ledger.add_batch(
                outcome["batch"], applied=outcome["rules"], rejected=outcome["rejected"],
                sampling={"epoch": epoch, "batch": batch,
                          "batch_size": hint_batch_size(_load(outdir / "insights.json")["insights"], args.batch_size),
                          "seed": args.seed_base + args.roll * 10000 + epoch * 100 + batch},
            )
            ledger.rules = _load(outdir / "rules.json") if (outdir / "rules.json").exists() else ledger.rules
            _write(outdir / "rule_ledger.json", {"rules": ledger.rules, "batches": ledger.batches})
            if not outcome["rules"]:
                print(f"epoch {epoch} batch {batch}: no executable rules; next batch")
                continue
            accepted.append({
                "epoch": epoch, "batch": batch, "layer": locked_layer,
                "rule_count": len(outcome["rules"]),
            })
            print(f"epoch {epoch} batch {batch}: {len(outcome['rules'])} rules live")
        print(f"epoch {epoch} closed with {len(ledger.rules)} rules")
    _write(outdir / "accepted_epochs.json", accepted)
    if args.test_at_end:
        stage_test(args, splits)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("analyze", "synthesize", "validate", "test", "epochs"), required=True)
    parser.add_argument("--batch", type=int, default=1, help="batch index for single-stage calls")
    parser.add_argument("--epoch", type=int, default=1, help="epoch index for single-stage calls")
    parser.add_argument("--max-rounds", "--max-batches", dest="max_batches", type=int, default=3,
                        help="cap on batches per epoch; 0 means keep going until the "
                             "epoch has read every analysis in the pool")
    parser.add_argument("--max-big-epochs", "--max-epochs", dest="max_epochs", type=int, default=3)
    parser.add_argument("--start-epoch", type=int, default=1,
                        help="first epoch to run; earlier epochs are assumed present in the outdir "
                             "and their rules are the starting rule set")
    parser.add_argument("--roll-per-epoch", action="store_true",
                        help="before every epoch after the first, run the agent under the current "
                             "rule set on the whole evolution split and analyse those trajectories; "
                             "the router and every batch of that epoch then read that one picture")
    parser.add_argument("--roll-per-batch", dest="roll_per_batch",
                        action="store_true",
                        help="after the first epoch, every batch first runs the agent under the "
                             "current rule set on its own block of evolution problems and analyses "
                             "those fresh trajectories, instead of re-reading the frozen baseline's")
    parser.add_argument("--roll", type=int, default=1,
                        help="sampling roll; a new roll re-draws every batch of an epoch, so the "
                             "same epoch can be repeated on the same rule set")
    parser.add_argument("--layer-schedule", default="",
                        help="comma-separated layer per epoch, e.g. L1,L1,L2,L2; "
                             "empty lets each epoch pick its layer in its first batch")
    parser.add_argument("--test-at-end", action="store_true",
                        help="after the last epoch, run the frozen test half")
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
    parser.add_argument("--ground-truth-root", default="",
                        help="directory holding the evolution split's answer key, kept outside the "
                             "directory the agent container mounts; empty disables it")
    parser.add_argument("--ground-truth-dataset", default="",
                        help="dataset directory the answer key belongs to (defaults to the root "
                             "with its _gt suffix removed)")
    parser.add_argument("--ground-truth-name", default="{idx}_{id}_golden.xlsx,golden.xlsx",
                        help="comma-separated candidate file names for the answer key")
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--runner", type=Path, default=DEFAULT_RUNNER)
    parser.add_argument("--model", default="DeepSeek-V4.1-Flash")
    parser.add_argument("--base-url", default="https://llmapi.paratera.com")
    parser.add_argument("--provider", choices=("openai", "anthropic"), default="anthropic")
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--temperature", type=float, default=0.2,
                        help="sampling temperature for every analysis, synthesis, compression and "
                             "routing call; the reported experiments were all run at 0.2")
    parser.add_argument("--max-events", type=int, default=10)
    parser.add_argument("--analysis-concurrency", type=int, default=8)
    args = parser.parse_args()

    splits = _load(args.splits)
    if args.stage == "analyze":
        stage_analyze(args, splits)
    elif args.stage == "synthesize":
        stage_synthesize(args, splits, epoch=args.epoch)
    elif args.stage == "validate":
        stage_validate(args, splits, epoch=args.epoch)
    elif args.stage == "test":
        stage_test(args, splits)
    else:
        stage_epochs(args, splits)


if __name__ == "__main__":
    main()
