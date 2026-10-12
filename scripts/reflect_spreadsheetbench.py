#!/usr/bin/env python3
"""Adapt SpreadsheetBench logs to the generic four-trajectory reflector.

This is intentionally only an input adapter. Candidate generation happens in
``layerevo.evolution.reflection`` and contains no SpreadsheetBench-specific
instructions.
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
from typing import Any

from layerevo.evolution.reflection import (
    ModelSelfReflector,
    ReflectionTrace,
    write_reflection_artifact,
)


#: The executable surface this adapter exposes to candidate generation.  It is
#: shared with the trajectory-analysis driver so both protocols agree on it:
#: a layer or operator the host cannot execute must be refused before probing.
HOST_CAPABILITIES: dict[str, Any] = {
    # This adapter currently has no LoRA/GRPO training bridge.  The
    # generic router supports L3 whenever a host advertises it, but
    # it must not select an unexecutable layer here.
    "layers": ["L1", "L2"],
    "operator_families": {
        "L1": ["prompt_revision", "skill_addition", "tool_addition", "memory_entry"],
        # An L2 rule selects a workflow node, and the model names that node far
        # more often than it names the family ("pre_execution_logic_check",
        # not "workflow_graph").  Both are accepted: the check exists to refuse
        # families the host cannot run, not to punish the naming.  Every L2
        # attempt of the first L1,L1,L2,L2 line was lost to that wording.
        "L2": ["workflow_graph", "add_step", "syntax_validation", "pre_execution_logic_check"],
        "L3": ["lora_sft", "grpo"],
    },
    "executable_l1_kinds": {
        "skill": "adds durable instructions to the prompt the agent reads; the rule text is prose",
        "tool": "installs a Python helper module in the execution environment at /mnt/data/tools/<rule_id>.py and announces it; the rule text is the module body and 'doc' is the one-line usage note the agent sees",
    },
    "l1_rule_format": {
        "kind": "skill | tool",
        "operator_family": "prompt_revision | skill_addition | tool_addition | memory_entry",
        "text": "prose for a skill; Python module body for a tool",
        "doc": "required for a tool: the one-line usage note",
    },
    "executable_l2_steps": {
        "add_step": ["syntax_validation", "pre_execution_logic_check"],
        "syntax_validation": "compile the generated code before execution; the compiler error is returned as ordinary feedback so the agent can repair it",
        "pre_execution_logic_check": "a constrained model call reviews task context plus candidate code and returns APPROVE or a concrete defect as ordinary feedback",
        "only_instruction_types": "optional list that scopes the step to those instruction types; omit it to apply the step to every task",
    },
    "l2_policy_format": {
        "add_step": "exactly one executable step name",
        "only_instruction_types": ["Sheet-Level Manipulation"],
    },
    "fixed_for_budget_matched_comparison": ["max_turn_num", "max_tokens", "model", "prompt_template"],
    "training_available": False,
    "note": (
        "L3 becomes selectable only after this adapter receives a training bridge. "
        "L2 is executable only for the listed steps; a workflow change outside that "
        "vocabulary has no host implementation and will be rejected before probing."
    ),
}


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _key(value: Any) -> str:
    return str(value)


def _metrics(records: list[dict[str, Any]], task_ids: set[str] | None) -> dict[str, Any]:
    selected = [row for row in records if task_ids is None or _key(row["id"]) in task_ids]
    if not selected:
        return {"tasks": 0, "hard_passes": 0, "soft_cases": 0}
    return {
        "tasks": len(selected),
        "hard_passes": sum(int(row.get("hard_restriction", 0)) for row in selected),
        "soft_cases": sum(sum(row.get("test_case_results", [])) for row in selected),
    }


def _compact_conversation(conversation: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Keep the model-visible trajectory bounded while preserving endpoints."""
    if len(conversation) <= limit:
        return conversation
    head = max(1, limit // 2)
    tail = max(1, limit - head)
    return conversation[:head] + [{"role": "system", "content": "[middle events omitted]"}] + conversation[-tail:]


#: How many expected cell values one analysis call carries.
GROUND_TRUTH_CELL_CAP = 80


def _jsonable(value: Any) -> Any:
    """A cell value the analysis prompt can serialise.

    Spreadsheet cells carry datetimes and decimals, and the analysis record is
    written with ``json.dumps``; one such value used to abort the whole call.
    """

    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (datetime.datetime, datetime.date, datetime.time)):
        return value.isoformat(sep=" ") if isinstance(value, datetime.datetime) else value.isoformat()
    return str(value)


def _cells_in_range(worksheet: Any, cell_range: str) -> list[tuple[str, Any]]:
    return [(cell.coordinate, cell.value) for row in worksheet[cell_range] for cell in row]


def make_ground_truth_reader(dataset_path: Path, golden_root: Path,
                             golden_templates: tuple[str, ...],
                             *, cap: int = GROUND_TRUTH_CELL_CAP):
    """Build a ``task id -> expected answer`` reader for the evolution split.

    The answer key is supervision for the analysis stage only: the trajectories
    being analysed come from the split the rules are allowed to learn from, and
    knowing what the task wanted is what turns a failure into a diagnosis.
    Held-out tasks are never analysed, and the agent cannot reach these files
    because they live outside the directory its container mounts.
    """

    dataset = {str(row["id"]): row for row in _load_json(dataset_path / "dataset.json")}

    def reader(task_id: str) -> dict[str, Any] | None:
        row = dataset.get(str(task_id))
        if row is None or not row.get("answer_position"):
            return None
        folder = golden_root / "spreadsheet" / str(task_id)
        path = None
        for template in golden_templates:
            candidate = folder / template.format(idx=1, id=task_id)
            if candidate.exists():
                path = candidate
                break
        if path is None:
            return None
        try:
            import openpyxl

            workbook = openpyxl.load_workbook(path, data_only=True)
        except Exception:
            return None
        expected: dict[str, Any] = {}
        for part in str(row["answer_position"]).split(","):
            # Releases name the target either as ``'Sheet'!A1:B2`` or as a bare
            # range (``P2:P7``), and a bare range means the first sheet.
            if "!" in part:
                sheet, cell_range = part.split("!", 1)
                sheet = sheet.strip().strip("'")
            else:
                sheet, cell_range = workbook.sheetnames[0], part
            if sheet not in workbook.sheetnames:
                continue
            try:
                cells = _cells_in_range(workbook[sheet], cell_range)
            except Exception:
                continue
            for coordinate, value in cells:
                if len(expected) >= cap:
                    break
                expected[f"{sheet}!{coordinate}"] = _jsonable(value)
            if len(expected) >= cap:
                break
        if not expected:
            return None
        return {
            "answer_position": row["answer_position"],
            "expected_values": expected,
            "truncated": len(expected) >= cap,
        }

    return reader


def load_traces(
    conversations_path: Path,
    evaluation_path: Path,
    max_events: int,
    task_ids: set[str] | None = None,
    ground_truth: Any = None,
) -> list[ReflectionTrace]:
    evaluations = {_key(row["id"]): row for row in _load_json(evaluation_path)}
    traces: list[ReflectionTrace] = []
    with conversations_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if task_ids is not None and _key(row.get("id")) not in task_ids:
                continue
            result = evaluations.get(_key(row.get("id")))
            if result is None:
                continue
            hard = float(result.get("hard_restriction", 0.0))
            traces.append(
                ReflectionTrace(
                    task_id=_key(row["id"]),
                    task_type=str(row.get("instruction_type", "")),
                    score=hard,
                    passed=hard >= 1.0,
                    trajectory={
                        "instruction": row.get("instruction", ""),
                        "conversation": _compact_conversation(row.get("conversation", []), max_events),
                        "agent_solution": row.get("solution", ""),
                    },
                    ground_truth=ground_truth(row["id"]) if ground_truth else None,
                )
            )
    return traces


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--conversations", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="qwen3.5-4b")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--provider", choices=("openai", "anthropic"), default="openai")
    parser.add_argument("--max-tokens", type=int, default=4096,
                        help="per-call output budget; reasoning models may need a larger value")
    parser.add_argument("--max-events", type=int, default=10)
    parser.add_argument(
        "--task-ids-json", type=Path,
        help="JSON list of task ids for this evolution round (for example splits.json's evolve list).",
    )
    parser.add_argument(
        "--previous-reflection", type=Path,
        help="Prior model reflection artifact. Its candidate and measured outcome are fed back verbatim.",
    )
    parser.add_argument(
        "--parent-evaluation", type=Path,
        help="Parent evaluation paired with --evaluation to derive a non-human promotion decision.",
    )
    parser.add_argument(
        "--sample-seed", type=int,
        help="Seed for a random draw inside each outcome group. Without it the draw "
             "falls back to score order, where every failure ties and the same two "
             "failures are re-read every round.",
    )
    parser.add_argument(
        "--exclude-sampled", type=Path, nargs="*", default=[],
        help="Prior reflection artifacts whose sampled task ids must not be drawn again "
             "while their outcome group still has alternatives.",
    )
    parser.add_argument(
        "--no-compress", action="store_true",
        help="Disable model-authored compression of long trajectories.",
    )
    args = parser.parse_args()

    task_ids = None
    if args.task_ids_json:
        ids_doc = _load_json(args.task_ids_json)
        ids = ids_doc.get("evolve", ids_doc) if isinstance(ids_doc, dict) else ids_doc
        task_ids = {_key(value) for value in ids}
    traces = load_traces(args.conversations, args.evaluation, args.max_events, task_ids)
    excluded_ids: list[str] = []
    artifacts = list(args.exclude_sampled)
    if args.previous_reflection is not None:
        artifacts.append(args.previous_reflection)
    for artifact_path in artifacts:
        if not artifact_path.exists():
            continue
        excluded_ids.extend(
            _key(value) for value in _load_json(artifact_path).get("sampled_task_ids", [])
        )
    current_state: dict[str, Any] = {
        "benchmark_adapter": "SpreadsheetBench",
        "agent_mode": "react_exec",
        "manual_strategy_candidates": "disabled; only model-authored candidates may be evaluated",
        "current_l1": "baseline benchmark prompt",
        "current_l2": {"max_turn_num": 5},
        "current_l3": f"base {args.model}; no adapter loaded",
    }
    if args.previous_reflection:
        previous = _load_json(args.previous_reflection)
        feedback: dict[str, Any] = {
            "previous_model_authored_plan": previous.get("plan"),
            "previous_sampled_task_ids": previous.get("sampled_task_ids"),
        }
        if args.parent_evaluation:
            parent_metrics = _metrics(_load_json(args.parent_evaluation), task_ids)
            child_metrics = _metrics(_load_json(args.evaluation), task_ids)
            feedback["paired_probe"] = {
                "parent": parent_metrics,
                "candidate": child_metrics,
                "decision": "rejected" if child_metrics["hard_passes"] < parent_metrics["hard_passes"] else "not_yet_gated",
            }
        current_state["previous_round_feedback"] = feedback
    reflector = ModelSelfReflector(
        model=args.model, base_url=args.base_url, provider=args.provider, max_tokens=args.max_tokens
    )
    artifact = reflector.reflect(
        traces,
        host_capabilities=HOST_CAPABILITIES,
        current_agent_state=current_state,
        sampling_seed=args.sample_seed,
        exclude_task_ids=excluded_ids,
        compress_trajectories=not args.no_compress,
    )
    write_reflection_artifact(args.output, artifact)
    print(json.dumps({
        "output": str(args.output),
        "sample_size": artifact["sample_size"],
        "sampled_task_ids": artifact["sampled_task_ids"],
        "sampling": artifact["sampling"],
        "compression": {
            "compressed": artifact["compression"]["compressed_task_ids"],
            "fallback": artifact["compression"]["fallback_task_ids"],
            "usage": artifact["compression"]["usage"],
        },
        "candidates": artifact["plan"]["candidates"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
