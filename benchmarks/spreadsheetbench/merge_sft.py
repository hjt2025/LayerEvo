"""Merge verified evolution examples without duplicating equivalent targets."""

import argparse
import hashlib
import json
import re
from pathlib import Path


def merge_examples(inputs, evolution_ids, heldout_ids):
    merged = {}
    total = 0
    for path in inputs:
        for line in path.open(encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            task_id = str(row["task_id"])
            if task_id not in evolution_ids or task_id in heldout_ids:
                raise ValueError(f"training example outside evolution split: {task_id}")
            verification = row.get("verification", {})
            if verification.get("hard_restriction") != 1 or verification.get("test_case_results") != [1]:
                raise ValueError(f"unverified example: {task_id}")
            # Only ignore rollout output directory names when comparing examples.
            # Keep the selected example's original text intact for training.
            target = json.dumps({"task_id": task_id,
                                 "prompt_messages": row["prompt_messages"],
                                 "completion": row["completion"]},
                                ensure_ascii=False, sort_keys=True)
            canonical = re.sub(r"multi_react_exec_(?:q-exp11b-l3-e[123]-evolve|"
                               r"q-l3only-cumulative-e[123]-evolve)",
                               "multi_react_exec_equivalent_rollout", target)
            digest = hashlib.sha256(canonical.encode()).hexdigest()
            origin = {"file": str(path), "example_id": row.get("example_id", task_id)}
            if digest not in merged:
                row["example_id"] = f"{task_id}:merged:{digest}"
                row["merged_from"] = []
                merged[digest] = row
            merged[digest]["merged_from"].append(origin)
            total += 1
    return list(merged.values()), total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-lengths", type=int, nargs="+", default=[7168, 6656, 6144, 5632, 4096])
    args = parser.parse_args()
    splits = json.loads(args.splits.read_text())
    records, total = merge_examples(args.inputs, set(map(str, splits["evolve"])),
                                    set(map(str, splits["test"])))
    if not records:
        raise ValueError("merged dataset is empty")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    windows = {}
    for name, selected in [("verified", records), *[
            (f"train_{length}", [row for row in records if row["tokens"]["total"] <= length])
            for length in args.max_lengths]]:
        (args.output_dir / f"{name}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected))
        windows[name] = len(selected)
    manifest = {"inputs": list(map(str, args.inputs)), "source_examples": total,
                "merged_examples": len(records), "duplicates_removed": total - len(records),
                "unique_tasks": len({row["task_id"] for row in records}),
                "window_example_counts": windows, "heldout_used": False,
                "deduplication": "task + full prompt + completion; ignore rollout output directory only",
                "training_initialization": "original base model with fresh LoRA"}
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
