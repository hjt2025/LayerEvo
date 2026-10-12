"""Score frozen baseline and evolved LoCoMo rules on the held-out 1,386 questions."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.locomo.evolve import _read, _rows, _run_qa, _write


def _scores(rows: list[dict]) -> dict:
    categories: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        categories[row["category"]].append(row["score"])
    return {
        "questions": len(rows),
        "mean_token_f1": sum(row["score"] for row in rows) / len(rows),
        "by_category": {cat: {"questions": len(scores), "mean_token_f1": sum(scores) / len(scores)}
                        for cat, scores in sorted(categories.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heldout", type=Path, required=True)
    parser.add_argument("--evolution-dir", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--qa-model", default="openai/qwen3.5-4b")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--qa-temperature", type=float, default=None)
    parser.add_argument("--baseline-results", type=Path, default=None,
                        help="reuse a completed no-rules baseline on the identical held-out split")
    args = parser.parse_args()
    log = args.evolution_dir.parent / "evolution.log"
    if not log.exists() or '"status": "evolution_complete"' not in log.read_text(encoding="utf-8"):
        raise RuntimeError("evolution has not completed; held-out data must stay sealed")
    heldout_rows = _read(args.heldout)
    questions = sum(len(row["qa"]) for row in heldout_rows)
    if questions != 1386:
        raise RuntimeError(f"expected 1,386 held-out questions, found {questions}")
    rules_path = args.evolution_dir / "rules.json"
    rules_bytes = rules_path.read_bytes()
    rules = json.loads(rules_bytes)
    args.outdir.mkdir(parents=True, exist_ok=True)
    _write(args.outdir / "frozen_rules.json", rules)
    results = {"rules_sha256": hashlib.sha256(rules_bytes).hexdigest()}
    for name, active in (("baseline", []), ("evolved", rules)):
        args.memory_dir = args.outdir / f"memory-{name}"
        output = args.outdir / f"{name}.jsonl"
        if name == "baseline" and args.baseline_results:
            rows = _rows(args.baseline_results, questions)
            expected_ids = {f"{row['sample_id']}:{qa['_source_index']}"
                            for row in heldout_rows for qa in row["qa"]}
            if {row["question_id"] for row in rows} != expected_ids:
                raise RuntimeError("baseline results are from a different held-out split")
            if not output.exists():
                shutil.copyfile(args.baseline_results, output)
        else:
            rows = _run_qa(args.heldout, output, active, args)
        results[name] = _scores(rows)
        _write(args.outdir / "summary.json", results)
        print(json.dumps({"stage": name, **results[name]}), flush=True)
    print(json.dumps({"status": "heldout_complete", "summary": str(args.outdir / 'summary.json')}), flush=True)


if __name__ == "__main__":
    main()
