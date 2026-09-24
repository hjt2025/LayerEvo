#!/usr/bin/env python3
"""Materialise a model-authored reflection candidate without rewriting it.

Benchmark adapters may consume L1 and L2 content differently. SpreadsheetBench
accepts L1 text and L2 declarative runtime policy JSON, so this command copies
the corresponding model fields verbatim from an audited reflection artifact.
It deliberately has no hand-authored task strategy and never selects/rewrites
candidate content.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reflection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layer", default="L1")
    args = parser.parse_args()

    artifact = json.loads(args.reflection.read_text(encoding="utf-8"))
    candidates = artifact.get("plan", {}).get("candidates", [])
    candidate = next((item for item in candidates if item.get("layer") == args.layer), None)
    if candidate is None:
        raise SystemExit(f"model proposed no {args.layer} candidate; nothing was materialised")
    patch = candidate.get("patch", {})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.layer == "L1":
        prompt_append = patch.get("prompt_append")
        if not isinstance(prompt_append, str) or not prompt_append.strip():
            raise SystemExit("model L1 candidate has no executable prompt_append")
        args.output.write_text(prompt_append.strip() + "\n", encoding="utf-8")
    elif args.layer == "L2":
        runtime_changes = patch.get("runtime_changes")
        if not isinstance(runtime_changes, dict) or not runtime_changes:
            raise SystemExit("model L2 candidate has no declarative runtime_changes")
        args.output.write_text(json.dumps(runtime_changes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        raise SystemExit(f"materialisation for {args.layer} requires a configured host training bridge")
    print(json.dumps({
        "layer": args.layer,
        "model": artifact.get("model"),
        "sampled_task_ids": artifact.get("sampled_task_ids"),
        "output": str(args.output),
        "hypothesis": candidate.get("hypothesis"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
