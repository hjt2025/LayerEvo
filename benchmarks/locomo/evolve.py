"""Question-level LoCoMo memory evolution using the SpreadsheetBench epoch/batch flow.

Only the evolution JSON is opened by this process. Run held-out evaluation in a
separate invocation after the final rule file has been frozen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from layerevo.evolution.reflection import ModelSelfReflector


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _key(row: dict) -> str:
    if row.get("question_id"):
        return str(row["question_id"])
    return hashlib.sha256((row["sample_id"] + "\0" + row["question"]).encode()).hexdigest()[:16]


def _rows(path: Path, expected: int) -> list[dict]:
    if not path.exists():
        raise RuntimeError(f"missing roll: {path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    keys = [_key(row) for row in rows]
    if len(rows) != expected or len(set(keys)) != expected or any(
        row.get("prediction", "").startswith("ERROR:") or "score" not in row for row in rows
    ):
        raise RuntimeError(f"incomplete or invalid roll: {path} ({len(rows)}/{expected})")
    return rows


def _llm(reflector: ModelSelfReflector, prompt: str) -> dict:
    payload, raw, response = reflector._ask_json(prompt)
    return {"payload": payload, "raw_response": raw,
            "usage": {"prompt_tokens": getattr(response.usage, "prompt_tokens", None),
                      "completion_tokens": getattr(response.usage, "completion_tokens", None)}}


def _analyse(reflector: ModelSelfReflector, row: dict, outdir: Path) -> dict:
    path = outdir / "analysis" / f"{_key(row)}.json"
    if path.exists():
        return _read(path)["insight"]
    evidence = {name: row.get(name) for name in
                ("sample_id", "category", "question", "gold", "prediction", "score", "memory_excerpt")}
    prompt = (
        "Analyse this scored LoCoMo memory QA trajectory. The gold answer belongs to the "
        "evolution set. Explain whether the retrieved memory missed a fact, confused a speaker "
        "or date, or whether the answerer failed despite adequate memory. Suggest one reusable "
        "memory-system improvement, grounded in this record. Return JSON only with keys "
        "outcome ('pass' or 'fail'), failure_cause, required_vs_actual, reusable_rule, evidence. "
        "Do not invent facts.\n\n" + json.dumps(evidence, ensure_ascii=False)
    )
    call = _llm(reflector, prompt)
    insight = {"task_id": _key(row), "score": row["score"], "outcome": call["payload"].get("outcome"),
               "failure_cause": call["payload"].get("failure_cause", ""),
               "required_vs_actual": call["payload"].get("required_vs_actual", ""),
               "reusable_rule": call["payload"].get("reusable_rule", ""),
               "evidence": call["payload"].get("evidence", "")}
    _write(path, {"insight": insight, "call": call})
    return insight


def _policy(rules: list[dict]) -> dict:
    policy = {"top_k": 5, "context_chars": 50000}
    for rule in rules:
        if rule["layer"] == "L2":
            policy.update(rule["patch"])
    return policy


def _prompt(rules: list[dict]) -> str:
    return "\n".join(rule["patch"]["instruction"] for rule in rules if rule["layer"] == "L1")


def _adapter(rules: list[dict]) -> str | None:
    return next((rule["patch"]["adapter"] for rule in reversed(rules)
                 if rule["layer"] == "L3"), None)


def _run_qa(data: Path, output: Path, rules: list[dict], args: argparse.Namespace) -> list[dict]:
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        expected = sum(len(row["qa"]) for row in _read(data))
        try:
            return _rows(output, expected)
        except RuntimeError:
            output.unlink()
    policy = _policy(rules)
    prompt_path = output.with_suffix(".prompt.txt")
    prompt_path.write_text(_prompt(rules), encoding="utf-8")
    l3_rule = next((rule for rule in reversed(rules) if rule["layer"] == "L3"), None)
    model = f"openai/{l3_rule['patch']['model']}" if l3_rule else args.qa_model
    cmd = [sys.executable, "-u", str(Path(__file__).with_name("run_eval.py")),
           "--compressor", "light-memory", "--direct-qa", "--model", model,
           "--data-path", str(data), "--output", str(output),
           "--persist-dir", str(args.memory_dir), "--top-k", str(policy["top_k"]),
           "--retrieval-context-chars", str(policy["context_chars"]),
           "--qa-max-tokens", "256", "--half-life", "9999", "--no-org",
           "--workers", str(args.workers), "--prompt-append", str(prompt_path)]
    env = {**os.environ, "OPENAI_API_BASE": args.base_url, "OPENAI_API_KEY": "dummy",
           "LITELLM_LOG": "ERROR", "LOCOMO_DISABLE_THINKING": "1"}
    with output.with_suffix(".log").open("w", encoding="utf-8") as log:
        result = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"QA runner failed ({result.returncode}): {output.with_suffix('.log')}")
    return _rows(output, sum(len(row["qa"]) for row in _read(data)))


def _subset(train: list[dict], selected: set[str], path: Path) -> int:
    subset = []
    for row in train:
        kept = [qa for qa in row["qa"] if
                f"{row['sample_id']}:{qa['_source_index']}" in selected]
        if kept:
            subset.append({**row, "qa": kept})
    _write(path, subset)
    return sum(len(row["qa"]) for row in subset)


def _route(reflector: ModelSelfReflector, insights: list[dict], rules: list[dict], path: Path,
           *, l3_enabled: bool = False) -> str:
    if path.exists():
        return _read(path)["layer"]
    counts = Counter("pass" if item["score"] >= 0.8 else "fail" for item in insights)
    examples = sorted(insights, key=lambda row: row["score"])[:8] + sorted(
        insights, key=lambda row: row["score"], reverse=True)[:8]
    prompt = (
        "Choose one layer for this LoCoMo memory-system evolution epoch. "
        "L1 edits the answerer's memory-use instructions. L2 edits executable retrieval policy "
        "(top_k 2..12, context_chars 20000..60000). "
        + ("L3 performs LoRA SFT of the answerer on labeled evolution questions. " if l3_enabled else "")
        + "Choose based on the failure evidence, not a fixed schedule. "
        + f"Reply JSON only with layer ({'L1, L2, or L3' if l3_enabled else 'L1 or L2'}) and rationale.\n"
        f"Outcome counts: {dict(counts)}\nActive rules: {json.dumps(rules, ensure_ascii=False)}\n"
        f"Representative analyses: {json.dumps(examples, ensure_ascii=False)}"
    )
    call = _llm(reflector, prompt)
    layer = call["payload"].get("layer")
    if layer not in (("L1", "L2", "L3") if l3_enabled else ("L1", "L2")):
        raise RuntimeError(f"invalid routed layer: {layer!r}")
    _write(path, {"layer": layer, "call": call})
    return layer


def _train_l3(batch_rows: list[dict], rules: list[dict], path: Path,
              args: argparse.Namespace) -> list[dict]:
    if path.exists():
        return _read(path)["rules"]
    path.parent.mkdir(parents=True, exist_ok=True)
    roll = path.parent / "sft_roll.jsonl"
    roll.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in batch_rows),
                    encoding="utf-8")
    prompt = path.parent / "sft_prompt.txt"
    prompt.write_text(_prompt(rules), encoding="utf-8")
    adapter = (path.parent / "adapter").resolve()
    command = [str(args.l3_trainer.resolve()), "--roll", str(roll.resolve()),
               "--train-split", str(args.train.resolve()),
               "--output", str(adapter), "--base-model", str(args.l3_base_model),
               "--prompt-append", str(prompt.resolve()), "--max-steps", str(args.l3_max_steps),
               "--adapter-model", args.l3_adapter_model]
    if parent := _adapter(rules):
        command.extend(["--parent-adapter", parent])
    with (path.parent / "train.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
    if result.returncode or not (adapter / "adapter_config.json").exists():
        raise RuntimeError(f"L3 training failed: {path.parent / 'train.log'}")
    updated = rules + [{"id": f"rule_{len(rules)+1}", "layer": "L3",
                        "patch": {"adapter": str(adapter), "model": args.l3_adapter_model},
                        "hypothesis": "Supervised LoRA adaptation on labeled evolution questions",
                        "evidence_task_ids": [_key(row) for row in batch_rows]}]
    _write(path, {"rules": updated, "training_log": str(path.parent / "train.log")})
    return updated


def _edit(reflector: ModelSelfReflector, insights: list[dict], rules: list[dict], layer: str,
          path: Path) -> list[dict]:
    if path.exists():
        return _read(path)["rules"]
    output_schema = ({"instruction": "one concise reusable memory-use instruction"} if layer == "L1"
                     else {"top_k": "integer 2..12", "context_chars": "integer 20000..60000"})
    prompt = (
        f"You are editing only {layer} of a LoCoMo conversational memory system. "
        "Use the 16 analysed training trajectories to propose one narrow rule. "
        "Do not encode a specific question's answer, person, date, or gold phrase into the rule. "
        "Avoid repeating active rules. Return JSON only with keys patch, hypothesis, evidence_task_ids. "
        f"The patch must match {json.dumps(output_schema)}. "
        "L1 is appended to the QA system prompt. L2 controls the memory retriever.\n"
        f"Active rules: {json.dumps(rules, ensure_ascii=False)}\n"
        f"Analyses: {json.dumps(insights, ensure_ascii=False)}"
    )
    call = _llm(reflector, prompt)
    patch = call["payload"].get("patch", {})
    if layer == "L1":
        instruction = patch.get("instruction") if isinstance(patch, dict) else None
        if not isinstance(instruction, str) or not instruction.strip() or len(instruction) > 800:
            raise RuntimeError("model supplied no executable L1 instruction")
        patch = {"instruction": instruction.strip()}
    else:
        if not isinstance(patch, dict):
            raise RuntimeError("model supplied no executable L2 policy")
        try:
            top_k, context_chars = int(patch["top_k"]), int(patch["context_chars"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("model supplied an invalid L2 policy") from exc
        if not (2 <= top_k <= 12 and 20000 <= context_chars <= 60000):
            raise RuntimeError("model supplied an out-of-range L2 policy")
        patch = {"top_k": top_k, "context_chars": context_chars}
    evidence_ids = call["payload"].get("evidence_task_ids", [])
    allowed = {item["task_id"] for item in insights}
    if not isinstance(evidence_ids, list) or not evidence_ids or not set(evidence_ids) <= allowed:
        correction = _llm(
            reflector,
            "The proposed patch below cited invalid task ids. Select the training analyses "
            "that actually support this exact patch. Return JSON only with the key "
            "evidence_task_ids, containing one or more ids from allowed_task_ids. "
            "If none support it, return an empty list.\n"
            f"patch: {json.dumps(patch, ensure_ascii=False)}\n"
            f"allowed_task_ids: {json.dumps(sorted(allowed))}\n"
            f"analyses: {json.dumps(insights, ensure_ascii=False)}",
        )
        call["evidence_correction"] = correction
        evidence_ids = correction["payload"].get("evidence_task_ids", [])
        if not isinstance(evidence_ids, list) or not evidence_ids or not set(evidence_ids) <= allowed:
            raise RuntimeError("edit cites no valid training evidence after correction")
    updated = rules + [{"id": f"rule_{len(rules)+1}", "layer": layer, "patch": patch,
                        "hypothesis": call["payload"].get("hypothesis", ""),
                        "evidence_task_ids": evidence_ids}]
    _write(path, {"rules": updated, "call": call})
    return updated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--memory-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--qa-model", default="openai/qwen3.5-4b")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--reflection-model", default="qwen3.5-4b")
    parser.add_argument("--l3-trainer", type=Path,
                        help="executable that trains a LoRA adapter and makes it available to QA")
    parser.add_argument("--l3-base-model", default=".models/Qwen3.5-4B")
    parser.add_argument("--l3-adapter-model", default="locomo-l3")
    parser.add_argument("--l3-max-steps", type=int, default=0)
    parser.add_argument("--layer-schedule", default="",
                        help="optional fixed layer per epoch, e.g. L1,L1,L2,L2; empty uses model routing")
    args = parser.parse_args()
    schedule = [part.strip().upper() for part in args.layer_schedule.split(",") if part.strip()]
    allowed_layers = ("L1", "L2", "L3") if args.l3_trainer else ("L1", "L2")
    if schedule and (len(schedule) != args.epochs or any(layer not in allowed_layers for layer in schedule)):
        parser.error(f"--layer-schedule must contain exactly one of {allowed_layers} per epoch")
    train = _read(args.train)
    expected = sum(len(row["qa"]) for row in train)
    if expected != 154:
        raise RuntimeError(f"evolution file must contain 154 questions, found {expected}")
    baseline = _rows(args.baseline, expected)
    args.outdir.mkdir(parents=True, exist_ok=True)
    reflector = ModelSelfReflector(provider="openai", model=args.reflection_model,
                                   base_url=args.base_url, max_tokens=1200)
    rules_path = args.outdir / "rules.json"
    rules = _read(rules_path) if rules_path.exists() else []
    keys = [_key(row) for row in baseline]
    if len(set(keys)) != expected:
        raise RuntimeError("baseline question IDs are not unique")
    for epoch in range(1, args.epochs + 1):
        pool_path = args.outdir / f"epoch{epoch}" / "pool.jsonl"
        pool = baseline if epoch == 1 else _run_qa(args.train, pool_path, rules, args)
        insights = [_analyse(reflector, row, args.outdir / f"epoch{epoch}") for row in pool]
        router_path = args.outdir / f"epoch{epoch}" / "router.json"
        if schedule:
            layer = schedule[epoch - 1]
            if router_path.exists() and _read(router_path).get("layer") != layer:
                raise RuntimeError(f"epoch {epoch} already uses a different layer")
            _write(router_path, {"layer": layer, "mode": "fixed_schedule", "schedule": schedule})
        else:
            layer = _route(reflector, insights, rules, router_path,
                           l3_enabled=bool(args.l3_trainer))
        for batch, start in enumerate(range(0, expected, args.batch_size), 1):
            batch_dir = args.outdir / f"epoch{epoch}" / f"batch{batch}"
            selected = set(keys[start:start + args.batch_size])
            stage_data = batch_dir / "questions.json"
            count = _subset(train, selected, stage_data)
            if count != len(selected):
                raise RuntimeError(f"batch {batch} question selection failed")
            if epoch == 1 and batch == 1:
                batch_rows = [row for row in pool if _key(row) in selected]
            else:
                batch_rows = _run_qa(stage_data, batch_dir / "roll.jsonl", rules, args)
            if layer == "L3":
                rules = _train_l3(batch_rows, rules, batch_dir / "edit.json", args)
            else:
                batch_insights = [_analyse(reflector, row, batch_dir) for row in batch_rows]
                rules = _edit(reflector, batch_insights, rules, layer, batch_dir / "edit.json")
            _write(rules_path, rules)
            print(json.dumps({"epoch": epoch, "batch": batch, "layer": layer,
                              "questions": count, "score": sum(row["score"] for row in batch_rows) / count,
                              "rules": len(rules)}), flush=True)
    print(json.dumps({"status": "evolution_complete", "rules": str(rules_path),
                      "test_opened": False}), flush=True)


if __name__ == "__main__":
    main()
