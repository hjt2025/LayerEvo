"""Build verified SpreadsheetBench SFT examples from the evolution split.

Passing rollouts contribute their final successful assistant action. Failed
rollouts contribute nothing unless a separate reflector repairs the program
and the official workbook comparator accepts a fresh, isolated execution.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from benchmarks.spreadsheetbench.supervision import filter_complete_trajectories

REPO = Path(__file__).resolve().parents[2]
BENCH = REPO / ".external/SpreadsheetBench"
sys.path.insert(0, str(BENCH / "inference"))
sys.path.insert(0, str(BENCH / "evaluation"))

from code_exec import extract_code  # noqa: E402
from evaluation import compare_workbooks, resolve_golden_file  # noqa: E402


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _field(prompt: str, name: str) -> str:
    match = re.search(rf"^### {re.escape(name)}\s*\n([^\n]+)", prompt, re.MULTILINE)
    if not match:
        raise ValueError(f"task prompt has no {name}")
    return match.group(1).strip()


def _mount_relative(path: str, *, prefix: str) -> Path:
    root = Path("/mnt/data")
    absolute = Path(path)
    if not absolute.is_absolute() or root not in absolute.parents:
        raise ValueError(f"path is outside /mnt/data: {path}")
    relative = absolute.relative_to(root)
    if not relative.parts or relative.parts[0] != prefix or ".." in relative.parts:
        raise ValueError(f"unexpected {prefix} path: {path}")
    return relative


def load_evolution_roll(conversations: Path, evaluation: Path, split: Path,
                        *, allowed_missing: set[str] | None = None) -> tuple[list[dict], dict[str, dict]]:
    splits = _load_json(split)
    if splits.get("test_cases") != 1:
        raise ValueError("this verifier requires the one-case SpreadsheetBench-Verified split")
    allowed = {str(value) for value in splits["evolve"]}
    heldout = {str(value) for value in splits["test"]}
    if not allowed or allowed & heldout:
        raise ValueError("evolution and held-out task IDs overlap or are empty")
    scores = {str(row["id"]): row for row in _load_json(evaluation)
              if str(row["id"]) in allowed}
    rows: dict[str, dict] = {}
    for line in conversations.open(encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        task_id = str(row["id"])
        if task_id not in allowed:
            raise ValueError(f"conversation outside evolution split: {task_id}")
        if task_id in rows:
            raise ValueError(f"duplicate conversation for task {task_id}")
        turns = row.get("conversation")
        if not isinstance(turns, list) or len(turns) < 3 or len(turns) % 2 != 1 or not all(
            isinstance(turn, str) for turn in turns
        ):
            raise ValueError(f"invalid conversation for task {task_id}")
        rows[task_id] = row
    expected = allowed - (allowed_missing or set())
    score_only = set(scores) - expected
    if (set(rows) != expected or expected - set(scores)
            or not score_only <= (allowed_missing or set())
            or any(int(scores[task_id].get("hard_restriction", 0))
                   or any(scores[task_id].get("test_case_results", []))
                   for task_id in score_only)):
        raise ValueError(f"incomplete evolution roll: conversations={len(rows)}, scores={len(scores)}, "
                         f"expected={len(expected)}")
    scores = {task_id: scores[task_id] for task_id in expected}
    if any(len(row.get("test_case_results", [])) != 1 for row in scores.values()):
        raise ValueError("one-case evaluation results are required for repair verification")
    return [rows[task_id] for task_id in sorted(expected)], scores


def unusable_input_ids(split: Path, dataset: Path) -> set[str]:
    """Identify split tasks the runner skips because no input workbook exists."""
    allowed = {str(value) for value in _load_json(split)["evolve"]}
    catalog = {str(row["id"]): row for row in _load_json(dataset / "dataset.json")}
    missing = set()
    for task_id in allowed:
        row = catalog.get(task_id)
        folder = dataset / row["spreadsheet_path"] if row else None
        if not folder or not folder.is_dir() or not any(
            path.suffix == ".xlsx" and "golden" not in path.name.lower()
            and "answer" not in path.name.lower() for path in folder.iterdir()
        ):
            missing.add(task_id)
    return missing


def _messages(turns: list[str]) -> list[dict]:
    return [{"role": "user" if index % 2 == 0 else "assistant", "content": text}
            for index, text in enumerate(turns)]


def repair_preflight(row: dict, dataset: Path, golden_root: Path) -> str | None:
    task_id = str(row["id"])
    try:
        prompt = row["conversation"][0]
        input_rel = _mount_relative(_field(prompt, "spreadsheet_path"), prefix="spreadsheet")
        _mount_relative(_field(prompt, "output_path"), prefix="outputs")
        source = dataset / input_rel
        if not source.is_file() or not zipfile.is_zipfile(source):
            return "missing or invalid input workbook"
        resolve_golden_file(str(dataset), task_id, ("1_{id}_golden.xlsx", "initial_golden.xlsx"),
                            1, str(golden_root))
    except (ValueError, FileNotFoundError) as exc:
        return str(exc)
    return None


def successful_example(row: dict, score: dict, *, source_run: str) -> dict | None:
    cases = score.get("test_case_results", [])
    if int(score.get("hard_restriction", 0)) != 1 or not cases or not all(value == 1 for value in cases):
        return None
    turns = row["conversation"]
    final_action = turns[-2]
    code = extract_code(final_action)
    if not code.strip():
        return None
    return {
        "task_id": str(row["id"]), "source": "environment_pass",
        "prompt_messages": _messages(turns[:-2]), "completion": final_action,
        "verification": {"hard_restriction": 1, "test_case_results": cases,
                         "source_run": source_run},
        "lineage": {"conversation_sha256": _sha(json.dumps(turns, ensure_ascii=False)),
                    "completion_sha256": _sha(final_action)},
    }


def successful_turn_examples(row: dict, score: dict, *, source_run: str) -> list[dict]:
    """Supervise executable actions along a passing trajectory, including inspection."""
    final = successful_example(row, score, source_run=source_run)
    if final is None:
        return []
    turns = row["conversation"]
    examples = []
    for index in range(1, len(turns) - 2, 2):
        action, feedback = turns[index:index + 2]
        code = extract_code(action)
        try:
            compile(code, "<successful_spreadsheet_action>", "exec")
        except SyntaxError:
            continue
        if re.search(r"Environment validation failed\.|Traceback|\b[A-Za-z]*Error\b|\bException\b|"
                     r"Error occur when running code", feedback):
            continue
        examples.append({
            "task_id": str(row["id"]),
            "example_id": f"{row['id']}:turn_{(index + 1) // 2}",
            "source": "environment_pass_intermediate",
            "action_feedback": feedback,
            "prompt_messages": _messages(turns[:index]),
            "completion": action,
            "verification": {"hard_restriction": 1, "test_case_results": [1],
                             "source_run": source_run, "turn_index": index},
            "lineage": {"conversation_sha256": _sha(json.dumps(turns, ensure_ascii=False)),
                        "completion_sha256": _sha(action)},
        })
    final["example_id"] = f"{row['id']}:turn_{(len(turns) - 1) // 2}"
    examples.append(final)
    return examples


def _standalone_success(row: dict, *, output_dir: Path, dataset: Path,
                        golden_root: Path, image: str) -> dict:
    task_id = str(row["id"])
    source_hash = _sha(json.dumps(row["conversation"], ensure_ascii=False))
    artifact = output_dir / "standalone_success" / f"{task_id}.json"
    if artifact.exists():
        saved = _load_json(artifact)
        if saved.get("source_sha256") != source_hash:
            raise ValueError(f"cached standalone result is from another rollout: {artifact}")
        return saved["verification"]
    code = extract_code(row["conversation"][-2])
    reason = repair_preflight(row, dataset, golden_root)
    verification = ({"passed": False, "feedback": reason, "exit_code": None}
                    if reason else verify_repair(row, code, dataset=dataset,
                                                 golden_root=golden_root, image=image))
    _write_json(artifact, {"task_id": task_id, "source_sha256": source_hash,
                           "verification": verification})
    return verification


def _reflection_response(prompt, *, model, base_url, provider, temperature, max_tokens):
    system = "Diagnose and repair SpreadsheetBench programs using execution evidence. Never inspect golden workbooks."
    if provider == "anthropic":
        from anthropic import Anthropic
        client = Anthropic(base_url=base_url, api_key=os.environ.get(
            "ANTHROPIC_AUTH_TOKEN", os.environ.get("ANTHROPIC_API_KEY", "")))
        response = client.messages.create(
            model=model, system=system, messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens, thinking={"type": "disabled"},
            extra_body={"temperature": temperature})
        return "\n".join(part.text for part in response.content if part.type == "text")
    from openai import OpenAI
    client = OpenAI(base_url=base_url, api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    response = client.chat.completions.create(
        model=model, messages=[{"role": "system", "content": system},
                               {"role": "user", "content": prompt}],
        temperature=temperature, max_tokens=max_tokens,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    return response.choices[0].message.content or ""


def _locate_error(row, feedback, **model_config):
    turns = row["conversation"]
    actions = (len(turns) - 1) // 2
    prompt = (
        "Locate the earliest consequential erroneous assistant action in this failed trajectory. "
        "Action numbers are 1-based; inspection alone is not an error. Use the task and tool "
        "observations as evidence. If the error cannot be localized, select action 1. "
        "Return JSON only: {\"error_turn\": integer, \"reason\": string, \"evidence\": string}.\n"
        + json.dumps({"task": turns[0], "actions": [
            {"turn": i + 1, "program": turns[2 * i + 1], "feedback": turns[2 * i + 2]}
            for i in range(actions)], "evaluation_feedback": feedback}, ensure_ascii=False))
    content = _reflection_response(prompt, **model_config).strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    try:
        diagnosis = json.loads(content)
        turn = diagnosis["error_turn"]
        if isinstance(turn, bool) or not isinstance(turn, int) or not 1 <= turn <= actions:
            raise ValueError("error_turn outside original trajectory")
        if not isinstance(diagnosis.get("reason"), str) or not isinstance(diagnosis.get("evidence"), str):
            raise ValueError("missing diagnosis evidence")
        return diagnosis
    except (ValueError, KeyError, TypeError):
        return {"error_turn": 1, "reason": "Invalid localization; restart from task", "evidence": content}


def _reflect(row, feedback, **model_config):
    prompt = (
        "Resume from the retained valid trajectory prefix and rethink the diagnosed error. "
        "Previous repaired actions and their execution feedback are included below; fix the "
        "latest attempt rather than repeating the original failed program. Return only one "
        "complete standalone Python program in a ```python block. Each action executes in "
        "a fresh container: inspect the workbook dynamically and include all required imports, "
        "loading and transformations; earlier variables or file changes do not persist. "
        "Write the exact requested output_path. Do not hardcode answer cells or inspect golden files.\n"
        + json.dumps({"conversation": row["conversation"],
                      "diagnosis": row.get("repair_diagnosis"),
                      "original_failed_suffix": row.get("original_failed_suffix"),
                      "environment_feedback": feedback}, ensure_ascii=False))
    return extract_code(_reflection_response(prompt, **model_config)).strip()


def repair_trajectory(row, *, diagnose, generate, verify, artifact_dir,
                      model, provider, max_rounds=5, max_attempts=5):
    if not 1 <= max_rounds <= 5:
        raise ValueError("Repair trajectory must have at most five action rounds")
    original = row["conversation"]
    if (len(original) - 1) // 2 > 5:
        raise ValueError("Original teacher trajectory exceeds five rounds")
    original_hash = _sha(json.dumps(original, ensure_ascii=False))
    diagnosis_path = artifact_dir / "localization.json"
    fingerprint = {"protocol": "error-localized-first-output-v2", "model": model, "provider": provider,
                   "failed_conversation_sha256": original_hash,
                   "max_trajectory_rounds": max_rounds, "max_attempts": max_attempts}
    feedback = row["repair_evaluation_feedback"]
    if diagnosis_path.exists():
        saved = _load_json(diagnosis_path)
        if saved["fingerprint"] != fingerprint:
            raise ValueError("cached localization has a different repair protocol")
        diagnosis = saved["diagnosis"]
    else:
        diagnosis = diagnose(row, feedback)
        _write_json(diagnosis_path, {"fingerprint": fingerprint, "diagnosis": diagnosis})
    error_turn = diagnosis["error_turn"]
    if not isinstance(error_turn, int) or isinstance(error_turn, bool) or not 1 <= error_turn <= (len(original) - 1) // 2:
        raise ValueError("invalid localized error turn")
    retained = error_turn - 1
    conversation = list(original[:1 + 2 * retained])
    suffix = original[1 + 2 * retained:]
    for attempt in range(1, min(max_attempts, max_rounds - retained) + 1):
        current = {**row, "conversation": list(conversation), "repair_diagnosis": diagnosis,
                   "original_failed_suffix": suffix}
        path = artifact_dir / f"attempt_{attempt}.json"
        context_hash = _sha(json.dumps(conversation, ensure_ascii=False))
        if path.exists():
            saved = _load_json(path)
            if saved["fingerprint"] != fingerprint or saved["context_sha256"] != context_hash:
                raise ValueError("cached correction has a different repair context")
            code, verification = saved["code"], saved["verification"]
        else:
            code = generate(current, feedback)
            verification = verify(row, code)
            _write_json(path, {"fingerprint": fingerprint, "context_sha256": context_hash,
                              "attempt": attempt, "trajectory_turn": retained + attempt,
                              "code": code, "verification": verification})
        example = repaired_example(current, code, verification, model=model, attempt=attempt)
        observation = verification.get('execution_feedback', verification.get('feedback', ''))
        conversation += [f"```python\n{code}\n```", observation]
        _write_json(artifact_dir / "trajectory.json", {
            "fingerprint": fingerprint, "diagnosis": diagnosis, "conversation": conversation,
            "retained_original_rounds": retained, "repair_rounds": attempt,
            "total_rounds": retained + attempt, "passed": bool(verification.get("passed"))})
        if example:
            example["prompt_messages"] = _messages(current["conversation"])
            example["repaired_conversation"] = conversation
            example["repair_diagnosis"] = diagnosis
            example["repair_trajectory_rounds"] = retained + attempt
            example["lineage"]["failed_conversation_sha256"] = original_hash
            example["lineage"]["repair_context_sha256"] = context_hash
            return example
        if verification.get('output_exists'):
            break
        feedback = observation
    return None


def verify_repair(row: dict, code: str, *, dataset: Path, golden_root: Path,
                  image: str, timeout: int = 120) -> dict:
    task_id = str(row["id"])
    prompt = row["conversation"][0]
    input_rel = _mount_relative(_field(prompt, "spreadsheet_path"), prefix="spreadsheet")
    output_rel = _mount_relative(_field(prompt, "output_path"), prefix="outputs")
    if task_id not in input_rel.parts or task_id not in output_rel.name:
        raise ValueError(f"task {task_id} has mismatched input/output paths")
    input_folder = dataset / input_rel.parent
    if not (dataset / input_rel).is_file():
        raise FileNotFoundError(dataset / input_rel)
    try:
        compile(code, "<reflected_spreadsheet_solution>", "exec")
    except SyntaxError as exc:
        return {"passed": False, "feedback": f"SyntaxError: {exc}", "exit_code": None}
    with tempfile.TemporaryDirectory(prefix=f"sb-repair-{task_id}-") as scratch:
        root = Path(scratch)
        destination = root / input_rel.parent
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(input_folder, destination,
                        ignore=shutil.ignore_patterns("*golden*", "*answer*"))
        tools_dir = dataset / "tools"
        if tools_dir.is_dir():
            shutil.copytree(tools_dir, root / "tools")
        result_path = root / output_rel
        result_path.parent.mkdir(parents=True, exist_ok=True)
        (root / "repair.py").write_text(code + "\n", encoding="utf-8")
        command = ["docker", "run", "--rm", "--network", "none", "--cpus", "2",
                   "--memory", "4g", "--pids-limit", "128", "--cap-drop", "ALL",
                   "--security-opt", "no-new-privileges", "--user", f"{os.getuid()}:{os.getgid()}",
                   "--mount", f"type=bind,src={root},dst=/mnt/data",
                   "--workdir", "/mnt/data", "--entrypoint", "python", image,
                   "/mnt/data/repair.py"]
        try:
            execution = subprocess.run(command, text=True, capture_output=True,
                                       timeout=timeout, check=False)
        except subprocess.TimeoutExpired:
            return {"passed": False, "feedback": f"execution timed out after {timeout}s", "exit_code": None,
                    "output_exists": result_path.is_file()}
        if execution.returncode:
            return {"passed": False, "feedback": (execution.stderr or execution.stdout)[-2500:],
                    "output_exists": result_path.is_file(),
                    "exit_code": execution.returncode}
        golden = resolve_golden_file(str(dataset), task_id,
                                     ("1_{id}_golden.xlsx", "initial_golden.xlsx"),
                                     1, str(golden_root))
        try:
            passed, detail = compare_workbooks(golden, str(result_path),
                                               row["instruction_type"],
                                               _field(prompt, "answer_position"))
        except (AttributeError, TypeError, ValueError, KeyError, FileNotFoundError,
                zipfile.BadZipFile) as exc:
            return {"passed": False,
                    "feedback": f"official workbook comparison raised {type(exc).__name__}: {exc}",
                    "exit_code": execution.returncode,
                    "output_exists": result_path.is_file(),
                    "execution_feedback": execution.stdout[-2500:],
                    "stdout_tail": execution.stdout[-1000:]}
        return {"passed": bool(passed), "feedback": detail or (
            "official workbook comparison passed" if passed else "official workbook comparison failed"),
                "exit_code": execution.returncode,
                "output_exists": result_path.is_file(), "stdout_tail": execution.stdout[-1000:],
                "execution_feedback": execution.stdout[-2500:]}


def repaired_example(row: dict, code: str, verification: dict, *, model: str,
                     attempt: int) -> dict | None:
    if not verification.get("passed"):
        return None
    completion = f"```python\n{code.rstrip()}\n```"
    return {
        "task_id": str(row["id"]), "source": "reflected_environment_pass",
        "prompt_messages": [{"role": "user", "content": row["conversation"][0]}],
        "completion": completion,
        "verification": {"hard_restriction": 1, "test_case_results": [1],
                         "repair_attempt": attempt, "feedback": verification["feedback"]},
        "lineage": {"reflection_model": model, "completion_sha256": _sha(completion),
                    "failed_conversation_sha256": _sha(json.dumps(row["conversation"], ensure_ascii=False))},
    }


def _training_token_counts(tokenizer, record: dict) -> tuple[int, int]:
    prompt = record["prompt_messages"]
    full = [*prompt, {"role": "assistant", "content": record["completion"]}]
    prompt_tokens = tokenizer.apply_chat_template(prompt, tokenize=True,
                                                  add_generation_prompt=True, enable_thinking=False)
    full_tokens = tokenizer.apply_chat_template(full, tokenize=True,
                                                add_generation_prompt=False, enable_thinking=False)
    prompt_ids = getattr(prompt_tokens, "input_ids", prompt_tokens)
    full_ids = getattr(full_tokens, "input_ids", full_tokens)
    if len(full_ids) <= len(prompt_ids) or full_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError(f"assistant target is not a suffix of the prompt: {record['task_id']}")
    return len(full_ids), len(full_ids) - len(prompt_ids)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conversations", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=BENCH / "data/spreadsheetbench_verified_400")
    parser.add_argument("--golden-root", type=Path, default=BENCH / "data/spreadsheetbench_verified_400_gt")
    parser.add_argument("--image", default="layerevo/spreadsheetbench-api:latest")
    parser.add_argument("--reflection-model", default="qwen3.5-4b")
    parser.add_argument("--reflection-provider", choices=("openai", "anthropic"), default="openai")
    parser.add_argument("--reflection-base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-repair-attempts", type=int, default=5)
    parser.add_argument("--max-repair-rounds", type=int, default=5,
                        help="total retained plus regenerated action rounds, hard limit 5")
    parser.add_argument("--max-failures", type=int, default=0,
                        help="0 processes all failures; positive limits correction attempts for a smoke run")
    parser.add_argument("--repair-workers", type=int, default=1)
    parser.add_argument("--successful-only", action="store_true")
    parser.add_argument("--supervise-successful-turns", action="store_true",
                        help="train on executable actions throughout each passing trajectory")
    parser.add_argument("--allow-missing-unusable", action="store_true",
                        help="allow only tasks without a usable input workbook to be absent")
    parser.add_argument("--verify-success-standalone", action="store_true",
                        help="replay final code in isolation; shorten SFT context only if it still passes")
    parser.add_argument("--tokenizer", default=str(REPO / ".models/Qwen3.5-4B"))
    parser.add_argument("--max-seq-length", type=int, default=4096)
    args = parser.parse_args()
    if (args.max_repair_attempts < 1 or args.max_failures < 0 or args.max_seq_length < 128
            or args.repair_workers < 1 or not 1 <= args.max_repair_rounds <= 5):
        parser.error("invalid attempt limit")
    if args.supervise_successful_turns and args.verify_success_standalone:
        parser.error("full-trajectory supervision cannot shorten successful prompts")
    missing = unusable_input_ids(args.splits, args.dataset) if args.allow_missing_unusable else set()
    rows, scores = load_evolution_roll(args.conversations, args.evaluation, args.splits,
                                       allowed_missing=missing)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    failures = []
    successful_ids = []
    standalone_passes = 0
    for row in rows:
        task_id = str(row["id"])
        example = successful_example(row, scores[task_id], source_run=args.conversations.name)
        if example:
            successful_ids.append(task_id)
            if args.verify_success_standalone:
                verification = _standalone_success(row, output_dir=args.output_dir,
                                                   dataset=args.dataset, golden_root=args.golden_root,
                                                   image=args.image)
                example["verification"]["standalone_pass"] = verification["passed"]
                if verification["passed"]:
                    example["prompt_messages"] = example["prompt_messages"][:1]
                    example["source"] = "environment_pass_standalone"
                    standalone_passes += 1
            records.extend(successful_turn_examples(row, scores[task_id],
                                                   source_run=args.conversations.name)
                           if args.supervise_successful_turns else [example])
        else:
            failures.append(row)
    _write_json(args.output_dir / "selection.json", {
        "evolution_tasks": len(rows), "environment_passes": len(successful_ids),
        "failures": len(failures), "success_ids": successful_ids,
        "failed_ids": [str(row["id"]) for row in failures],
    })
    success_action_examples = len(records)
    corrected = 0
    ineligible = {str(row["id"]): reason for row in failures
                  if (reason := repair_preflight(row, args.dataset, args.golden_root))}
    eligible_failures = [row for row in failures if str(row["id"]) not in ineligible]
    _write_json(args.output_dir / "repair_preflight.json", ineligible)
    selected_failures = (eligible_failures[:args.max_failures or None]
                         if not args.successful_only else [])
    def repair_one(row: dict) -> dict | None:
        task_id = str(row["id"])
        feedback = "Official evaluation: hard_restriction=0, test_case_results=" + str(
            scores[task_id].get("test_case_results", []))
        model_config = {"model": args.reflection_model, "provider": args.reflection_provider,
                        "base_url": args.reflection_base_url, "temperature": args.temperature,
                        "max_tokens": args.max_tokens}
        return repair_trajectory(
            {**row, "repair_evaluation_feedback": feedback},
            diagnose=lambda current, evaluation: _locate_error(current, evaluation, **model_config),
            generate=lambda current, observation: _reflect(current, observation, **model_config),
            verify=lambda current, code: verify_repair(current, code, dataset=args.dataset,
                                                       golden_root=args.golden_root, image=args.image),
            artifact_dir=args.output_dir / "corrections" / task_id / "localized_v1",
            model=args.reflection_model, provider=args.reflection_provider,
            max_rounds=args.max_repair_rounds, max_attempts=args.max_repair_attempts)

    if selected_failures:
        with ThreadPoolExecutor(max_workers=args.repair_workers) as executor:
            for index, (row, example) in enumerate(zip(selected_failures,
                                                        executor.map(repair_one, selected_failures)), 1):
                if example:
                    records.append(example)
                    corrected += 1
                print(json.dumps({"task_id": str(row["id"]), "corrected": bool(example),
                                  "processed_failures": index}), flush=True)
    ids = [row.get("example_id", row["task_id"]) for row in records]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate SFT task IDs")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    ready, overlength = [], []
    for record in records:
        total, target = _training_token_counts(tokenizer, record)
        record["tokens"] = {"total": total, "assistant_target": target}
        (ready if total <= args.max_seq_length else overlength).append(record)
    ready, rejected_trajectories = filter_complete_trajectories(records, args.max_seq_length, max_rounds=5)
    _write_json(args.output_dir / 'trajectory_filter.json', rejected_trajectories)
    for name, items in (("verified.jsonl", records), ("train.jsonl", ready),
                        ("overlength.jsonl", overlength)):
        output = args.output_dir / name
        temporary = output.with_suffix(".tmp")
        temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in items),
                             encoding="utf-8")
        temporary.replace(output)
    _write_json(args.output_dir / "manifest.json", {
        "source_conversations": str(args.conversations), "source_evaluation": str(args.evaluation),
        "split": str(args.splits), "evolution_tasks": len(rows),
        "unusable_missing_ids": sorted(missing),
        "environment_passes": len(rows) - len(failures),
        "standalone_successes": standalone_passes if args.verify_success_standalone else None,
        "supervise_successful_turns": args.supervise_successful_turns,
        "success_action_examples": success_action_examples,
        "failed_tasks": len(failures), "ineligible_repairs": len(ineligible),
        "eligible_failed_tasks": len(eligible_failures),
        "failed_tasks_processed": len(selected_failures),
        "repair_workers": args.repair_workers,
        "repair_protocol": "error-localized-v1", "max_repair_rounds": args.max_repair_rounds,
        "all_eligible_failures_processed": len(selected_failures) == len(eligible_failures),
        "verified_repairs": corrected, "verified_examples": len(records),
        "training_examples": len(ready), "overlength_examples": len(overlength),
        "tokenizer": str(args.tokenizer), "max_seq_length": args.max_seq_length,
        "reflection_model": None if args.successful_only else args.reflection_model,
        "reflection_provider": None if args.successful_only else args.reflection_provider,
        "heldout_used": False,
    })
    print(json.dumps({"status": "complete", "verified_examples": len(records),
                      "training_examples": len(ready), "overlength": len(overlength),
                      "environment_passes": len(rows) - len(failures),
                      "verified_repairs": corrected,
                      "output": str(args.output_dir / "train.jsonl")}), flush=True)


if __name__ == "__main__":
    main()
