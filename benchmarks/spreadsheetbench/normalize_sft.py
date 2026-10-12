"""Use executable Python blocks for teacher actions without changing their code."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

from benchmarks.spreadsheetbench.build_sft import extract_code, _training_token_counts


def normalize_example(row):
    if row.get("verification", {}).get("test_case_results") != [1] or row.get(
            "verification", {}).get("hard_restriction") != 1:
        raise ValueError("unverified teacher example")
    normalized = copy.deepcopy(row)
    code = extract_code(row["completion"])
    compile(code, "<teacher_target>", "exec")
    normalized["completion"] = f"```python\n{code}\n```"
    for message in normalized["prompt_messages"]:
        if message["role"] == "assistant":
            message["content"] = f"```python\n{extract_code(message['content'])}\n```"
    normalized["original_example_id"] = row.get("example_id", row["task_id"])
    normalized["example_id"] = f"normalized:{normalized['original_example_id']}"
    lineage = normalized.setdefault("lineage", {})
    lineage["original_completion_sha256"] = hashlib.sha256(row["completion"].encode()).hexdigest()
    lineage["completion_sha256"] = hashlib.sha256(normalized["completion"].encode()).hexdigest()
    normalized["normalization"] = "Python code unchanged; assistant protocol markup removed"
    return normalized


def normalize_examples(rows, skip_invalid=False):
    normalized, invalid, excluded_tasks = [], [], set()
    for row in rows:
        try:
            normalized.append(normalize_example(row))
        except SyntaxError as exc:
            if not skip_invalid:
                raise
            invalid.append({'task_id': row['task_id'],
                            'example_id': row.get('example_id', row['task_id']),
                            'error': str(exc)})
            if row.get('source') == 'environment_pass':
                excluded_tasks.add(str(row['task_id']))
    normalized = [row for row in normalized if str(row['task_id']) not in excluded_tasks]
    return normalized, invalid, sorted(excluded_tasks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--tokenizer", default=".models/Qwen3.5-4B")
    parser.add_argument("--source-model", default="DeepSeek-V4.1-Flash")
    parser.add_argument("--skip-invalid-targets", action="store_true",
                        help="Exclude non-executable targets and their affected passing trajectories")
    parser.add_argument("--allow-overlength", action="store_true",
                        help="Keep all verified examples for cumulative merging; filter by window later")
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    split = json.loads(args.splits.read_text())
    train, test = set(map(str, split['evolve'])), set(map(str, split['test']))
    original = [json.loads(line) for line in args.input.open() if line.strip()]
    for row in original:
        if str(row['task_id']) not in train or str(row['task_id']) in test:
            raise ValueError("teacher sample outside evolution split")
    rows, invalid, excluded_tasks = normalize_examples(original, args.skip_invalid_targets)
    if not rows:
        raise ValueError('no executable verified targets remain')
    for normalized in rows:
        total, target = _training_token_counts(tokenizer, normalized)
        normalized['tokens'] = {'total': total, 'assistant_target': target}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'verified.jsonl').write_text(
        ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
    counts = {}
    for length in (6656, 6144, 5632, 4096):
        selected = [row for row in rows if row['tokens']['total'] <= length]
        (args.output_dir / f'train_{length}.jsonl').write_text(
            ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in selected))
        counts[str(length)] = len(selected)
    if not args.allow_overlength and counts['6656'] != len(rows):
        raise ValueError("normalization changed the number of retained training examples")
    manifest = {'source': str(args.input), 'source_model': args.source_model,
                'teacher_model': args.source_model if 'deepseek' in args.source_model.lower() else None,
                'student_model': 'Qwen3.5-4B', 'examples': len(rows),
                'unique_tasks': len({row['task_id'] for row in rows}),
                'source_examples': len(original), 'invalid_targets': invalid,
                'excluded_trajectory_tasks': excluded_tasks,
                'window_example_counts': counts, 'heldout_used': False,
                'normalization': 'All assistant actions use Python fences; extracted code unchanged',
                'training_initialization': 'original base model with fresh LoRA'}
    (args.output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest), flush=True)


if __name__ == '__main__':
    main()
