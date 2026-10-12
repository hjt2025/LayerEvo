from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from layerevo.core.events import EvalResult
from layerevo.rl.task import RLTask

DATASETS = {
    "dapo": ("dapo-math-17k.jsonl", "evolve", "zhuzilin/dapo-math-17k"),
    "aime2024": ("aime-2024.jsonl", "test", "zhuzilin/aime-2024"),
    "aime2025": ("aime-2025.jsonl", "test", "MathArena/aime_2025"),
}


def output_token_budget(requested, context_limit, prompt_tokens):
    if requested <= 0 or context_limit <= 0 or prompt_tokens < 0:
        raise ValueError("Token limits must be positive and prompt tokens nonnegative")
    available = min(context_limit, 32768) - prompt_tokens - 32
    if available <= 0:
        raise ValueError("Problem prompt exceeds the available context window")
    return min(requested, 32768, available)


def load_tasks(dataset, data_dir=Path("data/slime/retool")):
    filename, split, source = DATASETS[dataset]
    path = Path(data_dir) / filename
    tasks = []
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        prompt = row["prompt"]
        if isinstance(prompt, list):
            prompt = "\n\n".join(m["content"] for m in prompt if m["role"] == "user")
        label = str(row["label"]).strip()
        if not isinstance(prompt, str) or not prompt.strip() or not re.fullmatch(r"[+-]?\d+", label):
            raise ValueError(f"Invalid integer math record at {path}:{index + 1}")
        tasks.append(RLTask(
            description=prompt, label=label, task_type="math", max_steps=1,
            metadata={"task_id": f"{dataset}:{index + 1:05d}",
                      "task_source": source, "split": split},
        ))
    return tasks


def dataset_manifest(data_dir=Path("data/slime/retool")):
    result = {}
    for dataset, (filename, split, source) in DATASETS.items():
        path = Path(data_dir) / filename
        tasks = load_tasks(dataset, data_dir)
        result[dataset] = {
            "path": str(path.resolve()), "source": source, "split": split,
            "count": len(tasks), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    if result["aime2024"]["count"] != 30 or result["aime2025"]["count"] != 30:
        raise ValueError("Each AIME test set must contain exactly 30 problems")
    return result


class IntegerMathEvaluator:
    def __init__(self, label):
        self.label = label

    @staticmethod
    def extract_answer(text):
        # Accept declared answers only, never an intermediate derivation integer.
        answers = re.findall(
            r"(?:FINAL\s+ANSWER|Answer)\s*[:：]\s*\$?\s*([+-]?\d+)(?![\w/]|\.\d)"
            r"|\\boxed\{\s*([+-]?\d+)\s*\}", text, re.IGNORECASE,
        )
        return next((a or b for a, b in reversed(answers)), "")

    async def evaluate(self, event):
        prediction = self.extract_answer(event.final_output or "") if event.exit_reason == "done" else ""
        passed = bool(prediction) and int(prediction) == int(self.label)
        return EvalResult(
            passed=passed, score=float(passed), reward=float(passed),
            reason=f"prediction={prediction or 'none'}; exit_reason={event.exit_reason}",
        )
