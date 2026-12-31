from __future__ import annotations
import hashlib, json, random, re
from pathlib import Path
from typing import Any

def load_prompt(name, env):
    return Path(__file__).with_name("rollout_system.txt").read_text()


_CHOICE_LABELS = ["A", "B", "C", "D", "E", "F", "G"]

def _coerce_choices(raw_choices: Any) -> list[dict]:
    if isinstance(raw_choices, list):
        choices: list[dict] = []
        for idx, item in enumerate(raw_choices):
            if isinstance(item, dict):
                label = str(item.get("label") or _CHOICE_LABELS[idx]).strip()
                text = str(item.get("text") or item.get("content") or "").strip()
            else:
                label = _CHOICE_LABELS[idx]
                text = str(item).strip()
            if text:
                choices.append({"label": label, "text": text})
        return choices

    if isinstance(raw_choices, dict):
        labels = sorted(raw_choices.keys())
        return [
            {"label": str(label).strip(), "text": str(raw_choices[label]).strip()}
            for label in labels
            if str(raw_choices[label]).strip()
        ]

    return []

def _coerce_theorem_types(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    if raw is None:
        return []
    text = str(raw).strip()
    return [text] if text else []

def _normalize_label(text: str) -> str:
    return str(text).strip().upper().rstrip(".):")

def _normalize_item(item: dict, row_idx: int, source_path: str) -> dict:
    mcq = item.get("mcq", {}) if isinstance(item.get("mcq"), dict) else {}
    question = str(mcq.get("question") or item.get("question") or "").strip()
    choices = _coerce_choices(mcq.get("choices") or item.get("choices") or [])
    correct = mcq.get("correct_choice") or item.get("correct_choice") or {}

    if isinstance(correct, dict):
        correct_label = _normalize_label(correct.get("label", ""))
        correct_text = str(correct.get("text") or "").strip()
    else:
        correct_label = _normalize_label(correct)
        correct_text = ""

    choice_by_label = {
        _normalize_label(choice["label"]): choice["text"]
        for choice in choices
    }
    if correct_label and not correct_text:
        correct_text = choice_by_label.get(correct_label, "")
    if correct_label and correct_text and correct_label not in choice_by_label:
        choices.append({"label": correct_label, "text": correct_text})
        choices.sort(key=lambda choice: _CHOICE_LABELS.index(choice["label"]) if choice["label"] in _CHOICE_LABELS else len(_CHOICE_LABELS))
        choice_by_label[correct_label] = correct_text

    month = str(item.get("month") or "").strip()
    item_no = item.get("no", row_idx + 1)
    item_id = f"{month}:{item_no}" if month else str(item_no)

    return {
        "id": item_id,
        "month": month,
        "no": item_no,
        "paper_link": str(item.get("paper_link") or "").strip(),
        "theorem": str(item.get("theorem") or "").strip(),
        "sketch": str(item.get("sketch") or "").strip(),
        "theorem_type": _coerce_theorem_types(item.get("theorem_type")),
        "question": question,
        "choices": choices,
        "correct_choice": {
            "label": correct_label,
            "text": correct_text,
        },
        "source_path": source_path,
    }

class ChoiceShuffler:
    shuffle_choices = True

    @staticmethod
    def _item_shuffle_seed(item_id: str, seed: int) -> int:
        digest = hashlib.sha256(f'{seed}:{item_id}'.encode('utf-8')).hexdigest()
        return int(digest[:16], 16)

    def _shuffle_item_choices(self, item: dict, seed: int) -> dict:
        if not self.shuffle_choices:
            return {**item, 'choices': [dict(c) for c in item['choices']], 'correct_choice': dict(item['correct_choice'])}
        shuffled_choices = [dict(c) for c in item['choices']]
        rng = random.Random(self._item_shuffle_seed(str(item['id']), seed))
        rng.shuffle(shuffled_choices)
        original_correct = _normalize_label(item['correct_choice']['label'])
        remapped_choices: list[dict] = []
        new_correct_choice = dict(item['correct_choice'])
        for idx, choice in enumerate(shuffled_choices):
            new_label = _CHOICE_LABELS[idx]
            old_label = _normalize_label(choice['label'])
            remapped_choices.append({'label': new_label, 'text': choice['text']})
            if old_label == original_correct:
                new_correct_choice = {'label': new_label, 'text': choice['text']}
        transformed = dict(item)
        transformed['choices'] = remapped_choices
        transformed['correct_choice'] = new_correct_choice
        return transformed

def _build_system(skill_content: str) -> str:
    if skill_content.strip():
        skill_section = f"## Skill\n{skill_content.strip()}\n\n"
    else:
        skill_section = ""
    return load_prompt("rollout_system", env="livemathematicianbench").format(skill_section=skill_section)

def _format_choices(choices: list[dict]) -> str:
    return "\n".join(
        f"{choice['label']}. {choice['text']}"
        for choice in choices
    )

def _build_user(
    item: dict,
    *,
    use_theorem: bool = False,
    use_sketch: bool = False,
    diagnostic_mode: bool = False,
    diagnostic_instruction: str = "",
    diagnostic_trace_context: str = "",
) -> str:
    parts = [f"## Question\n{item['question']}", f"## Choices\n{_format_choices(item['choices'])}"]
    if use_theorem and item.get("theorem"):
        parts.append(f"## Theorem\n{item['theorem']}")
    if use_sketch and item.get("sketch"):
        parts.append(f"## Proof Sketch\n{item['sketch']}")
    if diagnostic_trace_context.strip():
        parts.append(
            "## Previous Codex Trace Snapshot\n"
            "This is a partial transcript from an earlier attempt. Use it as your current reasoning context.\n\n"
            f"{diagnostic_trace_context.strip()}"
        )
    if diagnostic_mode and diagnostic_instruction.strip():
        parts.append(f"## Training Readout\n{diagnostic_instruction.strip()}")
    return "\n\n".join(parts)
