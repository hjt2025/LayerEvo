"""OfficeQA scoring with the pinned upstream reward function; no judge model."""

import re

from layerevo.core.events import EvalResult
from recipe.officeqa.vendor.reward import score_answer


def extract_answer(output: str) -> str:
    matches = re.findall(r"<FINAL_ANSWER>\s*(.*?)\s*</FINAL_ANSWER>", output or "", re.I | re.S)
    if matches:
        return matches[-1].strip()
    matches = re.findall(r"^\s*FINAL\s+ANSWER\s*[:：]\s*(.+)$", output or "", re.I | re.M)
    return matches[-1].strip() if matches else (output or "").strip()


def evaluate_answer(output: str, expected: str, tolerance: float = 0.01) -> EvalResult:
    prediction = extract_answer(output)
    score = score_answer(ground_truth=expected, predicted=prediction, tolerance=tolerance)
    return EvalResult(passed=bool(score), score=score, reward=score,
                      reason="official scorer: match" if score else "official scorer: no match")
