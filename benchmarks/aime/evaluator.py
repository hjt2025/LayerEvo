"""Exact-answer evaluator for AIME 2026."""

from __future__ import annotations

import re
from collections.abc import Iterable

from layerevo.core.events import EvalResult

from .task import AIMETask

_FINAL_ANSWER = re.compile(r"final\s+answer\s*[:：]\s*(.+)", re.IGNORECASE)
_BOXED_ANSWER = re.compile(r"\\boxed\{\s*(\d{1,3})\s*\}")
_INTEGER = re.compile(r"\b\d{1,3}\b")


class AIMEEvaluator:
    """Scores an AIME response by exact match of its final integer answer."""

    async def evaluate(self, task: AIMETask, state) -> EvalResult:
        answer = self.extract_answer(message.content for message in state.messages if message.role == "assistant")
        return self.evaluate_answer(answer, task.answer)

    @staticmethod
    def extract_answer(outputs: Iterable[str]) -> str:
        """Extract the final declared answer, preferring ``FINAL ANSWER``."""
        text = "\n".join(output for output in outputs if isinstance(output, str))
        declared = list(_FINAL_ANSWER.finditer(text))
        candidate = declared[-1].group(1) if declared else text
        boxed = _BOXED_ANSWER.findall(candidate)
        if boxed:
            return boxed[-1]
        integers = _INTEGER.findall(candidate)
        return integers[-1] if integers else ""

    @staticmethod
    def evaluate_answer(answer: str, expected: str) -> EvalResult:
        passed = answer.isdigit() and int(answer) == int(expected)
        return EvalResult(
            passed=passed,
            score=1.0 if passed else 0.0,
            reward=1.0 if passed else 0.0,
            reason="exact integer match" if passed else f"expected {expected}; extracted {answer or 'none'}",
        )
