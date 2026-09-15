"""WebShopTask — wraps one WebShop episode as a LayerEvo task.

Tasks are pinned by ``session_id`` (product id + instruction index) so the
same environment state can be replayed across agent versions — the
foundation of the paired-run comparisons in paper §4.3.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from layerevo.core.runtime import BaseTask

logger = logging.getLogger(__name__)

_TASK_INSTRUCTIONS = (
    "Shop for products matching the instruction using the Act tool: "
    "search with 'search[<query>]' and interact with pages via 'click[<button>]'. "
    "Click 'buy now' on a product that satisfies ALL attribute constraints."
)


@dataclass
class WebShopTask(BaseTask):
    """A single WebShop shopping episode.

    Fields:
        session_id: WebShop session identifier (e.g. ``"1_1"``); pins the
            product and instruction for reproducible paired runs.
        instruction: The natural-language shopping instruction (filled at
            reset time if empty).
    """

    # BaseTask.description has no default; make it optional for this task type
    # (the description is rewritten from the landing observation at run time).
    description: str | list = ""
    session_id: str = ""
    instruction: str = ""

    def __post_init__(self) -> None:
        if not self.session_id and not self.instruction:
            raise ValueError("WebShopTask requires a session_id (or a free-form instruction)")
        if not self.description:
            if self.instruction:
                self.description = f"{self.instruction}\n\n{_TASK_INSTRUCTIONS}"
            else:
                self.description = f"WebShop session {self.session_id}.\n\n{_TASK_INSTRUCTIONS}"
        if not self.success_criteria:
            self.success_criteria = "A product satisfying all instruction constraints is purchased."
        self.metadata.setdefault("task_id", self.task_id)
        self.metadata.setdefault("task_source", "webshop")
        if self.max_steps == 50:  # BaseTask default — tighten for WebShop
            self.max_steps = 15

    @property
    def task_id(self) -> str:
        return f"webshop:{self.session_id or 'adhoc'}"

    def bind_observation(self, observation: str, instruction: str | None = None) -> None:
        """Reset the task text from the environment's landing observation."""
        from .env import extract_instruction

        instr = instruction if instruction is not None else extract_instruction(observation)
        if instr:
            self.instruction = instr
        self.description = f"{instr or self.instruction}\n\nPage:\n{observation}\n\n{_TASK_INSTRUCTIONS}"


def load_webshop_tasks(
    session_ids: list[str] | None = None,
    instructions: dict[str, str] | None = None,
    max_tasks: int | None = None,
) -> list[WebShopTask]:
    """Load WebShop tasks from pinned session ids.

    Args:
        session_ids: Session identifiers (e.g. from the WebShop dev split).
            If None, returns an empty list — session ids must come from the
            environment's data files (see the WebShop repo's data/).
        instructions: Optional mapping session_id -> instruction text, for
            building task descriptions without a reset.
        max_tasks: Cap on the number of tasks returned.

    Returns:
        List of WebShopTask, one per session id.
    """
    instructions = instructions or {}
    tasks = [
        WebShopTask(
            session_id=sid,
            instruction=instructions.get(sid, ""),
            metadata={"task_id": "", "task_source": "webshop", "session_id": sid},
        )
        for sid in (session_ids or [])
    ]
    for t in tasks:
        t.metadata["task_id"] = t.task_id
    if max_tasks:
        tasks = tasks[:max_tasks]
    logger.info("Loaded %d WebShop tasks", len(tasks))
    return tasks


def make_task_groups_by_difficulty(tasks: list[WebShopTask]) -> dict[str, list[Any]]:
    """Group tasks by instruction length as a coarse difficulty proxy (§4.2)."""
    groups: dict[str, list[WebShopTask]] = {"short": [], "medium": [], "long": []}
    for t in tasks:
        n = len(t.instruction.split())
        bucket = "short" if n <= 10 else ("medium" if n <= 25 else "long")
        groups[bucket].append(t)
    return {k: v for k, v in groups.items() if v}