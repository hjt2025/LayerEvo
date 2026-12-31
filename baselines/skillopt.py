"""SkillOpt baseline: bounded block-level text updates with a buffer of rejected proposals."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from baselines.common import check_skill, json_text, representatives, token_count

ROUNDS = 6
PATIENCE = 3
EDIT_BUDGET = 4
TOKEN_BUDGET = 2000
PROMPT_BUDGET = 42000
BATCH_SIZE = {
    'alfworld': 39,
    'livemathematicianbench': 35,
    'officeqa': 50,
    'spreadsheetbench': 40,
    'docvqa': 40,
    'searchqa': 80,
}


def blocks(skill: str) -> list[str]:
    return re.split(r'\n[ \t]*\n', skill.strip()) if skill.strip() else []


def apply_edits(skill: str, edits: list[dict[str, Any]]) -> str:
    original = blocks(skill)
    updated = original.copy()
    appended = []
    changed = set()
    if not isinstance(edits, list) or not 1 <= len(edits) <= EDIT_BUDGET:
        raise ValueError('Provide one to four edits')
    for edit in edits:
        index, text = edit['block'], edit['text']
        if type(index) is not int or not 0 <= index <= len(original) or not isinstance(text, str):
            raise ValueError(f'Choose an integer block from 0 to {len(original)} and supply text')
        if index == 0:
            if not text.strip():
                raise ValueError('Block 0 appends substantive text')
            appended.append(text.strip())
        else:
            if index in changed or text.strip() == original[index - 1]:
                raise ValueError('Replace or delete each existing block at most once')
            updated[index - 1] = text.strip()
            changed.add(index)
    return '\n\n'.join(filter(None, updated + appended))


async def propose(
    model,
    contract: dict[str, Any],
    views: list[dict[str, Any]],
    incumbent: str,
    rejected: list[dict[str, Any]],
    stage: Path,
    epoch: int,
    *,
    prompt_budget: int = PROMPT_BUDGET,
) -> str:
    def candidate(reply: dict[str, Any]) -> str:
        return apply_edits(incumbent, reply['edits']) if incumbent else reply['skill'].strip()

    def validate(reply: dict[str, Any]) -> None:
        if not incumbent:
            check_skill(reply['skill'], TOKEN_BUDGET)
        check_skill(candidate(reply), TOKEN_BUDGET)
        if not isinstance(reply['diagnosis'], str) or not reply['diagnosis'].strip():
            raise ValueError('State the training-evidence rationale for the edit')

    if incumbent:
        schema = (
            'Only the numbered skill_blocks are editable. Change at most four blocks. '
            'Block 0 appends; a positive integer replaces that existing block; empty text deletes it. '
            'Return {"edits":[{"block":0,"text":"new Markdown"}],"diagnosis":"training-based cause"}.'
        )
    else:
        schema = (
            'The initial skill is empty. Make one insertion by writing a complete concise Markdown skill. '
            'Return {"skill":"reusable Markdown","diagnosis":"training-based cause"}.'
        )
    instruction = (
        'Derive general rules that address recurring failure causes while preserving successful behavior. '
        'Do not edit or reproduce any training answer or benchmark instructions. '
        'Keep the resulting skill under 2000 tokens. Rejection notices give previous proposals to avoid.\n'
    )
    prior = [
        {
            'variant': entry['variant'],
            'gate': entry['gate'],
            'reason': entry['reason'],
            'proposal': entry['proposal'][:1600],
        }
        for entry in rejected[-3:]
    ]
    excerpt = 260
    while True:
        evidence = [
            {
                'score': row['score'],
                'passed': row['passed'],
                'task': row['task'][:excerpt],
                'steps': [
                    {
                        'action': step['action'][: max(32, excerpt // 2)],
                        'feedback': step['feedback'][: max(32, excerpt // 3)],
                    }
                    for step in row['steps'][-2:]
                ],
            }
            for row in views
        ]
        prompt = (
            instruction
            + json_text({
                'interface': contract,
                'skill_blocks': dict(enumerate(blocks(incumbent), 1)),
                'rejected_buffer': prior,
                'batch': evidence,
                'detailed_examples': representatives(views, 4),
            })
            + '\n'
            + schema
        )
        if token_count(prompt) <= prompt_budget:
            break
        excerpt //= 2
        if excerpt < 16:
            raise ValueError('SkillOpt batch does not fit the optimizer context')
    update = await model.json(prompt, stage / 'edits.json', validate)
    return candidate(update)


async def compress(model, contract: dict[str, Any], skill: str, stage: Path) -> str:
    def validate(reply: dict[str, Any]) -> None:
        check_skill(reply['skill'], TOKEN_BUDGET)

    reply = await model.json(
        'Consolidate duplicated guidance and compress the current skill to at most 2000 tokens. '
        'Preserve each distinct rule, its applicability, and required answer format. '
        'Return {"skill":"compressed Markdown"}.\n' + json_text({'interface': contract, 'skill': skill}),
        stage / 'compression.json',
        validate,
    )
    return reply['skill'].strip()
