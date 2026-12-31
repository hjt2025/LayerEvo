"""SpreadsheetBench adapter contract, protocol, and split validation (80 / 40 / 280)."""

from __future__ import annotations

import os
from pathlib import Path

from layerevo.io import REPO_ROOT
from layerevo.protocol import MAX_CONTEXT_TOKENS

BENCH = Path(os.environ.get('LAYEREVO_SPREADSHEET_BENCH', str(REPO_ROOT / '.external' / 'SpreadsheetBench')))
MAX_CODE_GENERATION_ROUNDS = 30
MAX_OUTPUT_TOKENS = 4096
CONTEXT_TOKENS = MAX_CONTEXT_TOKENS

PROTOCOL = (
    'Solve spreadsheet manipulation tasks by generating and executing Python. '
    'Inspect the provided input workbook when necessary. Follow the public instruction, '
    'answer position and output path. Maximum 30 code-generation rounds, 4096 output tokens '
    'per round. No ground-truth access. Skills must be reusable across workbooks; '
    'do not memorize task IDs, answers, filenames or worksheet-specific constants.'
)


def validate_splits(splits: dict) -> None:
    if [len(splits[s]) for s in ('train', 'val', 'test')] != [80, 40, 280]:
        raise ValueError('Require official 80/40/280 partition')
    if len(set(sum((splits[s] for s in ('train', 'val', 'test')), []))) != 400:
        raise ValueError('Split identities overlap')


def l1_contract() -> dict:
    return {
        'interface': 'Python code execution with returned output or traceback',
        'operations': 'Inspect and modify the provided workbook using executed Python; no native glob/read/grep or answer function',
        'scope': 'Use task-provided input/output paths and answer position; no ground-truth access',
        'feedback': (
            'Empty stdout does not imply execution failure or missing workbook data; '
            'inspect values explicitly when needed. A traceback identifies the failed operation, not an impossible task'
        ),
        'budget': {
            'code_generation_rounds': MAX_CODE_GENERATION_ROUNDS,
            'max_output_tokens': MAX_OUTPUT_TOKENS,
            'context_tokens': CONTEXT_TOKENS,
        },
        'completion': (
            'Save the modified workbook at the requested output path, preserving unrelated cells and sheets; '
            'successful execution alone does not prove task correctness'
        ),
    }
