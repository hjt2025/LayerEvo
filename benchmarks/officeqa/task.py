"""Load the pinned OfficeQA partition and keep scoring labels outside agent prompts."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from benchmarks.officeqa.prepare_data import DEFAULT_OUTDIR, load_split


def source_files(row: dict) -> list[str]:
    value = row.get('source_files', [])
    if isinstance(value, str):
        value = json.loads(value) if value.strip().startswith('[') else value.splitlines()
    if not isinstance(value, list) or not value:
        raise ValueError(f"Invalid source_files for {row.get('uid')}")
    files = [name.strip() for name in value]
    if any(
        Path(name).name != name or not name.startswith('treasury_bulletin_') or not name.endswith('.txt')
        for name in files
    ):
        raise ValueError('Source filenames must be Treasury Bulletin text basenames')
    return files


@dataclass(frozen=True)
class OfficeQAQuestion:
    uid: str
    question: str
    answer: str = field(repr=False)
    split: str = 'train'
    difficulty: str = ''
    files: tuple[str, ...] = ()
    tolerance: float = 0.01
    file_hashes: dict = field(default_factory=dict, repr=False)


def load_officeqa_questions(split: str = 'train', data_dir: Path = DEFAULT_OUTDIR) -> list[OfficeQAQuestion]:
    if split not in ('train', 'test'):
        raise ValueError('OfficeQA supports only train and test')
    rows = json.loads((Path(data_dir) / f'{split}.json').read_text(encoding='utf-8'))
    expected = load_split()[split]
    ids = [row['uid'] for row in rows]
    if len(ids) != len(expected) or set(ids) != set(expected):
        raise ValueError(f'{split}.json does not match the pinned {len(expected)} question UIDs')
    by_id = {row['uid']: row for row in rows}
    return [
        OfficeQAQuestion(
            uid=uid,
            question=by_id[uid]['question'],
            answer=str(by_id[uid]['answer']),
            split=split,
            difficulty=str(by_id[uid].get('difficulty', '')),
            files=tuple(source_files(by_id[uid])),
            tolerance=float(by_id[uid].get('tolerance', 0.01)),
            file_hashes=dict(by_id[uid].get('file_hashes', {})),
        )
        for uid in expected
    ]
