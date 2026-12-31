"""Unified adapter registry and data-root resolution for all six benchmarks."""

from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path

from layerevo.io import REPO_ROOT, read_json


@lru_cache(maxsize=None)
def native(benchmark: str):
    from benchmarks.alfworld import adapter as alf
    from benchmarks.docvqa import adapter as doc
    from benchmarks.livemathematicianbench import adapter as live
    from benchmarks.officeqa import adapter as office
    from benchmarks.officeqa import prepare_corpus
    from benchmarks.searchqa import adapter as search
    from benchmarks.spreadsheetbench import adapter as sheet

    data_root = Path(os.environ.get('LAYEREVO_DATA_ROOT', str(REPO_ROOT)))
    for module, name in [(doc, 'docvqa'), (live, 'livemathematicianbench'), (search, 'searchqa')]:
        cand = data_root / 'data' / name / 'items.json'
        if cand.is_file():
            module.DATA = cand
            if hasattr(module, 'DATA_DIR'):
                module.DATA_DIR = cand.parent

    doc_candidates = [
        data_root / 'data' / 'officeqa' / 'documents',
        data_root / 'data' / 'officeqa' / 'corpus' / 'documents',
        prepare_corpus.DEFAULT_DOCS,
    ]
    docs = next((p for p in doc_candidates if p.is_dir() and any(p.glob('*.txt'))), None)
    if docs is not None:
        office.DEFAULT_DOCS = docs
    if (data_root / 'data' / 'officeqa' / 'train_items.json').is_file():
        office.ROOT = data_root / 'data' / 'officeqa'
    office.MAX_TOOL_TURNS = int(os.environ.get('OFFICEQA_MAX_TOOL_TURNS', '40'))

    sheet_bench = Path(os.environ.get('LAYEREVO_SPREADSHEET_BENCH', str(data_root / '.external' / 'SpreadsheetBench')))
    if sheet_bench.is_dir():
        sheet.BENCH = sheet_bench

    modules = {
        'alfworld': alf,
        'docvqa': doc,
        'livemathematicianbench': live,
        'officeqa': office,
        'searchqa': search,
        'spreadsheetbench': sheet,
    }
    if benchmark not in modules:
        raise KeyError(f'Unknown benchmark: {benchmark}')
    return modules[benchmark]


def catalog(benchmark: str) -> dict:
    module = native(benchmark)
    if benchmark == 'spreadsheetbench':
        return {
            str(row['id']): row
            for row in read_json(module.BENCH / 'data' / 'spreadsheetbench_verified_400' / 'dataset.json')
        }
    return module.items()
