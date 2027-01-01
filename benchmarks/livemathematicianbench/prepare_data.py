"""Prepare the pinned clean LiveMathematicianBench questions from the public dataset."""

from __future__ import annotations

import json
import random
from urllib.request import urlopen

from benchmarks.livemathematicianbench.adapter import DATA, clean_catalog, has_meta_option
from benchmarks.livemathematicianbench.vendor.offline import _normalize_item
from layerevo.io import write_json

SOURCE = 'https://huggingface.co/datasets/LiveMathematicianBench/LiveMathematicianBench'
REVISION = 'b72450f6ce96c26158d64d945a5d31ef7727be41'
MONTHS = ('202511', '202512', '202601', '202602')


def prepare() -> list[dict]:
    rows = []
    for month in MONTHS:
        path = f'data/{month}/qa_{month}_final.json'
        with urlopen(f'{SOURCE}/resolve/{REVISION}/{path}', timeout=90) as response:
            questions = json.load(response)
        for index, question in enumerate(questions):
            item = _normalize_item(question, index, path)
            # Repair a bell in a LaTeX gamma command and a stray DEL in the source.
            for choice in item['choices']:
                choice['text'] = choice['text'].replace('\x07gamma', r'\gamma').replace('\x7f', '')
            if not has_meta_option(item):
                for key in ('theorem', 'sketch', 'paper_link'):
                    item.pop(key)
                rows.append(item)

    random.Random(42).shuffle(rows)
    catalog = clean_catalog(rows)
    if [row['id'] for row in rows] != list(catalog):
        raise ValueError('Clean LiveMath question order differs from the pinned split')
    return rows


if __name__ == '__main__':
    items = prepare()
    write_json(DATA, items)
    print(f'Prepared {len(items)} clean questions at {DATA}')
