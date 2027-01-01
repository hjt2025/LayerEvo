"""Materialize the pinned SkillOpt SearchQA split (400/200/1400) locally."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from datasets import load_dataset

SKILLOPT_SPLIT_DIR = Path(os.environ.get('SKILLOPT_SPLIT_DIR', str(Path(__file__).resolve().parents[2] / 'data' / 'searchqa_id_split')))
DEFAULT_OUTPUT = Path(os.environ.get('LAYEREVO_DATA_ROOT', str(Path(__file__).resolve().parents[2]))) / 'data' / 'searchqa'
REPO_ID = 'lucadiliello/searchqa'
EXPECTED_COUNTS = {'train': 400, 'val': 200, 'test': 1400}
REQUIRED_FIELDS = ('question', 'context', 'answers')


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def materialize(output_dir: Path = DEFAULT_OUTPUT, split_dir: Path = SKILLOPT_SPLIT_DIR) -> dict:
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((split_dir / 'split_manifest.json').read_text(encoding='utf-8'))
    split_ids: dict[str, list[str]] = {}
    needed: dict[str, str] = {}
    for split in ('train', 'val', 'test'):
        rows = json.loads((split_dir / split / 'items.json').read_text(encoding='utf-8'))
        if len(rows) != EXPECTED_COUNTS[split]:
            raise ValueError(f'Unexpected SearchQA {split} count: {len(rows)} != {EXPECTED_COUNTS[split]}')
        ids = []
        for row in rows:
            item_id = str(row['id'])
            if item_id in needed:
                raise ValueError(f'Duplicate SearchQA id across splits: {item_id}')
            needed[item_id] = split
            ids.append(item_id)
        split_ids[split] = ids

    print(f'Loading {REPO_ID} for {len(needed)} pinned SearchQA items...', flush=True)
    ds = load_dataset(REPO_ID)

    found: dict[str, dict] = {}
    duplicates: set[str] = set()
    for source_split_name, split_ds in ds.items():
        for row in split_ds:
            key = str(row.get('key', ''))
            if key not in needed:
                continue
            if key in found:
                duplicates.add(key)
                continue
            missing_fields = [f for f in REQUIRED_FIELDS if f not in row]
            if missing_fields:
                raise ValueError(f'SearchQA row {key!r} missing fields: {missing_fields}')
            raw_answers = row.get('answers') or []
            if isinstance(raw_answers, str):
                raw_answers = [raw_answers]
            answers = [str(a).strip() for a in raw_answers if str(a).strip()]
            if not answers:
                raise ValueError(f'Empty gold answers for SearchQA key={key}')
            found[key] = {
                'id': key,
                'question': str(row['question']).strip(),
                'context': str(row['context']),
                'answers': answers,
                'answer': answers[0],
                'split': needed[key],
                'source_split': str(source_split_name),
            }
        if len(found) == len(needed):
            break

    if duplicates:
        raise ValueError(f'Duplicate keys in source dataset: {sorted(duplicates)[:5]}')

    missing = sorted(set(needed) - set(found))
    if missing:
        raise RuntimeError(f'Missing {len(missing)} SearchQA items from {REPO_ID}: {missing[:10]}')

    ordered_items = []
    for split in ('train', 'val', 'test'):
        for item_id in split_ids[split]:
            ordered_items.append(found[item_id])

    items_path = output_dir / 'items.json'
    splits_path = output_dir / 'splits.json'
    manifest_path = output_dir / 'split_manifest.json'
    prov_path = output_dir / 'provenance.json'

    items_path.write_text(json.dumps(ordered_items, ensure_ascii=False, indent=2), encoding='utf-8')
    splits_path.write_text(json.dumps(split_ids, ensure_ascii=False, indent=2), encoding='utf-8')
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    provenance = {
        'dataset_repo': REPO_ID,
        'source_manifest': str((split_dir / 'split_manifest.json').resolve()),
        'tasks': len(ordered_items),
        'counts': {s: len(split_ids[s]) for s in ('train', 'val', 'test')},
        'items_sha256': sha256_file(items_path),
        'splits_sha256': sha256_file(splits_path),
    }
    prov_path.write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Materialized SearchQA cleanly: {provenance["counts"]} -> {output_dir}', flush=True)
    return provenance


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--split-dir', type=Path, default=SKILLOPT_SPLIT_DIR)
    args = parser.parse_args()
    materialize(args.output, args.split_dir)


if __name__ == '__main__':
    main()
