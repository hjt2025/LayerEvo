import os
"""Materialize the pinned SkillOpt DocVQA 10% validation split (107/53/374) locally."""

import argparse
import hashlib
import json
from pathlib import Path

from datasets import load_dataset
from PIL import Image

SKILLOPT_SPLIT_DIR = Path(os.environ.get('SKILLOPT_SPLIT_DIR', str(Path(__file__).resolve().parents[2] / 'data' / 'docvqa_id_split')))
DEFAULT_OUTPUT = Path(os.environ.get('LAYEREVO_DATA_ROOT', str(Path(__file__).resolve().parents[2]))) / 'data' / 'docvqa'
REPO_ID = 'lmms-lab/DocVQA'
CONFIG = 'DocVQA'
REVISION = '539088ef8a8ada01ac8e2e6d4e372586748a265e'
EXPECTED_COUNTS = {'train': 107, 'val': 53, 'test': 374}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def materialize(output_dir: Path = DEFAULT_OUTPUT, split_dir: Path = SKILLOPT_SPLIT_DIR) -> dict:
    output_dir = output_dir.resolve()
    images_dir = output_dir / 'images'
    images_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((split_dir / 'split_manifest.json').read_text(encoding='utf-8'))
    split_items = {}
    needed = {}
    for split in ('train', 'val', 'test'):
        rows = json.loads((split_dir / split / 'items.json').read_text(encoding='utf-8'))
        if len(rows) != EXPECTED_COUNTS[split]:
            raise ValueError(f'Unexpected DocVQA {split} count: {len(rows)} != {EXPECTED_COUNTS[split]}')
        split_items[split] = rows
        for row in rows:
            qid = str(row['questionId'])
            if qid in needed:
                raise ValueError(f'Duplicate questionId across splits: {qid}')
            needed[qid] = {**row, '_split': split}

    print(f'Loading {REPO_ID} ({CONFIG}, split=validation, rev={REVISION}) for {len(needed)} items...', flush=True)
    ds = load_dataset(
        REPO_ID,
        data_files={'validation': f'{CONFIG}/validation-*.parquet'},
        split='validation',
        revision=REVISION,
    )

    found = {}
    for example in ds:
        qid = str(example['questionId'])
        if qid not in needed:
            continue
        meta = needed[qid]
        doc_id = str(meta.get('docId') or example.get('docId') or '')
        img_name = f'q{qid}_d{doc_id}.png'
        img_path = images_dir / img_name
        if not img_path.exists():
            image = example['image']
            if not isinstance(image, Image.Image):
                image = Image.open(image)
            image.save(img_path, format='PNG')
        raw_answers = example.get('answers') or []
        if isinstance(raw_answers, str):
            raw_answers = [raw_answers]
        answers = [str(a).strip() for a in raw_answers if str(a).strip()]
        if not answers:
            raise ValueError(f'Empty gold answers for questionId={qid}')
        found[qid] = {
            'id': qid,
            'questionId': qid,
            'docId': doc_id,
            'question': str(example['question']).strip(),
            'answers': answers,
            'answer': answers[0],
            'image_path': str(img_path),
            'image_relpath': f'images/{img_name}',
            'ucsf_document_id': str(meta.get('ucsf_document_id') or example.get('ucsf_document_id') or ''),
            'ucsf_document_page_no': str(meta.get('ucsf_document_page_no') or example.get('ucsf_document_page_no') or ''),
            'topic': str(meta.get('topic') or '|'.join(example.get('question_types') or []) or 'docvqa'),
            'split': meta['_split'],
            'source_split': 'validation',
        }
        if len(found) == len(needed):
            break

    missing = sorted(set(needed) - set(found))
    if missing:
        raise RuntimeError(f'Missing {len(missing)} DocVQA items from upstream validation split: {missing[:10]}')

    ordered_items = []
    splits = {}
    for split in ('train', 'val', 'test'):
        ids = [str(row['questionId']) for row in split_items[split]]
        splits[split] = ids
        for qid in ids:
            ordered_items.append(found[qid])

    items_path = output_dir / 'items.json'
    splits_path = output_dir / 'splits.json'
    manifest_path = output_dir / 'split_manifest.json'
    prov_path = output_dir / 'provenance.json'

    items_path.write_text(json.dumps(ordered_items, ensure_ascii=False, indent=2), encoding='utf-8')
    splits_path.write_text(json.dumps(splits, ensure_ascii=False, indent=2), encoding='utf-8')
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    provenance = {
        'dataset_repo': REPO_ID,
        'dataset_config': CONFIG,
        'dataset_revision': REVISION,
        'source_split': 'validation',
        'source_manifest': str((split_dir / 'split_manifest.json').resolve()),
        'tasks': len(ordered_items),
        'counts': {s: len(splits[s]) for s in ('train', 'val', 'test')},
        'items_sha256': sha256_file(items_path),
        'splits_sha256': sha256_file(splits_path),
        'images_count': len(list(images_dir.glob('*.png'))),
    }
    prov_path.write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Materialized DocVQA cleanly: {provenance["counts"]} -> {output_dir}', flush=True)
    return provenance


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--split-dir', type=Path, default=SKILLOPT_SPLIT_DIR)
    args = parser.parse_args()
    materialize(args.output, args.split_dir)


if __name__ == '__main__':
    main()
