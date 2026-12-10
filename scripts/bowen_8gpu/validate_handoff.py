"""CPU-only validation of frozen policy assets; never starts training."""
import argparse
import hashlib
import json
from pathlib import Path


def validate(root, allow_pending=False):
    for line in (root / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split('  ', 1)
        path = root / name
        assert path.resolve().is_relative_to(root.resolve()), name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
    spec = json.loads((root / 'handoff.json').read_text())
    assert len(spec['arms_policy']) == spec['arms']
    pending = []
    for arm in spec['arms_policy']:
        folder = root / arm['bundle_dir']
        assert (folder / 'skill.md').read_text().strip()
        if arm.get('availability') == 'pending_source_export':
            meta = json.loads((folder / 'bundle.json').read_text())
            assert hashlib.sha256((folder / 'skill.md').read_bytes()).hexdigest() == meta['skill_sha256']
            assert not arm['train_ready'] and meta['missing_assets']
            pending.append(f"{arm['benchmark']}/rank{arm['rank']}")
            continue
        splits = json.loads((folder / 'splits.json').read_text())
        train = list(map(str, splits['train'] + splits['val']))
        test = list(map(str, splits['test']))
        assert not set(train) & set(test)
        memory_receipt = folder / 'memory_sources.json'
        if memory_receipt.exists():
            evidence = json.loads(memory_receipt.read_text())
            assert evidence['uses_case_memory'] == arm['uses_l2']
            assert hashlib.sha256((folder / 'skill.md').read_bytes()).hexdigest() == evidence['skill_sha256']
            for asset in evidence['assets'].values():
                path = folder / asset['file']
                assert path.resolve().is_relative_to(folder.resolve())
                assert hashlib.sha256(path.read_bytes()).hexdigest() == asset['sha256']
                records = json.loads(path.read_text())
                assert len(records) == asset['records']
                assert all(str(row['source_task_id']) in train for row in records)
        if arm['uses_l2']:
            for split, ids in [('train', train), ('test', test)]:
                lookup = json.loads((folder / f'retrieved_cases_{split}.json').read_text())
                assert set(lookup) == set(ids)
        if arm['requested_timing'] == 'dynamic':
            for split, ids in [('train', train), ('test', test)]:
                index = json.loads((folder / 'dynamic' / split / 'case_memory_index.json').read_text())
                assert set(index['queries']) == set(ids)
                assert len(index['cases']) == len(index['embeddings'])
                assert all(case['task_id'] in train for case in index['cases'])
                assert (folder / 'dynamic' / split / index['initial_lookup']).is_file()
    print(f"Verified all hashes and {spec['arms']} policy inventories; {len(pending)} arms await original database export.")
    if pending and not allow_pending:
        raise ValueError('Not train-ready: missing original assets for ' + ', '.join(pending))
    print('The bundled original GRPO runner uses static cases. Dynamic assets do not prove dynamic training support.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--allow-pending', action='store_true', help='Validate inventory only; does not approve missing L2 for training')
    args = parser.parse_args()
    validate(args.root, args.allow_pending)
