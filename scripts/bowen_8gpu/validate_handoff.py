"""CPU-only validation of frozen policy assets; never starts training."""
import argparse
import hashlib
import json
from pathlib import Path


def validate(root):
    for line in (root / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split('  ', 1)
        path = root / name
        assert path.resolve().is_relative_to(root.resolve()), name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
    spec = json.loads((root / 'handoff.json').read_text())
    assert len(spec['arms_policy']) == 15
    for arm in spec['arms_policy']:
        folder = root / arm['bundle_dir']
        assert (folder / 'skill.md').read_text().strip()
        splits = json.loads((folder / 'splits.json').read_text())
        train = list(map(str, splits['train'] + splits['val']))
        test = list(map(str, splits['test']))
        assert not set(train) & set(test)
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
    print('Verified all hashes, 15 arms, L2 lookup coverage, training-only dynamic corpus and vectors.')
    print('The bundled original GRPO runner uses static cases. Dynamic assets do not prove dynamic training support.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    validate(parser.parse_args().root)
