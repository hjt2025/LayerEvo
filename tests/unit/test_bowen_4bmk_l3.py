import json
from pathlib import Path

from scripts.bowen_8gpu import run_4bmk_top3_l3_3ep as runner

REPO = Path(__file__).resolve().parents[2]


def test_exported_15_bundles_are_complete_and_non_empty():
    manifest_path = REPO / 'artifacts' / 'bowen_4bmk_top3_l1' / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    assert set(manifest) == {'livemathematicianbench', 'docvqa', 'searchqa', 'officeqa', 'spreadsheetbench'}
    for bmk, entries in manifest.items():
        assert len(entries) == 3, f'{bmk} expected 3 entries'
        for idx, entry in enumerate(entries, 1):
            assert entry['rank'] == idx
            bdir = REPO / entry['bundle_dir']
            skill = (bdir / 'skill.md').read_text().strip()
            assert len(skill) > 0, f'{bmk} rank{idx} has empty skill'
            splits = json.loads((bdir / 'splits.json').read_text())
            assert set(splits) >= {'train', 'val', 'test'}
            if bmk == 'spreadsheetbench':
                prompts = json.loads((bdir / 'initial_prompts_train.json').read_text())
                assert len(prompts) == len(splits['train']) + len(splits['val'])
                assert all(str(tid) in prompts and prompts[str(tid)].strip() for tid in splits['train'] + splits['val'])
            if entry['uses_case_memory']:
                tr = json.loads((bdir / 'retrieved_cases_train.json').read_text())
                te = json.loads((bdir / 'retrieved_cases_test.json').read_text())
                assert len(tr) == len(splits['train']) + len(splits['val'])
                assert len(te) == len(splits['test'])


def test_compute_batch_size_divides_evenly():
    for num_train, gpus, expected in [
        (52, 8, 4),
        (120, 8, 8),
        (160, 8, 8),
        (600, 8, 8),
        (74, 8, 2),
        (52, 4, 4),
        (120, 4, 4),
        (74, 4, 2),
    ]:
        got = runner.compute_batch_size(num_train, gpus)
        assert got == expected and num_train % got == 0
