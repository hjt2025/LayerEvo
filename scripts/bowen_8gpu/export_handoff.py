"""Freeze the existing BoWen Top-3 bundles and portable dynamic retrieval assets."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import shutil
import tarfile

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def git_bytes(revision, path):
    return subprocess.check_output(['git', 'show', f'{revision}:{path}'], cwd=REPO)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


async def export(output, ref, alfworld_inventory=None, source_repo=None):
    from scripts.bowen_8gpu.sync_existing_memory import sync, source_path
    source_repo = (source_repo or REPO).resolve()
    revision = subprocess.check_output(['git', 'rev-parse', ref], cwd=REPO, text=True).strip()
    if output.exists():
        raise ValueError('Use a fresh output directory; never overwrite a frozen handoff')
    output.mkdir(parents=True)
    paths = subprocess.check_output(['git', 'ls-tree', '-r', '--name-only', revision,
        'artifacts/bowen_4bmk_top3_l1', 'scripts/bowen_8gpu'], cwd=REPO, text=True).splitlines()
    for name in paths:
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(git_bytes(revision, name))
    manifest = json.loads((output / 'artifacts/bowen_4bmk_top3_l1/manifest.json').read_text())
    if alfworld_inventory:
        extra = json.loads((alfworld_inventory / 'artifacts/bowen_4bmk_top3_l1/manifest.json').read_text())['alfworld']
        manifest['alfworld'] = extra
        for entry in extra:
            shutil.copytree(alfworld_inventory / entry['bundle_dir'], output / entry['bundle_dir'])
        write_json(output / 'artifacts/bowen_4bmk_top3_l1/manifest.json', manifest)
    rows = []
    for benchmark, entries in manifest.items():
        if len(entries) != 3:
            raise ValueError(f'Expected exactly three arms: {benchmark}')
        for entry in entries:
            folder = output / entry['bundle_dir']
            if benchmark == 'alfworld':
                if hashlib.sha256((folder / 'skill.md').read_bytes()).hexdigest() != entry['skill_sha256']:
                    raise ValueError('ALFWorld skill hash changed')
                rows.append({k: entry[k] for k in ['benchmark', 'rank', 'variant', 'source_epoch', 'bundle_dir', 'availability', 'train_ready']} | {
                    'uses_l2': True, 'requested_timing': 'dynamic', 'current_runner_timing': 'unsupported',
                    'dynamic_training_verified': False, 'static_fallback_requires_explicit_record': True})
                continue
            splits = json.loads((folder / 'splits.json').read_text())
            train = splits['train'] + splits['val']
            uses_l2 = entry['uses_case_memory']
            if uses_l2:
                for suffix, ids in [('train', train), ('test', splits['test'])]:
                    lookup = json.loads((folder / f'retrieved_cases_{suffix}.json').read_text())
                    if set(map(str, ids)) != set(lookup):
                        raise ValueError(f'Missing or extra case mappings: {folder}/{suffix}')
                    if not all(isinstance(v, str) for v in lookup.values()):
                        raise ValueError('Case contexts must be text')
            desired = 'dynamic' if uses_l2 and benchmark == 'spreadsheetbench' else 'static' if uses_l2 else 'off'
            rows.append({'benchmark': benchmark, 'rank': entry['rank'], 'variant': entry['variant'],
                'source_epoch': entry['source_epoch'], 'bundle_dir': entry['bundle_dir'],
                'uses_l2': uses_l2, 'requested_timing': desired,
                'current_runner_timing': 'static' if uses_l2 else 'off',
                'dynamic_training_verified': False if desired == 'dynamic' else None,
                'static_fallback_requires_explicit_record': desired == 'dynamic'})
            if desired != 'dynamic':
                continue
            # Export final selected bank, distilled case text and vectors; raw source runs are unnecessary at destination.
            from recipe.agent_benchmarks.case_retrieval import prepare_lookup
            from recipe.agent_benchmarks.run_suite import read
            from recipe.spreadsheet_evolution import v17 as sheet
            source = source_repo / 'runs' / entry['source_run']
            epoch = entry['source_epoch']
            state = read(source / f'epoch{epoch:02d}/test/input.json')['policy']
            policy = read(source / 'case_memory_policy.json')
            items = {str(v['id']): v for v in read(sheet.BENCH / 'data/spreadsheetbench_verified_400/dataset.json')}
            for split, ids in [('train', train), ('test', splits['test'])]:
                target = folder / 'dynamic' / split
                state['case_memory_bank_path'] = str(source_path(source_repo,
                    state.get('case_memory_bank_path') or state['skill_memory_path']))
                augmented = await prepare_lookup(target, ids, state, source_path(source_repo, policy['seed']), train,
                    lambda task: items[task]['instruction'],
                    source_repo / 'runs/case_memory_setup_20261126/embedding_cache', dynamic=True,
                    compact_contrastive=False)
                index_path = Path(augmented['_case_memory_index'])
                index = read(index_path)
                index['initial_lookup'] = 'case_memory_context.json'
                write_json(index_path, index)
                if any(case['task_id'] not in set(train) for case in index['cases']):
                    raise ValueError('Held-out case in dynamic corpus')
    sync(source_repo, output)
    write_json(output / 'handoff.json', {'source_ref': ref, 'source_revision': revision,
        'benchmarks': len(manifest), 'arms': len(rows), 'epochs': 3,
        'train_ready_arms': sum(row.get('train_ready', True) for row in rows),
        'selection': 'existing BoWen Top-3 unchanged; v3 not included',
        'arms_policy': rows,
        'dynamic_training_status': 'existing runner is static; implement and verify dynamic training or explicitly record supported static fallback'})
    book = REPO / 'docs/BOWEN_TOP3_GRPO_TASK_20261210.md'
    (output / book.name).write_bytes(book.read_bytes())
    for name in ['validate_handoff.py', 'materialize_index.py', 'export_alfworld_top3.py', 'sync_existing_memory.py']:
        path = REPO / 'scripts/bowen_8gpu' / name
        (output / name).write_bytes(path.read_bytes())
    files = sorted(p for p in output.rglob('*') if p.is_file())
    (output / 'SHA256SUMS').write_text(''.join(
        f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(output)}\n' for p in files))
    archive = output.with_suffix('.tar.gz')
    with tarfile.open(archive, 'w:gz') as handle:
        handle.add(output, arcname=output.name)
    print(archive)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=REPO / 'artifacts/bowen_handoff_20261210')
    parser.add_argument('--ref', default='origin/BoWen')
    parser.add_argument('--source-repo', type=Path, default=REPO, help='Checkout containing the original training runs')
    parser.add_argument('--alfworld-inventory', type=Path, help='Existing package containing the recovered ALFWorld inventory')
    args = parser.parse_args()
    os.environ.setdefault('LAYEREVO_EMBEDDING_ENDPOINT', 'http://127.0.0.1:28197/v1/embeddings')
    asyncio.run(export(args.output.resolve(), args.ref, args.alfworld_inventory, args.source_repo))


if __name__ == '__main__':
    main()
