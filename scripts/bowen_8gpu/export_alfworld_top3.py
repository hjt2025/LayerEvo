"""Hydrate verified ALFWorld Top-3 bundles on the machine holding their real banks."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def source_path(repository, original):
    parts = Path(original).parts
    if 'runs' not in parts:
        raise ValueError(f'Expected source run path: {original}')
    relative = Path(*parts[parts.index('runs'):])
    result = (repository / relative).resolve()
    if not result.is_relative_to(repository.resolve()) or not result.is_file():
        raise FileNotFoundError(f'Missing original evidence: {result}')
    return result


async def hydrate(repository, package):
    sys.path.insert(0, str(repository))
    from recipe.agent_benchmarks.case_retrieval import prepare_lookup
    from recipe.alfworld import v21_adapter as adapter
    manifest_path = package / 'artifacts/bowen_4bmk_top3_l1/manifest.json'
    manifest = read(manifest_path)
    for meta in manifest['alfworld']:
        folder = package / meta['bundle_dir']
        state = read(folder / 'source_summary.json')['selected_state']
        if hashlib.sha256(state['skills'].encode()).hexdigest() != meta['skill_sha256']:
            raise ValueError('Source skill changed')
        source = repository / 'runs' / meta['source_run']
        splits = read(source / 'splits.json')
        adapter.validate_splits(splits)
        train, test = splits['train'] + splits['val'], splits['test']
        if set(train) & set(test):
            raise ValueError('Held-out task included in training identities')
        policy = read(source / 'case_memory_policy.json')
        bank = source_path(repository, state['case_memory_bank_path'])
        seed = source_path(repository, policy['seed'])
        if hashlib.sha256(seed.read_bytes()).hexdigest() != policy['sha256']:
            raise ValueError('Original seed hash changed')
        for name, path in [('case_memory_bank.json', bank), ('seed_memory.json', seed)]:
            shutil.copy2(path, folder / name)
        write(folder / 'splits.json', splits)
        write(folder / 'case_memory_policy.json', policy)
        # Raw trajectory files are read only here; destination indices contain all case text and vectors.
        def relocate_records(path):
            rows = read(path)
            for row in rows:
                phase = source_path(repository, str(Path(row['source_phase']) / 'summary.json')).parent
                row['source_phase'] = str(phase)
            return rows
        runtime_seed = folder / 'hydration/seed.json'
        runtime_bank = folder / 'hydration/bank.json'
        write(runtime_seed, relocate_records(seed))
        write(runtime_bank, relocate_records(bank))
        items = adapter.items()
        for split, ids in [('train', train), ('test', test)]:
            target = folder / 'dynamic' / split
            augmented = await prepare_lookup(target, ids,
                {**state, 'case_memory_bank_path': str(runtime_bank)}, runtime_seed, train,
                lambda task: items[task]['question'], package / 'hydration_embedding_cache',
                dynamic=True, compact_contrastive=meta['variant'] == 'v2.8', min_semantic=0.48)
            index_path = Path(augmented['_case_memory_index'])
            index = read(index_path)
            if any(case['task_id'] not in set(train) for case in index['cases']):
                raise ValueError('Held-out case in index')
            index['initial_lookup'] = 'case_memory_context.json'
            write(index_path, index)
            contexts = read(Path(augmented['_case_memory_file']))
            write(folder / f'retrieved_cases_{split}.json', contexts['lookup'])
        meta.update(availability='source_assets_exported', missing_assets=[], assets_ready=True,
                    train_ready=False, training_adapter_status='L2 injection still requires a verified adapter')
        write(folder / 'bundle.json', meta)
    write(manifest_path, manifest)
    handoff = read(package / 'handoff.json')
    for arm in handoff['arms_policy']:
        if arm['benchmark'] == 'alfworld':
            arm.update(availability='source_assets_exported', assets_ready=True, train_ready=False)
    handoff['alfworld_status'] = 'case assets exported; L2-aware GRPO adapter acceptance still required'
    write(package / 'handoff.json', handoff)
    sums = package / 'SHA256SUMS'
    sums.write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(package)}\n'
        for p in sorted(package.rglob('*')) if p.is_file() and p != sums))
    print('All three original ALFWorld case banks exported. Run validation and adapter smoke before training.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-repo', type=Path, required=True)
    parser.add_argument('--package', type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get('LAYEREVO_EMBEDDING_ENDPOINT'):
        parser.error('Set LAYEREVO_EMBEDDING_ENDPOINT to a local CPU embedding service')
    asyncio.run(hydrate(args.source_repo.resolve(), args.package.resolve()))


if __name__ == '__main__':
    main()
