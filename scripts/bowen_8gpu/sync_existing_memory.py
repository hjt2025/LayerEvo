"""Freeze existing Top-3 skills and training experience without changing L2 flags."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def source_path(repository, original):
    parts = Path(original).parts
    if 'runs' not in parts:
        raise ValueError('Expected a training run source path')
    path = (repository / Path(*parts[parts.index('runs'):])).resolve()
    if not path.is_relative_to(repository.resolve()) or not path.is_file():
        raise FileNotFoundError(path)
    return path


def sync(repository, destination):
    manifest_path = destination / 'artifacts/bowen_4bmk_top3_l1/manifest.json'
    manifest = read(manifest_path)
    inventory = []
    for benchmark, entries in manifest.items():
        for entry in entries:
            folder = destination / entry['bundle_dir']
            if benchmark == 'alfworld':
                inventory.append({'benchmark': benchmark, 'rank': entry['rank'],
                                  'availability': entry['availability'], 'memory_exported': False})
                continue
            source = repository / 'runs' / entry['source_run']
            state = read(source / f'epoch{entry["source_epoch"]:02d}/test/input.json')['policy']
            if (folder / 'skill.md').read_bytes() != state['skills'].encode():
                raise ValueError(f'Frozen skill differs from source epoch: {folder}')
            splits = read(folder / 'splits.json')
            allowed = set(map(str, splits['train'] + splits['val']))
            heldout = set(map(str, splits['test']))
            if allowed & heldout:
                raise ValueError('Overlapping splits')
            receipt = {'benchmark': benchmark, 'rank': entry['rank'], 'variant': entry['variant'],
                'source_run': entry['source_run'], 'source_epoch': entry['source_epoch'],
                'uses_case_memory': entry['uses_case_memory'],
                'skill_sha256': hashlib.sha256((folder / 'skill.md').read_bytes()).hexdigest(),
                'assets': {}}
            sources = {'l1_experience': ('l1_experience_memory.json', source_path(repository, state['skill_memory_path']))}
            if entry['uses_case_memory']:
                policy = read(source / 'case_memory_policy.json')
                seed = source_path(repository, policy['seed'])
                if hashlib.sha256(seed.read_bytes()).hexdigest() != policy['sha256']:
                    raise ValueError('Case seed changed')
                sources.update({
                    'l2_case_bank': ('case_memory_bank.json', source_path(repository,
                        state.get('case_memory_bank_path') or state['skill_memory_path'])),
                    'l2_seed': ('seed_memory.json', seed),
                })
                write(folder / 'case_memory_policy.json', policy)
            for role, (name, src) in sources.items():
                records = read(src)
                if any(str(row['source_task_id']) not in allowed for row in records):
                    raise ValueError(f'Non-training identity in {src}')
                shutil.copy2(src, folder / name)
                receipt['assets'][role] = {'file': name, 'source': str(src.relative_to(repository)),
                    'sha256': hashlib.sha256(src.read_bytes()).hexdigest(), 'records': len(records)}
            write(folder / 'memory_sources.json', receipt)
            entry['memory_manifest'] = 'memory_sources.json'
            write(folder / 'bundle.json', entry)
            inventory.append(receipt)
    write(manifest_path, manifest)
    write(destination / 'artifacts/bowen_4bmk_top3_l1/MEMORY_INVENTORY.json', {
        'purpose': 'L1 evolution evidence is provenance; its presence never enables L2 for an L1-only arm',
        'arms': inventory})
    return inventory


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-repo', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    args = parser.parse_args()
    result = sync(args.source_repo.resolve(), args.destination.resolve())
    print('Exported existing memory for', sum('assets' in r for r in result), 'arms; ALFWorld original banks remain pending')
