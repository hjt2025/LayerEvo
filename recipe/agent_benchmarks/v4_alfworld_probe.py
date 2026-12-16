"""Small real v4 L1/L2 search probe on shared inference; no test or RL calls."""
import argparse
import asyncio
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
import threading

from openai import AsyncOpenAI, OpenAI

from recipe.agent_benchmarks import v3, v4
from recipe.agent_benchmarks.case_retrieval import build_compact_cases, embed, prepare_lookup
from recipe.agent_benchmarks.run_suite import read, write
from recipe.alfworld import v21_adapter as adapter

REPO = Path(__file__).resolve().parents[2]
SOURCE = REPO / 'runs' / v3.SOURCES['alfworld'] / 'epoch01/train'
OUTPUT = REPO / 'runs/v4_alfworld_smoke_20261214'
OWNER = REPO / 'runs/v3_officeqa_repaired_20261212'
BASE = 'http://127.0.0.1:28098/v1'


class SharedInferenceReleased(RuntimeError):
    pass


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_owner():
    status = read(OWNER / 'status.json')
    if status.get('state') != 'running' or (OWNER / 'gpu_released.json').exists():
        raise SharedInferenceReleased('OfficeQA shared inference lease ended; preserve probe and yield GPUs')
    state = read(OWNER / 'backend_state.json')
    if state.get('adapter'):
        raise SharedInferenceReleased('Shared backend has switched to an adapter')


def instrument(client, seed, folder, asynchronous=True):
    original = client.chat.completions.create
    counters = {}
    lock = threading.Lock()
    def setup(kwargs):
        check_owner()
        payload = json.dumps(kwargs['messages'], ensure_ascii=False, sort_keys=True)
        key = hashlib.sha256(payload.encode()).hexdigest()
        with lock:
            if key not in counters:
                existing = [int(path.stem.rsplit('-', 1)[1]) for path in
                            (folder/'generation_audit').glob(key+'-*.json')]
                counters[key] = max(existing, default=-1) + 1
            count = counters[key]
            counters[key] = count + 1
        generation_seed = (seed + int(key[:8], 16) + count) % (2**31)
        kwargs['seed'] = generation_seed
        return key, count, generation_seed
    def audit(kwargs, result, key, count, generation_seed):
        check_owner()
        write(folder / 'generation_audit' / f'{key}-{count:03d}.json', {
            'messages_sha256': key, 'seed': generation_seed,
            'messages': kwargs['messages'], 'model': kwargs.get('model'),
            'response': result.model_dump(), 'time': time.time()})
        return result
    async def create_async(**kwargs):
        details = setup(kwargs)
        return audit(kwargs, await original(**kwargs), *details)
    def create_sync(**kwargs):
        details = setup(kwargs)
        return audit(kwargs, original(**kwargs), *details)
    client.chat.completions.create = create_async if asynchronous else create_sync
    return client


def actor_class(seed, folder):
    class Actor(AsyncOpenAI):
        def __init__(self, *args, **kwargs):
            kwargs['max_retries'] = 0
            super().__init__(*args, **kwargs)
            instrument(self, seed, folder)
    return Actor


def prepare(root):
    full = v4.specification('alfworld')
    descriptor = read(SOURCE / 'input.json')
    if descriptor['policy'] != v3.INITIAL or descriptor['samples'] != 8:
        raise ValueError('Cold source is not an empty-skill, no-L2 policy')
    source_summary = read(SOURCE / 'summary.json')
    if source_summary.get('state') != 'complete' or source_summary.get('errors'):
        raise ValueError('Cold source is incomplete')
    rows = {i: read(SOURCE / f'sample{i:02d}.json') for i in range(1, 9)}
    allowed = set(full['splits']['train'])
    catalog = adapter.items()
    # Choose diverse train tasks with observed cold successes, never using val/test scores.
    successful = {r['task_id'] for batch in rows.values() for r in batch
                  if r['task_id'] in allowed and r['passed']}
    eligible = [t for t in full['splits']['train'] if t in successful]
    chosen, kinds = [], set()
    for task in eligible:
        kind = catalog[task]['task_type']
        if kind not in kinds:
            chosen.append(task)
            kinds.add(kind)
        if len(chosen) == 4:
            break
    chosen += [t for t in eligible if t not in chosen][:4-len(chosen)]
    if len(chosen) != 4:
        raise ValueError('Need four train tasks for this small case-memory probe')
    validation, kinds = [], set()
    for task in full['splits']['val']:
        kind = catalog[task]['task_type']
        if kind not in kinds:
            validation.append(task)
            kinds.add(kind)
        if len(validation) == 2:
            break
    spec = {**full, 'scope': 'smoke: four train tasks, two val tasks, no test, no RL',
            'official_result': False, 'splits': {'train': chosen, 'val': validation, 'test': full['splits']['test']},
            'source_splits_sha256': digest(REPO / 'configs/v4/splits/alfworld.json'),
            'inference': {'api_base': BASE, 'replicas': ['local', 'lab'],
                          'shared_owner': str(OWNER), 'owns_backend': False},
            'cold_source': str(SOURCE),
            'source_sha256': {str(p.relative_to(REPO)): digest(p) for p in
                [Path(__file__), Path(v4.__file__), Path(v3.__file__), Path(v3.isolated_l1.__file__), Path(adapter.__file__)]}}
    v3.freeze(root / 'specification.json', spec)
    v3.freeze(root / 'splits.json', spec['splits'])
    v3.freeze(root / 'empty_seed.json', [])
    target = root / 'cold/epoch01/train'
    for sample, batch in rows.items():
        selected = [r for r in batch if r['task_id'] in chosen]
        if len(selected) != 4 or {r['task_id'] for r in selected} != set(chosen) or any(r['sample'] != sample for r in selected):
            raise ValueError('Missing or duplicate cold task samples')
        v3.freeze(target / f'sample{sample:02d}.json', selected)
    v3.freeze(target / 'input.json', {**descriptor, 'ids': chosen,
              'label': 'v4-smoke-cold-train-only-filtered-raw'})
    selected_rows = [r for batch in rows.values() for r in batch if r['task_id'] in chosen]
    v3.freeze(target / 'summary.json', {'state': 'complete', 'total': 32,
              'passed': sum(bool(r['passed']) for r in selected_rows), 'errors': 0,
              'raw_trajectory_reuse_only': True})
    v3.freeze(root / 'cold/raw_reuse.json', {'source': str(SOURCE),
              'source_sha256': {p.name: digest(p) for p in [SOURCE/'input.json', *sorted(SOURCE.glob('sample*.json'))]},
              'allowed_train_ids': chosen, 'validation_used': False,
              'fresh_reflection_and_skill_required': True})
    return spec


async def run(root):
    spec = prepare(root)
    train, val = spec['splits']['train'], spec['splits']['val']
    def status(**values):
        write(root / 'status.json', {'state': 'running', 'benchmark': 'alfworld',
              'version': 'v4', 'scope': spec['scope'], 'official_result': False,
              'time': time.time(), **values})
    check_owner()
    vectors = await asyncio.to_thread(embed, ['v4 embedding readiness'])
    if len(vectors) != 1 or len(vectors[0]) != 1024:
        raise ValueError('Qwen3-Embedding-0.6B must return 1024 dimensions')
    write(root / 'preflight.json', {'state': 'complete', 'train_only': True,
          'embedding_dimensions': 1024, 'embedding_model': spec['l2']['embedding_model'],
          'backend_ownership': 'read-only shared inference; no start/stop/reload',
          'rl_verified': False, 'test_allowed': False, 'time': time.time()})
    original_actor = adapter.AsyncOpenAI
    async def update(folder, epoch, state, seed):
        check_owner()
        model = v3.reflector('alfworld', BASE)
        model.client = instrument(OpenAI(base_url=BASE, api_key='EMPTY', timeout=1200, max_retries=0), seed, folder, asynchronous=False)
        try:
            return await v3.update_l1(folder, epoch, train, deepcopy(state), model,
                lambda **values: status(node=str(folder.relative_to(root)), **values))
        finally:
            model.client.close()
    async def retrieval(folder, ids, state):
        records = read(Path(state['skill_memory_path']))
        if not records or any(r['source_task_id'] not in train for r in records):
            raise ValueError('Case bank contains held-out identities or is empty')
        items = adapter.items()
        return await prepare_lookup(folder, ids, state, root/'empty_seed.json', train,
            lambda task: items[task]['question'], root/'embedding_cache',
            dynamic=True, compact_contrastive=True, min_semantic=.48)
    async def seal(folder, state):
        if not state.get('skills', '').strip():
            raise ValueError('Cold/joint L1 is empty; do not count this as v4')
        augmented = await retrieval(folder/'assets', train, state)
        records = read(Path(state['skill_memory_path']))
        skill_file = folder/'skill.md'
        skill_file.write_text(state['skills'])
        value = {**state, 'l1_training_task_ids': train,
                 'bank_task_ids': sorted({r['source_task_id'] for r in records}),
                 'l2_timing': 'dynamic', 'embedding_model': spec['l2']['embedding_model'],
                 'skill_sha256': digest(skill_file), 'bank_sha256': digest(Path(state['skill_memory_path'])),
                 'index_sha256': augmented['_case_memory_index_sha256']}
        v4.validate_state(value, spec)
        return value
    async def phase(folder, ids, state, samples, seed):
        check_owner()
        adapter.AsyncOpenAI = actor_class(seed, folder)
        augmented = await retrieval(folder, ids, state)
        return await adapter.phase(folder, ids, augmented, samples,
                                   'v4-smoke-' + str(folder.relative_to(root)))
    async def evaluate(folder, state, seed):
        status(stage='validation', node=str(folder.relative_to(root)))
        result = await phase(folder, val, state, 1, seed)
        return v4.score(result, spec, 'val')
    try:
        cold_receipt = root/'cold/result.json'
        if cold_receipt.exists():
            cold = read(cold_receipt)
        else:
            status(stage='cold_start_reflection', reused_raw_trajectories=32)
            state = await update(root/'cold', 1, deepcopy(v3.INITIAL), 42)
            state = await seal(root/'cold', state)
            value = await evaluate(root/'cold/val', state, 42)
            cold = {'id': 'cold', 'round': 0, 'state': state, 'val_score': value}
            write(cold_receipt, cold)
        frontier, candidates = [{'id': 'joint', 'source': cold}], []
        for depth in range(1, 4):
            next_frontier = []
            for branch in frontier:
                node_id = branch['id'] + '-d' + str(depth)
                folder = root/'nodes'/node_id
                receipt = folder/'result.json'
                parent = branch['source']
                seed = int(hashlib.sha256(('42'+node_id).encode()).hexdigest()[:8],16)
                if receipt.exists():
                    node = read(receipt)
                else:
                    status(stage='joint_train_roll', node=node_id, depth=depth, train_trajectories=32)
                    await phase(folder/f'epoch{depth+1:02d}'/'train', train, parent['state'], 8, seed)
                    state = await update(folder, depth+1, parent['state'], seed)
                    state = await seal(folder, state)
                    value = await evaluate(folder/'val', state, seed)
                    node = {'id': node_id, 'round': depth, 'parent_id': parent['id'],
                            'state': state, 'val_score': value, 'seed': seed}
                    write(receipt, node)
                candidates.append(node)
                next_frontier.extend(v4.successors(parent, node, depth))
            frontier = next_frontier
        winner = v4.choose(candidates)
        write(root/'selected_l1_l2.json', winner)
        write(root/'summary.json', {'state': 'complete', 'scope': spec['scope'],
              'official_result': False, 'cold_validation': cold['val_score'],
              'joint_candidates': candidates, 'selected_l1_l2': winner,
              'test_evaluations': 0, 'rl_epochs': 0})
        status(state='complete', stage='smoke_complete', joint_candidates=len(candidates),
               selected_node=winner['id'], selected_val=winner['val_score'])
    finally:
        adapter.AsyncOpenAI = original_actor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/'probe.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.environ['LAYEREVO_INFERENCE_BASE_URL'] = BASE
        os.environ['LAYEREVO_EXTERNAL_BACKEND'] = '1'
        os.environ.setdefault('LAYEREVO_EMBEDDING_ENDPOINT', 'http://127.0.0.1:28197/v1/embeddings')
        if args.prepare_only:
            prepare(args.output)
            print('Pinned four train tasks, two val tasks; 32 raw train-only trajectories.', flush=True)
            return
        try:
            asyncio.run(run(args.output))
        except SharedInferenceReleased as error:
            write(args.output/'status.json', {'state': 'waiting_for_inference', 'reason': str(error),
                  'resume_safe': True, 'time': time.time()})
        except Exception as error:
            write(args.output/'status.json', {'state': 'failed', 'error': f'{type(error).__name__}: {error}',
                  'time': time.time()})
            traceback.print_exc()
            raise


if __name__ == '__main__':
    main()
