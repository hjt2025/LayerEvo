"""Validation-selected v4 controller; GPU execution is supplied by a backend."""
import argparse
from copy import deepcopy
import fcntl
import hashlib
import importlib
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
COUNTS = {
    'alfworld': [39, 18, 134], 'spreadsheetbench': [80, 40, 280],
    'officeqa': [50, 24, 172], 'docvqa': [107, 53, 374],
    'livemathematicianbench': [35, 17, 125], 'searchqa': [400, 200, 1400],
}
SINGLE_TURN = {'docvqa', 'livemathematicianbench', 'searchqa'}


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def specification(benchmark):
    splits = read(REPO / 'configs/v4/splits' / (benchmark + '.json'))
    groups = [splits[k] for k in ('train', 'val', 'test')]
    if [len(x) for x in groups] != COUNTS[benchmark]:
        raise ValueError('Unexpected split sizes')
    ids = [str(x) for group in groups for x in group]
    if len(ids) != len(set(ids)):
        raise ValueError('Splits overlap or contain duplicate IDs')
    return {
        'version': 'v4', 'benchmark': benchmark, 'splits': splits,
        'cold_start_rounds': 1, 'joint_depth': 3, 'rl_epochs': 3,
        'rollouts_per_train_task': 8, 'seed': 42,
        'l1': 'v3 repaired / v2.1 success-only isolated evolution',
        'l2': {'timing': 'static' if benchmark in SINGLE_TURN else 'dynamic',
               'selection': 'contrastive-compact-v28', 'min_semantic': 0.48,
               'same_task_excluded': True, 'static_fallback_allowed': False,
               'embedding_model': 'Qwen/Qwen3-Embedding-0.6B'},
        'validation_metric': 'mean_anls' if benchmark == 'docvqa' else 'accuracy',
        'selection': 'unrounded validation score; ties prefer earlier round then node ID',
        'integration': 'requires BoWen backend implementation and rollout audit',
    }


def score(summary, spec, split):
    if (summary.get('state') != 'complete' or summary.get('errors') != 0
            or summary.get('total') != len(spec['splits'][split])):
        raise ValueError('Evaluation incomplete or contains infrastructure errors')
    value = summary[spec['validation_metric']]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('Metric must be finite and on the 0..1 scale')
    return value


def validate_state(state, spec, *, rl=False):
    train = set(spec['splits']['train'])
    if not state.get('skills', '').strip() or not state.get('skill_memory_path'):
        raise ValueError('Nonempty L1 and training case bank are mandatory')
    if state.get('l2_timing') != spec['l2']['timing']:
        raise ValueError('L2 timing mismatch; static fallback is forbidden')
    if state.get('embedding_model') != spec['l2']['embedding_model']:
        raise ValueError('Qwen3-Embedding-0.6B is mandatory')
    for key in ('l1_training_task_ids', 'bank_task_ids', 'rl_training_task_ids') if rl else ('l1_training_task_ids', 'bank_task_ids'):
        ids = state.get(key)
        if not ids or not set(ids) <= train:
            raise ValueError('Missing provenance or held-out task in ' + key)
    for key in ('skill_sha256', 'bank_sha256', 'index_sha256'):
        value = state.get(key, '')
        if len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError('Missing frozen asset digest: ' + key)
    if rl and not state.get('adapter'):
        raise ValueError('RL checkpoint must identify its adapter')


def choose(nodes):
    return min(nodes, key=lambda n: (-n['val_score'], n['round'], n['id']))


def successors(parent, child, depth):
    if depth == 3:
        return []
    continued = {'id': child['id'] + '-keep', 'source': child}
    if child['val_score'] < parent['val_score']:
        return [{'id': child['id'] + '-retry', 'source': parent}, continued]
    return [continued]


def run(root, spec, backend):
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'v4.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pinned = root / 'specification.json'
        if pinned.exists() and read(pinned) != spec:
            raise ValueError('Changed specification requires a fresh output root')
        write(pinned, spec)
        # A backend is synchronous and must finish and durably checkpoint before return.
        # Repeated calls use the same workdir/seed and must resume without extra updates.
        def call(operation, name, **payload):
            folder = root / name
            request = {'operation': operation, 'benchmark': spec['benchmark'],
                       'workdir': str(folder.resolve()), 'protocol': deepcopy(spec),
                       **deepcopy(payload)}
            folder.mkdir(parents=True, exist_ok=True)
            req_path, result_path = folder / 'request.json', folder / 'response.json'
            if req_path.exists() and read(req_path) != request:
                raise ValueError('Cached backend request differs: ' + name)
            write(req_path, request)
            if result_path.exists() and operation != 'preflight':
                return read(result_path)
            response = backend.execute(deepcopy(request))
            # No unvalidated successful receipt may be cached.
            if operation in {'cold_start', 'evolve', 'rl_epoch'}:
                validate_state(response, spec, rl=operation == 'rl_epoch')
            elif operation == 'evaluate':
                score(response, spec, payload['split'])
            elif operation == 'preflight':
                required = {'ready': True, 'embedding_model': spec['l2']['embedding_model'],
                            'l2_timing': spec['l2']['timing'], 'static_fallback_allowed': False,
                            'train_only_verified': True, 'rl_context_alignment_verified': True}
                if any(response.get(k) != v for k, v in required.items()):
                    raise ValueError('Backend preflight failed; do not run or downgrade L2')
            if operation == 'rl_epoch':
                for key in ('skills', 'skill_sha256', 'bank_sha256', 'index_sha256', 'l2_timing'):
                    if response.get(key) != payload['frozen_l1_l2'].get(key):
                        raise ValueError('RL changed frozen L1/L2: ' + key)
            write(result_path, response)
            return response

        def evaluate(name, state, split):
            summary = call('evaluate', name, state=state, ids=spec['splits'][split],
                           train_ids=spec['splits']['train'], split=split, samples=1,
                           learn=False, write_memory=False)
            return score(summary, spec, split), summary

        call('preflight', 'preflight')
        train = spec['splits']['train']
        cold = call('cold_start', 'cold', train_ids=train, seed=spec['seed'],
                    samples=8, update_l1=True, use_l2=False,
                    build_l2_from_train=True, initial_skills='', initial_adapter=None)
        cold_score, _ = evaluate('cold/val', cold, 'val')
        base = {'id': 'cold', 'round': 0, 'state': cold, 'val_score': cold_score}
        frontier, candidates = [{'id': 'joint', 'source': base}], []
        for depth in range(1, 4):
            next_frontier = []
            for branch in frontier:
                parent = branch['source']
                node_id = branch['id'] + '-d' + str(depth)
                seed = int(hashlib.sha256((str(spec['seed']) + node_id).encode()).hexdigest()[:8], 16)
                state = call('evolve', 'nodes/' + node_id, parent_state=parent['state'],
                             train_ids=train, samples=8, seed=seed, depth=depth,
                             update_l1=True, update_l2=True)
                value, _ = evaluate('nodes/' + node_id + '/val', state, 'val')
                node = {'id': node_id, 'round': depth, 'state': state,
                        'val_score': value, 'parent_id': parent['id'], 'seed': seed}
                candidates.append(node)
                next_frontier.extend(successors(parent, node, depth))
            frontier = next_frontier
        winner = choose(candidates)
        # Freeze selection before revealing any test score.
        write(root / 'selected_l1_l2.json', winner)
        _, ablation = evaluate('selected_l1_l2/test', winner['state'], 'test')
        current, rl_nodes = winner['state'], []
        for epoch in range(1, 4):
            current = call('rl_epoch', f'rl/epoch{epoch:02d}', parent_state=current,
                           frozen_l1_l2=winner['state'], train_ids=train,
                           epoch=epoch, seed=spec['seed'] + epoch, samples=8,
                           continue_optimizer=True, update_l1=False, update_l2=False)
            for key in ('skills', 'skill_sha256', 'bank_sha256', 'index_sha256', 'l2_timing'):
                if current.get(key) != winner['state'].get(key):
                    raise ValueError('RL changed frozen L1/L2: ' + key)
            value, _ = evaluate(f'rl/epoch{epoch:02d}/val', current, 'val')
            rl_nodes.append({'id': f'rl{epoch}', 'round': epoch, 'state': current, 'val_score': value})
        rl_winner = choose(rl_nodes)
        write(root / 'selected_rl.json', rl_winner)
        _, final_test = evaluate('selected_rl/test', rl_winner['state'], 'test')
        summary = {'state': 'complete', 'version': 'v4', 'benchmark': spec['benchmark'],
                   'joint_candidates': len(candidates), 'selected_l1_l2': winner,
                   'l1_l2_test': ablation, 'rl_candidates': rl_nodes,
                   'selected_rl': rl_winner, 'final_test': final_test,
                   'test_used_for_selection': False}
        write(root / 'summary.json', summary)
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', choices=COUNTS, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--backend', help='module exposing synchronous execute(request); BoWen must implement it')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    spec = specification(args.benchmark)
    if args.prepare_only:
        path = args.output / 'specification.json'
        if path.exists() and read(path) != spec:
            parser.error('Output already contains a different specification')
        write(path, spec)
        print('Protocol pinned; training/backend integration has not been started.')
        return
    if not args.backend:
        parser.error('--backend is required; existing static Top-3 runner is not a v4 backend')
    run(args.output, spec, importlib.import_module(args.backend))


if __name__ == '__main__':
    main()
