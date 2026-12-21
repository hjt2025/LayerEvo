"""Replay one validation-selected v5 harness under fixed test-time retrieval conditions."""

import argparse
import asyncio
import fcntl
import hashlib
import os
from pathlib import Path
import time

from layerevo.evolution.case_memory import contrastive_search, render_compact_cases
from recipe.agent_benchmarks import case_retrieval, v5, v5_phase
from recipe.math_evolution.dual_backend import DualBackend

LABELS = {
    'static_contrastive': 'Static + Contrastive',
    'dynamic_contrastive': 'Dynamic + Contrastive',
    'static_ranked': 'Static + Ranked',
    'dynamic_ranked': 'Dynamic + Ranked',
    'l1_only': 'L1 only',
    'l2_only': 'L2 only',
}
L2_TIE_ORDER = ('static_contrastive', 'dynamic_contrastive', 'static_ranked', 'dynamic_ranked')


def l2_comparison(spec):
    timing = spec['l2']['timing']
    if spec['benchmark'] in v5.SINGLE_TURN and timing == 'static':
        return 'static_contrastive', ('static_ranked',)
    if spec['benchmark'] not in v5.SINGLE_TURN and timing in ('static', 'dynamic'):
        main = timing + '_contrastive'
        return main, tuple(key for key in L2_TIE_ORDER if key != main)
    raise ValueError('No v5 L2 comparison defined for this benchmark and timing')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ablation_test_samples(spec):
    return 8 if spec['l1'].get('implementation') in {'v6', 'v6.1'} else spec['test_samples']


def prepare(root):
    spec = v5.read(root / 'specification.json')
    main_arm, alternatives = l2_comparison(spec)
    if spec['l2']['selection'] != 'contrastive-compact-v28':
        raise ValueError('This ablation reuses a contrastive v5 main run')
    output = root / 'l2_injection_ablation'
    request = {
        'benchmark': spec['benchmark'],
        'source': 'selected_l1_l2/test',
        'selection_split': 'val',
        'added_arms': [*alternatives, 'l1_only', 'l2_only'],
        'full_test_tasks_per_arm': len(spec['splits']['test']),
        'samples_per_task': ablation_test_samples(spec),
        'test_used_for_selection': False,
        'added_validation_arms': list(alternatives),
        'l2_only_policy_selection': 'highest unrounded val avg@8 among the L1+L2 injection variants',
        'l2_policy_tie_order': [key for key in L2_TIE_ORDER if key in (main_arm, *alternatives)],
    }
    marker = output / 'request.json'
    saved = v5.read(marker) if marker.is_file() else None
    status_path = output / 'status.json'
    if saved != request:
        if saved is not None:
            status = v5.read(status_path)['state']
            if status == 'complete' and (output / 'comparison.json').is_file():
                return output, spec
            if status != 'queued':
                raise ValueError('The ablation request changed after starting')
        v5.write(marker, request)
        v5.write(status_path, {'state': 'queued', **request, 'time': time.time()})
    return output, spec


def frozen_evaluation(formal, winner, spec, split):
    original = v5.read(formal / 'request.json')
    settings = v5.read(formal / 'input.json')
    summary = v5.read(formal / 'response.json')
    ids = spec['splits'][split]
    samples = spec['val_samples'] if split == 'val' else spec['test_samples']
    state = settings['policy']
    if (winner['tier'] != 'L1+L2' or winner['state'] != original['state']
            or original['split'] != split or original['ids'] != ids or settings['ids'] != ids
            or original['learn'] or original['write_memory'] or not original['use_l2']
            or state.get('adapter') or state['_case_memory_dynamic'] != (spec['l2']['timing'] == 'dynamic')
            or settings['samples'] != samples or settings['seed'] != 4200
            or settings['sampling'] != spec['sampling']
            or settings['context_tokens'] != spec['max_context_tokens']):
        raise ValueError(f'The formal {split} does not match the frozen v5 L1+L2 candidate')
    for key in ('skills', 'skill_sha256', 'bank_sha256', 'index_sha256'):
        if state[key] != winner['state'][key]:
            raise ValueError(f'Frozen candidate changed before {split}: {key}')
    if (digest(state['skill_memory_path']) != state['bank_sha256']
            or digest(state['_v5_frozen_index']) != state['index_sha256']
            or digest(state['_case_memory_file']) != state['_case_memory_sha256']
            or hashlib.sha256(state['skills'].encode()).hexdigest() != state['skill_sha256']):
        raise ValueError('Could not verify the frozen skill and case memory')
    index, sha = case_retrieval.dynamic_index(state['_case_memory_index'])
    frozen = v5.read(state['_v5_frozen_index'])
    if (sha != state['_case_memory_index_sha256'] or set(index['queries']) != set(ids)
            or any(index[key] != frozen[key] for key in
                   ('cases', 'embeddings', 'selection_mode', 'min_semantic', 'max_failed'))
            or index['initial_lookup'] != state['_case_memory_file']):
        raise ValueError(f'The {split} lookup does not use the selected frozen bank')
    accuracy = v5.score(summary, spec, split)
    if split == 'val' and accuracy != winner['val_score']:
        raise ValueError('Validation score differs from the winning candidate receipt')
    return settings, summary, index


async def retrieval_variants(folder, settings, index, alternatives):
    state = settings['policy']
    lookup_path = folder / 'ranked_retrieval' / 'case_memory_context.json'
    index_path = lookup_path.with_name('case_memory_index.json')
    source_sha = state['_case_memory_index_sha256']
    lookup = v5.read(lookup_path) if lookup_path.is_file() else None
    if lookup is None:
        lookup = {'lookup': {}, 'audit': {}, 'source_index_sha256': source_sha}
        ids = settings['ids']
        for start in range(0, len(ids), 16):
            batch = ids[start:start + 16]
            vectors = await asyncio.to_thread(case_retrieval.embed, [
                f'Instruct: {case_retrieval.QUERY_INSTRUCTION}\nQuery: {index["queries"][task]}' for task in batch
            ])
            for task, vector in zip(batch, vectors, strict=True):
                ranked = contrastive_search(
                    index['queries'][task], vector, index['cases'], index['embeddings'], exclude_task=task,
                    min_semantic=index['min_semantic'], max_failed=index['max_failed'],
                    prefer_contrastive_pair=False,
                )
                lookup['lookup'][task] = render_compact_cases(ranked)
                lookup['audit'][task] = [
                    {key: row[key] for key in ('case_id', 'semantic_score', 'bm25_score', 'rrf_score')}
                    for row in ranked
                ]
        v5.write(lookup_path, lookup)
    if lookup['source_index_sha256'] != source_sha or set(lookup['lookup']) != set(settings['ids']):
        raise ValueError('Ranked lookup does not match the frozen split index')
    ranked_index = {**index, 'selection_mode': 'hybrid-gated-compact', 'initial_lookup': str(lookup_path)}
    if index_path.is_file() and v5.read(index_path) != ranked_index:
        raise ValueError('Ranked retrieval index changed')
    v5.write(index_path, ranked_index)
    ranked_state = {**state, '_case_memory_file': str(lookup_path), '_case_memory_sha256': digest(lookup_path),
                    '_case_memory_index': str(index_path), '_case_memory_index_sha256': digest(index_path)}
    return {
        key: {**(ranked_state if key.endswith('_ranked') else state),
              '_case_memory_dynamic': key.startswith('dynamic_')}
        for key in alternatives
    }


def metrics(score, label, metric):
    return {**{key: score[key] for key in ('passed', 'total', 'accuracy', 'errors')},
            metric: score[metric], 'label': label}


async def run(root, output, spec, *, endpoints=None, manage_backend=True):
    main_arm, alternatives = l2_comparison(spec)
    winner = v5.read(root / 'selected_l1_l2.json')
    winner_dir = root / 'cold' if winner['id'] == 'cold' else root / 'nodes' / winner['id']
    val_settings, val_main, val_index = frozen_evaluation(winner_dir / 'val', winner, spec, 'val')
    test_settings, test_main, test_index = frozen_evaluation(root / 'selected_l1_l2/test', winner, spec, 'test')
    state = test_settings['policy']
    metric = spec['validation_metric']
    backend = DualBackend(output, tool_calling=spec['benchmark'] not in v5.SINGLE_TURN,
                          max_model_len=spec['max_context_tokens'])
    backend_started = False

    async def evaluate(folder, split, key, label, variant, settings, results):
        nonlocal backend_started
        v5.write(output / 'status.json', {
            'state': 'running', 'split': split, 'arm': key, 'label': label,
            'completed_arms': list(results), 'total': len(settings['ids']) * settings['samples'],
            'time': time.time(),
        })
        if (folder / 'summary.json').is_file():
            score = v5.read(folder / 'summary.json')
        else:
            if manage_backend and not backend_started:
                backend_started = True
                await backend.ensure()
            score = await v5_phase.phase(
                folder, spec['benchmark'], settings['ids'], variant, settings['samples'], settings['seed'],
                f'v5-l2-{split}-ablation-{key}',
                endpoints=(['http://127.0.0.1:18090/v1', 'http://127.0.0.1:18091/v1']
                           if manage_backend else endpoints),
            )
        v5.score(score, spec, split, samples=settings['samples'] if split == 'test' else None)
        results[key] = metrics(score, label, metric)

    test_samples = ablation_test_samples(spec)
    ablation_test_settings = {**test_settings, 'samples': test_samples}
    validation = {main_arm: {**metrics(val_main, LABELS[main_arm], metric), 'reused': True}}
    tests = (
        {main_arm: {**metrics(test_main, LABELS[main_arm], metric), 'reused': True}}
        if test_samples == spec['test_samples']
        else {}
    )
    try:
        val_output = output / 'val'
        variants = await retrieval_variants(val_output, val_settings, val_index, alternatives)
        for key in alternatives:
            await evaluate(val_output / key, 'val', key, LABELS[key], variants[key], val_settings, validation)
        # The ordered candidates also fix the tie-break before any supplemental tests.
        best = max((key for key in L2_TIE_ORDER if key in validation),
                   key=lambda key: validation[key][metric])
        selection = {'checkpoint': winner['id'], 'selected_policy': best,
                     'val_avg8': validation[best][metric], 'candidates': validation,
                     'test_used_for_selection': False}
        selected_path = output / 'selected_l2_mode.json'
        if selected_path.is_file() and v5.read(selected_path) != selection:
            raise ValueError('The validation-selected L2 mode changed after freezing')
        v5.write(selected_path, selection)

        variants = await retrieval_variants(output, test_settings, test_index, alternatives)
        variants[main_arm] = state
        variants['l1_only'] = v5.l1_only_state(state)
        variants['l2_only'] = {**variants[best], 'skills': '', 'skill_entries': [],
                               'skill_sha256': hashlib.sha256(b'').hexdigest()}
        test_arms = (*alternatives, 'l1_only', 'l2_only')
        if main_arm not in tests:
            test_arms = (main_arm, *test_arms)
        for key in test_arms:
            await evaluate(output / key, 'test', key, LABELS[key], variants[key], ablation_test_settings, tests)
    finally:
        if backend_started:
            await backend.stop()
    tests['l2_only']['retrieval_policy'] = best
    v5.write(output / 'comparison.json', {
        'state': 'complete', 'checkpoint': winner['id'], 'validation_avg8': winner['val_score'],
        'skill_sha256': state['skill_sha256'], 'bank_sha256': state['bank_sha256'],
        'test_used_for_selection': False,
        'validation': validation, 'l2_only_retrieval_policy': best, 'arms': tests,
    })
    v5.write(output / 'status.json', {'state': 'complete', 'time': time.time()})


def execute(root, *, prepare_only=False, endpoints=None, manage_backend=True):
    root = Path(root).resolve()
    output, spec = prepare(root)
    if prepare_only or v5.read(output / 'status.json')['state'] == 'complete':
        return
    os.environ.setdefault('LAYEREVO_EMBEDDING_ENDPOINT', 'http://127.0.0.1:28197/v1/embeddings')
    with (output / 'executor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            asyncio.run(run(root, output, spec, endpoints=endpoints, manage_backend=manage_backend))
        except Exception as error:
            v5.write(output / 'status.json', {'state': 'failed', 'error': f'{type(error).__name__}: {error}',
                                             'time': time.time()})
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    execute(args.run, prepare_only=args.prepare_only)


if __name__ == '__main__':
    main()
