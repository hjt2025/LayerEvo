import asyncio
from copy import deepcopy
import hashlib
from types import SimpleNamespace

import pytest

from layerevo.evolution.case_memory import inject_current_cases
from recipe.agent_benchmarks import case_retrieval as retrieval
from recipe.agent_benchmarks import alfworld_dynamic_contrastive as experiment
from recipe.agent_benchmarks.run_suite import read, write


def test_dynamic_contrastive_updates_selection_gates_irrelevant_cases_and_replays(tmp_path, monkeypatch):
    cases = [
        {'case_id': name, 'task_id': name, 'passed': passed, 'context': name, 'search_text': name}
        for name, passed in [('success-a', True), ('pitfall-a', False),
                             ('success-b', True), ('pitfall-b', False), ('pitfall-c', False)]]
    vectors = [[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0]]
    initial = tmp_path / 'initial.json'
    write(initial, {'audit': {'query': [
        {'case_id': row['case_id'], 'semantic_score': 1.0, 'bm25_score': 0.0, 'rrf_score': .02}
        for row in cases[:2]]}})
    index = tmp_path / 'index.json'
    write(index, {'cases': cases, 'embeddings': vectors, 'queries': {'query': 'original task'},
                  'initial_lookup': str(initial), 'selection_mode': 'contrastive-compact-v28',
                  'min_semantic': .48, 'max_failed': 1})
    digest = hashlib.sha256(index.read_bytes()).hexdigest()
    history = [{'role': 'system', 'content': 'PERSISTENT_SKILL'},
               {'role': 'user', 'content': 'original task'}]
    def forbidden(*args, **kwargs):
        raise AssertionError('Initial cases and resumed receipts must not be re-embedded')
    monkeypatch.setattr(retrieval, 'embed', forbidden)
    first = retrieval.retrieve_turn(index, 'query', history, tmp_path / 'audit', digest)
    assert first['case_ids'] == ['success-a', 'pitfall-a']
    assert 'compact reference cards' in first['context']
    history += [{'role': 'assistant', 'content': 'take object'},
                {'role': 'user', 'content': 'Need a different recovery procedure'}]
    before = deepcopy(history)
    queries = []
    def embed(texts):
        queries.extend(texts)
        return [[0, 1, 0]]
    monkeypatch.setattr(retrieval, 'embed', embed)
    monkeypatch.setattr(retrieval, 'hybrid_search', forbidden)
    second = retrieval.retrieve_turn(index, 'query', history, tmp_path / 'audit', digest)
    assert second['case_ids'][0] == 'success-b'
    assert len(second['case_ids']) == 2
    assert 'Need a different recovery procedure' in queries[0]
    assert 'pitfall-a' not in second['context']
    receipt = read(second['audit_path'])
    assert receipt['selection_mode'] == 'contrastive-compact-v28'
    assert all(row['semantic_score'] >= .48 for row in receipt['ranking'])
    monkeypatch.setattr(retrieval, 'embed', forbidden)
    assert retrieval.retrieve_turn(index, 'query', history, tmp_path / 'audit', digest) == second
    assert history == before
    visible = inject_current_cases(history, second['context'])
    assert visible[0]['content'] == 'PERSISTENT_SKILL' and 'success-a' not in str(visible)

    history += [{'role': 'assistant', 'content': 'try unrelated action'},
                {'role': 'user', 'content': 'unrelated observation'}]
    monkeypatch.setattr(retrieval, 'embed', lambda texts: [[0, 0, 1]])
    empty = retrieval.retrieve_turn(index, 'query', history, tmp_path / 'audit', digest)
    assert empty['case_ids'] == [] and empty['context'] == ''
    assert inject_current_cases(history, empty['context']) == history


def test_single_eligible_pitfall_is_allowed_instead_of_forcing_two_cases(tmp_path, monkeypatch):
    index = tmp_path / 'index.json'
    write(index, {'queries': {'query': 'task'}, 'cases': [
        {'case_id': 'own', 'task_id': 'query', 'passed': True, 'search_text': 'task', 'context': 'own'},
        {'case_id': 'failure', 'task_id': 'other', 'passed': False, 'search_text': 'task', 'context': 'warning'}],
        'embeddings': [[1, 0], [1, 0]], 'selection_mode': 'contrastive-compact-v28',
        'min_semantic': .48, 'max_failed': 1})
    messages = [{'role': 'user', 'content': 'task'}, {'role': 'assistant', 'content': 'action'},
                {'role': 'user', 'content': 'feedback'}]
    monkeypatch.setattr(retrieval, 'embed', lambda texts: [[1, 0]])
    assert retrieval.retrieve_turn(index, 'query', messages, tmp_path / 'audit')['case_ids'] == ['failure']


def test_prepared_experiment_preserves_reference_skill_and_first_turn_contexts(tmp_path, monkeypatch):
    cases = [{'case_id': str(i), 'task_id': f'train-{i}', 'passed': i != 1,
              'context': f'card-{i}', 'search_text': str(i)} for i in range(3)]
    source = tmp_path / 'static'
    lookup_path = source / 'case_memory/lookup.json'
    selected = [{**cases[i], 'semantic_score': .8, 'bm25_score': 1, 'rrf_score': .02} for i in [0, 1]]
    write(lookup_path, {'selection_mode': 'contrastive-compact-v28', 'min_semantic': .48, 'max_failed': 1,
        'same_task_excluded': True, 'training_identities_only': True, 'seed_memory': '/tmp/seed',
        'lookup': {'query': experiment.render_compact_cases(selected)}, 'audit': {'query': selected}})
    state = {'skills': 'FROZEN_SKILL', 'adapter': None, 'workflow': {},
             '_case_memory_file': str(lookup_path), '_case_memory_sha256': experiment.digest(lookup_path)}
    write(source / 'test/arm_protocol.json', {'policy': state, 'max_environment_calls': 50,
        'max_output_tokens': 4096, 'seed': 6000, 'temperature': 1.0, 'thinking': False,
        'concurrency': 16, 'samples_per_task': 1})
    index = tmp_path / 'original_index.json'
    write(index, {'cases': cases, 'embeddings': [[1.] * 1024] * 3,
                  'queries': {'query': 'original public observation'}, 'initial_lookup': 'old'})
    monkeypatch.setattr(experiment, 'load_benchmark_tasks', lambda split: [SimpleNamespace(task_id='query')])
    monkeypatch.setattr(experiment.pure_l2, 'build_alfworld_cases', lambda *args: cases)
    root = tmp_path / 'new'
    result = experiment.prepare_state(root, source, index)
    assert result['skills'] == 'FROZEN_SKILL' and result['_case_memory_dynamic']
    assert read(result['_case_memory_file']) == read(lookup_path)
    assert read(result['_case_memory_index'])['selection_mode'] == 'contrastive-compact-v28'
    assert experiment.prepare_state(root, source, index) == result
    changed = read(index); changed['cases'][0]['context'] = 'changed'
    write(index, changed)
    with pytest.raises(ValueError, match='original training case corpus'):
        experiment.prepare_state(root, source, index)


def test_experiment_evaluation_uses_shared_external_backend(tmp_path, monkeypatch):
    state = {'skills': 'skill', 'workflow': {}, 'adapter': None}
    monkeypatch.setattr(experiment, 'prepare_state', lambda root: state)
    monkeypatch.setattr(experiment, 'label_static_reference', lambda: None)
    monkeypatch.setattr(experiment.arms, 'load_benchmark_tasks', lambda split: [SimpleNamespace(task_id='q')])
    async def evaluate(root, **kwargs):
        assert kwargs['shared'] is True
        assert kwargs['state'] == state
        assert experiment.os.environ['LAYEREVO_INFERENCE_BASE_URL'] == 'http://cloud/v1'
        write(root / 'summary.json', {'state': 'complete', 'passed': 1, 'total': 1, 'errors': 0})
    monkeypatch.setattr(experiment.arms, 'evaluate', evaluate)
    for key in ['LAYEREVO_EXTERNAL_BACKEND', 'LAYEREVO_INFERENCE_BASE_URL', 'LAYEREVO_EMBEDDING_ENDPOINT']:
        monkeypatch.setenv(key, '')
    summary = asyncio.run(experiment.run(tmp_path, 'http://cloud/v1'))
    assert summary['display_name'] == 'Dynamic + Contrastive'
