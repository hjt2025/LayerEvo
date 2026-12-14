from copy import deepcopy
from types import SimpleNamespace

import pytest

from recipe.agent_benchmarks import v4


def spec():
    s = v4.specification('alfworld')
    s['splits'] = {'train': ['train'], 'val': ['val'], 'test': ['test']}
    return s


class Backend:
    def __init__(self, falling=True):
        self.calls = []
        self.falling = falling

    def execute(self, request):
        q = deepcopy(request)
        self.calls.append(q)
        op = q['operation']
        if op == 'preflight':
            return {'ready': True, 'embedding_model': 'Qwen/Qwen3-Embedding-0.6B',
                    'l2_timing': 'dynamic', 'static_fallback_allowed': False,
                    'train_only_verified': True, 'rl_context_alignment_verified': True}
        if op == 'cold_start':
            return {'skills': 'cold', 'skill_memory_path': 'cold-bank',
                    'l1_training_task_ids': ['train'], 'bank_task_ids': ['train'],
                    'l2_timing': 'dynamic', 'embedding_model': 'Qwen/Qwen3-Embedding-0.6B',
                    'skill_sha256': 'a'*64, 'bank_sha256': 'b'*64, 'index_sha256': 'c'*64,
                    'quality': .8, 'adapter': None}
        if op in {'evolve', 'rl_epoch'}:
            assert q['train_ids'] == ['train']
            state = deepcopy(q['parent_state'])
            if op == 'evolve':
                state['skills'] += '/' + str(q['seed'])
                state['skill_sha256'] = v4.hashlib.sha256(state['skills'].encode()).hexdigest()
                state['quality'] += -.1 if self.falling else .01
            else:
                state['rl_training_task_ids'] = ['train']
                state['adapter'] = f'adapter-{q["epoch"]}'
                state['quality'] = [.5, .3, .6][q['epoch'] - 1]
            return state
        assert op == 'evaluate'
        assert q['ids'] == [q['split']]
        return {'state': 'complete', 'total': 1, 'passed': 0, 'errors': 0,
                'accuracy': q['state']['quality']}


def test_all_declines_fork_at_two_levels_and_never_after_last(tmp_path):
    backend = Backend()
    result = v4.run(tmp_path, spec(), backend)
    evolutions = [q for q in backend.calls if q['operation'] == 'evolve']
    assert len(evolutions) == 7
    assert [q['depth'] for q in evolutions] == [1, 2, 2, 3, 3, 3, 3]
    # A declining first update forks from both exact cold state and updated state.
    assert evolutions[1]['parent_state']['skills'] == 'cold'
    assert evolutions[2]['parent_state']['skills'] != 'cold'
    assert len({q['seed'] for q in evolutions}) == 7
    tests = [q for q in backend.calls if q.get('split') == 'test']
    assert len(tests) == 2
    assert tests[0]['state']['adapter'] is None
    assert tests[1]['state']['adapter'] == 'adapter-3'
    assert (tmp_path/'selected_l1_l2.json').is_file()
    assert result['selected_l1_l2']['round'] == 1
    assert result['selected_rl']['round'] == 3
    rl = [q for q in backend.calls if q['operation'] == 'rl_epoch']
    assert rl[2]['parent_state']['adapter'] == 'adapter-2'  # declining R2 survives
    assert result['test_used_for_selection'] is False
    original_count = len(backend.calls)
    v4.run(tmp_path, spec(), backend)
    assert len(backend.calls) == original_count + 1  # live preflight; no duplicate training/test


def test_no_decline_has_three_joint_candidates(tmp_path):
    result = v4.run(tmp_path, spec(), Backend(falling=False))
    assert result['joint_candidates'] == 3
    assert result['selected_l1_l2']['round'] == 3


def test_heldout_provenance_and_static_fallback_rejected():
    backend = Backend()
    state = backend.execute({'operation': 'cold_start'})
    v4.validate_state(state, spec())
    state['bank_task_ids'] += ['val']
    with pytest.raises(ValueError, match='held-out'):
        v4.validate_state(state, spec())
    state['bank_task_ids'] = ['train']
    state['l2_timing'] = 'static'
    with pytest.raises(ValueError, match='static fallback'):
        v4.validate_state(state, spec())


@pytest.mark.parametrize('benchmark', v4.COUNTS)
def test_canonical_splits_and_v3_timing(benchmark):
    s = v4.specification(benchmark)
    assert [len(s['splits'][key]) for key in ('train', 'val', 'test')] == v4.COUNTS[benchmark]
    assert s['l2']['timing'] == ('static' if benchmark in v4.SINGLE_TURN else 'dynamic')
    assert s['l2']['static_fallback_allowed'] is False


def test_docvqa_selects_anls_and_rejects_partial_or_infra_errors():
    s = spec()
    s['validation_metric'] = 'mean_anls'
    result = {'state': 'complete', 'total': 1, 'errors': 0, 'accuracy': 0, 'mean_anls': .8}
    assert v4.score(result, s, 'val') == .8
    for change in [{'errors': 1}, {'total': 0}, {'state': 'running'}, {'mean_anls': float('nan')}]:
        with pytest.raises(ValueError):
            v4.score({**result, **change}, s, 'val')


def test_changed_spec_cannot_resume_cached_results(tmp_path):
    v4.run(tmp_path, spec(), Backend())
    changed = spec()
    changed['seed'] += 1
    with pytest.raises(ValueError, match='Changed specification'):
        v4.run(tmp_path, changed, Backend())


def test_failed_evaluation_not_cached(tmp_path):
    backend = Backend()
    original = backend.execute
    def execute(request):
        response = original(request)
        if request['operation'] == 'evaluate':
            response['errors'] = 1
        return response
    with pytest.raises(ValueError, match='infrastructure'):
        v4.run(tmp_path, spec(), SimpleNamespace(execute=execute))
    assert not (tmp_path/'cold/val/response.json').exists()


def test_preflight_failure_can_be_fixed_without_cached_success(tmp_path):
    backend = Backend()
    original = backend.execute
    def execute(request):
        response = original(request)
        if request['operation'] == 'preflight':
            response['static_fallback_allowed'] = True
        return response
    with pytest.raises(ValueError, match='preflight'):
        v4.run(tmp_path, spec(), SimpleNamespace(execute=execute))
    assert not (tmp_path/'preflight/response.json').exists()
    assert v4.run(tmp_path, spec(), backend)['state'] == 'complete'


def test_rl_cannot_change_frozen_assets_or_cache_that_checkpoint(tmp_path):
    backend = Backend()
    original = backend.execute
    def execute(request):
        response = original(request)
        if request['operation'] == 'rl_epoch':
            response['bank_sha256'] = 'd'*64
        return response
    with pytest.raises(ValueError, match='changed frozen'):
        v4.run(tmp_path, spec(), SimpleNamespace(execute=execute))
    assert not (tmp_path/'rl/epoch01/response.json').exists()


def test_tie_prefers_earlier_round_then_stable_node_id():
    nodes = [{'id': 'z', 'round': 1, 'val_score': .5},
             {'id': 'a', 'round': 2, 'val_score': .5},
             {'id': 'b', 'round': 1, 'val_score': .5}]
    assert v4.choose(nodes)['id'] == 'b'
