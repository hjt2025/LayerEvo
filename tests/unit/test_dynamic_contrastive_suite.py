import asyncio
from types import SimpleNamespace

import pytest

from recipe.agent_benchmarks import dynamic_contrastive_suite as suite
from recipe.agent_benchmarks.run_suite import read, write


def test_priority_queue_runs_v29_then_six_benchmarks_then_remaining_l1(tmp_path, monkeypatch):
    marker = tmp_path / 'v29'
    monkeypatch.setattr(suite, 'V29_ROOT', marker)
    events = []
    async def cloud_run(**kwargs):
        variants = kwargs['phase2_variants']
        events.extend(variants)
        assert kwargs['api_base'] == 'http://cloud-api/v1'
        assert kwargs['phase1_arms'] == ()
        if variants == ('v2.9',):
            write(marker / 'summary.json', {'state': 'complete'})
        else:
            assert kwargs['reuse_source'] == marker
        return {'errors': {}}
    async def benchmark(root, name, api_base):
        assert (marker / 'summary.json').exists()
        assert api_base == 'http://cloud-api/v1'
        events.append(name)
        return {'test': {'passed': 1, 'total': 1}}
    monkeypatch.setattr(suite.cloud, 'run_suite', cloud_run)
    monkeypatch.setattr(suite, 'run_benchmark', benchmark)
    for key in ['LAYEREVO_EXTERNAL_BACKEND', 'LAYEREVO_INFERENCE_BASE_URL', 'LAYEREVO_EMBEDDING_ENDPOINT']:
        monkeypatch.setenv(key, 'unused')
    result = asyncio.run(suite.run(tmp_path / 'queue', 'http://cloud-api/v1'))
    assert events == ['v2.9', *suite.BENCHMARKS, 'v2.4', 'v2.6', 'v2.1']
    assert result['state'] == 'complete'


def test_queue_does_not_start_priority_groups_if_v29_failed(tmp_path, monkeypatch):
    monkeypatch.setattr(suite, 'V29_ROOT', tmp_path / 'v29')
    async def failed(**kwargs):
        return {'errors': {'v2.9': 'failure'}}
    async def forbidden(*args, **kwargs):
        raise AssertionError('v2.9 has not completed')
    monkeypatch.setattr(suite.cloud, 'run_suite', failed)
    monkeypatch.setattr(suite, 'run_benchmark', forbidden)
    with pytest.raises(RuntimeError, match='v2.9 must complete'):
        asyncio.run(suite.run(tmp_path / 'queue', 'http://cloud-api/v1'))


def test_single_turn_dynamic_context_uses_pinned_initial_lookup_without_extra_turns(tmp_path, monkeypatch):
    from recipe.agent_benchmarks import case_retrieval as retrieval
    index = tmp_path / 'index.json'
    write(index, {'queries': {'q': 'public question'}})
    calls = []
    def retrieve(index_path, task, messages, audit, expected):
        calls.append((task, messages, str(audit), expected))
        return {'context': 'PINNED CONTRASTIVE CASES'}
    monkeypatch.setattr(retrieval, 'retrieve_turn', retrieve)
    state = {'_case_memory_dynamic': True, '_case_memory_index': str(index),
             '_case_memory_file': str(tmp_path / 'cases.json'), '_case_memory_index_sha256': 'digest'}
    result = asyncio.run(retrieval.initial_context(state, 'q', 1))
    assert result == 'PINNED CONTRASTIVE CASES'
    assert calls == [('q', [{'role': 'user', 'content': 'public question'}],
                      str(tmp_path / 'dynamic_retrieval/sample01'), 'digest')]


@pytest.mark.parametrize('name', ['officeqa', 'docvqa', 'searchqa', 'livemathematicianbench'])
def test_benchmark_adapter_uses_explicit_external_api_without_local_inference(tmp_path, monkeypatch, name):
    adapter = suite.grpo.ADAPTERS[name]
    urls = []
    class Client:
        def __init__(self, *, base_url, **kwargs):
            urls.append(base_url)
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            pass
    async def episode(*args):
        return {'passed': True, 'anls': 1., 'f1': 1., 'sub_em': 1.}
    monkeypatch.setattr(adapter, 'AsyncOpenAI', Client)
    monkeypatch.setattr(adapter, 'episode', episode)
    monkeypatch.setattr(adapter, 'items', lambda: {'q': {}})
    if name == 'livemathematicianbench':
        data = tmp_path / 'items.json'; write(data, [{'id': 'q'}])
        monkeypatch.setattr(adapter, 'DATA', data)
    else:
        monkeypatch.setattr(adapter, 'Slots', lambda *args, **kwargs: asyncio.Semaphore(1))
    root = tmp_path / name
    result = asyncio.run(adapter.phase(root, ['q'], {'skills': '', 'adapter': None}, 1,
                                       'dynamic-contrastive-test', api_base='http://cloud-api/v1'))
    assert urls == ['http://cloud-api/v1'] and result['passed'] == 1
    assert read(root / 'input.json')['api_base'] == 'http://cloud-api/v1'
