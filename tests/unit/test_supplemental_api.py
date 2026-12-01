import io
import json
from concurrent.futures import ThreadPoolExecutor

from recipe.math_evolution.supplemental_api import RollingTPM, SupplementalAPI, load_supplement


def test_sliding_window_reservations_reconcile_and_survive_process_reload(tmp_path):
    now = [100.0]
    path = tmp_path / 'usage.json'
    budget = RollingTPM(path, 70000, clock=lambda: now[0])
    key = budget.reserve(60000)
    assert key and budget.reserve(11000) is None
    budget.finish(key, 20000)
    reloaded = RollingTPM(path, 70000, clock=lambda: now[0])
    key2 = reloaded.reserve(50000)
    assert key2 and budget.reserve(1) is None
    now[0] = 161
    assert budget.reserve(20000)
    assert budget.reserve(1) is None  # In-flight requests retain their reservation.


def test_concurrent_calls_cannot_oversubscribe_tpm(tmp_path):
    budget = RollingTPM(tmp_path / 'usage.json', 70000)
    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(lambda _: budget.reserve(10000), range(30)))
    assert sum(key is not None for key in results) == 7


class Opener:
    def __init__(self, fail=False): self.requests, self.fail = [], fail
    def open(self, request, timeout):
        self.timeout = timeout
        self.requests.append(request)
        if self.fail: raise RuntimeError('Provider unavailable')
        return io.BytesIO(json.dumps({'model': 'Qwen/Qwen3.5-4B', 'choices': [
            {'message': {'content': 'READY', 'reasoning_content': None}}], 'usage': {'total_tokens': 30}}).encode())


def api(tmp_path, opener):
    return SupplementalAPI({'api_key': 'private-test-key', 'base_url': 'https://api.siliconflow.cn/v1',
        'target_model': 'Qwen/Qwen3.5-4B', 'tokens_per_minute': 70000, 'state_path': str(tmp_path / 'usage.json')},
        opener=opener, counter=lambda payload: 100)


def test_forward_maps_only_raw_model_disables_thinking_and_preserves_sampling(tmp_path):
    opener = Opener(); backend = api(tmp_path, opener)
    payload = {'model': 'qwen35-raw', 'messages': [{'role': 'user', 'content': 'Test'}],
               'max_tokens': 4096, 'temperature': 1.0, 'seed': 6000, 'top_k': 40, 'presence_penalty': 2.0,
               'chat_template_kwargs': {'enable_thinking': False}}
    result = backend.try_forward('/v1/chat/completions', json.dumps(payload).encode(), 'POST')
    assert result[1:] == (200, 'siliconflow:Qwen/Qwen3.5-4B')
    forwarded = json.loads(opener.requests[0].data)
    assert forwarded['model'] == 'Qwen/Qwen3.5-4B' and forwarded['enable_thinking'] is False
    assert forwarded['temperature'] == 1.0 and forwarded['seed'] == 6000 and forwarded['max_tokens'] == 4096
    assert 'chat_template_kwargs' not in forwarded
    state = (tmp_path / 'usage.json').read_text()
    assert 'private-test-key' not in state and json.loads(state)['tokens'] == 30


def test_other_models_streaming_thinking_and_lora_aliases_are_never_routed(tmp_path):
    opener = Opener(); backend = api(tmp_path, opener)
    for payload in [{'model': 'qwen3.5-4b'}, {'model': 'deepseek-ai/DeepSeek-V4-Flash'},
                    {'model': 'qwen35-raw', 'stream': True}, {'model': 'qwen35-raw', 'enable_thinking': True}]:
        assert backend.try_forward('/v1/chat/completions', json.dumps(payload).encode(), 'POST') is None
    assert not opener.requests


def test_supplement_timeout_is_configurable_and_bounded(tmp_path):
    opener = Opener(); backend = api(tmp_path, opener)
    body = json.dumps({'model': 'qwen35-raw', 'messages': [], 'max_tokens': 100}).encode()
    backend.config['request_timeout_seconds'] = 60
    assert backend.try_forward('/v1/chat/completions', body, 'POST') is not None
    assert opener.timeout == 60
    backend.config['request_timeout_seconds'] = 999
    assert backend.try_forward('/v1/chat/completions', body, 'POST') is not None
    assert opener.timeout == 120


def test_budget_exhaustion_and_provider_failure_return_to_local_without_waiting(tmp_path):
    opener = Opener(fail=True); backend = api(tmp_path, opener)
    body = json.dumps({'model': 'qwen35-raw', 'messages': [], 'max_tokens': 70000}).encode()
    assert backend.try_forward('/v1/chat/completions', body, 'POST') is None and not opener.requests
    body = json.dumps({'model': 'qwen35-raw', 'messages': [], 'max_tokens': 1000}).encode()
    assert backend.try_forward('/v1/chat/completions', body, 'POST') is None
    assert len(opener.requests) == 1
    assert backend.try_forward('/v1/chat/completions', body, 'POST') is None
    assert len(opener.requests) == 1
    state = json.loads((tmp_path / 'usage.json').read_text())
    assert state['failures'] == 1 and state['reserved_or_used_last_minute'] == 1100


def test_absent_or_disabled_configuration_leaves_original_replicas_unchanged(tmp_path):
    path = tmp_path / 'config.json'
    assert load_supplement(path) is None
    path.write_text('{"enabled":false}')
    assert load_supplement(path) is None


def test_api_schema_violation_falls_back_locally_before_reaching_experiment(tmp_path):
    opener = Opener(); backend = api(tmp_path, opener)
    payload = {'model': 'qwen35-raw', 'messages': [], 'max_tokens': 100,
        'response_format': {'type': 'json_schema', 'json_schema': {'schema': {
            'type': 'object', 'required': ['ready'], 'properties': {'ready': {'type': 'boolean'}}}}}}
    # The test API returns READY, which is not valid JSON despite the requested strict format.
    assert backend.try_forward('/v1/chat/completions', json.dumps(payload).encode(), 'POST') is None
    state = json.loads((tmp_path / 'usage.json').read_text())
    assert state['failures'] == 1 and state['tokens'] == 30
    audit = (tmp_path / 'usage.calls.jsonl').read_text()
    assert 'JSONDecodeError' in audit and 'private-test-key' not in audit


def test_modern_output_limit_is_fully_reserved_before_any_api_call(tmp_path):
    opener = Opener(); backend = api(tmp_path, opener)
    payload = {'model': 'qwen35-raw', 'messages': [], 'max_completion_tokens': 70000}
    assert backend.try_forward('/v1/chat/completions', json.dumps(payload).encode(), 'POST') is None
    assert not opener.requests


def test_prompt_estimate_counts_tokens_and_normalizes_tool_arguments(monkeypatch):
    from recipe.agent_benchmarks import provider
    from recipe.math_evolution.supplemental_api import estimate_prompt_tokens
    from types import SimpleNamespace
    def render(messages, **kwargs):
        assert kwargs['return_dict'] is False
        assert messages[0]['tool_calls'][0]['function']['arguments'] == {'path': 'doc.txt'}
        return list(range(10000))
    monkeypatch.setattr(provider, 'tokenizer', lambda: SimpleNamespace(apply_chat_template=render))
    payload = {'messages': [{'role': 'assistant', 'tool_calls': [{'id': 'call1', 'type': 'function',
        'function': {'name': 'read', 'arguments': '{"path":"doc.txt"}'}}]}]}
    assert estimate_prompt_tokens(payload) == 11012
