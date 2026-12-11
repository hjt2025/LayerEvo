import io
import json
import urllib.error

from recipe.math_evolution.dual_proxy import ReplicaScheduler, candidate_endpoints, forward_to_replicas, load_extra_replicas
from recipe.math_evolution.dual_proxy import context_error
from recipe.math_evolution.dual_proxy import ReplicaHealth


class Opener:
    def __init__(self, outcomes):
        self.outcomes = iter(outcomes)
        self.requests = []

    def open(self, request, timeout):
        self.requests.append(request)
        outcome = next(self.outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        response = io.BytesIO(outcome)
        response.status = 200
        return response


def test_primary_cloud_alias_gets_primary_timeout_and_preserves_model_mapping():
    class NoOptionalHealth:
        def ready(self, *args):
            raise AssertionError('Primary requests must not be dropped while another health probe runs')
        def succeeded(self, *args):
            raise AssertionError('Primary endpoint is not an optional replica')
    class TimedOpener(Opener):
        def open(self, request, timeout):
            self.timeout = timeout
            return super().open(request, timeout)
    opener = TimedOpener([b'{"ok":true}'])
    endpoint = 'http://cloud'
    result = forward_to_replicas(opener, [endpoint], '/v1/chat/completions',
        b'{"model":"qwen35-raw"}', 'POST',
        model_aliases={endpoint: {'qwen35-raw': 'qwen3.5-4b'}},
        optional_gpu_timeout=180, primary_endpoints=[endpoint], primary_timeout=900,
        health=NoOptionalHealth())
    assert result[1] == 200 and opener.timeout == 900
    assert json.loads(opener.requests[0].data)['model'] == 'qwen3.5-4b'


def test_optional_cloud_alias_retains_shorter_timeout():
    class TimedOpener(Opener):
        def open(self, request, timeout):
            self.timeout = timeout
            return super().open(request, timeout)
    opener = TimedOpener([b'{}'])
    forward_to_replicas(opener, ['http://extra'], '/v1/chat/completions',
        b'{"model":"qwen35-raw"}', 'POST',
        model_aliases={'http://extra': {'qwen35-raw': 'qwen3.5-4b'}},
        primary_endpoints=['http://primary'], primary_timeout=900, optional_gpu_timeout=180)
    assert opener.timeout == 180


def test_dead_replica_fails_over_with_identical_request_and_reports_actual_replica():
    opener = Opener([urllib.error.URLError('Connection refused'), b'{"ok":true}'])
    result = forward_to_replicas(opener, ['http://local', 'http://remote'], '/v1/chat/completions', b'{"seed":6000}', 'POST')
    assert result == (b'{"ok":true}', 200, 'http://remote')
    assert [r.full_url for r in opener.requests] == ['http://local/v1/chat/completions', 'http://remote/v1/chat/completions']
    assert all(r.data == b'{"seed":6000}' and r.method == 'POST' for r in opener.requests)


def test_client_context_error_is_reported_without_retrying_other_replica():
    error = urllib.error.HTTPError('http://local', 400, 'Context too long', {}, io.BytesIO(b'context error'))
    opener = Opener([error])
    assert forward_to_replicas(opener, ['http://local', 'http://remote'], '/v1/chat/completions', b'{}', 'POST') == (b'context error', 400, 'http://local')
    assert len(opener.requests) == 1


def test_server_unavailability_is_retried_and_total_outage_returns_last_error():
    error = urllib.error.HTTPError('http://local', 503, 'Unavailable', {}, io.BytesIO(b'not ready'))
    opener = Opener([error, urllib.error.URLError('Connection refused')])
    data, code, endpoint = forward_to_replicas(opener, ['http://local', 'http://remote'], '/v1/models', None, 'GET')
    assert code == 503 and endpoint == 'http://remote' and b'Connection refused' in data


def test_cloud_gpu_receives_native_model_alias_with_unchanged_request_parameters():
    aliases = {'http://cloud': {'qwen35-raw': 'qwen3.5-4b'}}
    body = json.dumps({'model': 'qwen35-raw', 'seed': 6000, 'temperature': 1., 'max_tokens': 4096,
                       'chat_template_kwargs': {'enable_thinking': False}}).encode()
    opener = Opener([b'{"ok":true}'])
    assert forward_to_replicas(opener, ['http://cloud'], '/v1/chat/completions', body, 'POST', aliases)[1] == 200
    data = json.loads(opener.requests[0].data)
    assert data['model'] == 'qwen3.5-4b'
    assert data['seed'] == 6000 and data['max_tokens'] == 4096 and data['chat_template_kwargs']['enable_thinking'] is False
    assert json.loads(body)['model'] == 'qwen35-raw'


def test_optional_gpu_error_falls_back_to_primary_with_original_alias_and_body():
    aliases = {'http://cloud': {'qwen35-raw': 'qwen3.5-4b'}}
    body = b'{"model":"qwen35-raw","seed":6000}'
    error = urllib.error.HTTPError('http://cloud', 400, 'Unsupported setting', {}, io.BytesIO(b'error'))
    opener = Opener([error, b'{"ok":true}'])
    result = forward_to_replicas(opener, ['http://cloud', 'http://local'], '/v1/chat/completions', body, 'POST', aliases)
    assert result[2] == 'http://local' and opener.requests[1].data == body


def test_dead_cloud_health_routes_to_local_and_skips_cloud_during_cooldown():
    now = [0.]
    health = ReplicaHealth(clock=lambda: now[0])
    aliases = {'http://cloud': {'qwen35-raw': 'qwen3.5-4b'}}
    body = b'{"model":"qwen35-raw","temperature":1,"max_tokens":4096}'
    opener = Opener([urllib.error.URLError('Connection refused'), b'local result'])
    result = forward_to_replicas(opener, ['http://cloud', 'http://local'], '/v1/chat/completions',
        body, 'POST', aliases, health=health)
    assert result == (b'local result', 200, 'http://local')
    assert [r.full_url for r in opener.requests] == ['http://cloud/health', 'http://local/v1/chat/completions']
    assert opener.requests[-1].data == body
    assert not health.eligible('http://cloud')
    again = Opener([b'next local result'])
    forward_to_replicas(again, ['http://cloud', 'http://local'], '/v1/chat/completions',
        body, 'POST', aliases, health=health)
    assert [r.full_url for r in again.requests] == ['http://local/v1/chat/completions']


def test_cloud_generation_timeout_falls_back_then_recovers_after_health_probe():
    now = [0.]; health = ReplicaHealth(clock=lambda: now[0])
    aliases = {'http://cloud': {'qwen35-raw': 'qwen3.5-4b'}}
    body = b'{"model":"qwen35-raw","seed":42,"chat_template_kwargs":{"enable_thinking":false}}'
    opener = Opener([b'', TimeoutError('timed out'), b'local result'])
    result = forward_to_replicas(opener, ['http://cloud', 'http://local'], '/v1/chat/completions',
        body, 'POST', aliases, health=health)
    assert result[2] == 'http://local' and opener.requests[-1].data == body
    assert health.snapshot()['http://cloud']['failures'] == 1
    now[0] = 31
    recovered = Opener([b'', b'cloud result'])
    result = forward_to_replicas(recovered, ['http://cloud', 'http://local'], '/v1/chat/completions',
        body, 'POST', aliases, health=health)
    assert result == (b'cloud result', 200, 'http://cloud')
    assert [r.full_url for r in recovered.requests] == ['http://cloud/health', 'http://cloud/v1/chat/completions']
    assert health.eligible('http://cloud') and health.snapshot()['http://cloud']['last_error'] == ''


def test_cloud_503_falls_back_through_real_http_connections():
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading
    received = []
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200); self.end_headers()
        def do_POST(self):
            received.append((self.server.role, self.rfile.read(int(self.headers['Content-Length']))))
            self.send_response(503 if self.server.role == 'cloud' else 200)
            self.end_headers(); self.wfile.write(b'busy' if self.server.role == 'cloud' else b'local result')
        def log_message(self, *args): pass
    servers = [ThreadingHTTPServer(('127.0.0.1', 0), Handler) for _ in range(2)]
    for server, role in zip(servers, ['cloud', 'local']):
        server.role = role; threading.Thread(target=server.serve_forever, daemon=True).start()
    cloud, local = [f'http://127.0.0.1:{s.server_port}' for s in servers]
    body = b'{"model":"qwen35-raw","temperature":1,"seed":42}'
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        health = ReplicaHealth()
        result = forward_to_replicas(opener, [cloud, local], '/v1/chat/completions', body, 'POST',
            {cloud: {'qwen35-raw': 'qwen3.5-4b'}}, health=health)
        assert result == (b'local result', 200, local)
        assert [name for name, _ in received] == ['cloud', 'local']
        assert received[-1][1] == body and not health.eligible(cloud)
    finally:
        for server in servers: server.shutdown(); server.server_close()


def test_optional_gpu_wait_budget_can_match_client_timeout_without_affecting_primary():
    class TimedOpener(Opener):
        def __init__(self, outcomes):
            super().__init__(outcomes)
            self.timeouts = []
        def open(self, request, timeout):
            self.timeouts.append(timeout)
            return super().open(request, timeout)
    aliases = {'http://cloud': {'qwen35-raw': 'qwen3.5-4b'}}
    opener = TimedOpener([urllib.error.URLError('unavailable'), b'{"ok":true}'])
    result = forward_to_replicas(opener, ['http://cloud', 'http://local'], '/v1/chat/completions',
        b'{"model":"qwen35-raw"}', 'POST', aliases, optional_gpu_timeout=900)
    assert result[1] == 200 and opener.timeouts == [900, 3300]


def test_only_raw_model_is_balanced_across_three_gpus():
    bases = ['http://local', 'http://remote']
    aliases = {'http://cloud': {'qwen35-raw': 'qwen3.5-4b'}}
    body = b'{"model":"qwen35-raw"}'
    assert [candidate_endpoints(bases, aliases, '/v1/chat/completions', body, 'POST', n)[0]
            for n in range(6)] == ['http://local', 'http://remote', 'http://cloud'] * 2
    assert 'http://cloud' not in candidate_endpoints(bases, aliases, '/v1/chat/completions', b'{"model":"qwen3.5-4b"}', 'POST', 0)
    assert 'http://cloud' not in candidate_endpoints(bases, aliases, '/v1/models', None, 'GET', 0)
    opener = Opener([b'{"ok":true}'])
    forward_to_replicas(opener, ['http://cloud', 'http://local'], '/v1/chat/completions', b'{"model":"qwen3.5-4b"}', 'POST', aliases)
    assert [r.full_url for r in opener.requests] == ['http://local/v1/chat/completions']


def test_extra_gpu_configuration_is_optional_and_explicit(tmp_path):
    path = tmp_path / 'extra.json'
    assert load_extra_replicas(path) == {}
    path.write_text(json.dumps({'enabled': True, 'replicas': [{'endpoint': 'http://127.0.0.1:18093',
                       'models': {'qwen35-raw': 'qwen3.5-4b'}}]}))
    assert load_extra_replicas(path) == {'http://127.0.0.1:18093': {'qwen35-raw': 'qwen3.5-4b'}}


def test_eight_gpu_requests_assign_four_to_double_weight_cloud_and_two_per_primary():
    scheduler = ReplicaScheduler()
    endpoints = ['local', 'remote', 'cloud']
    assigned = [scheduler.acquire(endpoints, {'cloud': 2})[0] for _ in range(8)]
    assert assigned.count('cloud') == 4
    assert assigned.count('local') == assigned.count('remote') == 2
    for endpoint in assigned: scheduler.release(endpoint)
    assert all(value == 0 for value in scheduler.active.values())


def test_faster_replica_receives_next_request_before_busy_replicas():
    scheduler = ReplicaScheduler()
    endpoints = ['local', 'remote', 'cloud']
    for _ in range(3): scheduler.acquire(endpoints, {})
    scheduler.release('cloud')
    assert scheduler.acquire(endpoints, {})[0] == 'cloud'


def test_weight_changes_can_be_applied_without_recreating_scheduler():
    scheduler = ReplicaScheduler()
    endpoints = ['local', 'remote', 'cloud']
    assigned = [scheduler.acquire(endpoints, {})[0] for _ in range(3)]
    assert sorted(assigned) == sorted(endpoints)
    assert scheduler.acquire(endpoints, {'cloud': 2})[0] == 'cloud'


def test_actor_context_limit_is_preserved_when_backends_offer_longer_context():
    body = json.dumps({'messages': [], 'max_tokens': 4096}).encode()
    result = context_error('/v1/chat/completions', body, 'POST', 32768, lambda _: 32000)
    assert result[1] == 400 and b'maximum context length' in result[0]
    assert context_error('/v1/chat/completions', body, 'POST', 131072, lambda _: 32000) is None
    assert context_error('/v1/chat/completions', body, 'POST', None, lambda _: 32000) is None


def test_context_guard_honors_completion_budget_and_exact_boundary():
    body = json.dumps({'messages': [], 'max_tokens': 16384, 'max_completion_tokens': 768}).encode()
    assert context_error('/v1/chat/completions', body, 'POST', 32768, lambda _: 32000) is None
    assert context_error('/v1/chat/completions', body, 'POST', 32768, lambda _: 32001)[1] == 400


def test_context_count_matches_vllm_nullable_function_schema_without_mutating_request(monkeypatch):
    from recipe.math_evolution.dual_proxy import prompt_tokens
    from recipe.agent_benchmarks import provider
    from types import SimpleNamespace
    calls = []
    def template(messages, **kwargs):
        calls.append(kwargs)
        return [1, 2, 3]
    monkeypatch.setattr(provider, 'tokenizer', lambda: SimpleNamespace(apply_chat_template=template))
    payload = {'messages': [{'role': 'user', 'content': 'Question'}],
        'tools': [{'type': 'function', 'function': {'name': 'read', 'parameters': {}}}]}
    assert prompt_tokens(payload) == 3
    assert calls[0]['tools'][0]['function']['strict'] is None
    assert 'strict' not in payload['tools'][0]['function']


def test_prefix_affinity_keeps_multiturn_trajectory_on_warm_gpu_and_spills_when_overloaded():
    from recipe.math_evolution.dual_proxy import affinity_key
    turn1 = json.dumps({'model': 'qwen35-raw', 'messages': [
        {'role': 'system', 'content': 'sys'}, {'role': 'user', 'content': 'q1'}]}).encode()
    turn2 = json.dumps({'model': 'qwen35-raw', 'messages': [
        {'role': 'system', 'content': 'sys'}, {'role': 'user', 'content': 'q1'},
        {'role': 'assistant', 'content': 'call1'}, {'role': 'tool', 'content': 'obs1'}]}).encode()
    turn3 = json.dumps({'model': 'qwen35-raw', 'messages': [
        {'role': 'system', 'content': 'sys'}, {'role': 'user', 'content': 'q1'},
        {'role': 'assistant', 'content': 'call1'}, {'role': 'tool', 'content': 'obs1'},
        {'role': 'assistant', 'content': 'call2'}, {'role': 'tool', 'content': 'obs2'}]}).encode()
    other_rollout = json.dumps({'model': 'qwen35-raw', 'messages': [
        {'role': 'system', 'content': 'sys'}, {'role': 'user', 'content': 'q1'},
        {'role': 'assistant', 'content': 'different_call1'}, {'role': 'tool', 'content': 'obs1'}]}).encode()

    assert affinity_key('/v1/chat/completions', turn1, 'POST') is None
    k2 = affinity_key('/v1/chat/completions', turn2, 'POST')
    k3 = affinity_key('/v1/chat/completions', turn3, 'POST')
    ko = affinity_key('/v1/chat/completions', other_rollout, 'POST')
    assert k2 is not None and k2 == k3 and k2 != ko

    scheduler = ReplicaScheduler(affinity_slack=2.0)
    endpoints = ['local', 'lab', 'cloud']
    ep2 = scheduler.acquire(endpoints, {}, key=k2)[0]
    scheduler.release(ep2)
    # Even when ep2 has 2 more active requests than minimum, turn 3 sticks to ep2.
    scheduler.active[ep2] = 2
    assert scheduler.acquire(endpoints, {}, key=k3)[0] == ep2
    scheduler.release(ep2)
    # Once ep2 exceeds minimum + slack (3 > 0 + 2), turn 3 spills to an underloaded replica.
    scheduler.active[ep2] = 3
    spilled = scheduler.acquire(endpoints, {}, key=k3)[0]
    assert spilled != ep2
    scheduler.release(spilled)
    snap = scheduler.snapshot()
    assert snap['affinity_hits'] == 1 and snap['affinity_misses'] == 1 and snap['affinity_spills'] == 1
