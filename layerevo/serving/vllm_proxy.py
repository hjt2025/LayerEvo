"""Local OpenAI-compatible load-balancing proxy with KV-prefix affinity for vLLM replicas."""

from __future__ import annotations

import argparse
from collections import OrderedDict
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
import urllib.error
import urllib.parse
import urllib.request


def load_replica_config(path: Path | None = None):
    path = Path(path) if path else Path.home() / '.config' / 'layerevo' / 'inference_extra_replicas.json'
    if not path.exists():
        return {}, {}
    config = json.loads(path.read_text())
    if not config.get('enabled'):
        return {}, {}
    aliases, weights = {}, {}
    for replica in config['replicas']:
        endpoint = replica['endpoint'].rstrip('/')
        url = urllib.parse.urlsplit(endpoint)
        if url.scheme != 'http' or url.hostname != '127.0.0.1' or not url.port or url.path:
            raise ValueError('Extra replicas must use a local http://127.0.0.1:<port> endpoint')
        aliases[endpoint] = replica.get('models', {})
        weight = replica.get('weight', 1)
        if type(weight) is not int or not 1 <= weight <= 4:
            raise ValueError('GPU scheduling weights must be integers from 1 to 4')
        weights[endpoint] = weight
    return aliases, weights


def affinity_key(path: str, body: bytes | None, method: str) -> str | None:
    """Stable prefix key for multi-turn trajectories so consecutive turns reuse KV prefix cache."""
    if method != 'POST' or path != '/v1/chat/completions' or not body:
        return None
    try:
        payload = json.loads(body)
    except (TypeError, ValueError):
        return None
    messages = payload.get('messages')
    if not isinstance(messages, list) or len(messages) < 3:
        return None
    raw = json.dumps(
        {'model': payload.get('model'), 'prefix': messages[:3]},
        sort_keys=True,
        separators=(',', ':'),
        ensure_ascii=True,
    ).encode()
    return hashlib.blake2b(raw, digest_size=16).hexdigest()


class ReplicaScheduler:
    def __init__(self, affinity_slack: float = 2.0, max_affinity_entries: int = 4096):
        self.active: dict[str, int] = {}
        self.load: dict[str, tuple[float, float]] = {}
        self.cursor = 0
        self.affinity: OrderedDict[str, str] = OrderedDict()
        self.affinity_slack = affinity_slack
        self.max_affinity_entries = max_affinity_entries
        self.affinity_hits = 0
        self.affinity_misses = 0
        self.affinity_spills = 0
        self.lock = threading.Lock()

    def _remember_locked(self, key: str | None, endpoint: str) -> None:
        if key is None:
            return
        self.affinity[key] = endpoint
        self.affinity.move_to_end(key)
        while len(self.affinity) > self.max_affinity_entries:
            self.affinity.popitem(last=False)

    def update_load(self, snapshot: dict[str, tuple[float, float]]) -> None:
        with self.lock:
            self.load = dict(snapshot)

    def _score_locked(self, endpoint: str, weights: dict[str, int]) -> float:
        base = self.active.get(endpoint, 0) / weights.get(endpoint, 1)
        item = self.load.get(endpoint)
        if not item:
            return base
        kv, waiting = item
        return base + waiting * 4.0 + (kv * 8.0 if kv >= 0.65 else kv * 2.0)

    def acquire(self, candidates: list[str], weights: dict[str, int], key: str | None = None) -> list[str]:
        with self.lock:
            minimum = min(self._score_locked(endpoint, weights) for endpoint in candidates)
            if key is not None and key in self.affinity:
                preferred = self.affinity[key]
                if (
                    preferred in candidates
                    and self._score_locked(preferred, weights) <= minimum + self.affinity_slack
                ):
                    self.affinity.move_to_end(key)
                    self.active[preferred] = self.active.get(preferred, 0) + 1
                    self.affinity_hits += 1
                    return [preferred] + [other for other in candidates if other != preferred]
                self.affinity_spills += 1
            slots = [endpoint for endpoint in candidates for _ in range(weights.get(endpoint, 1))]
            for offset in range(len(slots)):
                endpoint = slots[(self.cursor + offset) % len(slots)]
                if self._score_locked(endpoint, weights) == minimum:
                    self.cursor = (self.cursor + offset + 1) % len(slots)
                    self.active[endpoint] = self.active.get(endpoint, 0) + 1
                    if key is not None:
                        if key not in self.affinity:
                            self.affinity_misses += 1
                        self._remember_locked(key, endpoint)
                    return [endpoint] + [other for other in candidates if other != endpoint]
            endpoint = candidates[0]
            self.active[endpoint] = self.active.get(endpoint, 0) + 1
            return list(candidates)

    def pin(self, key: str | None, endpoint: str) -> None:
        if key is None or not endpoint:
            return
        with self.lock:
            self._remember_locked(key, endpoint)

    def release(self, endpoint: str) -> None:
        with self.lock:
            self.active[endpoint] -= 1

    def snapshot(self) -> dict:
        with self.lock:
            return {
                'active': dict(self.active),
                'load': {ep: {'kv': v[0], 'waiting': v[1]} for ep, v in self.load.items()},
                'affinity_entries': len(self.affinity),
                'affinity_hits': self.affinity_hits,
                'affinity_misses': self.affinity_misses,
                'affinity_spills': self.affinity_spills,
                'affinity_slack': self.affinity_slack,
            }


class ReplicaHealth:
    def __init__(self, timeout: float = 3.0, interval: float = 10.0, cooldown: float = 30.0, clock=time.monotonic):
        self.timeout = timeout
        self.interval = interval
        self.cooldown = cooldown
        self.clock = clock
        self.states: dict[str, dict] = {}
        self.lock = threading.Lock()

    def eligible(self, endpoint: str) -> bool:
        with self.lock:
            return self.states.get(endpoint, {}).get('blocked_until', 0) <= self.clock()

    def failed(self, endpoint: str, error) -> None:
        with self.lock:
            state = self.states.setdefault(endpoint, {})
            state.update(
                blocked_until=self.clock() + self.cooldown,
                last_error=str(error)[:500],
                failures=state.get('failures', 0) + 1,
            )

    def succeeded(self, endpoint: str) -> None:
        with self.lock:
            self.states.setdefault(endpoint, {}).update(blocked_until=0, checked_at=self.clock(), last_error='')

    def ready(self, endpoint: str, opener) -> bool:
        with self.lock:
            state = self.states.setdefault(endpoint, {})
            if state.get('blocked_until', 0) > self.clock():
                return False
            if self.clock() - state.get('checked_at', -float('inf')) < self.interval:
                return True
            if state.get('checking'):
                return False
            state['checking'] = True
        try:
            request = urllib.request.Request(endpoint + '/health', method='GET')
            with opener.open(request, timeout=self.timeout) as response:
                if response.status != 200:
                    raise OSError(f'Health endpoint returned {response.status}')
            self.succeeded(endpoint)
            return True
        except Exception as error:
            self.failed(endpoint, error)
            return False
        finally:
            with self.lock:
                self.states[endpoint]['checking'] = False

    def snapshot(self) -> dict:
        with self.lock:
            return {
                endpoint: {
                    'cooldown_remaining_seconds': max(0, state.get('blocked_until', 0) - self.clock()),
                    'failures': state.get('failures', 0),
                    'last_error': state.get('last_error', ''),
                    'checking': state.get('checking', False),
                }
                for endpoint, state in self.states.items()
            }


class RequestAdmission:
    def __init__(self, config: Path | None = None):
        self.config = config
        self.limit = None
        self.active = self.waiting = 0
        self.errors = self.timeouts = 0
        self.condition = threading.Condition()
        self.reload()

    def reload(self) -> None:
        if self.config:
            try:
                value = json.loads(self.config.read_text())['limit']
                if type(value) is int and 1 <= value <= 64:
                    self.limit = value
            except (OSError, ValueError, KeyError):
                pass

    def acquire(self) -> None:
        with self.condition:
            self.waiting += 1
            try:
                while True:
                    self.reload()
                    if self.limit is None or self.active < self.limit:
                        self.active += 1
                        return
                    self.condition.wait(timeout=1)
            finally:
                self.waiting -= 1

    def release(self) -> None:
        with self.condition:
            self.active -= 1
            self.condition.notify_all()

    def snapshot(self) -> dict:
        with self.condition:
            self.reload()
            return {
                'limit': self.limit,
                'active': self.active,
                'waiting': self.waiting,
                'errors': self.errors,
                'timeouts': self.timeouts,
            }

    def record(self, code: int, body: bytes) -> None:
        if code >= 500 or code == 429:
            with self.condition:
                self.errors += 1
                if b'timed out' in body.lower() or b'timeout' in body.lower():
                    self.timeouts += 1


def candidate_endpoints(endpoints, aliases, path, body, method, turn):
    available = list(endpoints)
    if method == 'POST' and path == '/v1/chat/completions':
        try:
            model = json.loads(body).get('model')
        except (TypeError, ValueError):
            model = None
        available.extend(
            endpoint for endpoint, models in aliases.items() if model in models and endpoint not in available
        )
    position = turn % len(available)
    return available[position:] + available[:position]


def forward_to_replicas(
    opener,
    endpoints,
    path,
    body,
    method,
    model_aliases=None,
    optional_gpu_timeout: float = 180.0,
    health=None,
    primary_endpoints=(),
    primary_timeout: float = 3300.0,
):
    if not endpoints:
        raise ValueError('At least one inference endpoint is required')
    data, code, endpoint = b'{"error":"No compatible inference replica"}', 503, endpoints[-1]
    for endpoint in endpoints:
        forwarded = body
        aliases = (model_aliases or {}).get(endpoint)
        optional = bool(aliases) and endpoint not in primary_endpoints
        if aliases and body is not None:
            payload = json.loads(body)
            if payload.get('model') not in aliases:
                continue
            payload['model'] = aliases[payload['model']]
            forwarded = json.dumps(payload).encode()
        if optional and health and not health.ready(endpoint, opener):
            continue
        request = urllib.request.Request(
            endpoint + path,
            data=forwarded,
            method=method,
            headers={'Content-Type': 'application/json', 'Authorization': 'Bearer EMPTY'},
        )
        try:
            timeout = primary_timeout if endpoint in primary_endpoints or not aliases else optional_gpu_timeout
            with opener.open(request, timeout=timeout) as response:
                if optional and health:
                    health.succeeded(endpoint)
                return response.read(), response.status, endpoint
        except urllib.error.HTTPError as error:
            data, code = error.read(), error.code
            error.close()
            if optional and health and (code >= 500 or code in {401, 403, 404, 408, 429}):
                health.failed(endpoint, f'HTTP {code}')
            if code < 500 and code != 429 and not aliases:
                return data, code, endpoint
        except Exception as error:
            data, code = json.dumps({'error': str(error)}).encode(), 503
            if optional and health:
                health.failed(endpoint, error)
    return data, code, endpoint


def prompt_tokens(payload: dict) -> int:
    from layerevo.provider import template_messages, tokenizer

    tools = payload.get('tools')
    if tools:
        tools = [
            {**tool, 'function': {**tool['function'], 'strict': tool['function'].get('strict')}}
            for tool in tools
        ]
    return len(
        tokenizer().apply_chat_template(
            template_messages(payload['messages']),
            tools=tools,
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
            enable_thinking=payload.get('chat_template_kwargs', {}).get('enable_thinking', False),
        )
    )


def context_error(path, body, method, limit, counter=prompt_tokens):
    if not limit or method != 'POST' or path != '/v1/chat/completions':
        return None
    payload = json.loads(body)
    if 'messages' not in payload:
        return None
    count = counter(payload)
    output = payload.get('max_completion_tokens', payload.get('max_tokens', 4096))
    if count + output <= limit:
        return None
    return (
        json.dumps({
            'error': {
                'message': (
                    f"This model's maximum context length is {limit} tokens. "
                    f'Your request contains {count} input tokens and requests {output} output tokens.'
                ),
                'type': 'BadRequestError',
                'code': 400,
            }
        }).encode(),
        400,
        'local-context-limit',
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=28102)
    parser.add_argument('--endpoints', nargs='+', required=True)
    parser.add_argument('--replica-config', type=Path)
    parser.add_argument('--optional-gpu-timeout', type=float, default=180)
    parser.add_argument('--primary-timeout', type=float, default=3300)
    parser.add_argument(
        '--admission-config',
        type=Path,
        default=Path.home() / '.config' / 'layerevo' / 'inference_admission.json',
    )
    parser.add_argument('--max-context-tokens', type=int)
    parser.add_argument('--health-timeout', type=float, default=3.0)
    parser.add_argument('--health-interval', type=float, default=10.0)
    parser.add_argument('--retry-cooldown', type=float, default=30.0)
    args = parser.parse_args()

    scheduler = ReplicaScheduler()
    health = ReplicaHealth(args.health_timeout, args.health_interval, args.retry_cooldown)
    admission = RequestAdmission(args.admission_config)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        extra_aliases, weights = load_replica_config(args.replica_config)
    except (OSError, ValueError, KeyError):
        extra_aliases, weights = {}, {}

    def poll_metrics():
        while True:
            try:
                aliases_now, _ = load_replica_config(args.replica_config)
            except (OSError, ValueError, KeyError):
                aliases_now = extra_aliases
            targets = list(dict.fromkeys(list(args.endpoints) + list(aliases_now.keys())))
            snapshot = {}
            for ep in targets:
                try:
                    with opener.open(ep + '/metrics', timeout=1.5) as resp:
                        text = resp.read().decode(errors='replace')
                    kv = waiting = 0.0
                    for line in text.splitlines():
                        if line.startswith('vllm:kv_cache_usage_perc{'):
                            kv = max(kv, float(line.split()[-1]))
                        elif line.startswith('vllm:num_requests_waiting{'):
                            waiting = max(waiting, float(line.split()[-1]))
                    snapshot[ep] = (kv, waiting)
                except Exception:
                    continue
            if snapshot:
                scheduler.update_load(snapshot)
            time.sleep(2.0)

    threading.Thread(target=poll_metrics, daemon=True).start()

    class Handler(BaseHTTPRequestHandler):
        def forward(self):
            if self.command == 'GET' and self.path == '/layerevo/replicas':
                data = json.dumps(health.snapshot()).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            if self.command == 'GET' and self.path == '/layerevo/admission':
                data = json.dumps(admission.snapshot()).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            if self.command == 'GET' and self.path == '/layerevo/context':
                data = json.dumps({'max_context_tokens': args.max_context_tokens}).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            if self.command == 'GET' and self.path == '/layerevo/scheduler':
                data = json.dumps(scheduler.snapshot()).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            admitted = self.command == 'POST' and self.path == '/v1/chat/completions'
            if admitted:
                admission.acquire()
            try:
                self.forward_admitted()
            finally:
                if admitted:
                    admission.release()

        def forward_admitted(self):
            body = self.rfile.read(int(self.headers.get('Content-Length', 0))) if self.command == 'POST' else None
            result = context_error(self.path, body, self.command, args.max_context_tokens)
            if result is not None:
                data, code, _ = result
                self.send_response(code)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            try:
                aliases_now, weights_now = load_replica_config(args.replica_config)
            except (OSError, ValueError, KeyError):
                aliases_now, weights_now = extra_aliases, weights
            candidates = candidate_endpoints(args.endpoints, aliases_now, self.path, body, self.command, 0)
            candidates = [
                endpoint for endpoint in candidates
                if endpoint not in aliases_now or health.eligible(endpoint)
            ]
            key = affinity_key(self.path, body, self.command)
            candidates = scheduler.acquire(candidates, weights_now, key=key)
            try:
                result = forward_to_replicas(
                    opener,
                    candidates,
                    self.path,
                    body,
                    self.command,
                    model_aliases=aliases_now,
                    optional_gpu_timeout=args.optional_gpu_timeout,
                    health=health,
                    primary_endpoints=args.endpoints,
                    primary_timeout=args.primary_timeout,
                )
            finally:
                scheduler.release(candidates[0])
            if key is not None and result[1] == 200 and result[2] != candidates[0]:
                scheduler.pin(key, result[2])
            data, code, endpoint = result
            if self.command == 'POST' and self.path == '/v1/chat/completions':
                admission.record(code, data)
            try:
                self.send_response(code)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.send_header('X-LayerEvo-Replica', endpoint)
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                admission.record(503, b'client timeout or disconnect')

        do_POST = forward
        do_GET = forward

        def log_message(self, *args):
            pass

    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
