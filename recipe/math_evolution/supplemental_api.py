"""Optional same-model cloud capacity with a persistent shared TPM reservation ledger."""

from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time
import urllib.request
import uuid


class RollingTPM:
    def __init__(self, path, limit=70000, clock=time.time):
        self.path, self.limit, self.clock = Path(path), limit, clock
        self.lock = threading.Lock()

    @contextmanager
    def ledger(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock, open(self.path.with_suffix('.lock'), 'a') as lock:
            os.chmod(lock.name, 0o600)
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                state = json.loads(self.path.read_text())
            except FileNotFoundError:
                state = {'events': [], 'requests': 0, 'tokens': 0, 'failures': 0}
            now = self.clock()
            state['events'] = [e for e in state['events'] if now < e['expires']]
            yield state
            state['updated_at'] = self.clock()
            state['limit_tpm'] = self.limit
            state['reserved_or_used_last_minute'] = sum(e['tokens'] for e in state['events'])
            temporary = self.path.with_suffix('.tmp')
            fd = os.open(temporary, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600)
            with os.fdopen(fd, 'w') as stream:
                json.dump(state, stream)
            temporary.replace(self.path)

    def reserve(self, tokens):
        with self.ledger() as state:
            if tokens <= 0 or sum(e['tokens'] for e in state['events']) + tokens > self.limit:
                return None
            key = uuid.uuid4().hex
            state['events'].append({'id': key, 'tokens': tokens, 'expires': self.clock() + 3600})
            return key

    def finish(self, key, actual_tokens=None, failed=False, audit=None):
        with self.ledger() as state:
            event = next(e for e in state['events'] if e['id'] == key)
            if actual_tokens is not None:
                event['tokens'] = max(0, actual_tokens)
            event['expires'] = self.clock() + 60
            state['requests'] += 1
            state['tokens'] += event['tokens']
            state['failures'] += int(failed)
            if audit is not None:
                path = self.path.with_suffix('.calls.jsonl')
                if path.exists() and path.stat().st_size > 8 * 1024**2:
                    path.replace(path.with_suffix('.previous.jsonl'))
                fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
                with os.fdopen(fd, 'a') as stream:
                    stream.write(json.dumps({**audit, 'tokens': event['tokens'], 'failed': failed}) + '\n')


def estimate_prompt_tokens(payload):
    try:
        from recipe.agent_benchmarks.provider import tokenizer
        from recipe.agent_benchmarks.training import template_messages
        tokens = tokenizer().apply_chat_template(template_messages(payload['messages']), tools=payload.get('tools'),
            tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False)
        return math.ceil(len(tokens) * 1.05) + 512
    except Exception:
        return len(json.dumps(payload['messages'], ensure_ascii=False).encode()) + 1024


class SupplementalAPI:
    def __init__(self, config, opener=None, counter=estimate_prompt_tokens):
        self.config = config
        self.counter = counter
        self.opener = opener or urllib.request.build_opener()
        self.budget = RollingTPM(config['state_path'], config.get('tokens_per_minute', 70000))
        self.cooldown = 0

    def try_forward(self, path, body, method):
        if method != 'POST' or path != '/v1/chat/completions' or time.time() < self.cooldown:
            return None
        try:
            payload = json.loads(body)
        except (TypeError, ValueError):
            return None
        # The raw alias is never used for LoRA deployments. Never substitute raw weights for an adapter.
        if payload.get('model') != 'qwen35-raw' or payload.get('stream') or payload.get('n', 1) != 1:
            return None
        template = payload.get('chat_template_kwargs', {})
        if template.get('enable_thinking') or payload.get('enable_thinking'):
            return None
        output_limit = int(payload.get('max_completion_tokens', payload.get('max_tokens', 4096)))
        reserved = self.counter(payload) + output_limit
        ticket = self.budget.reserve(reserved)
        if ticket is None:
            return None
        payload['model'] = self.config['target_model']
        payload['enable_thinking'] = False
        payload.pop('chat_template_kwargs', None)
        request = urllib.request.Request(self.config['base_url'].rstrip('/') + '/chat/completions',
            data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json',
                'Authorization': 'Bearer ' + self.config['api_key']})
        actual = None
        failed = True
        audit = {'time': time.time(), 'backend': 'siliconflow', 'model': self.config['target_model'],
                 'request_sha256': hashlib.sha256(body).hexdigest()}
        try:
            with self.opener.open(request, timeout=min(120, max(1, float(
                    self.config.get('request_timeout_seconds', 120))))) as response:
                data = response.read()
            result = json.loads(data)
            actual = result.get('usage', {}).get('total_tokens')
            if not isinstance(actual, int) or actual < 0:
                actual = None
            if result.get('model') != self.config['target_model'] or not result.get('choices'):
                raise ValueError('Supplemental API returned an unexpected model or response')
            if any(choice.get('message', {}).get('reasoning_content') for choice in result['choices']):
                raise ValueError('Supplemental API did not disable thinking')
            if payload.get('response_format', {}).get('type') == 'json_schema':
                from jsonschema import validate
                content = result['choices'][0]['message']['content']
                validate(json.loads(content), payload['response_format']['json_schema']['schema'])
            audit.update({'response_id': result.get('id'), 'completion_sha256': hashlib.sha256(
                json.dumps(result['choices'][0].get('message', {}), sort_keys=True).encode()).hexdigest()})
            failed = False
            return data, 200, 'siliconflow:' + self.config['target_model']
        except Exception as error:
            audit.update({'failure_type': type(error).__name__, 'http_status': getattr(error, 'code', None)})
            self.cooldown = time.time() + 60
            return None
        finally:
            self.budget.finish(ticket, actual, failed=failed, audit=audit)


def load_supplement(path=None):
    path = Path(path) if path else Path.home() / '.config/layerevo/siliconflow_supplement.json'
    if not path.exists():
        return None
    config = json.loads(path.read_text())
    if not config.get('enabled'):
        return None
    if config.get('target_model') != 'Qwen/Qwen3.5-4B' or not 0 < config.get('tokens_per_minute', 70000) <= 70000:
        raise ValueError('Supplement must use Qwen/Qwen3.5-4B at no more than 70000 TPM')
    config.setdefault('state_path', str(path.with_name('siliconflow_tpm_state.json')))
    return SupplementalAPI(config)
