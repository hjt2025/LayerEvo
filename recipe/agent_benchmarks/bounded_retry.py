"""Persistent attempt budgets for optional task-level evolution failures."""

import asyncio
from copy import deepcopy
import hashlib
import json
from pathlib import Path

POLICY = {'max_attempts': 5, 'scope': 'per model step across process restarts',
    'on_exhaustion': 'skip current task skill update and preserve its input state'}


class ModelAttemptsExhausted(RuntimeError):
    def __init__(self, details):
        self.details = details
        super().__init__(f'Model attempt limit reached: {details["path"]}: {details.get("last_error", "")}')


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


async def ask(model, prompt, path, validate):
    path = Path(path)
    limit = model.max_evolution_attempts
    ledger = path.with_name(path.stem + '_attempt_budget.json')
    retry = path.with_name(path.stem + '_retry.json')
    signature = hashlib.sha256(prompt.encode()).hexdigest()
    if ledger.exists():
        state = json.loads(ledger.read_text())
        if state['limit'] != limit:
            raise ValueError('Evolution retry budget has a different limit')
        if state['prompt_sha256'] != signature:
            # Instructions may be repaired; the same logical step keeps its spent attempts.
            previous = state.get('previous_prompt_sha256', [])
            state['previous_prompt_sha256'] = (previous + [state['prompt_sha256']])[-5:]
            state['prompt_sha256'] = signature
            write(ledger, state)
    else:
        previous = json.loads(retry.read_text()) if retry.exists() else {}
        state = {'path': str(path.resolve()), 'limit': limit, 'attempts': min(limit, previous.get('attempt', 0)),
            'last_error': previous.get('error', ''), 'prompt_sha256': signature}
        write(ledger, state)
    while state['attempts'] < limit:
        state['attempts'] += 1
        state['status'] = 'inflight'
        write(ledger, state)
        correction = ('\nCorrect the schema error in your prior response: ' + state['last_error']) if state['last_error'] else ''
        payload = None
        try:
            # The inner parser's implicit retry must not multiply the persisted budget.
            call = getattr(model, '_ask_json_once', None) or model._ask_json
            payload, raw, response = await asyncio.to_thread(call, prompt + correction)
        except Exception as error:
            state['last_error'] = f'{type(error).__name__}: {error}'[:2000]
        else:
            try:
                validate(payload)
            except (ValueError, KeyError, TypeError) as error:
                state['last_error'] = str(error)[:2000]
            else:
                write(path, {'prompt': prompt + correction, 'payload': payload, 'raw_response': raw,
                    'usage': response.usage.model_dump() if response.usage else {}})
                state['status'] = 'success'
                write(ledger, state)
                return payload
        state['status'] = 'failed'
        write(ledger, state)
        write(retry, {'attempt': state['attempts'], 'limit': limit,
            'error': state['last_error'], 'payload': payload})
    state['status'] = 'exhausted'
    write(ledger, state)
    raise ModelAttemptsExhausted(state)


def skip_update(current, output, error):
    metadata = {'skipped': True, 'skip_reason': 'model_attempt_limit',
        'failed_step': error.details, 'retry_policy': POLICY}
    write(output / 'skipped.json', metadata)
    return deepcopy(current), metadata
