"""Persistent attempt budgets for structured model calls during skill evolution."""

from __future__ import annotations

import asyncio
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

from layerevo.io import read_json, write_json

POLICY = {
    'max_attempts': 5,
    'scope': 'per model step across process restarts',
    'on_exhaustion': 'skip current task skill update and preserve its input state',
}


class ModelAttemptsExhausted(RuntimeError):
    def __init__(self, details: dict):
        self.details = details
        loc = details.get('path', details.get('task_id', '<unknown>'))
        err = details.get('last_error', details.get('error', ''))
        super().__init__(f'Model attempt limit reached: {loc}: {err}')


async def ask_bounded(model, prompt: str, path: str | Path, validate):
    path = Path(path)
    limit = model.max_evolution_attempts
    ledger = path.with_name(path.stem + '_attempt_budget.json')
    retry = path.with_name(path.stem + '_retry.json')
    signature = hashlib.sha256(prompt.encode()).hexdigest()
    if ledger.exists():
        state = read_json(ledger)
        if state['limit'] != limit:
            raise ValueError('Evolution retry budget has a different limit')
        if state['prompt_sha256'] != signature:
            previous = state.get('previous_prompt_sha256', [])
            state['previous_prompt_sha256'] = (previous + [state['prompt_sha256']])[-5:]
            state['prompt_sha256'] = signature
            write_json(ledger, state)
    else:
        previous = read_json(retry) if retry.exists() else {}
        state = {
            'path': str(path.resolve()),
            'limit': limit,
            'attempts': min(limit, previous.get('attempt', 0)),
            'last_error': previous.get('error', ''),
            'prompt_sha256': signature,
        }
        write_json(ledger, state)
    while state['attempts'] < limit:
        state['attempts'] += 1
        state['status'] = 'inflight'
        write_json(ledger, state)
        correction = (
            '\nCorrect the schema error in your prior response: ' + state['last_error']
            if state['last_error']
            else ''
        )
        payload = None
        try:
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
                write_json(path, {
                    'prompt': prompt + correction,
                    'payload': payload,
                    'raw_response': raw,
                    'usage': response.usage.model_dump() if response.usage else {},
                })
                state['status'] = 'success'
                write_json(ledger, state)
                return payload
        state['status'] = 'failed'
        write_json(ledger, state)
        write_json(retry, {
            'attempt': state['attempts'],
            'limit': limit,
            'error': state['last_error'],
            'payload': payload,
        })
    state['status'] = 'exhausted'
    write_json(ledger, state)
    raise ModelAttemptsExhausted(state)


async def ask(reflector, prompt: str, path: str | Path, validate):
    path = Path(path)
    if path.exists():
        payload = read_json(path)['payload']
        try:
            validate(payload)
            return payload
        except (ValueError, KeyError, TypeError):
            path.replace(path.with_name(f'{path.stem}.invalid.{time.time_ns()}.json'))
    if getattr(reflector, 'max_evolution_attempts', None) is not None:
        return await ask_bounded(reflector, prompt, path, validate)
    correction = ''
    for attempt in range(8):
        payload, raw, response = await asyncio.to_thread(reflector._ask_json, prompt + correction)
        try:
            validate(payload)
        except (ValueError, KeyError, TypeError) as error:
            correction = '\nCorrect the schema error in your prior response: ' + str(error)
            write_json(
                path.with_name(path.stem + '_retry.json'),
                {'attempt': attempt + 1, 'error': str(error), 'payload': payload},
            )
            continue
        write_json(path, {
            'prompt': prompt + correction,
            'payload': payload,
            'raw_response': raw,
            'usage': response.usage.model_dump() if response.usage else {},
        })
        return payload
    raise RuntimeError('Model did not produce a valid evolution proposal; resume from cached trajectories')


def skip_update(current: dict, output: Path, error: ModelAttemptsExhausted):
    metadata = {
        'skipped': True,
        'skip_reason': 'model_attempt_limit',
        'failed_step': error.details,
        'retry_policy': POLICY,
    }
    write_json(output / 'skipped.json', metadata)
    return deepcopy(current), metadata
