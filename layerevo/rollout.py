"""Unified multi-replica vLLM rollout & evaluation phase runner for all six benchmarks.

Shared by both the LayerEvo main pipeline and external baselines to guarantee
100% identical decoding, prompt construction, context fitting, and auditing.
"""

from __future__ import annotations

import asyncio
from contextvars import ContextVar
import hashlib
import json
import os
from pathlib import Path
import time

import httpx
from openai import APIConnectionError, APITimeoutError, AsyncOpenAI, InternalServerError
from openai.types.chat import ChatCompletion

from benchmarks.registry import catalog, native
from layerevo.concurrency import Slots, gather_cancel_on_error, limit, tune_rollout_slots
from layerevo.io import read_json, write_json
from layerevo.l2.retrieval import append_episode_cases, for_task, retrieve_turn
from layerevo.protocol import (
    CONTEXT_RESERVE_TOKENS,
    SINGLE_TURN_BENCHMARKS,
    active_profile,
    actor_sampling_spec,
    effective_max_context_tokens,
    load_splits,
    sanitize_actor_payload,
)
from layerevo.provider import tokenizer

DEFAULT_VLLM_BASE = 'http://127.0.0.1:28102/v1'
SPREADSHEET_MAX_COMPLETION_TOKENS = 4096
SPREADSHEET_MAX_ROUNDS = 30
CURRENT = ContextVar('layerevo_episode', default=None)


def default_vllm_base() -> str:
    return os.environ.get('LAYEREVO_VLLM_BASE', DEFAULT_VLLM_BASE).strip() or DEFAULT_VLLM_BASE


def _default_endpoints() -> list[str]:
    raw = os.environ.get('LAYEREVO_VLLM_ENDPOINTS', '').strip()
    if raw:
        return [u.strip() for u in raw.split(',') if u.strip()]
    return [default_vllm_base()]


def resolve_actor_model(state: dict, endpoints=None) -> str:
    """Resolve vLLM target model name and guard against silent LoRA -> raw fallback."""
    explicit = state.get('_actor_model')
    if state.get('adapter'):
        if explicit == 'qwen35-raw':
            raise ValueError(
                f"Refusing to evaluate LoRA adapter {state['adapter']!r} with actor model 'qwen35-raw'"
            )
        if explicit:
            return explicit
        return 'qwen3.5-4b' if endpoints else os.environ.get('LAYEREVO_ADAPTER_MODEL', 'qwen3.5-4b')
    return explicit or 'qwen35-raw'


class CapturingClient(AsyncOpenAI):
    """OpenAI-compatible vLLM client enforcing unified decoding hygiene and turn audit logs."""

    def __init__(self, folder: Path, state: dict, seed: int, endpoints=None, benchmark: str | None = None, **kwargs):
        profile = active_profile()
        actor_cfg = actor_sampling_spec(benchmark, profile)
        primary_timeout = float(actor_cfg['timeout']) if profile is not None else 1200.0
        send_seed = bool(actor_cfg.get('send_seed', True))
        urls = list(endpoints or _default_endpoints())
        super().__init__(base_url=urls[0], api_key='EMPTY', timeout=primary_timeout, max_retries=0, **kwargs)
        self.endpoints = urls
        self.benchmark = benchmark
        self.replicas = [
            AsyncOpenAI(
                base_url=url,
                api_key='EMPTY',
                timeout=primary_timeout if idx < 2 else httpx.Timeout(connect=5.0, read=120.0, write=30.0, pool=10.0),
                max_retries=0,
                http_client=httpx.AsyncClient(
                    trust_env=False,
                    limits=httpx.Limits(max_connections=512, max_keepalive_connections=256),
                    timeout=primary_timeout if idx < 2 else httpx.Timeout(connect=5.0, read=120.0, write=30.0, pool=10.0),
                ),
            )
            for idx, url in enumerate(urls)
        ]
        self._cooldown_until = [0.0] * len(urls)
        self._fail_counts = [0] * len(urls)

        def _eligible(idx: int) -> bool:
            return idx < 2 or time.monotonic() >= self._cooldown_until[idx]

        def _mark_extra_failed(idx: int) -> None:
            if idx >= 2:
                self._fail_counts[idx] += 1
                backoff = min(300.0, 60.0 * self._fail_counts[idx])
                self._cooldown_until[idx] = time.monotonic() + backoff

        def _mark_extra_ok(idx: int) -> None:
            if idx >= 2:
                self._fail_counts[idx] = 0
                self._cooldown_until[idx] = 0.0

        async def create(**payload):
            context = CURRENT.get()
            if context is None:
                raise RuntimeError('Actor generation has no explicit task/sample attribution')
            turn = context['turn']
            request = sanitize_actor_payload(payload, benchmark=benchmark)
            request['model'] = resolve_actor_model(state, endpoints=endpoints)
            if send_seed:
                request['seed'] = int(
                    hashlib.sha256(f'{seed}/{context["task"]}/{context["sample"]}/{turn}'.encode()).hexdigest()[:8],
                    16,
                ) % (2**31)
            else:
                request.pop('seed', None)

            primary_count = min(2, len(self.replicas))
            start_idx = context['gpu'] % len(self.replicas)
            if not _eligible(start_idx):
                start_idx = (context['gpu'] + turn) % primary_count
                context['gpu'] = start_idx
            order = (
                [start_idx]
                + [i for i in range(primary_count) if i != start_idx]
                + [i for i in range(primary_count, len(self.replicas)) if i != start_idx and _eligible(i)]
            )
            signature = hashlib.sha256(
                json.dumps(request, sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest()
            path = (
                folder
                / 'generation_inputs'
                / hashlib.sha256(str(context['task']).encode()).hexdigest()[:16]
                / f'sample{context["sample"]:02d}'
                / f'turn{turn:03d}.json'
            )
            if path.exists():
                saved = read_json(path)
                if saved['request_sha256'] == signature:
                    response = ChatCompletion.model_validate(saved['response'])
                else:
                    for key in ('model', 'seed', 'temperature', 'top_p', 'presence_penalty', 'extra_body'):
                        if saved['request'].get(key) != request.get(key):
                            raise ValueError(f'Changed decoding policy ({key}) needs a fresh phase')
                    if saved['request']['messages'] == request['messages']:
                        raise ValueError('Changed decoding budget cannot reuse an identical context')
                    history = path.with_name(path.stem + '.prior-' + saved['request_sha256'][:16] + '.json')
                    if not history.exists():
                        path.rename(history)
                    else:
                        path.unlink()
            if not path.exists():
                max_attempts = max(6, len(order))
                for attempt in range(max_attempts):
                    idx = order[min(attempt, len(order) - 1)]
                    try:
                        response = await self.replicas[idx].chat.completions.create(**request)
                        _mark_extra_ok(idx)
                        if idx != start_idx:
                            context['gpu'] = idx
                        break
                    except (APIConnectionError, APITimeoutError, InternalServerError):
                        _mark_extra_failed(idx)
                        if attempt == max_attempts - 1:
                            raise
                        if idx < primary_count:
                            await asyncio.sleep(2 ** min(attempt, 2))
                data = response.model_dump()
                write_json(
                    path,
                    {
                        'task_id': context['task'],
                        'sample': context['sample'],
                        'turn': turn,
                        'request_sha256': signature,
                        'request': request,
                        'actor_model': request['model'],
                        'response': data,
                        'recorded_at': time.time(),
                    },
                )
            context['turn'] += 1
            context['files'].append(str(path))
            return response

        self.chat.completions.create = create

    async def close(self):
        await asyncio.gather(*(client.close() for client in self.replicas))
        await super().close()


def spreadsheet_prompt_for_item(item: dict, tag: str, bench, skills: str = '') -> str:
    """Build the official SpreadsheetBench PROMPT_NO_DF_RCT_FORMAT prompt."""
    from benchmarks.spreadsheetbench.local_backend import initial_prompt

    prompt = initial_prompt(item, tag, bench)
    if skills and skills.strip():
        prompt += '\n\n### Frozen execution strategy for this experiment\n' + skills.strip()
    return prompt


def spreadsheet_completion_budget(messages: list[dict], token_counter, max_context_tokens: int) -> int:
    remaining = max_context_tokens - token_counter(messages) - CONTEXT_RESERVE_TOKENS
    return max(0, min(SPREADSHEET_MAX_COMPLETION_TOKENS, remaining))


async def spreadsheet_episode(
    client,
    item: dict,
    state: dict,
    sample: int,
    *,
    label: str = 'layerevo',
    bench=None,
    token_counter=None,
    max_context_tokens: int | None = None,
) -> dict:
    """Run one SpreadsheetBench episode with official prompt formatting and context guard."""
    from benchmarks.spreadsheetbench.local_backend import LocalSpreadsheetEnvironment

    module = native('spreadsheetbench')
    bench_path = Path(bench or module.BENCH)
    ctx_limit = int(max_context_tokens or effective_max_context_tokens())
    counter = token_counter or (
        lambda msgs: len(
            tokenizer().apply_chat_template(
                msgs,
                tokenize=True,
                return_dict=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
    )
    prompt = spreadsheet_prompt_for_item(
        item, f'{label}-s{sample:02d}', bench_path, skills=state.get('skills', '')
    )
    if state.get('_case_memory_file') and not state.get('_case_memory_dynamic'):
        prompt += for_task(state, str(item['id']))
    active_prof = active_profile()
    max_rounds = (
        int(active_prof['harness']['max_turns']['spreadsheetbench'])
        if active_prof is not None
        else SPREADSHEET_MAX_ROUNDS
    )
    environment = await asyncio.to_thread(
        LocalSpreadsheetEnvironment, prompt, item, bench_path, max_rounds=max_rounds
    )
    messages = [{'role': 'user', 'content': prompt}]
    steps = []
    usage = []
    truncated = False
    additions, previous_cases = {}, ()
    try:
        for turn in range(1, max_rounds + 1):
            retrieval = None
            visible = messages
            if state.get('_case_memory_dynamic'):
                retrieval = await asyncio.to_thread(
                    retrieve_turn,
                    state['_case_memory_index'],
                    str(item['id']),
                    messages,
                    Path(state['_case_memory_file']).parent / 'dynamic_retrieval' / f'sample{sample:02d}',
                    state['_case_memory_index_sha256'],
                )
                visible, previous_cases = append_episode_cases(messages, retrieval, additions, previous_cases)
            output_budget = spreadsheet_completion_budget(visible, counter, ctx_limit)
            if output_budget <= 0:
                if not steps:
                    raise ValueError('SpreadsheetBench initial prompt leaves no room for a response')
                truncated = True
                break
            response = await client.chat.completions.create(
                model=resolve_actor_model(state),
                messages=visible,
                max_completion_tokens=output_budget,
                temperature=1.0,
                top_p=1.0,
                presence_penalty=0.0,
                extra_body={'chat_template_kwargs': {'enable_thinking': False}},
            )
            choice = response.choices[0]
            text = choice.message.content or ''
            feedback = await asyncio.to_thread(environment.step, text)
            steps.append({'action': text, 'observation': feedback['observation']})
            usage.append({
                'turn': turn,
                'finish_reason': choice.finish_reason,
                'max_completion_tokens': output_budget,
                'history_messages_dropped': 0,
                'usage': response.usage.model_dump() if response.usage else {},
                **({'case_retrieval_audit': retrieval['audit_path']} if retrieval else {}),
            })
            messages.extend([
                {'role': 'assistant', 'content': text},
                {'role': 'user', 'content': feedback['observation']},
            ])
            if choice.finish_reason == 'length':
                truncated = True
            if feedback['done']:
                break
        result = await asyncio.to_thread(environment.score, truncated)
        return {
            'task_id': str(item['id']),
            'sample': sample,
            'passed': bool(result['passed']),
            'reward': float(result['reward']),
            'initial_observation': prompt,
            'steps': steps,
            'messages': messages,
            'usage': usage,
            'failure_reason': result.get('reason', ''),
            'env_steps': len(steps),
            'context_truncated': truncated,
        }
    finally:
        await asyncio.to_thread(environment.close)


async def run_phase(
    folder: Path,
    benchmark: str,
    ids: list[str],
    state: dict,
    samples: int,
    seed: int,
    label: str,
    endpoints: list[str] | None = None,
    *,
    adaptive: bool = False,
) -> dict:
    """Execute one resumable multi-sample rollout/evaluation phase under the unified protocol."""
    state = dict(state)
    if state.get('adapter'):
        state['_actor_model'] = resolve_actor_model(state, endpoints=endpoints)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    splits, _ = load_splits(benchmark)
    all_ids = set(sum((splits[k] for k in ('train', 'val', 'test')), []))
    if not set(ids) <= all_ids:
        raise ValueError('Unknown benchmark identities')

    profile = active_profile()
    max_context_tokens = effective_max_context_tokens(profile)
    sampling = actor_sampling_spec(benchmark, profile)

    n_replicas = len(endpoints) if endpoints else 2
    concurrency = (
        limit('alfworld', 8, maximum=16)
        if benchmark == 'alfworld'
        else (128 if benchmark in SINGLE_TURN_BENCHMARKS else 64)
    )
    override_conc = os.environ.get('LAYEREVO_CONCURRENCY', '').strip()
    if override_conc.isdigit() and int(override_conc) >= 1:
        concurrency = int(override_conc)
    elif benchmark == 'alfworld' and n_replicas > 2 and not adaptive:
        concurrency = min(48, round(concurrency * n_replicas / 2))

    env_adaptive = os.environ.get('LAYEREVO_ADAPTIVE') == '1'
    metrics_env = [u.strip() for u in os.environ.get('LAYEREVO_METRICS_ENDPOINTS', '').split(',') if u.strip()]
    use_adaptive = adaptive or (env_adaptive and bool(metrics_env))

    descriptor = {
        'benchmark': benchmark,
        'ids': list(ids),
        'samples': samples,
        'policy': state,
        'seed': seed,
        'label': label,
        'sampling': sampling,
        'context_tokens': max_context_tokens,
        'rollout_format': 'whole_trajectory',
        'concurrency': concurrency,
    }
    if (folder / 'input.json').exists():
        cached = read_json(folder / 'input.json')
        cached['concurrency'] = concurrency
        if cached != descriptor:
            raise ValueError('Changed policy, population, or seed needs a new phase directory')
    write_json(folder / 'input.json', descriptor)
    if (folder / 'summary.json').exists():
        return read_json(folder / 'summary.json')

    module = native(benchmark)
    items = catalog(benchmark)
    if not set(ids) <= set(items):
        raise ValueError('Task catalog does not cover the exact pinned split')

    policy_file = folder / 'adaptive_concurrency.json'
    tune_endpoints = (
        metrics_env if (env_adaptive and metrics_env and not adaptive) else list(endpoints or _default_endpoints())
    )
    tune_n = len(tune_endpoints) if tune_endpoints else n_replicas
    per_gpu_cap = 8 if benchmark == 'docvqa' else (36 if benchmark in SINGLE_TURN_BENCHMARKS else 28)
    max_slots = (
        min(64, per_gpu_cap * max(1, tune_n))
        if benchmark == 'docvqa'
        else max(concurrency, per_gpu_cap * max(1, tune_n))
    )
    initial_slots = min(max_slots, concurrency if override_conc.isdigit() else max(16, 10 * max(1, tune_n)))
    if use_adaptive:
        write_json(policy_file, {'effective': initial_slots})
        semaphore = Slots('effective', initial_slots, maximum=max_slots, path=policy_file, per_replica_max=per_gpu_cap)
    else:
        semaphore = asyncio.Semaphore(concurrency)

    def effective_concurrency() -> int:
        return limit('effective', initial_slots, maximum=max_slots, path=policy_file) if use_adaptive else concurrency

    complete = 0
    started = time.time()
    async with CapturingClient(folder, state, seed, endpoints=endpoints, benchmark=benchmark) as client:
        async def one(task: str, sample: int):
            nonlocal complete
            target = (
                folder
                / 'tasks'
                / hashlib.sha256(str(task).encode()).hexdigest()[:16]
                / f'sample{sample:02d}.json'
            )
            if target.exists():
                row = read_json(target)
            else:
                async with semaphore:
                    context = {
                        'task': task,
                        'sample': sample,
                        'turn': 1,
                        'files': [],
                        'gpu': (ids.index(task) + sample - 1) % max(1, len(client.replicas)),
                    }
                    token = CURRENT.set(context)
                    try:
                        if benchmark == 'spreadsheetbench':
                            row = await spreadsheet_episode(
                                client,
                                items[task],
                                state,
                                sample,
                                label=label,
                                max_context_tokens=max_context_tokens,
                            )
                        elif benchmark == 'livemathematicianbench':
                            row = await module.episode(
                                client,
                                items[task],
                                state,
                                sample,
                                seed,
                                context_tokens=max_context_tokens,
                            )
                        elif benchmark in {'alfworld', 'officeqa'}:
                            row = await module.episode(
                                client,
                                items[task],
                                state,
                                sample,
                                context_tokens=max_context_tokens,
                                append_dynamic_cases=True,
                            )
                        else:
                            row = await module.episode(
                                client,
                                items[task],
                                state,
                                sample,
                                context_tokens=max_context_tokens,
                            )
                        row['generation_input_files'] = context['files']
                        if not context['files']:
                            raise ValueError('No real generation context was recorded')
                    finally:
                        CURRENT.reset(token)
                write_json(target, row)
            complete += 1
            write_json(
                folder / 'status.json',
                {
                    'state': 'running',
                    'benchmark': benchmark,
                    'completed': complete,
                    'total': len(ids) * samples,
                    'concurrency': effective_concurrency(),
                    'elapsed_seconds': time.time() - started,
                    'time': time.time(),
                },
            )
            return row

        tuner = (
            asyncio.create_task(tune_rollout_slots(semaphore, tune_endpoints, lambda data: write_json(policy_file, data)))
            if use_adaptive
            else None
        )
        try:
            rows = await gather_cancel_on_error(
                *(one(task, sample) for sample in range(1, samples + 1) for task in ids)
            )
        finally:
            if tuner is not None:
                tuner.cancel()
                await asyncio.gather(tuner, return_exceptions=True)

    for sample in range(1, samples + 1):
        write_json(folder / f'sample{sample:02d}.json', [row for row in rows if row['sample'] == sample])

    passed = sum(bool(row['passed']) for row in rows)
    summary = {
        'state': 'complete',
        'benchmark': benchmark,
        'samples': samples,
        'total': len(rows),
        'passed': passed,
        'accuracy': passed / len(rows),
        'errors': 0,
        'elapsed_seconds': time.time() - started,
        'concurrency': effective_concurrency(),
        'sampling_clean': True,
        'exact_action_contexts_recorded': True,
    }
    if benchmark == 'docvqa':
        summary['mean_anls'] = sum(float(row['anls']) for row in rows) / len(rows)
    write_json(folder / 'summary.json', summary)
    return summary
