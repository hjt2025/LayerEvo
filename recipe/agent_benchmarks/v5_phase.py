"""Clean v5 vLLM rollout & evaluation phase runner for all six benchmarks.

Key v5 guarantees:
- Enforces clean decoding on every vLLM request: presence_penalty=0.0, top_k removed,
  enable_thinking=False.
- Restores SpreadsheetBench official PROMPT_NO_DF_RCT_FORMAT (with instruction_type and
  both multi-turn action explanations) plus per-turn context budget fitting.
- Supports avg@8 validation (samples=8) and pure L1 evaluation (use_l2=False).
- Preserves same LiveMath choice-shuffle permutation across a group's 8 rollouts.
"""

import asyncio
from contextvars import ContextVar
from copy import deepcopy
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import time

from openai import AsyncOpenAI, APIConnectionError, APITimeoutError, InternalServerError
from openai.types.chat import ChatCompletion
import httpx

from recipe.agent_benchmarks import v5
from recipe.agent_benchmarks.concurrency import Slots, gather_cancel_on_error, limit, tune_rollout_slots
from recipe.agent_benchmarks.run_suite import read, write

REPO = Path(__file__).resolve().parents[2]
DEFAULT_VLLM_BASE = os.environ.get('LAYEREVO_V5_VLLM_BASE', 'http://127.0.0.1:18092/v1')
SPREADSHEET_CONTEXT_TOKENS = v5.MAX_CONTEXT_TOKENS
SPREADSHEET_MAX_COMPLETION_TOKENS = 4096
SPREADSHEET_MAX_ROUNDS = 30
CURRENT = ContextVar('v5_episode', default=None)


def sanitize_sampling_payload(payload, *, benchmark=None):
    """Apply active protocol decoding settings (default v5/v6 clean decoding, or opt-in profile)."""
    from recipe.agent_benchmarks import protocol_profiles
    profile = protocol_profiles.active_profile()
    request = deepcopy(payload)
    if profile is None:
        request['temperature'] = 1.0
        request['top_p'] = 1.0
        request['presence_penalty'] = 0.0
        extra = dict(request.get('extra_body') or {})
        extra.pop('top_k', None)
        chat_kwargs = dict(extra.get('chat_template_kwargs') or {})
        chat_kwargs['enable_thinking'] = False
        extra['chat_template_kwargs'] = chat_kwargs
        request['extra_body'] = extra
        return request
    actor = protocol_profiles.actor_sampling_spec(benchmark, profile)
    request['temperature'] = actor['temperature']
    request['top_p'] = actor['top_p']
    request['presence_penalty'] = actor['presence_penalty']
    if actor['max_tokens'] is None:
        request.pop('max_tokens', None)
        request.pop('max_completion_tokens', None)
    else:
        request['max_completion_tokens'] = int(actor['max_tokens'])
        request.pop('max_tokens', None)
    if not actor['send_seed']:
        request.pop('seed', None)
    if actor['stop_sequences']:
        request['stop'] = list(actor['stop_sequences'])
    else:
        request.pop('stop', None)
    extra = dict(request.get('extra_body') or {})
    extra['top_k'] = actor['top_k']
    extra['min_p'] = actor['min_p']
    extra['repetition_penalty'] = actor['repetition_penalty']
    chat_kwargs = dict(extra.get('chat_template_kwargs') or {})
    chat_kwargs['enable_thinking'] = actor['enable_thinking']
    extra['chat_template_kwargs'] = chat_kwargs
    request['extra_body'] = extra
    return request


@lru_cache(maxsize=None)
def native(benchmark):
    from recipe.alfworld import v21_adapter as alf
    from recipe.docvqa import v17 as doc
    from recipe.livemathematicianbench import v17 as live
    from recipe.officeqa import v17 as office
    from recipe.searchqa import v17 as search
    from recipe.spreadsheet_evolution import v17 as sheet

    data_root = Path(os.environ.get('LAYEREVO_DATA_ROOT', str(REPO)))
    for module, name in [(doc, 'docvqa'), (live, 'livemathematicianbench'), (search, 'searchqa')]:
        cand = data_root / 'data' / name / 'items.json'
        if cand.is_file():
            module.DATA = cand
            if hasattr(module, 'DATA_DIR'):
                module.DATA_DIR = cand.parent
    from benchmarks.officeqa import prepare_corpus
    candidates = [
        data_root / 'data/officeqa/documents',
        data_root / 'data/officeqa/corpus/documents',
        prepare_corpus.DEFAULT_DOCS,
    ]
    docs = next((p for p in candidates if p.is_dir() and any(p.glob('*.txt'))), None)
    if docs is not None:
        office.DEFAULT_DOCS = docs
    if (data_root / 'data/officeqa/train_items.json').is_file():
        office.ROOT = data_root / 'data/officeqa'
    office.MAX_TOOL_TURNS = 40
    sheet_bench = data_root / '.external/SpreadsheetBench'
    if sheet_bench.is_dir():
        sheet.BENCH = sheet_bench
    modules = {
        'alfworld': alf,
        'docvqa': doc,
        'livemathematicianbench': live,
        'officeqa': office,
        'searchqa': search,
        'spreadsheetbench': sheet,
    }
    return modules[benchmark]


def catalog(benchmark):
    module = native(benchmark)
    if benchmark == 'spreadsheetbench':
        return {
            str(row['id']): row
            for row in read(module.BENCH / 'data/spreadsheetbench_verified_400/dataset.json')
        }
    return module.items()


def _default_endpoints():
    raw = os.environ.get('LAYEREVO_V5_VLLM_ENDPOINTS', '').strip()
    if raw:
        return [u.strip() for u in raw.split(',') if u.strip()]
    return [DEFAULT_VLLM_BASE]


class V5CapturingClient(AsyncOpenAI):
    """OpenAI-compatible vLLM client enforcing v5/profile sampling hygiene and turn audit logs."""

    def __init__(self, folder, state, seed, endpoints=None, benchmark=None, **kwargs):
        from recipe.agent_benchmarks import protocol_profiles
        profile = protocol_profiles.active_profile()
        actor_cfg = protocol_profiles.actor_sampling_spec(benchmark, profile)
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
                    limits=httpx.Limits(max_connections=512, max_keepalive_connections=256),
                    timeout=primary_timeout if idx < 2 else httpx.Timeout(connect=5.0, read=120.0, write=30.0, pool=10.0),
                ),
            )
            for idx, url in enumerate(urls)
        ]
        self._cooldown_until = [0.0] * len(urls)
        self._fail_counts = [0] * len(urls)

        def _eligible(idx):
            return idx < 2 or time.monotonic() >= self._cooldown_until[idx]

        def _mark_extra_failed(idx):
            if idx >= 2:
                self._fail_counts[idx] += 1
                backoff = min(300.0, 60.0 * self._fail_counts[idx])
                self._cooldown_until[idx] = time.monotonic() + backoff

        def _mark_extra_ok(idx):
            if idx >= 2:
                self._fail_counts[idx] = 0
                self._cooldown_until[idx] = 0.0

        async def create(**payload):
            context = CURRENT.get()
            if context is None:
                raise RuntimeError('Actor generation has no explicit task/sample attribution')
            turn = context['turn']
            request = sanitize_sampling_payload(payload, benchmark=benchmark)
            request['model'] = resolve_actor_model(state, endpoints=endpoints)
            if send_seed:
                request['seed'] = int(
                    hashlib.sha256(
                        f'{seed}/{context["task"]}/{context["sample"]}/{turn}'.encode()
                    ).hexdigest()[:8],
                    16,
                ) % (2**31)
            else:
                request.pop('seed', None)
            primary_count = min(2, len(self.replicas))
            start_idx = context['gpu'] % len(self.replicas)
            if not _eligible(start_idx):
                start_idx = (context['gpu'] + turn) % primary_count
                context['gpu'] = start_idx
            order = [start_idx] + [i for i in range(primary_count) if i != start_idx] + [
                i for i in range(primary_count, len(self.replicas)) if i != start_idx and _eligible(i)
            ]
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
                saved = read(path)
                if saved['request_sha256'] == signature:
                    response = ChatCompletion.model_validate(saved['response'])
                else:
                    for key in ('model', 'seed', 'temperature', 'top_p', 'presence_penalty', 'extra_body'):
                        if saved['request'].get(key) != request.get(key):
                            raise ValueError(f'Changed v5 decoding policy ({key}) needs a fresh phase')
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
                            await asyncio.sleep(2**min(attempt, 2))
                data = response.model_dump()
                write(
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


def spreadsheet_prompt_for_item(item, tag, bench, skills=''):
    """Build the restored official SpreadsheetBench PROMPT_NO_DF_RCT_FORMAT prompt."""
    from recipe.spreadsheet_evolution.local_backend import initial_prompt

    prompt = initial_prompt(item, tag, bench)
    if skills and skills.strip():
        prompt += '\n\n### Frozen execution strategy for this experiment\n' + skills.strip()
    return prompt


def spreadsheet_completion_budget(messages, token_counter):
    remaining = SPREADSHEET_CONTEXT_TOKENS - token_counter(messages) - v5.CONTEXT_RESERVE_TOKENS
    return max(0, min(SPREADSHEET_MAX_COMPLETION_TOKENS, remaining))


async def spreadsheet_episode(client, item, state, sample, *, label='v5', bench=None, token_counter=None):
    """Run one SpreadsheetBench episode with PROMPT_NO_DF_RCT_FORMAT and a context guard."""
    from recipe.agent_benchmarks.case_retrieval import append_episode_cases, for_task, retrieve_turn
    from recipe.agent_benchmarks.provider import tokenizer
    from recipe.spreadsheet_evolution.local_backend import LocalSpreadsheetEnvironment

    module = native('spreadsheetbench')
    bench_path = Path(bench or module.BENCH)
    counter = token_counter or (
        lambda msgs: len(
            tokenizer().apply_chat_template(
                msgs, tokenize=True, return_dict=False,
                add_generation_prompt=True, enable_thinking=False,
            )
        )
    )
    prompt = spreadsheet_prompt_for_item(
        item, f'{label}-s{sample:02d}', bench_path, skills=state.get('skills', '')
    )
    if state.get('_case_memory_file') and not state.get('_case_memory_dynamic'):
        prompt += for_task(state, str(item['id']))
    from recipe.agent_benchmarks import protocol_profiles
    active_prof = protocol_profiles.active_profile()
    max_rounds = (
        int(active_prof['harness']['max_turns']['spreadsheetbench'])
        if active_prof is not None else SPREADSHEET_MAX_ROUNDS
    )
    environment = await asyncio.to_thread(LocalSpreadsheetEnvironment, prompt, item, bench_path, max_rounds=max_rounds)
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
            output_budget = spreadsheet_completion_budget(visible, counter)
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


def resolve_actor_model(state, endpoints=None):
    """Resolve vLLM target model name and guard against silent LoRA -> raw fallback."""
    explicit = state.get('_v5_actor_model')
    if state.get('adapter'):
        if explicit == 'qwen35-raw':
            raise ValueError(
                f"Refusing to evaluate LoRA adapter {state['adapter']!r} with actor model 'qwen35-raw'"
            )
        if explicit:
            return explicit
        return 'qwen3.5-4b' if endpoints else os.environ.get('LAYEREVO_V5_ADAPTER_MODEL', 'qwen3.5-4b')
    return explicit or 'qwen35-raw'


async def phase(folder, benchmark, ids, state, samples, seed, label, endpoints=None, *, adaptive=False):
    state = dict(state)
    if state.get('adapter'):
        state['_v5_actor_model'] = resolve_actor_model(state, endpoints=endpoints)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    spec = v5.specification(benchmark)
    all_ids = set(sum((spec['splits'][k] for k in ('train', 'val', 'test')), []))
    if not set(ids) <= all_ids:
        raise ValueError('Unknown benchmark identities')
    n_replicas = len(endpoints) if endpoints else 2
    concurrency = limit('v5-alfworld', 8, maximum=16) if benchmark == 'alfworld' else (
        128 if benchmark in v5.SINGLE_TURN else 64
    )
    override_conc = os.environ.get('LAYEREVO_V5_CONCURRENCY', '').strip()
    if override_conc.isdigit() and int(override_conc) >= 1:
        concurrency = int(override_conc)
    elif benchmark == 'alfworld' and n_replicas > 2 and not adaptive:
        concurrency = min(48, round(concurrency * n_replicas / 2))
    env_adaptive = os.environ.get('LAYEREVO_V5_ADAPTIVE') == '1'
    metrics_env = [u.strip() for u in os.environ.get('LAYEREVO_V5_METRICS_ENDPOINTS', '').split(',') if u.strip()]
    use_adaptive = adaptive or (env_adaptive and bool(metrics_env))
    descriptor = {
        'version': 'v5',
        'benchmark': benchmark,
        'ids': list(ids),
        'samples': samples,
        'policy': state,
        'seed': seed,
        'label': label,
        'sampling': spec['sampling'],
        'context_tokens': spec['max_context_tokens'],
        'rollout_format': spec['rl']['rollout_format'],
        'concurrency': concurrency,
    }
    if (folder / 'input.json').exists():
        cached = read(folder / 'input.json')
        cached['concurrency'] = concurrency
        if cached != descriptor:
            raise ValueError('Changed policy, population, or seed needs a new phase directory')
    write(folder / 'input.json', descriptor)
    if (folder / 'summary.json').exists():
        return read(folder / 'summary.json')

    module = native(benchmark)
    items = catalog(benchmark)
    if not set(ids) <= set(items):
        raise ValueError('Task catalog does not cover the exact pinned split')
    policy = folder / 'adaptive_concurrency.json'
    tune_endpoints = metrics_env if (env_adaptive and metrics_env and not adaptive) else list(endpoints or _default_endpoints())
    tune_n = len(tune_endpoints) if tune_endpoints else n_replicas
    per_gpu_cap = 8 if benchmark == 'docvqa' else (36 if benchmark in v5.SINGLE_TURN else 28)
    max_slots = min(64, per_gpu_cap * max(1, tune_n)) if benchmark == 'docvqa' else max(concurrency, per_gpu_cap * max(1, tune_n))
    initial_slots = min(max_slots, concurrency if override_conc.isdigit() else max(16, 10 * max(1, tune_n)))
    if use_adaptive:
        write(policy, {'effective': initial_slots})
        semaphore = Slots('effective', initial_slots, maximum=max_slots, path=policy, per_replica_max=per_gpu_cap)
    else:
        semaphore = asyncio.Semaphore(concurrency)

    def effective_concurrency():
        return limit('effective', initial_slots, maximum=max_slots, path=policy) if use_adaptive else concurrency

    complete = 0
    started = time.time()
    async with V5CapturingClient(folder, state, seed, endpoints=endpoints, benchmark=benchmark) as client:
        async def one(task, sample):
            nonlocal complete
            target = (
                folder
                / 'tasks'
                / hashlib.sha256(str(task).encode()).hexdigest()[:16]
                / f'sample{sample:02d}.json'
            )
            if target.exists():
                row = read(target)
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
                                client, items[task], state, sample, label=label
                            )
                        elif benchmark == 'livemathematicianbench':
                            # Keep identical choice permutation across all 8 rollouts of one task group.
                            row = await module.episode(client, items[task], state, sample, seed,
                                                       context_tokens=spec['max_context_tokens'])
                        elif benchmark in {'alfworld', 'officeqa'}:
                            row = await module.episode(client, items[task], state, sample,
                                                       context_tokens=spec['max_context_tokens'],
                                                       append_dynamic_cases=True)
                        else:
                            row = await module.episode(client, items[task], state, sample,
                                                       context_tokens=spec['max_context_tokens'])
                        row['generation_input_files'] = context['files']
                        if not context['files']:
                            raise ValueError('No real generation context was recorded')
                    finally:
                        CURRENT.reset(token)
                write(target, row)
            complete += 1
            write(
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

        tuner = asyncio.create_task(tune_rollout_slots(semaphore, tune_endpoints, lambda data: write(policy, data))) if use_adaptive else None
        try:
            rows = await gather_cancel_on_error(
                *(one(task, sample) for sample in range(1, samples + 1) for task in ids)
            )
        finally:
            if tuner is not None:
                tuner.cancel()
                await asyncio.gather(tuner, return_exceptions=True)

    for sample in range(1, samples + 1):
        write(folder / f'sample{sample:02d}.json', [row for row in rows if row['sample'] == sample])

    passed = sum(bool(row['passed']) for row in rows)
    summary = {
        'state': 'complete',
        'version': 'v5',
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
    write(folder / 'summary.json', summary)
    return summary
