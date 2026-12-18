"""Clean v5 vLLM rollout & evaluation phase runner for all six benchmarks.

Key v5 guarantees:
- Enforces clean decoding on every vLLM request: presence_penalty=0.0, top_k removed,
  enable_thinking=False.
- Restores SpreadsheetBench official PROMPT_NO_DF_RCT_FORMAT (with instruction_type and
  both multi-turn action explanations) plus per-turn 32K context budget fitting.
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

from recipe.agent_benchmarks import v5
from recipe.agent_benchmarks.run_suite import read, write

REPO = Path(__file__).resolve().parents[2]
DEFAULT_VLLM_BASE = os.environ.get('LAYEREVO_V5_VLLM_BASE', 'http://127.0.0.1:18092/v1')
SPREADSHEET_CONTEXT_TOKENS = 32768
SPREADSHEET_MAX_COMPLETION_TOKENS = 4096
SPREADSHEET_CONTEXT_RESERVE = 512
SPREADSHEET_MAX_ROUNDS = 30
CURRENT = ContextVar('v5_episode', default=None)


def sanitize_sampling_payload(payload):
    """Strip v4 decoding distortions (presence_penalty=2.0, top_k=40) for v5."""
    request = deepcopy(payload)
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
    """OpenAI-compatible vLLM client enforcing v5 sampling hygiene and turn audit logs."""

    def __init__(self, folder, state, seed, endpoints=None, **kwargs):
        urls = list(endpoints or _default_endpoints())
        super().__init__(base_url=urls[0], api_key='EMPTY', timeout=1200, max_retries=0, **kwargs)
        self.endpoints = urls
        self.replicas = [
            AsyncOpenAI(base_url=url, api_key='EMPTY', timeout=1200, max_retries=0)
            for url in urls
        ]

        async def create(**payload):
            context = CURRENT.get()
            if context is None:
                raise RuntimeError('Actor generation has no explicit task/sample attribution')
            turn = context['turn']
            request = sanitize_sampling_payload(payload)
            request['model'] = state.get('_v5_actor_model', 'qwen35-raw')
            request['seed'] = int(
                hashlib.sha256(
                    f'{seed}/{context["task"]}/{context["sample"]}/{turn}'.encode()
                ).hexdigest()[:8],
                16,
            ) % (2**31)
            replica = self.replicas[context['gpu'] % len(self.replicas)]
            original = replica.chat.completions.create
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
                for attempt in range(3):
                    try:
                        response = await original(**request)
                        break
                    except (APIConnectionError, APITimeoutError, InternalServerError):
                        if attempt == 2:
                            raise
                        await asyncio.sleep(2**attempt)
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


def fit_spreadsheet_context(messages, token_counter, *,
                            max_context=SPREADSHEET_CONTEXT_TOKENS,
                            max_completion_tokens=SPREADSHEET_MAX_COMPLETION_TOKENS,
                            reserve=SPREADSHEET_CONTEXT_RESERVE):
    """Enforce the 32K context budget by dropping oldest middle assistant+user pairs if needed.

    Preserves messages[0] (the task prompt + strategy + current dynamic L2) and the latest turn.
    Returns (visible_messages, output_budget, dropped_message_count).
    """
    selected = list(messages)
    dropped = 0
    while True:
        input_tokens = int(token_counter(selected))
        remaining = max_context - input_tokens - reserve
        if remaining >= max_completion_tokens:
            return selected, max_completion_tokens, dropped
        if len(selected) <= 3:
            # Cannot drop any further without losing anchor prompt or latest observation.
            output_budget = min(max_completion_tokens, remaining)
            return selected, max(0, output_budget), dropped
        # Drop the oldest assistant+user exchange right after the initial task user message.
        del selected[1:3]
        dropped += 2


async def spreadsheet_episode(client, item, state, sample, *, label='v5', bench=None, token_counter=None):
    """Run one SpreadsheetBench episode with official PROMPT_NO_DF_RCT_FORMAT & 32K guard."""
    from layerevo.evolution.case_memory import inject_current_cases
    from recipe.agent_benchmarks.case_retrieval import for_task, retrieve_turn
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
    environment = await asyncio.to_thread(LocalSpreadsheetEnvironment, prompt, item, bench_path)
    messages = [{'role': 'user', 'content': prompt}]
    steps = []
    usage = []
    truncated = False
    try:
        for turn in range(1, SPREADSHEET_MAX_ROUNDS + 1):
            retrieval = None
            candidate_messages = messages
            if state.get('_case_memory_dynamic'):
                retrieval = await asyncio.to_thread(
                    retrieve_turn,
                    state['_case_memory_index'],
                    str(item['id']),
                    messages,
                    Path(state['_case_memory_file']).parent / 'dynamic_retrieval' / f'sample{sample:02d}',
                    state['_case_memory_index_sha256'],
                )
                candidate_messages = inject_current_cases(messages, retrieval['context'])
            visible, output_budget, dropped = fit_spreadsheet_context(candidate_messages, counter)
            if output_budget <= 0:
                truncated = True
                break
            response = await client.chat.completions.create(
                model=state.get('_v5_actor_model', 'qwen35-raw'),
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
                'history_messages_dropped': dropped,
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


async def phase(folder, benchmark, ids, state, samples, seed, label, endpoints=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    spec = v5.specification(benchmark)
    all_ids = set(sum((spec['splits'][k] for k in ('train', 'val', 'test')), []))
    if not set(ids) <= all_ids:
        raise ValueError('Unknown benchmark identities')
    descriptor = {
        'version': 'v5',
        'benchmark': benchmark,
        'ids': list(ids),
        'samples': samples,
        'policy': state,
        'seed': seed,
        'label': label,
        'sampling': spec['sampling'],
        'concurrency': 64 if benchmark not in v5.SINGLE_TURN else 128,
    }
    if (folder / 'input.json').exists() and read(folder / 'input.json') != descriptor:
        raise ValueError('Changed policy, population, or seed needs a new phase directory')
    write(folder / 'input.json', descriptor)
    if (folder / 'summary.json').exists():
        return read(folder / 'summary.json')

    module = native(benchmark)
    items = catalog(benchmark)
    if not set(ids) <= set(items):
        raise ValueError('Task catalog does not cover the exact pinned split')
    semaphore = asyncio.Semaphore(descriptor['concurrency'])
    complete = 0
    started = time.time()
    async with V5CapturingClient(folder, state, seed, endpoints=endpoints) as client:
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
                            row = await module.episode(client, items[task], state, sample, seed)
                        else:
                            row = await module.episode(client, items[task], state, sample)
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
                    'concurrency': descriptor['concurrency'],
                    'elapsed_seconds': time.time() - started,
                    'time': time.time(),
                },
            )
            return row

        rows = await asyncio.gather(
            *(one(task, sample) for sample in range(1, samples + 1) for task in ids)
        )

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
        'concurrency': descriptor['concurrency'],
        'sampling_clean': True,
        'exact_action_contexts_recorded': True,
    }
    if benchmark == 'docvqa':
        summary['mean_anls'] = sum(float(row['anls']) for row in rows) / len(rows)
    write(folder / 'summary.json', summary)
    return summary
