"""ALFWorld adapter for unified SkillOpt v2.1-v2.9 L1 & Case-Memory evolution."""

import asyncio
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time

from openai import AsyncOpenAI

from benchmarks.alfworld.task import load_benchmark_tasks
from recipe.agent_benchmarks.concurrency import Slots
from recipe.agent_benchmarks.provider import tokenizer
from recipe.agent_benchmarks.run_suite import read, write
from recipe.agent_benchmarks.training import template_messages
from recipe.alfworld.official import upstream_hashes
from recipe.alfworld.official_session import OfficialSession
from recipe.alfworld.protocol import MAX_ENV_STEPS, MAX_OUTPUT_TOKENS, TEMPERATURE
from recipe.alfworld import text_baseline

REPO = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get('ALFWORLD_V21_SOURCE', str(REPO / 'runs/alfworld_v21_source_20261201')))
BASELINE_SUMMARY = REPO / 'runs/alfworld_no_initial_skill_protocol7_20261030/summary.json'
CONTEXT_TOKENS = 32768

PROTOCOL = (
    text_baseline.system_prompt(include_initial_skill=False)
    + f'\nMaximum {MAX_ENV_STEPS} environment steps per episode, maximum {MAX_OUTPUT_TOKENS} output tokens per turn. '
      'Choose strictly one admissible command from the current observation inside <action>...</action> after <think>...</think>. '
      'No external tools, Python, shell, calculator, or web access. '
      'Derive reusable household exploration, object manipulation, and state-tracking skills; '
      'never memorize specific task IDs, room IDs, or numbered object instances.'
)


def l1_contract():
    return {
        'interface': 'multi-turn text household environment (ALFWorld 0.4.2; output <think>...</think><action>...</action> per turn)',
        'operations': (
            'Choose exactly one admissible command shown in the current observation '
            '(e.g. go to, open, close, take, move/put, toggle, use, clean, heat, cool, examine, inventory, look)'
        ),
        'scope': (
            'Act strictly on visible room/receptacle/object observations and listed admissible commands; '
            'never invent unobserved objects or simulate environment feedback'
        ),
        'feedback': 'Text environment observation and updated admissible commands after each executed step',
        'budget': {
            'max_turns': MAX_ENV_STEPS,
            'max_completion_tokens': MAX_OUTPUT_TOKENS,
            'context_tokens': CONTEXT_TOKENS,
        },
        'completion': (
            f'Satisfy the stated household goal within {MAX_ENV_STEPS} environment steps '
            'so the environment terminates with reward 1.0'
        ),
        'unavailable': (
            'No external tools, no function calling, no Python/shell/calculator/web search, '
            'no walkthrough or ground-truth plan access'
        ),
    }


def validate_splits(splits):
    if [len(splits[s]) for s in ('train', 'val', 'test')] != [39, 18, 134]:
        raise ValueError('Require pinned ALFWorld 39/18/134 split')
    all_ids = splits['train'] + splits['val'] + splits['test']
    if len(set(all_ids)) != 191:
        raise ValueError('ALFWorld benchmark identities overlap')


def _public_goal(game_file: str, fallback_type: str) -> str:
    try:
        data = json.loads(Path(game_file).read_text())
        grammar = str(data.get('grammar') or '')
        match = re.search(r'Your task is to:[^\n\\"]+', grammar)
        if match:
            return match.group(0).strip()
    except (OSError, ValueError):
        pass
    return f'ALFWorld {fallback_type} household task.'


def items():
    output = {}
    for split in ('train', 'val', 'test'):
        for task in load_benchmark_tasks(split):
            output[task.task_id] = {
                'id': task.task_id,
                'question': _public_goal(task.game_file, task.task_type),
                'task_type': task.task_type,
                'split': split,
                'game_file': task.game_file,
            }
    return output


def prepare_source(root=ROOT):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    all_items = items()
    splits = {s: [tid for tid, row in all_items.items() if row['split'] == s] for s in ('train', 'val', 'test')}
    validate_splits(splits)
    write(root / 'splits.json', splits)
    write(root / 'split_manifest.json', {
        'benchmark': 'alfworld',
        'source': 'alfworld:39-18-134',
        'counts': {s: len(splits[s]) for s in ('train', 'val', 'test')},
        'upstream_hashes': upstream_hashes(),
    })
    for split in ('train', 'val', 'test'):
        write(root / f'{split}_items.json', [all_items[tid] for tid in splits[split]])
    if BASELINE_SUMMARY.exists() and not (root / 'baseline/summary.json').exists():
        (root / 'baseline').mkdir(parents=True, exist_ok=True)
        shutil.copyfile(BASELINE_SUMMARY, root / 'baseline/summary.json')
    write(root / 'manifest.json', {
        'benchmark': 'alfworld',
        'protocol': 'ALFWorld 0.4.2 no-initial-skill XML action protocol (protocol7, 39/18/134 split)',
        'max_env_steps': MAX_ENV_STEPS,
        'max_output_tokens': MAX_OUTPUT_TOKENS,
        'temperature': TEMPERATURE,
        'thinking': False,
        'baseline_source': str(BASELINE_SUMMARY) if BASELINE_SUMMARY.exists() else None,
        'upstream_hashes': upstream_hashes(),
    })
    return root


def fit_context(messages, context_tokens=CONTEXT_TOKENS):
    selected = list(messages)
    while True:
        count = len(tokenizer().apply_chat_template(
            template_messages(selected), tokenize=True, return_dict=False,
            add_generation_prompt=True, enable_thinking=False))
        if count + MAX_OUTPUT_TOKENS + 512 <= context_tokens:
            return selected
        if len(selected) <= 4:
            return selected
        # Drop oldest assistant+user exchange while keeping system + initial observation.
        selected = selected[:2] + selected[4:]


async def episode(client, item: dict, state: dict, sample: int, *, context_tokens=CONTEXT_TOKENS,
                  append_dynamic_cases=False) -> dict:
    session = OfficialSession(item['game_file'])
    skills = (state.get('skills') or '').strip()
    system = text_baseline.system_prompt(include_initial_skill=False) + (
        f'\nEvolved reusable rules:\n{skills}\n' if skills else ''
    )
    steps, usage = [], []
    failure = ''
    initial_pub = ''
    messages = []
    additions, previous_cases = {}, ()
    try:
        observation = await asyncio.to_thread(session.reset)
        initial_pub = text_baseline.public_observation(session, observation)
        user_initial = initial_pub
        if state.get('_case_memory_file') and not state.get('_case_memory_dynamic'):
            from recipe.agent_benchmarks.case_retrieval import for_task
            user_initial += for_task(state, item['id'])
        messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': user_initial}]
        for turn in range(1, MAX_ENV_STEPS + 1):
            retrieval = None
            if state.get('_case_memory_dynamic'):
                from recipe.agent_benchmarks.case_retrieval import append_episode_cases, retrieve_turn
                from layerevo.evolution.case_memory import inject_current_cases
                audit_root = Path(state['_case_memory_file']).parent / 'dynamic_retrieval' / f'sample{sample:02d}'
                retrieval = await asyncio.to_thread(
                    retrieve_turn, state['_case_memory_index'], item['id'],
                    messages, audit_root, state['_case_memory_index_sha256'],
                )
                if append_dynamic_cases:
                    visible, previous_cases = append_episode_cases(messages, retrieval, additions, previous_cases)
                else:
                    visible = fit_context(inject_current_cases(messages, retrieval['context']), context_tokens)
            else:
                visible = messages if append_dynamic_cases else fit_context(messages, context_tokens)
            input_tokens = len(tokenizer().apply_chat_template(
                template_messages(visible), tokenize=True, return_dict=False,
                add_generation_prompt=True, enable_thinking=False))
            remaining = context_tokens - input_tokens - 512
            if append_dynamic_cases and remaining <= 0:
                if not steps:
                    raise ValueError('ALFWorld initial prompt leaves no room for a response')
                failure = 'Whole trajectory reached the context budget'
                break
            output_budget = min(MAX_OUTPUT_TOKENS, remaining if append_dynamic_cases else max(256, remaining))
            response = await client.chat.completions.create(
                model='qwen3.5-4b' if state.get('adapter') else 'qwen35-raw',
                messages=visible,
                max_completion_tokens=output_budget,
                temperature=TEMPERATURE,
                top_p=1.0,
                presence_penalty=2.0,
                extra_body={'top_k': 40, 'chat_template_kwargs': {'enable_thinking': False}},
            )
            choice = response.choices[0]
            raw = choice.message.content or ''
            action = '' if choice.finish_reason == 'length' else text_baseline.extract_action(raw, xml_only=True)
            format_error = not bool(action)
            next_obs, reward, done = await asyncio.to_thread(session.step, action)
            usage.append({
                'turn': turn,
                'finish_reason': choice.finish_reason,
                'max_completion_tokens': output_budget,
                'history_messages_dropped': len(messages) - len(visible),
                'usage': response.usage.model_dump() if response.usage else {},
                **({'case_retrieval_audit': retrieval['audit_path']} if retrieval else {}),
            })
            steps.append({
                'action': action,
                'observation': next_obs,
                'raw_model_output': raw,
                'format_error': format_error,
                'environment_action': True,
                'reward': float(reward),
                'done': bool(done),
                'won': bool(session.won),
            })
            messages.append({'role': 'assistant', 'content': raw})
            messages.append({'role': 'user', 'content': text_baseline.public_observation(session, next_obs)})
            if done:
                break
        if not session.won and not failure:
            failure = f'Failed to complete ALFWorld goal within {MAX_ENV_STEPS} steps'
    finally:
        await asyncio.to_thread(session.close)
    return {
        'task_id': item['id'],
        'task_type': item['task_type'],
        'sample': sample,
        'passed': bool(session.won),
        'env_steps': session.n_steps,
        'format_errors': sum(1 for s in steps if s['format_error']),
        'failure_reason': failure,
        'initial_observation': initial_pub,
        'steps': steps,
        'messages': messages,
        'usage': usage,
    }


async def phase(root, ids, state, samples, label):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    descriptor = {
        'benchmark': 'alfworld',
        'label': label,
        'ids': list(ids),
        'samples': samples,
        'policy': {k: v for k, v in state.items() if not k.startswith('_')},
        'max_env_steps': MAX_ENV_STEPS,
        'max_output_tokens': MAX_OUTPUT_TOKENS,
        **({'case_memory_sha256': state['_case_memory_sha256']} if state.get('_case_memory_sha256') else {}),
        **({'case_memory_index_sha256': state['_case_memory_index_sha256']} if state.get('_case_memory_index_sha256') else {}),
    }
    if (root / 'input.json').exists() and read(root / 'input.json') != descriptor:
        cached = read(root / 'input.json')
        receipt_path = root.parent.parent / 'trajectory_reuse.json'
        same_policy = ({k: v for k, v in cached.items() if k != 'label'} ==
                       {k: v for k, v in descriptor.items() if k != 'label'})
        pinned = (read(receipt_path).get('sha256', {}).get('input.json')
                  if receipt_path.exists() else None)
        if not (same_policy and pinned == hashlib.sha256((root / 'input.json').read_bytes()).hexdigest()):
            raise ValueError('ALFWorld cached phase policy mismatch')
        # Reused cold trajectories retain their original label and bytes, including hardlinks.
        descriptor = cached
    write(root / 'input.json', descriptor)
    if (root / 'summary.json').exists():
        return read(root / 'summary.json')
    all_items = items()
    conc = int(os.environ.get('ALFWORLD_CONCURRENCY', '16'))
    semaphore = Slots('alfworld', conc, maximum=max(32, conc))
    completed = 0
    passed = 0
    total = len(ids) * samples
    base_url = os.environ.get('LAYEREVO_INFERENCE_BASE_URL', 'http://127.0.0.1:18092/v1')
    async with AsyncOpenAI(base_url=base_url, api_key='EMPTY', timeout=1200, max_retries=6) as client:
        for sample in range(1, samples + 1):
            async def one(task_id):
                nonlocal completed, passed
                safe = task_id.replace(':', '_')
                path = root / 'tasks' / safe / f'sample{sample:02d}.json'
                if path.exists():
                    row = read(path)
                else:
                    async with semaphore:
                        row = await episode(client, all_items[task_id], state, sample)
                    write(path, row)
                completed += 1
                passed += int(bool(row['passed']))
                write(root / 'status.json', {
                    'state': 'running',
                    'completed': completed,
                    'total': total,
                    'passed': passed,
                    'time': time.time(),
                })
                return row
            rows = await asyncio.gather(*(one(task_id) for task_id in ids))
            write(root / f'sample{sample:02d}.json', rows)
    summary = {
        'state': 'complete',
        'total': total,
        'passed': passed,
        'accuracy': passed / total if total else 0.0,
        'errors': 0,
        'metric': 'ALFWorld 0.4.2 episode success (reward 1.0)',
    }
    write(root / 'summary.json', summary)
    write(root / 'status.json', summary)
    return summary
