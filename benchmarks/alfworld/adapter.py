"""ALFWorld 0.4.2 multi-turn text benchmark adapter (39 / 18 / 134 split)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import re

from benchmarks.alfworld import text_baseline
from benchmarks.alfworld.official_session import OfficialSession
from benchmarks.alfworld.protocol import MAX_ENV_STEPS, MAX_OUTPUT_TOKENS, TEMPERATURE
from benchmarks.alfworld.task import load_benchmark_tasks
from layerevo.l2.case_memory import inject_current_cases
from layerevo.protocol import MAX_CONTEXT_TOKENS
from layerevo.provider import template_messages, tokenizer

CONTEXT_TOKENS = MAX_CONTEXT_TOKENS

PROTOCOL = (
    text_baseline.system_prompt(include_initial_skill=False)
    + f'\nMaximum {MAX_ENV_STEPS} environment steps per episode, maximum {MAX_OUTPUT_TOKENS} output tokens per turn. '
      'Choose strictly one admissible command from the current observation inside <action>...</action> after <think>...</think>. '
      'No external tools, Python, shell, calculator, or web access. '
      'Derive reusable household exploration, object manipulation, and state-tracking skills; '
      'never memorize specific task IDs, room IDs, or numbered object instances.'
)


def l1_contract() -> dict:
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


def validate_splits(splits: dict) -> None:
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


def items() -> dict:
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


def fit_context(messages: list[dict], context_tokens: int = CONTEXT_TOKENS) -> list[dict]:
    selected = list(messages)
    while True:
        count = len(
            tokenizer().apply_chat_template(
                template_messages(selected),
                tokenize=True,
                return_dict=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
        if count + MAX_OUTPUT_TOKENS + 512 <= context_tokens:
            return selected
        if len(selected) <= 4:
            return selected
        selected = selected[:2] + selected[4:]


async def episode(
    client,
    item: dict,
    state: dict,
    sample: int,
    *,
    context_tokens: int = CONTEXT_TOKENS,
    append_dynamic_cases: bool = False,
) -> dict:
    session = OfficialSession(item['game_file'])
    skills = (state.get('skills') or '').strip()
    system = text_baseline.system_prompt(include_initial_skill=False) + (
        f'\nEvolved reusable rules:\n{skills}\n' if skills else ''
    )
    steps, usage = [], []
    failure = ''
    initial_pub = ''
    messages: list[dict] = []
    additions, previous_cases = {}, ()
    try:
        observation = await asyncio.to_thread(session.reset)
        initial_pub = text_baseline.public_observation(session, observation)
        user_initial = initial_pub
        if state.get('_case_memory_file') and not state.get('_case_memory_dynamic'):
            from layerevo.l2.retrieval import for_task

            user_initial += for_task(state, item['id'])
        messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': user_initial}]
        for turn in range(1, MAX_ENV_STEPS + 1):
            retrieval = None
            if state.get('_case_memory_dynamic'):
                from layerevo.l2.retrieval import append_episode_cases, retrieve_turn

                audit_root = Path(state['_case_memory_file']).parent / 'dynamic_retrieval' / f'sample{sample:02d}'
                retrieval = await asyncio.to_thread(
                    retrieve_turn,
                    state['_case_memory_index'],
                    item['id'],
                    messages,
                    audit_root,
                    state['_case_memory_index_sha256'],
                )
                if append_dynamic_cases:
                    visible, previous_cases = append_episode_cases(messages, retrieval, additions, previous_cases)
                else:
                    visible = fit_context(inject_current_cases(messages, retrieval['context']), context_tokens)
            else:
                visible = messages if append_dynamic_cases else fit_context(messages, context_tokens)
            input_tokens = len(
                tokenizer().apply_chat_template(
                    template_messages(visible),
                    tokenize=True,
                    return_dict=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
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
                presence_penalty=0.0,
                extra_body={'chat_template_kwargs': {'enable_thinking': False}},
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
