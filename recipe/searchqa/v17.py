"""SearchQA single-turn QA benchmark adapter (SkillOpt 400/200/1400 split)."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import os
from pathlib import Path
import time

from openai import AsyncOpenAI

from recipe.agent_benchmarks.concurrency import Slots
from recipe.agent_benchmarks.provider import tokenizer
from recipe.agent_benchmarks.run_suite import read, write
from recipe.searchqa.evaluator import evaluate
from recipe.spreadsheet_evolution import v17

ROOT = Path(os.environ.get('SEARCHQA_RUN_ROOT', '/home/tsinghua/LayerEvo/runs/searchqa_v17_skillopt_20261201'))
DATA_DIR = Path('/home/tsinghua/LayerEvo/data/searchqa')
DATA = DATA_DIR / 'items.json'
MAX_CONTEXT_CHARS = 6000
MAX_COMPLETION_TOKENS = 16384
CONTEXT_TOKENS = 32768

SYSTEM_TEMPLATE = (
    'You are an expert question answering agent.\n\n'
    '{skill_section}## Task Format\n'
    'You will receive a CONTEXT containing document passages and a QUESTION.\n'
    'Read the context carefully and answer the question based on the information provided.\n\n'
    '## Answer Format\n'
    'Think step by step, then provide your final answer inside <answer>...</answer> tags.\n'
    'Keep your answer concise — typically a few words or a short phrase.\n'
    'Do not repeat the question. Do not include unnecessary explanation in the answer tags.\n\n'
    'Example:\n'
    '<answer>Abraham Lincoln</answer>'
)


def truncate_context(context: str, max_chars: int = MAX_CONTEXT_CHARS) -> str:
    """Truncate context at [DOC] boundaries to match SkillOpt pinned protocol."""
    if len(context) <= max_chars:
        return context
    docs = context.split('[DOC]')
    result = ''
    for doc in docs:
        candidate = result + '[DOC]' + doc if result else doc
        if len(candidate) > max_chars:
            break
        result = candidate
    if not result:
        result = context[:max_chars] + '\n...[truncated]'
    return result


def build_system(skill_content: str) -> str:
    section = f'## Skill\n{skill_content.strip()}\n\n' if skill_content and skill_content.strip() else ''
    return SYSTEM_TEMPLATE.format(skill_section=section)


def build_user(question: str, context: str) -> str:
    trimmed = truncate_context(str(context or ''))
    return f'## Context\n{trimmed}\n\n## Question\n{str(question).strip()}'


PROTOCOL = (
    build_system('')
    + '\nOne model response only, maximum 16384 output tokens. '
      'No tools, web search, Python or external lookup. '
      'Derive reusable evidence-extraction and concise exact-answer formatting skills; '
      'never memorize specific question IDs or answers.'
)


def validate_splits(splits):
    if [len(splits[s]) for s in ('train', 'val', 'test')] != [400, 200, 1400]:
        raise ValueError('Require pinned SearchQA 400/200/1400 split')
    if len(set(sum((splits[s] for s in ('train', 'val', 'test')), []))) != 2000:
        raise ValueError('SearchQA benchmark identities overlap')


def l1_contract():
    return {
        'interface': 'single-turn reading comprehension QA (retrieved [DOC] passages + one question; no tool calls)',
        'operations': 'Locate exact supporting spans across [DOC] snippets, disambiguate conflicting or noisy passages, and format a concise exact answer string',
        'scope': 'Use only the provided context passages and question; no external search or ground-truth access',
        'feedback': 'Single-turn response; no intermediate tool feedback or follow-up turns',
        'budget': {
            'max_turns': 1,
            'max_context_chars': MAX_CONTEXT_CHARS,
            'max_completion_tokens': MAX_COMPLETION_TOKENS,
            'context_tokens': CONTEXT_TOKENS,
        },
        'completion': 'Return the concise final answer inside <answer>...</answer>; scored by SQuAD EM (hard) and token F1 (soft)',
        'unavailable': 'No tools, no web search, no Python/shell/calculator',
    }


def items():
    return {str(row['id']): row for row in read(DATA)}


def public_messages(item: dict, state: dict, extra_user_suffix: str = '') -> list[dict]:
    system = build_system(state.get('skills', ''))
    user = build_user(item['question'], item.get('context', ''))
    if extra_user_suffix:
        user += extra_user_suffix
    return [
        {'role': 'system', 'content': system},
        {'role': 'user', 'content': user},
    ]


def _estimate_prompt_tokens(messages: list[dict]) -> int:
    return len(tokenizer().apply_chat_template(
        messages, tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False))


async def episode(client, item: dict, state: dict, sample: int, *, context_tokens=CONTEXT_TOKENS) -> dict:
    extra_suffix = ''
    if state.get('_case_memory_file'):
        from recipe.agent_benchmarks.case_retrieval import initial_context
        extra_suffix = await initial_context(state, item['id'], sample)
    messages = public_messages(item, state, extra_user_suffix=extra_suffix)
    prompt_tokens = _estimate_prompt_tokens(messages)
    output_budget = min(MAX_COMPLETION_TOKENS, context_tokens - prompt_tokens - 512)
    if output_budget < 512:
        raise ValueError(f'SearchQA prompt exceeds {context_tokens}-token budget (prompt_tokens={prompt_tokens})')
    response = await client.chat.completions.create(
        model='qwen3.5-4b' if state.get('adapter') else 'qwen35-raw',
        messages=messages,
        max_completion_tokens=output_budget,
        temperature=1.0,
        top_p=1.0,
        presence_penalty=2.0,
        extra_body={'top_k': 40, 'chat_template_kwargs': {'enable_thinking': False}},
    )
    choice = response.choices[0]
    text = choice.message.content or ''
    verdict = evaluate(text, item.get('answers', []))
    em = float(verdict['em'])
    f1 = float(verdict['f1'])
    sub = float(verdict['sub_em'])
    return {
        'task_id': str(item['id']),
        'sample': sample,
        'passed': bool(em >= 1.0),
        'em': em,
        'f1': f1,
        'sub_em': sub,
        'predicted_answer': verdict['predicted_answer'],
        'initial_observation': messages[1]['content'],
        'steps': [{'action': text, 'observation': ''}],
        'finish_reason': choice.finish_reason,
        'prompt_tokens': prompt_tokens,
        'usage': response.usage.model_dump() if response.usage else {},
    }


async def phase(root, ids, state, samples, label, *, api_base=None):
    descriptor = {
        'ids': ids,
        'policy': state,
        'samples': samples,
        'max_turns': 1,
        'max_context_chars': MAX_CONTEXT_CHARS,
        'max_completion_tokens': MAX_COMPLETION_TOKENS,
    }
    if api_base is not None:
        descriptor['api_base'] = api_base
    if (root / 'input.json').exists() and read(root / 'input.json') != descriptor:
        raise ValueError('Cached SearchQA phase protocol changed')
    write(root / 'input.json', descriptor)
    if (root / 'summary.json').exists():
        return read(root / 'summary.json')
    all_items = items()
    semaphore = Slots('searchqa', int(os.environ.get('SEARCHQA_CONCURRENCY', '16')), maximum=32)
    completed = 0
    passed = 0
    total_f1 = 0.0
    total_sub_em = 0.0
    async with AsyncOpenAI(base_url=api_base or 'http://127.0.0.1:18092/v1', api_key='EMPTY', timeout=1200, max_retries=2) as client:
        for sample in range(1, samples + 1):
            async def one(task):
                nonlocal completed, passed, total_f1, total_sub_em
                path = root / 'tasks' / str(task) / f'sample{sample:02d}.json'
                if path.exists():
                    row = read(path)
                else:
                    async with semaphore:
                        row = await episode(client, all_items[str(task)], state, sample)
                        write(path, row)
                completed += 1
                passed += int(row['passed'])
                total_f1 += float(row.get('f1', 0.0))
                total_sub_em += float(row.get('sub_em', 0.0))
                write(root / 'status.json', {
                    'state': 'running',
                    'completed': completed,
                    'total': len(ids) * samples,
                    'passed': passed,
                    'mean_f1': total_f1 / completed,
                    'time': time.time(),
                })
                return row
            from recipe.agent_benchmarks.concurrency import gather_cancel_on_error
            rows = await gather_cancel_on_error(*(one(task) for task in ids))
            write(root / f'sample{sample:02d}.json', rows)
    total = len(ids) * samples
    summary = {
        'state': 'complete',
        'total': total,
        'passed': passed,
        'accuracy': passed / total,
        'mean_f1': total_f1 / total,
        'mean_sub_em': total_sub_em / total,
        'errors': 0,
        'metric': 'SkillOpt SearchQA SQuAD exact match (hard) + token F1 (soft)',
    }
    write(root / 'summary.json', summary)
    return summary


def prepare_run_root(root: Path = ROOT) -> Path:
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    splits = read(DATA_DIR / 'splits.json')
    validate_splits(splits)
    all_items = items()
    write(root / 'splits.json', splits)
    write(root / 'split_manifest.json', read(DATA_DIR / 'split_manifest.json'))
    for split in ('train', 'val', 'test'):
        write(root / f'{split}_items.json', [all_items[tid] for tid in splits[split]])
    write(root / 'manifest.json', {
        'benchmark': 'searchqa',
        'version': 'L1 v1.7',
        'data_provenance': read(DATA_DIR / 'provenance.json'),
        'split_counts': {s: len(splits[s]) for s in ('train', 'val', 'test')},
        'training_splits': ['train', 'val'],
        'evolution_tasks': len(splits['train']) + len(splits['val']),
        'test_tasks': len(splits['test']),
        'max_turns': 1,
        'max_context_chars': MAX_CONTEXT_CHARS,
        'max_completion_tokens': MAX_COMPLETION_TOKENS,
        'context_tokens': CONTEXT_TOKENS,
        'temperature': 1.0,
        'thinking': False,
        'metric': 'SQuAD EM (hard) + token F1 (soft)',
    })
    return root


async def run(root, after):
    if not (root / 'splits.json').exists():
        prepare_run_root(root)
    await v17.run(root, after, phase_runner=phase, split_validator=validate_splits,
                  base_protocol=PROTOCOL, tag=root.name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT)
    parser.add_argument('--after', type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    asyncio.run(run(root, args.after.resolve()))


if __name__ == '__main__':
    main()
