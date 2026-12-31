"""SearchQA single-turn QA benchmark adapter (400 / 200 / 1400 split)."""

from __future__ import annotations

import os
from pathlib import Path

from benchmarks.searchqa.evaluator import evaluate
from layerevo.io import REPO_ROOT, read_json
from layerevo.protocol import MAX_CONTEXT_TOKENS
from layerevo.provider import tokenizer

DATA_DIR = Path(os.environ.get('LAYEREVO_DATA_ROOT', str(REPO_ROOT))) / 'data' / 'searchqa'
DATA = DATA_DIR / 'items.json'
MAX_CONTEXT_CHARS = 6000
MAX_COMPLETION_TOKENS = 16384
CONTEXT_TOKENS = MAX_CONTEXT_TOKENS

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
    """Truncate context at [DOC] boundaries."""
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


def validate_splits(splits: dict) -> None:
    if [len(splits[s]) for s in ('train', 'val', 'test')] != [400, 200, 1400]:
        raise ValueError('Require pinned SearchQA 400/200/1400 split')
    if len(set(sum((splits[s] for s in ('train', 'val', 'test')), []))) != 2000:
        raise ValueError('SearchQA benchmark identities overlap')


def l1_contract() -> dict:
    return {
        'interface': 'single-turn reading comprehension QA (retrieved [DOC] passages + one question; no tool calls)',
        'operations': (
            'Locate exact supporting spans across [DOC] snippets, disambiguate conflicting or noisy passages, '
            'and format a concise exact answer string'
        ),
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


def items() -> dict:
    return {str(row['id']): row for row in read_json(DATA)}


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
    return len(
        tokenizer().apply_chat_template(
            messages,
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )


async def episode(client, item: dict, state: dict, sample: int, *, context_tokens: int = CONTEXT_TOKENS) -> dict:
    extra_suffix = ''
    if state.get('_case_memory_file'):
        from layerevo.l2.retrieval import initial_context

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
        presence_penalty=0.0,
        extra_body={'chat_template_kwargs': {'enable_thinking': False}},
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
