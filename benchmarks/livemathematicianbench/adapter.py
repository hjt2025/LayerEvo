"""LiveMathematicianBench single-turn multiple-choice mathematics adapter (clean split)."""

from __future__ import annotations

import os
from pathlib import Path

from benchmarks.livemathematicianbench.vendor import offline
from benchmarks.livemathematicianbench.vendor.evaluator import evaluate
from layerevo.io import REPO_ROOT, read_json
from layerevo.protocol import MAX_CONTEXT_TOKENS, load_splits
from layerevo.provider import tokenizer

DATA_DIR = Path(os.environ.get('LAYEREVO_DATA_ROOT', str(REPO_ROOT))) / 'data' / 'livemathematicianbench'
DATA = DATA_DIR / 'items.json'
MAX_COMPLETION_TOKENS = 16384
CONTEXT_TOKENS = MAX_CONTEXT_TOKENS

PROTOCOL = (
    offline._build_system('')
    + '\nOne model response only, maximum 16384 output tokens. '
      'No tools, reference theorem, proof sketch or paper access. Option labels are shuffled; '
      'derive reusable reasoning procedures, never memorize question answers or labels.'
)


def validate_splits(splits: dict) -> None:
    pinned, _ = load_splits('livemathematicianbench')
    if splits != pinned:
        raise ValueError('LiveMathematicianBench requires the pinned clean split')


def has_meta_option(row: dict) -> bool:
    shortcut = 'one of the remaining options is correct, but a stronger result can be proven'
    return any(
        ' '.join(choice['text'].split()).lower().rstrip('.') == shortcut
        for choice in [*row['choices'], row['correct_choice']]
    )


def clean_catalog(rows: list[dict]) -> dict[str, dict]:
    """Select only pinned tasks, even if the local file contains extra questions."""
    splits, _ = load_splits('livemathematicianbench')
    ids = [task for group in splits.values() for task in group]
    wanted = set(ids)
    catalog = {}
    for row in rows:
        task = str(row['id'])
        if task not in wanted:
            continue
        if task in catalog or has_meta_option(row):
            raise ValueError(f'Duplicate or contaminated LiveMath item: {task}')
        catalog[task] = row
    missing = wanted - catalog.keys()
    if missing:
        raise ValueError(f'Missing clean LiveMath items: {sorted(missing)}')
    return {task: catalog[task] for task in ids}


def l1_contract() -> dict:
    return {
        'interface': 'single-turn multiple-choice mathematics reasoning (shuffled option labels; no tool calls)',
        'operations': (
            'Derive the mathematical solution step-by-step from the stated question and choices; '
            'check definitions, hypotheses, edge cases, signs and boundary conditions before selecting an option'
        ),
        'scope': (
            'Use only the public question and shuffled choices; '
            'no reference theorem, proof sketch, paper lookup or ground-truth access'
        ),
        'feedback': 'Single-turn response; no intermediate tool feedback or follow-up turns',
        'budget': {'max_turns': 1, 'max_completion_tokens': MAX_COMPLETION_TOKENS, 'context_tokens': CONTEXT_TOKENS},
        'completion': 'Return the selected shuffled choice label inside <answer>...</answer>',
        'unavailable': 'No tools, no Python/CAS/calculator, no external theorem, proof sketch or web lookup',
    }


def items() -> dict:
    return clean_catalog(read_json(DATA))


def public_messages(item: dict, state: dict, extra_user_suffix: str = '') -> list[dict]:
    public = {'question': item['question'], 'choices': item['choices']}
    user = offline._build_user(public, use_theorem=False, use_sketch=False)
    if extra_user_suffix:
        user += extra_user_suffix
    return [
        {'role': 'system', 'content': offline._build_system(state.get('skills', ''))},
        {'role': 'user', 'content': user},
    ]


async def episode(
    client,
    item: dict,
    state: dict,
    sample: int,
    seed: int,
    *,
    context_tokens: int = CONTEXT_TOKENS,
) -> dict:
    shuffled = offline.ChoiceShuffler()._shuffle_item_choices(item, seed)
    extra_suffix = ''
    if state.get('_case_memory_file'):
        from layerevo.l2.retrieval import initial_context

        extra_suffix = await initial_context(state, item['id'], sample)
    messages = public_messages(shuffled, state, extra_user_suffix=extra_suffix)
    tokens = len(
        tokenizer().apply_chat_template(
            messages,
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )
    output_budget = min(MAX_COMPLETION_TOKENS, context_tokens - tokens - 512)
    if output_budget < 512:
        raise ValueError(f'Math prompt exceeds {context_tokens}-token budget (prompt_tokens={tokens})')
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
    verdict = evaluate(text, shuffled['correct_choice'], shuffled['choices'])
    return {
        'task_id': str(item['id']),
        'sample': sample,
        'passed': bool(verdict['em']),
        'initial_observation': messages[1]['content'],
        'steps': [{'action': text, 'observation': ''}],
        'choice_shuffle_seed': seed,
        'presented_choices': shuffled['choices'],
        'prediction': verdict['predicted_label'],
        'correct_label': shuffled['correct_choice']['label'],
        'finish_reason': choice.finish_reason,
        'prompt_tokens': tokens,
        'usage': response.usage.model_dump() if response.usage else {},
    }
