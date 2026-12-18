"""DocVQA single-turn multimodal benchmark adapter (SkillOpt 107/53/374 split)."""

import argparse
import asyncio
import base64
import fcntl
import io
import math
import mimetypes
import os
from pathlib import Path
import time

from openai import AsyncOpenAI
from PIL import Image

from recipe.agent_benchmarks.concurrency import Slots
from recipe.agent_benchmarks.provider import tokenizer
from recipe.agent_benchmarks.run_suite import read, write
from recipe.docvqa.evaluator import evaluate
from recipe.spreadsheet_evolution import v17

ROOT = Path(os.environ.get('DOCVQA_RUN_ROOT', '/home/tsinghua/LayerEvo/runs/docvqa_v17_skillopt_20261130'))
DATA_DIR = Path('/home/tsinghua/LayerEvo/data/docvqa')
DATA = DATA_DIR / 'items.json'
MAX_COMPLETION_TOKENS = 16384
CONTEXT_TOKENS = 32768
MAX_IMAGE_PIXELS = 2048 * 2048  # <= 4096 Qwen3-VL vision tokens (32x32 per merged token)

SYSTEM_TEMPLATE = (
    'You are an expert visual document question answering agent.\n\n'
    '{skill_section}You will receive a document image and a question about the document.\n'
    'Read the visual evidence carefully and answer concisely.\n\n'
    'Rules:\n'
    '- Ground the answer in the visible document content.\n'
    '- Prefer exact spans, numbers, dates, and names from the document.\n'
    '- Do not invent content that is not visible.\n'
    '- If multiple near-matches exist, choose the one best supported by the document.\n\n'
    'Return the final answer inside <answer>...</answer>.'
)


def build_system(skill_content: str) -> str:
    section = f'## Skill\n{skill_content.strip()}\n\n' if skill_content and skill_content.strip() else ''
    return SYSTEM_TEMPLATE.format(skill_section=section)


PROTOCOL = (
    build_system('')
    + '\nOne model response only, maximum 16384 output tokens. '
      'No tools, OCR API, cropping tool, Python or web access. '
      'Derive reusable visual document reading and exact-answer extraction skills; '
      'never memorize specific question IDs, document IDs or answers.'
)


def validate_splits(splits):
    if [len(splits[s]) for s in ('train', 'val', 'test')] != [107, 53, 374]:
        raise ValueError('Require pinned DocVQA 107/53/374 split')
    if len(set(sum((splits[s] for s in ('train', 'val', 'test')), []))) != 534:
        raise ValueError('DocVQA benchmark identities overlap')


def l1_contract():
    return {
        'interface': 'single-turn multimodal visual document QA (one document image + one question; no tool calls)',
        'operations': 'Inspect visible text, layout, headers, tables, forms, numbers, dates, units and handwriting directly in the attached document image',
        'scope': 'Answer strictly from visible evidence in the supplied image; no external documents or ground-truth access',
        'feedback': 'Single-turn response; no intermediate tool feedback or follow-up turns',
        'budget': {'max_turns': 1, 'max_completion_tokens': MAX_COMPLETION_TOKENS, 'context_tokens': CONTEXT_TOKENS},
        'completion': 'Return the concise exact answer span inside <answer>...</answer>; scored by ANLS (exact match ANLS >= 0.999)',
        'unavailable': 'No tools, no OCR/crop/zoom API, no Python/shell/calculator/web search',
    }


def items():
    return {str(row['id']): row for row in read(DATA)}


def _image_to_data_uri(path: str) -> tuple[str, int]:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f'Missing DocVQA image: {file_path}')
    with Image.open(file_path) as img:
        width, height = img.size
        if width * height > MAX_IMAGE_PIXELS:
            scale = math.sqrt(MAX_IMAGE_PIXELS / (width * height))
            width = max(32, int(width * scale))
            height = max(32, int(height * scale))
            resized = img.convert('RGB').resize((width, height), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            resized.save(buf, format='PNG', optimize=True)
            raw_bytes = buf.getvalue()
            mime = 'image/png'
        else:
            raw_bytes = file_path.read_bytes()
            mime = mimetypes.guess_type(str(file_path))[0] or 'image/png'
    # Qwen3-VL uses patch_size=16, merge_size=2 -> 1 vision token per 32x32 pixels.
    est_image_tokens = math.ceil(width / 32) * math.ceil(height / 32) + 128
    encoded = base64.b64encode(raw_bytes).decode('ascii')
    return f'data:{mime};base64,{encoded}', est_image_tokens


def public_messages(item: dict, state: dict, extra_user_suffix: str = '') -> tuple[list[dict], str, int]:
    system = build_system(state.get('skills', ''))
    user_text = str(item['question']).strip() + '\n\nReturn the final answer inside <answer>...</answer>.'
    if extra_user_suffix:
        user_text += extra_user_suffix
    data_uri, est_image_tokens = _image_to_data_uri(item['image_path'])
    messages = [
        {'role': 'system', 'content': system},
        {
            'role': 'user',
            'content': [
                {'type': 'text', 'text': user_text},
                {'type': 'image_url', 'image_url': {'url': data_uri}},
            ],
        },
    ]
    return messages, user_text, est_image_tokens


def _estimate_text_tokens(system: str, user_text: str) -> int:
    text_messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': user_text}]
    return len(tokenizer().apply_chat_template(
        text_messages, tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False))


async def episode(client, item: dict, state: dict, sample: int, *, context_tokens=CONTEXT_TOKENS) -> dict:
    extra_suffix = ''
    if state.get('_case_memory_file'):
        from recipe.agent_benchmarks.case_retrieval import initial_context
        extra_suffix = await initial_context(state, item['id'], sample)
    messages, user_text, est_image_tokens = public_messages(item, state, extra_user_suffix=extra_suffix)
    text_tokens = _estimate_text_tokens(messages[0]['content'], user_text)
    est_prompt_tokens = text_tokens + est_image_tokens
    output_budget = min(MAX_COMPLETION_TOKENS, context_tokens - est_prompt_tokens - 512)
    if output_budget < 512:
        raise ValueError(f'DocVQA prompt exceeds {context_tokens}-token budget (est_prompt_tokens={est_prompt_tokens})')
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
    anls = float(verdict['anls'])
    passed = bool(anls >= 0.999)
    return {
        'task_id': str(item['id']),
        'sample': sample,
        'passed': passed,
        'anls': anls,
        'predicted_answer': verdict['predicted_answer'],
        'initial_observation': user_text + f'\n[document_image: {Path(item["image_path"]).name}]',
        'steps': [{'action': text, 'observation': ''}],
        'finish_reason': choice.finish_reason,
        'prompt_tokens_estimated': est_prompt_tokens,
        'usage': response.usage.model_dump() if response.usage else {},
    }


async def phase(root, ids, state, samples, label, *, api_base=None):
    descriptor = {
        'ids': ids,
        'policy': state,
        'samples': samples,
        'max_turns': 1,
        'max_completion_tokens': MAX_COMPLETION_TOKENS,
        'image_detail': 'auto',
    }
    if api_base is not None:
        descriptor['api_base'] = api_base
    if (root / 'input.json').exists() and read(root / 'input.json') != descriptor:
        raise ValueError('Cached DocVQA phase protocol changed')
    write(root / 'input.json', descriptor)
    if (root / 'summary.json').exists():
        return read(root / 'summary.json')
    all_items = items()
    semaphore = Slots('docvqa', int(os.environ.get('DOCVQA_CONCURRENCY', '8')), maximum=24)
    completed = 0
    passed = 0
    total_anls = 0.0
    async with AsyncOpenAI(base_url=api_base or 'http://127.0.0.1:18092/v1', api_key='EMPTY', timeout=1200, max_retries=2) as client:
        for sample in range(1, samples + 1):
            async def one(task):
                nonlocal completed, passed, total_anls
                path = root / 'tasks' / str(task) / f'sample{sample:02d}.json'
                if path.exists():
                    row = read(path)
                else:
                    async with semaphore:
                        row = await episode(client, all_items[str(task)], state, sample)
                        write(path, row)
                completed += 1
                passed += int(row['passed'])
                total_anls += float(row.get('anls', 0.0))
                write(root / 'status.json', {
                    'state': 'running', 'completed': completed, 'total': len(ids) * samples,
                    'passed': passed, 'mean_anls': total_anls / completed, 'time': time.time(),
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
        'mean_anls': total_anls / total,
        'errors': 0,
        'metric': 'SkillOpt DocVQA hard exact match (ANLS >= 0.999) + mean ANLS',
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
        'benchmark': 'docvqa',
        'version': 'L1 v1.7',
        'data_provenance': read(DATA_DIR / 'provenance.json'),
        'split_counts': {s: len(splits[s]) for s in ('train', 'val', 'test')},
        'max_turns': 1,
        'max_completion_tokens': MAX_COMPLETION_TOKENS,
        'context_tokens': CONTEXT_TOKENS,
        'temperature': 1.0,
        'thinking': False,
        'metric': 'ANLS >= 0.999 (hard) + mean ANLS (soft)',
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
