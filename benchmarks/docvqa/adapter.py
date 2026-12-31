"""DocVQA single-turn multimodal benchmark adapter (107 / 53 / 374 split)."""

from __future__ import annotations

import base64
import io
import math
import mimetypes
import os
from pathlib import Path

from PIL import Image

from benchmarks.docvqa.evaluator import evaluate
from layerevo.io import REPO_ROOT, read_json
from layerevo.protocol import MAX_CONTEXT_TOKENS
from layerevo.provider import tokenizer

DATA_DIR = Path(os.environ.get('LAYEREVO_DATA_ROOT', str(REPO_ROOT))) / 'data' / 'docvqa'
DATA = DATA_DIR / 'items.json'
MAX_COMPLETION_TOKENS = 16384
CONTEXT_TOKENS = MAX_CONTEXT_TOKENS
MAX_IMAGE_PIXELS = 2048 * 2048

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


def validate_splits(splits: dict) -> None:
    if [len(splits[s]) for s in ('train', 'val', 'test')] != [107, 53, 374]:
        raise ValueError('Require pinned DocVQA 107/53/374 split')
    if len(set(sum((splits[s] for s in ('train', 'val', 'test')), []))) != 534:
        raise ValueError('DocVQA benchmark identities overlap')


def l1_contract() -> dict:
    return {
        'interface': 'single-turn multimodal visual document QA (one document image + one question; no tool calls)',
        'operations': (
            'Inspect visible text, layout, headers, tables, forms, numbers, dates, units '
            'and handwriting directly in the attached document image'
        ),
        'scope': 'Answer strictly from visible evidence in the supplied image; no external documents or ground-truth access',
        'feedback': 'Single-turn response; no intermediate tool feedback or follow-up turns',
        'budget': {'max_turns': 1, 'max_completion_tokens': MAX_COMPLETION_TOKENS, 'context_tokens': CONTEXT_TOKENS},
        'completion': 'Return the concise exact answer span inside <answer>...</answer>; scored by ANLS (exact match ANLS >= 0.999)',
        'unavailable': 'No tools, no OCR/crop/zoom API, no Python/shell/calculator/web search',
    }


def items() -> dict:
    return {str(row['id']): row for row in read_json(DATA)}


def resized_image_bytes(image_path: str | Path) -> bytes:
    file_path = Path(image_path)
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
            return buf.getvalue()
        return file_path.read_bytes()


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
    return len(
        tokenizer().apply_chat_template(
            text_messages,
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
        presence_penalty=0.0,
        extra_body={'chat_template_kwargs': {'enable_thinking': False}},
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
