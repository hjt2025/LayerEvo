"""Tool-aware local inference and exact per-call training context capture."""

from contextvars import ContextVar
from copy import copy
from dataclasses import asdict, replace
from functools import lru_cache
import json
import os
from pathlib import Path
from threading import Lock
import time

from layerevo.providers.litellm_provider import LiteLLMProvider
from layerevo.providers._utils import to_openai_content, to_openai_tools
from recipe.agent_benchmarks.training import template_messages

CAPTURE = ContextVar('benchmark_call_directory', default=None)
MODEL = os.environ.get('LAYEREVO_MODEL_PATH', str(Path(__file__).resolve().parents[2] / '.models/Qwen3.5-4B'))
_TOKENIZER_LOCK = Lock()


@lru_cache(maxsize=1)
def _load_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL, local_files_only=True)


def tokenizer():
    with _TOKENIZER_LOCK:
        return _load_tokenizer()


tokenizer.cache_clear = _load_tokenizer.cache_clear
tokenizer.cache_info = _load_tokenizer.cache_info


def wire(message):
    result = {'role': message.role, 'content': to_openai_content(message.content)}
    if message.tool_call_id:
        result['tool_call_id'] = message.tool_call_id
    if message.name:
        result['name'] = message.name
    if message.tool_calls:
        result['tool_calls'] = [{'id': t.id, 'type': 'function', 'function': {
            'name': t.name, 'arguments': json.dumps(t.input, ensure_ascii=False)}} for t in message.tool_calls]
    return result


def history_groups(messages):
    anchors, groups = [], []
    first_user = False
    for message in messages:
        if message.role == 'system' or (message.role == 'user' and not first_user):
            anchors.append(message)
            first_user |= message.role == 'user'
        else:
            if message.role == 'assistant' or not groups:
                groups.append([])
            groups[-1].append(message)
    return anchors, groups


class ToolProvider(LiteLLMProvider):
    def __init__(self, history_turns=0, max_tokens=8192, seed=6000):
        super().__init__('openai/qwen3.5-4b', api_base=os.environ.get('LAYEREVO_INFERENCE_BASE_URL',
                         'http://127.0.0.1:18092/v1'), api_key='EMPTY',
                         timeout=900, temperature=1., top_p=1., max_tokens=max_tokens, seed=seed,
                         presence_penalty=2., extra_body={'top_k': 40,
                         'chat_template_kwargs': {'enable_thinking': False}})
        self.history_turns = history_turns
        self.max_input_tokens = 32768 - max_tokens - 512

    def prepare_context(self, messages, tools):
        schemas = to_openai_tools(tools)
        anchors, groups = history_groups(messages)
        if self.history_turns:
            groups = groups[-self.history_turns:]
        previews = {}
        minimum_output = min(2048, self.kwargs['max_tokens'])
        hard_input_limit = 32768 - minimum_output - 512
        while True:
            selected = anchors + [message for group in groups for message in group]
            public = [wire(message) for message in selected]
            count = len(tokenizer().apply_chat_template(template_messages(public), tools=schemas or None, tokenize=True,
                        return_dict=False, add_generation_prompt=True, enable_thinking=False))
            if count <= self.max_input_tokens:
                break
            if len(groups) >= 2:
                groups.pop(0)
                continue
            if count <= hard_input_limit:
                # Retain the whole interaction and reserve only the output space actually available.
                break
            candidates = [(len(str(message.content)), index, message) for index, message in enumerate(groups[0])
                          if message.role == 'tool' and len(str(message.content)) > 512] if groups else []
            if not candidates:
                raise ValueError('Task anchors or assistant/tool-call schema exceed the model context')
            _, index, message = max(candidates, key=lambda item: item[0])
            key = message.tool_call_id
            original = previews.get(key, {}).get('original', str(message.content))
            limit = max(256, previews.get(key, {}).get('visible_chars', len(original)) // 2)
            visible = original[:limit]
            marker = (f'\n[Tool output preview: {len(visible)}/{len(original)} characters shown to fit context. '
                      'Request a smaller Read range or narrower search for omitted content.]')
            groups[0][index] = replace(message, content=visible + marker)
            previews[key] = {'original': original, 'visible_chars': len(visible)}
        output_budget = min(self.kwargs['max_tokens'], 32768 - count - 512)
        audit = [{'tool_call_id': key, 'original_chars': len(value['original']),
                  'visible_chars': value['visible_chars']} for key, value in previews.items()]
        return selected, public, count, output_budget, audit

    async def complete(self, messages, tools, stream_callback=None):
        selected, public, count, output_budget, previews = self.prepare_context(messages, tools)
        delegate = copy(self)
        delegate.kwargs = {**self.kwargs, 'max_tokens': output_budget}
        response = await LiteLLMProvider.complete(delegate, selected, tools, stream_callback=stream_callback)
        # This provider exclusively serves our own GPUs, without a per-token API charge.
        response = replace(response, usage=replace(response.usage, cost_usd=0.0))
        if directory := CAPTURE.get():
            directory = Path(directory)
            directory.mkdir(parents=True, exist_ok=True)
            completion = {'role': 'assistant', 'content': response.content or ''}
            if response.tool_calls:
                completion['tool_calls'] = [{'id': t.id, 'type': 'function', 'function': {
                    'name': t.name, 'arguments': json.dumps(t.input, ensure_ascii=False)}} for t in response.tool_calls]
            record = {'messages': public + [completion], 'tools': to_openai_tools(tools),
                      'finish_reason': response.finish_reason, 'prompt_tokens': count,
                      'max_tokens': output_budget, 'context_previews': previews,
                      'usage': asdict(response.usage),
                      'encoding': 'tool_step'}
            (directory / f'{time.time_ns()}.json').write_text(json.dumps(record, ensure_ascii=False) + '\n')
        return response
