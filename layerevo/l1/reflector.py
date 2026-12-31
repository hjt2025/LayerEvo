"""OpenAI-compatible structured reflector client for L1 reflection and skill writing."""

from __future__ import annotations

import json
from typing import Any

import httpx
from openai import OpenAI


def _parse_json_object(content: str) -> dict:
    text = (content or '').strip()
    if text.startswith('```'):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == '```':
            text = '\n'.join(lines[1:-1]).strip()
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError('Structured reflection must return a JSON object')
    return payload


class StructuredReflector:
    """Clean decoding structured reflector for local vLLM or OpenAI-compatible APIs."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str = 'qwen35-raw',
        api_key: str = 'EMPTY',
        temperature: float = 1.0,
        top_p: float = 1.0,
        presence_penalty: float = 0.0,
        max_tokens: int | None = 4096,
        timeout: int = 1200,
    ):
        self.base_url = base_url
        self.model = model
        self.api_key = api_key
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.presence_penalty = float(presence_penalty)
        self.max_tokens = max_tokens
        self.timeout = int(timeout)
        self.top_k: int | None = None
        self.min_p: float | None = None
        self.repetition_penalty: float | None = None
        self.enable_thinking: bool = False
        self.force_json_object: bool = False
        self.use_flat_thinking_flag: bool = False
        self.response_format: dict[str, Any] = {'type': 'json_object'}
        self.reflection_system_prompt: str = 'Reply with one concise JSON object only. Keep strings short.'
        self.client: OpenAI | None = None

    def _client(self) -> OpenAI:
        if self.client is None:
            self.client = OpenAI(
                base_url=self.base_url,
                api_key=self.api_key,
                timeout=self.timeout,
                max_retries=2,
                http_client=httpx.Client(trust_env=False, timeout=self.timeout),
            )
        return self.client

    def _extra_body(self) -> dict[str, Any]:
        thinking = bool(self.enable_thinking)
        if self.use_flat_thinking_flag:
            return {'enable_thinking': thinking}
        extra: dict[str, Any] = {'chat_template_kwargs': {'enable_thinking': thinking}}
        if self.top_k is not None:
            extra['top_k'] = int(self.top_k)
        if self.min_p is not None:
            extra['min_p'] = float(self.min_p)
        if self.repetition_penalty is not None:
            extra['repetition_penalty'] = float(self.repetition_penalty)
        return extra

    def _completion_kwargs(self, messages: list[dict], *, response_format=None) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            'model': self.model,
            'messages': messages,
            'temperature': self.temperature,
            'top_p': self.top_p,
            'presence_penalty': self.presence_penalty,
            'extra_body': self._extra_body(),
        }
        if self.max_tokens is not None:
            kwargs['max_tokens'] = int(self.max_tokens)
        if response_format is not None:
            kwargs['response_format'] = response_format
        return kwargs

    def _ask_text_once(self, prompt: str):
        response = self._client().chat.completions.create(
            **self._completion_kwargs([
                {
                    'role': 'system',
                    'content': 'Summarize recorded evidence in plain text. Do not output JSON or invent facts.',
                },
                {'role': 'user', 'content': prompt},
            ])
        )
        if not self.enable_thinking and getattr(response.choices[0].message, 'reasoning_content', None):
            raise ValueError('API unexpectedly returned reasoning_content with enable_thinking=False')
        content = response.choices[0].message.content or ''
        if response.choices[0].finish_reason == 'length' or not content.strip():
            raise ValueError('Evidence summary was empty or reached the output cap')
        return content.strip(), response

    def _ask_json_once(self, prompt: str):
        response_format = {'type': 'json_object'} if self.force_json_object else self.response_format
        response = self._client().chat.completions.create(
            **self._completion_kwargs(
                [
                    {'role': 'system', 'content': self.reflection_system_prompt},
                    {'role': 'user', 'content': prompt},
                ],
                response_format=response_format,
            )
        )
        if not self.enable_thinking and getattr(response.choices[0].message, 'reasoning_content', None):
            raise ValueError('API unexpectedly returned reasoning_content with enable_thinking=False')
        if response.choices[0].finish_reason == 'length':
            raise ValueError('Structured reflection reached the output cap; no partial JSON accepted')
        content = response.choices[0].message.content or ''
        payload = _parse_json_object(content)
        return payload, content, response

    _ask_json = _ask_json_once
