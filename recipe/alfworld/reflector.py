"""Structured reflection transport using the same non-thinking Qwen sampling settings."""

import json

from layerevo.evolution.reflection import ModelSelfReflector


class StructuredReflector(ModelSelfReflector):
    def _ask_text_once(self, prompt):
        response = self._client().chat.completions.create(
            model=self.model,
            messages=[{'role': 'system', 'content': 'Summarize recorded evidence in plain text. Do not output JSON or invent facts.'},
                      {'role': 'user', 'content': prompt}],
            temperature=self.temperature, top_p=1., presence_penalty=2., max_tokens=self.max_tokens,
            extra_body={'top_k': 40, 'chat_template_kwargs': {'enable_thinking': False}},
        )
        content = response.choices[0].message.content or ''
        if response.choices[0].finish_reason == 'length' or not content.strip():
            raise ValueError('Evidence summary was empty or reached the output cap')
        return content.strip(), response

    def _ask_json_once(self, prompt):
        response = self._client().chat.completions.create(
            model=self.model,
            messages=[{'role': 'system', 'content': getattr(self, 'reflection_system_prompt', 'Reply with one concise JSON object only. Keep strings short.')},
                      {'role': 'user', 'content': prompt}],
            temperature=self.temperature, top_p=1., presence_penalty=2., max_tokens=self.max_tokens,
            response_format=getattr(self, 'response_format', {'type': 'json_object'}),
            extra_body={'top_k': 40, 'chat_template_kwargs': {'enable_thinking': False}},
        )
        if response.choices[0].finish_reason == 'length':
            raise ValueError('Structured reflection reached the output cap; no partial JSON accepted')
        content = response.choices[0].message.content or ''
        payload = json.loads(content)
        if not isinstance(payload, dict):
            raise ValueError('Structured reflection must return a JSON object')
        return payload, content, response
