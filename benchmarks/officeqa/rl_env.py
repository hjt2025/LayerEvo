"""Tool-call parser for OfficeQA VERL GRPO rollouts."""

from __future__ import annotations

import json
import re


def parse_call(raw: str, tools: list[dict]) -> dict:
    if raw.lstrip().startswith('{'):
        return json.loads(raw)
    function = re.fullmatch(r'\s*<function=([^>]+)>\s*(.*?)\s*</function>\s*', raw, re.S)
    if not function:
        raise ValueError('Expected native Qwen function-call XML')
    name, body = function.groups()
    schemas = {tool['function']['name']: tool['function']['parameters'] for tool in tools}
    properties = schemas.get(name, {}).get('properties', {})
    parameters = re.findall(r'<parameter=([^>]+)>(.*?)</parameter>', body, re.S)
    if re.sub(r'<parameter=[^>]+>.*?</parameter>', '', body, flags=re.S).strip():
        raise ValueError('Malformed parameter XML')
    arguments = {}
    for key, value in parameters:
        if key in arguments:
            raise ValueError('Duplicate function parameter')
        value = value.strip()
        arguments[key] = value if properties.get(key, {}).get('type') == 'string' else json.loads(value)
    return {'name': name, 'arguments': arguments}
