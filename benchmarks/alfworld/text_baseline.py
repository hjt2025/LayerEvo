"""ALFWorld system prompt, public observation renderer, and XML action parser."""

from __future__ import annotations

import hashlib
import json
import re

from benchmarks.alfworld.official import UPSTREAM
from benchmarks.alfworld.protocol import OBSERVATION_TEMPLATE
from layerevo.protocol import truncate_observation_text

INITIAL_SKILL = UPSTREAM / 'skillopt_initial.md'


def initial_skill() -> str:
    source = json.loads(INITIAL_SKILL.with_suffix('.source.json').read_text())
    if hashlib.sha256(INITIAL_SKILL.read_bytes()).hexdigest() != source['sha256']:
        raise ValueError('Vendored initial skill differs from its recorded upstream source')
    return INITIAL_SKILL.read_text().strip()


def system_prompt(include_initial_skill: bool = False) -> str:
    if not include_initial_skill:
        return (
            'You are an expert agent operating in the ALFWorld text environment. '
            'Each observation includes the current admissible commands. '
            'Choose exactly one of those commands for the next environment step. '
            'Do not invent environment feedback.\n\n'
            '**Output format**: Always output `<think>...</think>` for reasoning, '
            'then `<action>...</action>` for the chosen action.\n'
        )
    return (
        'You are an expert agent operating in the ALFWorld text environment. '
        'Each observation includes the current admissible commands. '
        'Choose exactly one of those commands for the next environment step. '
        'Use the output format below; do not invent environment feedback.\n\n'
        + initial_skill()
        + '\n'
    )


def public_observation(session, observation: str) -> str:
    commands = getattr(session, 'admissible_commands', [])
    initial = getattr(session, 'initial_obs', '')
    task = initial.split('Your task is to:', 1)[-1].strip() if 'Your task is to:' in initial else ''
    reminder = f'Your task is to: {task}\n' if task and 'Your task is to:' not in observation else ''
    rendered = OBSERVATION_TEMPLATE.format(
        task_reminder=reminder,
        observation=observation,
        commands='\n'.join(commands),
    )
    return truncate_observation_text(rendered)


def extract_action(raw: str, xml_only: bool = False) -> str:
    """Extract the single XML <action> command without rewriting entity spelling."""
    text = (raw or '').strip().replace('\r\n', '\n').replace('\r', '\n')
    lines = text.splitlines()
    if len(lines) >= 3 and lines[0] in ('```', '```text', '```plaintext') and lines[-1] == '```':
        text = '\n'.join(lines[1:-1]).strip()
    tagged = re.findall(r'<action>(.*?)</action>', text, flags=re.DOTALL | re.IGNORECASE)
    if tagged:
        complete = len(tagged) == text.lower().count('<action>') == text.lower().count('</action>') == 1
        return tagged[0].strip() if complete and '\n' not in tagged[0].strip() else ''
    if '<action' in text.lower() or '</action>' in text.lower():
        return ''
    if xml_only:
        return ''
    actions = re.findall(r'^[ \t]*Action:[ \t]*([^\r\n]+)$', text, flags=re.MULTILINE | re.IGNORECASE)
    if len(actions) == 1:
        action = actions[0].strip()
        return action[1:-1].strip() if action.startswith('`') and action.endswith('`') else action
    if not actions and '\n' not in text:
        if re.match(r'^(?:Thought|Observation|Action):', text, flags=re.IGNORECASE):
            return ''
        return text[1:-1].strip() if text.startswith('`') and text.endswith('`') else text
    return ''
