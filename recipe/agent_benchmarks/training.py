"""Supervise complete successful tool trajectories with their original schemas."""

import hashlib
import json
from pathlib import Path


def template_messages(raw):
    messages = json.loads(json.dumps(raw))
    for message in messages:
        for call in message.get('tool_calls', []):
            if isinstance(call['function']['arguments'], str):
                call['function']['arguments'] = json.loads(call['function']['arguments'])
    return messages


def encode_step(tokenizer, record, max_length=8192):
    messages = template_messages(record['messages'])
    if not messages or messages[-1]['role'] != 'assistant':
        raise ValueError('A supervised action must end in an assistant completion')
    kwargs = {'tools': record.get('tools') or None, 'tokenize': True,
              'return_dict': False, 'enable_thinking': False}
    prefix = tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True, **kwargs)
    complete = tokenizer.apply_chat_template(messages, add_generation_prompt=False, **kwargs)
    if complete[:len(prefix)] != prefix:
        raise ValueError('Tool trajectory template differs from the actual inference prefix')
    if len(complete) > max_length:
        return None
    labels = [-100] * len(prefix) + complete[len(prefix):]
    if not any(value != -100 for value in labels):
        raise ValueError('Tool action has no supervised completion tokens')
    return complete, labels


def collect_examples(phases, tokenizer, max_length=8192):
    examples, seen, report = [], set(), {'successful_episodes': 0, 'retained_episodes': 0,
                                       'excluded_episodes': [], 'unique_actions': 0}
    for phase in phases:
        config = json.loads((Path(phase) / 'run_config.json').read_text())
        if config['split'] != 'train':
            raise ValueError('Held-out phases must never supply SFT data')
        allowed = set(config['ids'])
        for result in sorted(Path(phase).glob('tasks/*/result.json')):
            outcome = json.loads(result.read_text())
            key = outcome.get('uid', outcome.get('task_id'))
            if outcome.get('split') != 'train' or key not in allowed:
                raise ValueError('SFT episode is outside the evolution partition')
            if not outcome['passed'] or outcome['exit_reason'] == 'error':
                continue
            report['successful_episodes'] += 1
            calls = [json.loads(p.read_text()) for p in sorted((result.parent / 'calls').glob('*.json'))]
            if not calls or any(row.get('finish_reason') == 'length' for row in calls):
                report['excluded_episodes'].append({'task_id': key, 'reason': 'missing_or_truncated_actions'})
                continue
            try:
                overlength = any(encode_step(tokenizer, row, max_length) is None for row in calls)
            except ValueError as error:
                report['excluded_episodes'].append({'task_id': key, 'reason': str(error)})
                continue
            if overlength:
                report['excluded_episodes'].append({'task_id': key, 'reason': 'whole_episode_excluded_overlength'})
                continue
            report['retained_episodes'] += 1
            for index, row in enumerate(calls):
                digest = hashlib.sha256(json.dumps({'messages': row['messages'], 'tools': row['tools']},
                                                  sort_keys=True).encode()).hexdigest()
                if digest not in seen:
                    seen.add(digest)
                    examples.append({**row, 'task_id': f'{key}:action{index}:{digest[:10]}'})
    report['unique_actions'] = len(examples)
    return examples, report
