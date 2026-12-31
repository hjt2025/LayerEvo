"""On-policy terminal-decision updates with the actor's actual bounded history."""

import asyncio
import json
import math
from pathlib import Path
import time
import uuid


def actor_context(conversation, tokenizer, turns, limit):
    anchors = conversation[:2]
    groups = [conversation[i:i + 2] for i in range(2, len(conversation), 2)]
    groups = groups[-turns:] if turns else groups
    while True:
        selected = anchors + [message for group in groups for message in group]
        encoded = tokenizer.apply_chat_template(selected, tokenize=True, add_generation_prompt=True,
                                                enable_thinking=False, return_dict=False)
        if hasattr(encoded, 'input_ids'):
            encoded = encoded.input_ids
        elif isinstance(encoded, dict):
            encoded = encoded['input_ids']
        ids = list(encoded)
        if any(type(token) is not int for token in ids):
            raise TypeError('Actor context must contain integer token IDs')
        if len(ids) <= limit:
            return selected, ids
        if not groups:
            raise ValueError('Task anchors exceed actor context')
        groups.pop(0)


async def run_windowed_episode(messages, tokenizer, generate, environment, output,
                               max_context, max_action_tokens, max_rounds):
    conversation = list(messages)
    identifier = uuid.uuid4().hex
    metrics = {'generate_sequences': 0., 'tool_calls': 0., 'compute_score': 0.}
    versions = []
    generated = 0
    rounds = 0
    final_prompt = final_ids = final_probs = None
    try:
        for _ in range(max_rounds):
            _, prompt = actor_context(conversation, tokenizer, environment.rollout_history_turns,
                                      min(28160, max_context - max_action_tokens - 512))
            budget = min(max_action_tokens, 24576 - generated)
            if budget <= 0:
                break
            started = time.monotonic()
            response = await generate(prompt, budget, identifier)
            metrics['generate_sequences'] += time.monotonic() - started
            ids, probs = list(response.token_ids), response.log_probs
            if not ids or len(ids) > budget or probs is None or len(probs) != len(ids) or any(not math.isfinite(x) for x in probs):
                raise RuntimeError('Invalid sampled tokens/log probabilities')
            generated += len(ids)
            version = getattr(response, 'extra_fields', {}).get('global_steps')
            if version is not None:
                versions.append(int(version))
            environment.observe_generation(ids, budget, tokenizer.eos_token_id, getattr(response, 'stop_reason', None))
            text = tokenizer.decode(ids, skip_special_tokens=True)
            started = time.monotonic()
            step = await asyncio.to_thread(environment.step, text)
            metrics['tool_calls'] += time.monotonic() - started
            conversation += [{'role': 'assistant', 'content': text}, {'role': 'user', 'content': step['observation']}]
            rounds += 1
            final_prompt, final_ids, final_probs = prompt, ids, list(probs)
            if step['done']:
                break
        if final_prompt is None:
            raise RuntimeError('No sampled decision in windowed rollout')
        started = time.monotonic()
        score = await asyncio.to_thread(environment.score)
        metrics['compute_score'] += time.monotonic() - started
        reward = score.get('reward')
        if not isinstance(reward, (float, int)) or not math.isfinite(reward):
            raise RuntimeError('Invalid terminal reward')
        record = {'rollout_id': identifier, 'task_id': environment.task_id, 'conversation': environment.conversation,
                  'score': score, 'rounds': rounds, 'generated_tokens': generated,
                  'supervised_tokens': len(final_ids), 'history_turns': environment.rollout_history_turns,
                  'objective': 'terminal decision only; exact actor context and sampled logprobs', 'metrics': metrics}
        directory = Path(output)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f'{identifier}.json').write_text(json.dumps(record) + '\n')
        return {'prompt_ids': final_prompt, 'response_ids': final_ids,
                'response_mask': [1] * len(final_ids), 'response_logprobs': final_probs,
                'reward_score': reward, 'num_turns': rounds * 2, 'metrics': metrics,
                'extra_fields': {'rollout_id': identifier, 'min_global_steps': min(versions) if versions else None,
                                 'max_global_steps': max(versions) if versions else None}}
    finally:
        await asyncio.to_thread(environment.close)
