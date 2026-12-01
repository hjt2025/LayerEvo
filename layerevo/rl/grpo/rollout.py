"""Environment-agnostic multi-turn GRPO rollouts with masked observations."""

import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import uuid

from .environment import GRPOEnvironment


def continuation_ids(tokenizer, messages, observation, sampled_prefix, enable_thinking=False, tools=None):
    feedback = observation if isinstance(observation, list) else [{'role': 'user', 'content': observation}]
    updated = [*messages, *feedback]
    template = {'tools': tools} if tools else {}
    ids = tokenizer.apply_chat_template(updated, tokenize=True, add_generation_prompt=True,
                                        enable_thinking=enable_thinking, **template)
    ids = getattr(ids, 'input_ids', ids)
    if ids[:len(sampled_prefix)] != sampled_prefix:
        # Qwen removes the empty thinking prefill from historical assistant
        # messages when re-rendering a conversation. Never rewrite sampled
        # history: derive only the new user/assistant suffix from the template.
        marker = 'boundary_' + uuid.uuid4().hex
        probe = [{'role': 'user', 'content': 'task'}, {'role': 'assistant', 'content': marker}, *feedback]
        rendered = tokenizer.apply_chat_template(probe, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=enable_thinking, **template)
        if rendered.count(marker) != 1:
            raise ValueError('Cannot locate the assistant boundary in this chat template')
        suffix = tokenizer.encode(rendered.split(marker, 1)[1], add_special_tokens=False)
        if not suffix or suffix[0] != tokenizer.eos_token_id:
            raise ValueError('Unsupported assistant end token; refusing to rewrite sampled history')
        if sampled_prefix[-1] == tokenizer.eos_token_id:
            suffix = suffix[1:]
        return updated, suffix
    return updated, ids[len(sampled_prefix):]


class MultiTurnGRPORollout:
    def __init__(self, output, env_factory, max_context=8192, max_rounds=5, enable_thinking=False):
        if max_context < 2 or max_rounds < 1:
            raise ValueError('Positive action and context budgets are required')
        self.output = Path(output)
        self.max_context, self.max_rounds = max_context, max_rounds
        self.enable_thinking = enable_thinking
        self.env_factory = env_factory

    def __call__(self, prompts, policy):
        tokenizer = policy.tokenizer
        states = []
        try:
            for prompt in prompts:
                if not prompt or prompt[-1]['role'] != 'user':
                    raise ValueError('A rollout must start from task messages ending in a user message')
                initial = tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True,
                                                         enable_thinking=self.enable_thinking)
                initial = getattr(initial, 'input_ids', initial)
                if len(initial) >= self.max_context:
                    raise ValueError('Prompt exceeds rollout context; no silent truncation is allowed')
                environment: GRPOEnvironment = self.env_factory(prompt)
                states.append({'initial': initial, 'sequence': list(initial), 'messages': list(prompt),
                               'mask': [], 'environment': environment, 'id': uuid.uuid4().hex, 'done': False})
            for round_index in range(self.max_rounds):
                buckets = {}
                for state in states:
                    budget = min(policy.max_action_tokens, self.max_context - len(state['sequence']))
                    if not state['done'] and budget > 0:
                        buckets.setdefault(budget, []).append(state)
                if not buckets:
                    break
                for budget, active in buckets.items():
                    if hasattr(policy, 'generate_batch'):
                        generated = policy.generate_batch([s['sequence'] for s in active], max_new_tokens=budget)
                    else:
                        generated = [policy.generate(s['sequence'], max_new_tokens=budget) for s in active]
                    if len(generated) != len(active):
                        raise RuntimeError('Generation batch does not match active episodes')
                    for state, ids in zip(active, generated):
                        if not ids:
                            raise RuntimeError('Generation returned no tokens')
                        state['sequence'] += ids
                        state['mask'] += [1] * len(ids)
                        response = tokenizer.decode(ids, skip_special_tokens=True)
                        state['messages'].append({'role': 'assistant', 'content': response})
                        step = state['environment'].step(response)
                        state['done'] = step['done'] or round_index + 1 == self.max_rounds
                        if state['done'] or len(state['sequence']) >= self.max_context:
                            continue
                        messages, external = continuation_ids(tokenizer, state['messages'], step['observation'],
                                                              state['sequence'], self.enable_thinking)
                        if len(state['sequence']) + len(external) >= self.max_context:
                            state['done'] = True
                            continue
                        state['messages'] = messages
                        state['sequence'] += external
                        state['mask'] += [0] * len(external)
                self.output.parent.mkdir(parents=True, exist_ok=True)
                status = {'stage': 'sampling', 'round': round_index + 1, 'episodes': len(states),
                          'active': sum(not s['done'] for s in states),
                          'generated_tokens': sum(sum(s['mask']) for s in states)}
                status_path = self.output.parent / f'rollout_status_rank{os.environ.get("RANK", "0")}.json'
                temporary = status_path.with_suffix('.tmp')
                temporary.write_text(json.dumps(status) + '\n')
                temporary.replace(status_path)
            with ThreadPoolExecutor(max_workers=min(4, max(1, len(states)))) as pool:
                scores = list(pool.map(lambda state: state['environment'].score(), states))
            result = {key: [] for key in ['prompt_ids', 'completion_ids', 'env_mask', 'environment_reward', 'rollout_id']}
            result['logprobs'] = None
            self.output.mkdir(parents=True, exist_ok=True)
            for state, score in zip(states, scores):
                environment = state['environment']
                mask = state['mask']
                record = {'rollout_id': state['id'], 'task_id': getattr(environment, 'task_id', state['id']),
                          'policy_step': getattr(policy, 'version', None),
                          'conversation': getattr(environment, 'conversation', state['messages']), 'score': score,
                          'generated_tokens': sum(mask), 'external_tokens': len(mask) - sum(mask),
                          'environment_type': type(environment).__module__ + '.' + type(environment).__qualname__,
                          'thinking': self.enable_thinking,
                          'history_tokenization': 'preserve_sampled_ids; append masked template suffix only'}
                (self.output / f'{state["id"]}.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
                result['prompt_ids'].append(state['initial'])
                result['completion_ids'].append(state['sequence'][len(state['initial']):])
                result['env_mask'].append(mask)
                result['environment_reward'].append(score['reward'])
                result['rollout_id'].append(state['id'])
            return result
        finally:
            for state in states:
                state['environment'].close()


def environment_reward(completions, environment_reward, **kwargs):
    if len(completions) != len(environment_reward):
        raise ValueError('Rollout/reward count mismatch')
    if any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in environment_reward):
        raise ValueError('Invalid or missing environment reward')
    return environment_reward
