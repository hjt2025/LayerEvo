"""Async multi-turn environment rollout shared by VERL task adapters."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
import time
import uuid

from layerevo.l2.retrieval import append_case_context, retrieve_turn


def continuation_ids(tokenizer, messages, observation, sampled_prefix, enable_thinking=False, tools=None):
    """Derive exact token IDs for the next observation turn without rewriting sampled assistant history."""
    feedback = observation if isinstance(observation, list) else [{'role': 'user', 'content': observation}]
    updated = [*messages, *feedback]
    template = {'tools': tools} if tools else {}
    ids = tokenizer.apply_chat_template(
        updated,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
        **template,
    )
    ids = getattr(ids, 'input_ids', ids)
    if ids[: len(sampled_prefix)] != sampled_prefix:
        is_gemma_tool = (
            any(isinstance(m, dict) and m.get('role') == 'tool' for m in feedback)
            and '<|tool_response>' in tokenizer.get_vocab()
        )
        if is_gemma_tool:
            marker = 'boundary_' + uuid.uuid4().hex
            first_name = next(
                (m.get('name') or 'tool' for m in feedback if isinstance(m, dict) and m.get('role') == 'tool'),
                'tool',
            )
            probe = [
                {'role': 'user', 'content': 'task'},
                {
                    'role': 'assistant',
                    'content': '',
                    'tool_calls': [
                        {'id': 'c0', 'type': 'function', 'function': {'name': first_name, 'arguments': {'x': marker}}}
                    ],
                },
                *feedback,
            ]
            rendered = tokenizer.apply_chat_template(
                probe, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking, **template
            )
            if '<tool_call|>' not in rendered:
                raise ValueError('Cannot locate Gemma-4 tool_call boundary in chat template')
            after_call = rendered.split('<tool_call|>', 1)[1]
            suffix = tokenizer.encode(after_call, add_special_tokens=False)
            tr_id = tokenizer.convert_tokens_to_ids('<|tool_response>')
            tc_end_id = tokenizer.convert_tokens_to_ids('<tool_call|>')
            if sampled_prefix[-1] == tr_id and suffix and suffix[0] == tr_id:
                suffix = suffix[1:]
            elif sampled_prefix[-1] != tc_end_id and tc_end_id >= 0 and suffix and suffix[0] == tr_id:
                suffix = [tc_end_id, *suffix]
            return updated, suffix

        marker = 'boundary_' + uuid.uuid4().hex
        probe = [{'role': 'user', 'content': 'task'}, {'role': 'assistant', 'content': marker}, *feedback]
        rendered = tokenizer.apply_chat_template(
            probe, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking, **template
        )
        if rendered.count(marker) != 1:
            raise ValueError('Cannot locate the assistant boundary in this chat template')
        suffix = tokenizer.encode(rendered.split(marker, 1)[1], add_special_tokens=False)
        valid_end_ids = {tokenizer.eos_token_id}
        for tok_str in ('<turn|>', '<end_of_turn>', '<|eot_id|>'):
            tid = tokenizer.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid >= 0 and tid != getattr(tokenizer, 'unk_token_id', None):
                valid_end_ids.add(tid)
        if not suffix or suffix[0] not in valid_end_ids:
            raise ValueError('Unsupported assistant end token; refusing to rewrite sampled history')
        if sampled_prefix[-1] == suffix[0]:
            suffix = suffix[1:]
        return updated, suffix
    return updated, ids[len(sampled_prefix) :]


async def run_episode(
    messages,
    tokenizer,
    generate,
    environment_factory,
    output,
    max_context: int = 8192,
    max_action_tokens: int = 4096,
    max_rounds: int = 5,
    max_response_tokens: int = 8192,
    enable_thinking: bool = False,
    *,
    max_prompt_tokens: int | None = None,
    context_reserve_tokens: int = 0,
) -> dict:
    environment = await asyncio.to_thread(environment_factory, messages)
    if getattr(environment, 'segmented_rollout', False):
        from layerevo.l3.dynamic_episode import run_dynamic_episode

        return await run_dynamic_episode(
            messages, tokenizer, generate, environment, output, max_context, max_action_tokens, max_rounds
        )
    if getattr(environment, 'windowed_rollout', False):
        from layerevo.l3.windowed_episode import run_windowed_episode

        return await run_windowed_episode(
            messages, tokenizer, generate, environment, output, max_context, max_action_tokens, max_rounds
        )

    conversation = list(messages)
    identifier = uuid.uuid4().hex
    metrics = {'generate_sequences': 0.0, 'tool_calls': 0.0, 'compute_score': 0.0}
    rounds = 0
    versions = []
    termination_reason = 'max_rounds'
    try:
        retrievals = []
        previous_cases = ()

        async def append_cases(observation):
            nonlocal previous_cases
            state = environment.dynamic_case_state
            receipt = await asyncio.to_thread(
                retrieve_turn,
                state['_case_memory_index'],
                environment.task_id,
                environment.conversation,
                Path(output) / identifier / 'retrieval',
                state['_case_memory_index_sha256'],
            )
            cases = tuple(receipt['case_ids'])
            appended = bool(cases and cases != previous_cases)
            retrievals.append({'case_ids': list(cases), 'appended': appended, 'audit_path': receipt['audit_path']})
            previous_cases = cases
            return append_case_context(observation, receipt['context']) if appended else observation

        append_dynamic = getattr(environment, 'append_dynamic_cases', False)
        if append_dynamic:
            conversation[-1] = {**conversation[-1], 'content': await append_cases(conversation[-1]['content'])}
        tools = getattr(environment, 'tools', None)
        template = {'tools': tools} if tools else {}
        initial = tokenizer.apply_chat_template(
            conversation,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            **template,
        )
        initial = list(initial['input_ids'] if isinstance(initial, dict) else getattr(initial, 'input_ids', initial))
        context_limit = max_context - context_reserve_tokens
        if (
            not initial
            or len(initial) >= context_limit
            or (max_prompt_tokens is not None and len(initial) > max_prompt_tokens)
        ):
            raise ValueError('Prompt exceeds context; refusing silent truncation')
        sequence, mask, logprobs = list(initial), [], []
        for _ in range(max_rounds):
            budget = min(max_action_tokens, context_limit - len(sequence), max_response_tokens - len(mask))
            if budget <= 0:
                termination_reason = 'context_limit' if len(sequence) >= context_limit else 'response_limit'
                break
            started = time.monotonic()
            result = await generate(sequence, budget, identifier)
            extra = getattr(result, 'extra_fields', {})
            version = extra.get('global_steps')
            if version is not None:
                versions.append(int(version))
            metrics['generate_sequences'] += time.monotonic() - started
            ids = list(result.token_ids)
            probabilities = result.log_probs
            if not ids or len(ids) > budget or probabilities is None or len(probabilities) != len(ids):
                raise RuntimeError('Missing or invalid sampled tokens/log probabilities')
            if any(not math.isfinite(p) for p in probabilities):
                raise RuntimeError('Nonfinite rollout log probabilities')
            sequence.extend(ids)
            mask.extend([1] * len(ids))
            logprobs.extend(probabilities)
            observe = getattr(environment, 'observe_generation', None)
            if observe:
                observe(ids, budget, tokenizer.eos_token_id, getattr(result, 'stop_reason', None))
            response = tokenizer.decode(ids, skip_special_tokens=True)
            raw_response = tokenizer.decode(ids, skip_special_tokens=False) if tools else response
            step_input = raw_response if (tools and '<|tool_call>' in raw_response) else response
            conversation.append({'role': 'assistant', 'content': response})
            started = time.monotonic()
            step = await asyncio.to_thread(environment.step, step_input)
            metrics['tool_calls'] += time.monotonic() - started
            rounds += 1
            if step['done']:
                termination_reason = 'environment_done'
                break
            if rounds == max_rounds:
                break
            observation = await append_cases(step['observation']) if append_dynamic else step['observation']
            updated, suffix = continuation_ids(
                tokenizer, conversation, observation, sequence, enable_thinking, tools=tools
            )
            if (
                len(sequence) + len(suffix) >= context_limit
                or len(mask) + len(suffix) >= max_response_tokens
            ):
                termination_reason = (
                    'context_limit' if len(sequence) + len(suffix) >= context_limit else 'response_limit'
                )
                break
            conversation = updated
            sequence.extend(suffix)
            mask.extend([0] * len(suffix))
            logprobs.extend([0.0] * len(suffix))
        mark_truncated = getattr(environment, 'mark_truncated', None)
        if mark_truncated and termination_reason in {'context_limit', 'response_limit'}:
            mark_truncated(termination_reason)
        started = time.monotonic()
        score = await asyncio.to_thread(environment.score)
        metrics['compute_score'] += time.monotonic() - started
        reward = score.get('reward')
        if not isinstance(reward, (int, float)) or not math.isfinite(reward):
            raise RuntimeError('Missing or nonfinite environment reward')
        if append_dynamic and len(set(versions)) > 1:
            raise ValueError('Policy changed within an episode')
        record = {
            'rollout_id': identifier,
            'task_id': getattr(environment, 'task_id', identifier),
            'conversation': getattr(environment, 'conversation', conversation),
            'score': score,
            'generated_tokens': sum(mask),
            'external_tokens': len(mask) - sum(mask),
            'rounds': rounds,
            'thinking': enable_thinking,
            'metrics': metrics,
            'termination_reason': termination_reason,
            'limits': {
                'max_context': max_context,
                'max_response_tokens': max_response_tokens,
                'max_action_tokens': max_action_tokens,
                'max_rounds': max_rounds,
                'context_reserve_tokens': context_reserve_tokens,
            },
            'policy_steps': sorted(set(versions)),
            'history_tokenization': 'preserve_sampled_ids; append masked template suffix only',
        }
        if append_dynamic:
            record.update(l2_timing='dynamic_append', retrievals=retrievals)
        directory = Path(output)
        directory.mkdir(parents=True, exist_ok=True)
        temporary = directory / f'{identifier}.tmp'
        temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
        temporary.replace(directory / f'{identifier}.json')
        return {
            'prompt_ids': initial,
            'response_ids': sequence[len(initial) :],
            'response_mask': mask,
            'response_logprobs': logprobs,
            'reward_score': reward,
            'num_turns': rounds * 2,
            'metrics': metrics,
            'extra_fields': {
                'rollout_id': identifier,
                'episode_generated_tokens': sum(mask),
                'min_global_steps': min(versions) if versions else None,
                'max_global_steps': max(versions) if versions else None,
            },
        }
    finally:
        await asyncio.to_thread(environment.close)
