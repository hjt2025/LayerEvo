"""vLLM multi-turn episodes with online per-turn dynamic retrieval."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
import time
import uuid

from layerevo.l2.case_memory import inject_current_cases
from layerevo.l2.retrieval import retrieve_turn


def context_ids(tokenizer, messages: list[dict], retrieval: dict, context_limit: int, output_limit: int):
    selected = list(messages)
    while True:
        visible = inject_current_cases(selected, retrieval['context'])
        ids = tokenizer.apply_chat_template(
            visible,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
        if isinstance(ids, dict):
            ids = ids['input_ids']
        elif hasattr(ids, 'input_ids'):
            ids = ids.input_ids
        ids = list(ids)
        if len(ids) + output_limit + 64 <= context_limit:
            return ids, visible
        if len(selected) <= 4:
            raise ValueError('Task/skill/current cases exceed context; never truncate anchors')
        selected = selected[:2] + selected[4:]


def trajectory_output(record: dict, metrics: dict | None = None) -> dict:
    segments = record['segments']
    versions = record['policy_steps']
    return {
        'prompt_ids': segments[0]['prompt_ids'],
        'response_ids': [token for s in segments for token in s['response_ids']],
        'response_mask': [1] * record['generated_tokens'],
        'response_logprobs': [p for s in segments for p in s['response_logprobs']],
        'reward_score': record['score']['reward'],
        'num_turns': len(segments) * 2,
        'metrics': metrics or {'generate_sequences': 0.0, 'tool_calls': 0.0, 'compute_score': 0.0},
        'extra_fields': {
            'action_segments': segments,
            'rollout_id': record['rollout_id'],
            'min_global_steps': min(versions) if versions else None,
            'max_global_steps': max(versions) if versions else None,
        },
    }


async def run_dynamic_episode(
    messages,
    tokenizer,
    generate,
    environment,
    output,
    max_context: int,
    max_action_tokens: int,
    max_rounds: int,
) -> dict:
    identifier = uuid.uuid4().hex
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=True)
    conversation = list(messages)
    segments = []
    versions = []
    metrics = {'generate_sequences': 0.0, 'tool_calls': 0.0, 'compute_score': 0.0}
    state = environment.dynamic_case_state
    try:
        for turn in range(1, max_rounds + 1):
            retrieval = await asyncio.to_thread(
                retrieve_turn,
                state['_case_memory_index'],
                environment.task_id,
                conversation,
                directory / identifier / 'retrieval',
                state['_case_memory_index_sha256'],
            )
            prompt, visible = context_ids(tokenizer, conversation, retrieval, max_context, max_action_tokens)
            started = time.monotonic()
            result = await generate(prompt, max_action_tokens, identifier)
            metrics['generate_sequences'] += time.monotonic() - started
            ids = list(result.token_ids)
            probs = result.log_probs
            if (
                not ids
                or len(ids) > max_action_tokens
                or probs is None
                or len(ids) != len(probs)
                or any(not math.isfinite(x) for x in probs)
            ):
                raise ValueError('Missing sampled action IDs or behavior logprobs')
            version = getattr(result, 'extra_fields', {}).get('global_steps')
            if version is not None:
                versions.append(int(version))
            environment.observe_generation(
                ids, max_action_tokens, tokenizer.eos_token_id, getattr(result, 'stop_reason', None)
            )
            text = tokenizer.decode(ids, skip_special_tokens=True)
            started = time.monotonic()
            step = await asyncio.to_thread(environment.step, text)
            metrics['tool_calls'] += time.monotonic() - started
            segments.append({
                'turn': turn,
                'prompt_ids': prompt,
                'response_ids': ids,
                'response_logprobs': list(probs),
                'case_ids': retrieval['case_ids'],
                'retrieval_audit': retrieval['audit_path'],
                'visible_messages': visible,
            })
            conversation.extend([
                {'role': 'assistant', 'content': text},
                {'role': 'user', 'content': step['observation']},
            ])
            if step['done']:
                break
        if len(set(versions)) > 1:
            raise ValueError('Policy changed within an episode')
        started = time.monotonic()
        score = await asyncio.to_thread(environment.score)
        metrics['compute_score'] += time.monotonic() - started
        reward = score['reward']
        if not isinstance(reward, (float, int)) or not math.isfinite(reward):
            raise ValueError('Invalid episode reward')
        record = {
            'rollout_id': identifier,
            'task_id': environment.task_id,
            'conversation': conversation,
            'score': score,
            'segments': segments,
            'generated_tokens': sum(len(s['response_ids']) for s in segments),
            'rounds': len(segments),
            'policy_steps': sorted(set(versions)),
            'l2_timing': 'dynamic',
            'loss_scope': 'all action tokens on their exact sampled contexts',
        }
        (directory / f'{identifier}.json').write_text(json.dumps(record, ensure_ascii=False) + '\n')
        return trajectory_output(record, metrics)
    finally:
        await asyncio.to_thread(environment.close)
