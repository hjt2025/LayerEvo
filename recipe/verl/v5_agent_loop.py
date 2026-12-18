"""VERL V1 AgentLoop for LayerEvo v5 (clean sampling, dynamic L2 + tools, 32K fitting, multimodal)."""

import asyncio
import json
import math
from pathlib import Path
import re
import time
import uuid

try:
    from omegaconf import OmegaConf
    from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput
except ModuleNotFoundError:  # Allows importing pure helpers outside the VERL worker venv.
    OmegaConf = None
    AgentLoopBase = object
    AgentLoopOutput = None

from recipe.verl.dynamic_episode import trajectory_output
from recipe.verl.episode import run_episode


def clean_v5_sampling_params(sampling_params, settings_sampling=None):
    """Strip presence_penalty=2.0 and top_k=40 for v5 VERL/vLLM rollouts."""
    params = dict(sampling_params or {})
    params.pop('max_new_tokens', None)
    if settings_sampling:
        params.update(settings_sampling)
    params['temperature'] = 1.0
    params['top_p'] = 1.0
    params['presence_penalty'] = 0.0
    params['top_k'] = -1
    return params


def _compact_table_lines(text):
    return ''.join(
        re.sub(r'(?<!\\)[ \t]*\|[ \t]*', '|', line)
        if line.strip().startswith('|') and line.strip().endswith('|')
        else line
        for line in text.splitlines(keepends=True)
    )


def _compact_context_tables(messages):
    result = []
    for msg in messages:
        content = msg.get('content')
        compacted = content
        if isinstance(content, str) and msg.get('role') == 'tool':
            compacted = _compact_table_lines(content)
        elif isinstance(content, str) and msg.get('role') == 'user':
            marker = '## Oracle Parsed Pages\n'
            start = content.find(marker)
            if start >= 0:
                start += len(marker)
                end = content.find('\n\n## Candidate Files', start)
                if end < 0:
                    end = len(content)
                compacted = content[:start] + _compact_table_lines(content[start:end]) + content[end:]
        result.append({**msg, 'content': compacted} if compacted != content else msg)
    return result


def v5_context_ids(tokenizer, messages, retrieval, context_limit, output_limit, *,
                   tools=None, reserve=512, enable_thinking=False):
    """Build exact v5 prompt token IDs with dynamic L2 injection and 32K context fitting."""
    from layerevo.evolution.case_memory import inject_current_cases
    from recipe.agent_benchmarks.training import template_messages

    selected = list(messages)
    anchor_len = 2 if (selected and selected[0].get('role') == 'system') else 1
    kwargs = {'tools': tools} if tools else {}

    def encode(msgs):
        ids = tokenizer.apply_chat_template(
            template_messages(msgs) if tools else msgs,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            return_dict=False,
            **kwargs,
        )
        if isinstance(ids, dict):
            ids = ids['input_ids']
        elif hasattr(ids, 'input_ids'):
            ids = ids.input_ids
        return list(ids)

    while True:
        visible = inject_current_cases(selected, retrieval['context'])
        ids = encode(visible)
        if len(ids) + output_limit + reserve <= context_limit:
            return ids, visible, output_limit
        # Drop the oldest assistant+feedback block after the anchor prefix.
        if len(selected) > anchor_len + 2:
            next_asst = next(
                (i for i in range(anchor_len + 1, len(selected)) if selected[i].get('role') == 'assistant'),
                None,
            )
            if next_asst is not None and next_asst > anchor_len:
                del selected[anchor_len:next_asst]
                continue
            del selected[anchor_len:anchor_len + 2]
            continue
        # Only anchor + latest exchange remain; compact markdown tables if possible.
        compacted = _compact_context_tables(selected)
        if compacted != selected:
            selected = compacted
            continue
        remaining = context_limit - len(ids) - reserve
        if remaining >= 256:
            return ids, visible, min(output_limit, remaining)
        raise ValueError(
            f'v5 context exceeds {context_limit}-token budget even after history pruning (prompt_tokens={len(ids)})'
        )


async def run_v5_dynamic_episode(messages, tokenizer, generate, environment, output,
                                 max_context, max_action_tokens, max_rounds, *, enable_thinking=False):
    """Run one dynamic-L2 multi-turn episode with exact per-action token/logprob capture."""
    from recipe.agent_benchmarks.case_retrieval import retrieve_turn

    identifier = uuid.uuid4().hex
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=True)
    conversation = list(messages)
    segments = []
    versions = []
    metrics = {'generate_sequences': 0.0, 'tool_calls': 0.0, 'compute_score': 0.0}
    state = environment.dynamic_case_state
    tools = getattr(environment, 'tools', None)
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
            prompt, visible, turn_budget = v5_context_ids(
                tokenizer,
                conversation,
                retrieval,
                max_context,
                max_action_tokens,
                tools=tools,
                enable_thinking=enable_thinking,
            )
            started = time.monotonic()
            result = await generate(prompt, turn_budget, identifier)
            metrics['generate_sequences'] += time.monotonic() - started
            ids = list(result.token_ids)
            probs = result.log_probs
            if (not ids or len(ids) > turn_budget or probs is None or len(ids) != len(probs)
                    or any(not math.isfinite(x) for x in probs)):
                raise ValueError('Missing sampled action IDs or behavior logprobs')
            version = getattr(result, 'extra_fields', {}).get('global_steps')
            if version is not None:
                versions.append(int(version))
            environment.observe_generation(
                ids, turn_budget, tokenizer.eos_token_id, getattr(result, 'stop_reason', None)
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
            obs = step['observation']
            if isinstance(obs, list):
                conversation.append({'role': 'assistant', 'content': text})
                conversation.extend(obs)
            else:
                conversation.extend([
                    {'role': 'assistant', 'content': text},
                    {'role': 'user', 'content': obs},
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
            'l2_min_semantic': state.get('l2_min_semantic', 0.6),
            'loss_scope': 'v5 episode-equal normalized action tokens; zero-advantage groups filtered',
        }
        (directory / f'{identifier}.json').write_text(json.dumps(record, ensure_ascii=False) + '\n')
        return trajectory_output(record, metrics)
    finally:
        await asyncio.to_thread(environment.close)


class LayerEvoV5AgentLoop(AgentLoopBase):
    """Unified VERL V1 AgentLoop for all six v5 benchmarks."""

    def __init__(self, *args, adapter_module, environment_config, **kwargs):
        super().__init__(*args, **kwargs)
        import importlib

        self.adapter = importlib.import_module(adapter_module)
        self.environment_config = OmegaConf.to_container(environment_config, resolve=True)
        if set(self.environment_config) == {'literal_json_path'}:
            self.environment_config = json.loads(
                Path(self.environment_config['literal_json_path']).read_text()
            )

    async def run(self, sampling_params, priority=0, **kwargs):
        settings = self.environment_config
        episode_settings = dict(settings)
        if isinstance(kwargs.get('extra_info'), dict) and kwargs['extra_info'].get('task_id'):
            episode_settings['task_id'] = kwargs['extra_info']['task_id']

        async def generate(ids, budget, request_id):
            params = clean_v5_sampling_params(sampling_params, settings.get('sampling'))
            params.update(max_tokens=budget, logprobs=True)
            return await self.server_manager.generate(
                request_id=request_id,
                prompt_ids=ids,
                sampling_params=params,
                priority=int(priority),
            )

        messages = list(kwargs['raw_prompt'])
        is_multimodal = any(isinstance(m.get('content'), list) for m in messages)
        if is_multimodal:
            multi_modal_data = await self.process_multi_modal_info(messages)
            images = multi_modal_data.get('images')
            self._assert_mm_supported(bool(multi_modal_data))
            mm_inputs = {}
            prompt_ids = await self.ct_build_initial_tokens(
                messages, images=images, mm_inputs_out=mm_inputs
            )
            params = clean_v5_sampling_params(sampling_params, settings.get('sampling'))
            budget = min(int(settings['max_action_tokens']), int(self.rollout_config.response_length))
            params.update(max_tokens=budget, logprobs=True)
            output = await self.server_manager.generate(
                request_id=uuid.uuid4().hex,
                prompt_ids=prompt_ids,
                sampling_params=params,
                image_data=images,
                priority=int(priority),
            )
            env = self.adapter.create_environment(messages, episode_settings)
            try:
                if hasattr(env, 'observe_generation'):
                    env.observe_generation(
                        output.token_ids, budget, self.tokenizer.eos_token_id,
                        getattr(output, 'stop_reason', None),
                    )
                response_text = self.tokenizer.decode(output.token_ids, skip_special_tokens=True)
                env.step(response_text)
                verdict = env.score()
            finally:
                env.close()
            merge_result, response_mask, response_logprobs = await self.ct_merge_assistant_token(
                prompt_ids,
                output.token_ids,
                [],
                [] if output.log_probs else None,
                assistant_logprobs=output.log_probs if output.log_probs else None,
            )
            response_ids = merge_result.token_ids[-len(response_mask):] if response_mask else []
            prompt_ids = merge_result.token_ids[:len(merge_result.token_ids) - len(response_mask)]
            resp_len = int(self.rollout_config.response_length)
            out_extra = dict(getattr(output, 'extra_fields', None) or {})
            version = out_extra.get('global_steps')
            step_val = int(version) if version is not None else 0
            extra_fields = {
                **out_extra,
                'turn_scores': [],
                'tool_rewards': [],
                'min_global_steps': step_val,
                'max_global_steps': step_val,
            }
            return AgentLoopOutput(
                prompt_ids=prompt_ids,
                response_ids=response_ids[:resp_len],
                response_mask=response_mask[:resp_len],
                response_logprobs=response_logprobs[:resp_len] if response_logprobs else None,
                multi_modal_data=multi_modal_data,
                reward_score=float(verdict['reward']),
                num_turns=2,
                metrics={},
                extra_fields=extra_fields,
            )

        environment = await asyncio.to_thread(self.adapter.create_environment, messages, episode_settings)
        if getattr(environment, 'segmented_rollout', False):
            if not self.config.trainer.use_v1:
                environment.close()
                raise ValueError('v5 dynamic multi-turn requires native VERL V1 trainer')
            from recipe.verl.native_segments import action_outputs

            result = await run_v5_dynamic_episode(
                messages,
                self.tokenizer,
                generate,
                environment,
                settings['rollout_output'],
                max_context=settings['max_context'],
                max_action_tokens=settings['max_action_tokens'],
                max_rounds=settings['max_rounds'],
                enable_thinking=False,
            )
            return action_outputs(result)

        result = await run_episode(
            messages,
            self.tokenizer,
            generate,
            lambda _msgs: environment,
            settings['rollout_output'],
            max_context=settings['max_context'],
            max_action_tokens=settings['max_action_tokens'],
            max_rounds=settings['max_rounds'],
            max_response_tokens=self.rollout_config.response_length,
            enable_thinking=False,
        )
        return AgentLoopOutput(**result)
