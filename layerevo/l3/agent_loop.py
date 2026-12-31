"""VERL V1 AgentLoop for LayerEvo with dynamic L2 retrieval, context fitting, and multimodal input."""

from __future__ import annotations

import importlib
import json
import math
from pathlib import Path
import uuid

try:
    from omegaconf import OmegaConf
    from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput
except ModuleNotFoundError:  # Allows importing pure helpers outside the VERL worker environment.
    OmegaConf = None
    AgentLoopBase = object
    AgentLoopOutput = None

from layerevo.l3.episode import run_episode


def resolve_sampling_params(sampling_params: dict | None, settings_sampling: dict | None = None) -> dict:
    """Resolve clean default or active protocol sampling params for VERL/vLLM rollouts."""
    params = dict(sampling_params or {})
    params.pop('max_new_tokens', None)
    cfg = dict(settings_sampling or {})
    if cfg.get('protocol_name'):
        send_seed = bool(cfg.get('send_seed', True))
        params['temperature'] = float(cfg.get('temperature', 1.0))
        params['top_p'] = float(cfg.get('top_p', 1.0))
        params['top_k'] = int(cfg.get('top_k', 40))
        params['min_p'] = float(cfg.get('min_p', 0.0))
        params['presence_penalty'] = float(cfg.get('presence_penalty', 2.0))
        params['repetition_penalty'] = float(cfg.get('repetition_penalty', 1.0))
        if cfg.get('stop'):
            params['stop'] = list(cfg['stop'])
        if not send_seed:
            params.pop('seed', None)
        return params
    if cfg:
        params.update(cfg)
    params['temperature'] = 1.0
    params['top_p'] = 1.0
    params['presence_penalty'] = 0.0
    params['top_k'] = -1
    return params


class LayerEvoAgentLoop(AgentLoopBase):
    """Unified VERL V1 AgentLoop for all six LayerEvo benchmarks."""

    def __init__(self, *args, adapter_module, environment_config, **kwargs):
        super().__init__(*args, **kwargs)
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
            params = resolve_sampling_params(sampling_params, settings.get('sampling'))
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
            if not images:
                raise ValueError('Multimodal rollout is missing its input image')
            self._assert_mm_supported(bool(multi_modal_data))
            prompt_ids = await self.ct_build_initial_tokens(messages, images=images)
            params = resolve_sampling_params(sampling_params, settings.get('sampling'))
            budget = min(
                int(settings['max_action_tokens']),
                int(self.rollout_config.response_length),
                int(settings['max_context']) - settings['context_reserve_tokens'] - len(prompt_ids),
            )
            if budget <= 0:
                raise ValueError('Multimodal prompt leaves no room for a response')
            if len(prompt_ids) > int(self.rollout_config.prompt_length):
                raise ValueError('Multimodal prompt exceeds the VERL prompt budget')
            params.update(max_tokens=budget, logprobs=True)
            output = await self.server_manager.generate(
                request_id=uuid.uuid4().hex,
                prompt_ids=prompt_ids,
                sampling_params=params,
                image_data=images,
                priority=int(priority),
            )
            if (
                not output.token_ids
                or len(output.token_ids) > budget
                or output.log_probs is None
                or len(output.log_probs) != len(output.token_ids)
                or not all(math.isfinite(p) for p in output.log_probs)
            ):
                raise ValueError('Missing or invalid sampled multimodal tokens and logprobs')
            env = self.adapter.create_environment(messages, episode_settings)
            try:
                if hasattr(env, 'observe_generation'):
                    env.observe_generation(
                        output.token_ids,
                        budget,
                        self.tokenizer.eos_token_id,
                        getattr(output, 'stop_reason', None),
                    )
                response_text = self.tokenizer.decode(output.token_ids, skip_special_tokens=True)
                env.step(response_text)
                verdict = env.score()
            finally:
                env.close()
            out_extra = dict(getattr(output, 'extra_fields', None) or {})
            version = out_extra.get('global_steps')
            step_val = int(version) if version is not None else 0
            extra_fields = {
                **out_extra,
                'turn_scores': [],
                'tool_rewards': [],
                'episode_generated_tokens': len(output.token_ids),
                'min_global_steps': step_val,
                'max_global_steps': step_val,
            }
            return AgentLoopOutput(
                prompt_ids=prompt_ids,
                response_ids=output.token_ids,
                response_mask=[1] * len(output.token_ids),
                response_logprobs=output.log_probs,
                multi_modal_data=multi_modal_data,
                reward_score=float(verdict['reward']),
                num_turns=2,
                metrics={},
                extra_fields=extra_fields,
            )

        result = await run_episode(
            messages,
            self.tokenizer,
            generate,
            lambda prompt: self.adapter.create_environment(prompt, episode_settings),
            settings['rollout_output'],
            max_context=settings['max_context'],
            max_action_tokens=settings['max_action_tokens'],
            max_rounds=settings['max_rounds'],
            max_response_tokens=self.rollout_config.response_length,
            enable_thinking=False,
            max_prompt_tokens=self.rollout_config.prompt_length,
            context_reserve_tokens=settings['context_reserve_tokens'],
        )
        return AgentLoopOutput(**result)
