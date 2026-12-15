"""Bind the common LayerEvo environment contract to verl's asynchronous rollout."""

import importlib
import json
from pathlib import Path

from omegaconf import OmegaConf
from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput

from recipe.verl.episode import run_episode


class LayerEvoAgentLoop(AgentLoopBase):
    def __init__(self, *args, adapter_module, environment_config, **kwargs):
        super().__init__(*args, **kwargs)
        self.adapter = importlib.import_module(adapter_module)
        self.environment_config = OmegaConf.to_container(environment_config, resolve=True)
        if set(self.environment_config) == {'literal_json_path'}:
            self.environment_config = json.loads(Path(self.environment_config['literal_json_path']).read_text())

    async def run(self, sampling_params, priority=0, **kwargs):
        settings = self.environment_config
        episode_settings = dict(settings)
        if isinstance(kwargs.get('extra_info'), dict) and kwargs['extra_info'].get('task_id'):
            episode_settings['task_id'] = kwargs['extra_info']['task_id']
        if settings.get('rollout_replay_manifest'):
            from recipe.verl.native_segments import replay_output,action_outputs
            return action_outputs(replay_output(settings,episode_settings['task_id'],
                                  kwargs['session_id'],kwargs['global_steps']))

        async def generate(ids, budget, request_id):
            params = dict(sampling_params)
            params.pop('max_new_tokens', None)
            params.update(settings.get('sampling', {}))
            params.update(max_tokens=budget, logprobs=True)
            return await self.server_manager.generate(request_id=request_id, prompt_ids=ids,
                                                      sampling_params=params, priority=int(priority))

        messages = list(kwargs['raw_prompt'])
        is_multimodal = any(isinstance(m.get('content'), list) for m in messages)
        if is_multimodal:
            from uuid import uuid4
            multi_modal_data = await self.process_multi_modal_info(messages)
            images = multi_modal_data.get('images')
            self._assert_mm_supported(bool(multi_modal_data))
            mm_inputs = {}
            prompt_ids = await self.ct_build_initial_tokens(
                messages, images=images, mm_inputs_out=mm_inputs,
            )
            params = dict(sampling_params)
            params.pop('max_new_tokens', None)
            params.update(settings.get('sampling', {}))
            budget = min(int(settings['max_action_tokens']), int(self.rollout_config.response_length))
            params.update(max_tokens=budget, logprobs=True)
            request_id = uuid4().hex
            output = await self.server_manager.generate(
                request_id=request_id,
                prompt_ids=prompt_ids,
                sampling_params=params,
                image_data=images,
                priority=int(priority),
            )
            env = self.adapter.create_environment(messages, episode_settings)
            if hasattr(env, 'observe_generation'):
                env.observe_generation(
                    output.token_ids, budget, self.tokenizer.eos_token_id,
                    getattr(output, 'stop_reason', None),
                )
            response_text = self.tokenizer.decode(output.token_ids, skip_special_tokens=True)
            env.step(response_text)
            verdict = env.score()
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

        result = await run_episode(
            messages, self.tokenizer, generate,
            lambda messages: self.adapter.create_environment(messages, episode_settings),
            settings['rollout_output'], max_context=settings['max_context'],
            max_action_tokens=settings['max_action_tokens'], max_rounds=settings['max_rounds'],
            max_response_tokens=self.rollout_config.response_length,
            enable_thinking=self.apply_chat_template_kwargs.get('enable_thinking', False),
        )
        if 'action_segments' in result['extra_fields']:
            if not self.config.trainer.use_v1:
                raise ValueError('Dynamic action outputs require the native VERL V1 trainer')
            from recipe.verl.native_segments import action_outputs
            return action_outputs(result)
        return AgentLoopOutput(**result)
