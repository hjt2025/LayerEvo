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

        async def generate(ids, budget, request_id):
            params = dict(sampling_params)
            params.pop('max_new_tokens', None)
            params.update(settings.get('sampling', {}))
            params.update(max_tokens=budget, logprobs=True)
            return await self.server_manager.generate(request_id=request_id, prompt_ids=ids,
                                                      sampling_params=params, priority=int(priority))

        result = await run_episode(
            list(kwargs['raw_prompt']), self.tokenizer, generate,
            lambda messages: self.adapter.create_environment(messages, episode_settings),
            settings['rollout_output'], max_context=settings['max_context'],
            max_action_tokens=settings['max_action_tokens'], max_rounds=settings['max_rounds'],
            max_response_tokens=self.rollout_config.response_length,
            enable_thinking=self.apply_chat_template_kwargs.get('enable_thinking', False),
        )
        return AgentLoopOutput(**result)
