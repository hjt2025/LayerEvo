import json

import pytest

from layerevo.rl.grpo import GRPOTrainingConfig, MultiTurnGRPORollout, environment_reward


class Tokenizer:
    eos_token_id = ord('~')

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, **kwargs):
        text = ''.join(f'<{m["role"]}>{m["content"]}~\n' for m in messages)
        if add_generation_prompt:
            text += '<assistant>'
        return [ord(char) for char in text] if tokenize else text

    def decode(self, ids, skip_special_tokens=True):
        return ''.join(chr(i) for i in ids if i != self.eos_token_id)


class Policy:
    tokenizer = Tokenizer()
    max_action_tokens = 8

    def generate(self, prompt_ids, max_new_tokens):
        return [ord('a'), self.tokenizer.eos_token_id]


def test_common_sampler_handles_another_task_without_spreadsheet(tmp_path):
    episodes = []

    class CounterEnvironment:
        def __init__(self, messages):
            self.actions = 0
            self.closed = False
            assert messages[0]['role'] == 'system'
            episodes.append(self)

        def step(self, response):
            assert response == 'a'
            self.actions += 1
            return {'observation': 'counter observation', 'done': self.actions == 3}

        def score(self):
            return {'reward': -0.25}

        def close(self):
            self.closed = True

    sampler = MultiTurnGRPORollout(tmp_path, env_factory=CounterEnvironment, max_context=1024, max_rounds=7)
    prompts = [[{'role': 'system', 'content': 'counter task'}, {'role': 'user', 'content': 'count'}]] * 2
    result = sampler(prompts, Policy())
    assert len(episodes) == 2 and episodes[0] is not episodes[1]
    assert all(e.actions == 3 and e.closed for e in episodes)
    assert result['environment_reward'] == [-0.25, -0.25]
    for tokens, mask in zip(result['completion_ids'], result['env_mask']):
        assert len(tokens) == len(mask)
        assert sum(mask) == 6
        assert 0 in mask
    assert environment_reward(['a'], [-0.25]) == [-0.25]


def test_common_sampler_closes_environment_after_failure(tmp_path):
    class BrokenEnvironment:
        closed = False

        def step(self, response):
            raise RuntimeError('tool failed')

        def close(self):
            self.closed = True

    env = BrokenEnvironment()
    sampler = MultiTurnGRPORollout(tmp_path, env_factory=lambda _: env)
    with pytest.raises(RuntimeError, match='tool failed'):
        sampler([[{'role': 'user', 'content': 'task'}]], Policy())
    assert env.closed


def test_common_config_has_no_benchmark_action_or_context_limit():
    config = GRPOTrainingConfig(base_model='model', train='tasks.jsonl', output='out',
                                max_rounds=20, max_context=32768)
    assert config.max_rounds == 20
    assert config.max_context == 32768


async def test_trl_bridge_prepares_frozen_runtime_job(tmp_path):
    from layerevo.evolution import AgentBundle, TRLGRPOBridge, TrainingSpec
    config = tmp_path / 'backend.json'
    config.write_text(json.dumps({'base_model': 'model', 'train': 'tasks.jsonl', 'output': 'unused',
                                  'adapter_module': 'tasks.counter.adapter'}))
    spec = TrainingSpec(backend='grpo', output_dir='job')
    bundle = AgentBundle(version='v1', runtime_config_yaml='frozen-runtime')
    result = await TRLGRPOBridge(str(config), workdir=str(tmp_path)).fit(spec, bundle)
    assert not result.artifact_path
    assert result.log['status'] == 'prepared'
    assert result.log['argv'][1:3] == ['-m', 'recipe.trl.train']
    frozen = json.loads((tmp_path / 'job/frozen_runtime.json').read_text())
    assert frozen['parent_version'] == 'v1'
    assert frozen['runtime_config_yaml'] == 'frozen-runtime'


def test_grpo_training_result_keeps_operator_family():
    from layerevo.evolution import TrainingResult, training_patch
    result = TrainingResult(artifact_path='adapter', log={'operator_family': 'grpo'})
    assert training_patch(result, hypothesis='GRPO').operator_family == 'grpo'


async def test_trl_bridge_never_registers_an_incomplete_adapter(tmp_path, monkeypatch):
    import asyncio
    from layerevo.evolution import AgentBundle, TRLGRPOBridge, TrainingSpec
    config = tmp_path / 'backend.json'
    config.write_text(json.dumps({'base_model': 'model', 'train': 'tasks.jsonl', 'output': 'unused',
                                  'adapter_module': 'tasks.counter.adapter'}))

    class Process:
        async def wait(self):
            return 0

    async def create(*args, **kwargs):
        return Process()

    monkeypatch.setattr(asyncio, 'create_subprocess_exec', create)
    bridge = TRLGRPOBridge(str(config), workdir=str(tmp_path), execute=True)
    with pytest.raises(RuntimeError, match='without a completed adapter'):
        await bridge.fit(TrainingSpec(backend='grpo', output_dir='job'), AgentBundle(version='v1'))


def test_distributed_group_uses_global_effective_batch():
    config = GRPOTrainingConfig(base_model='model', train='data', output='out',
                               world_size=2, grad_accum=4, num_generations=8)
    assert config.effective_batch == 8
