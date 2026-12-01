import json
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from recipe.alfworld import arms, grpo_adapter
from recipe.agent_benchmarks.run_suite import read, write


def test_alfworld_rule_actions_support_no_op_and_reject_memorized_entity_locations():
    plan = {'actions': [{'action': 'no_op', 'rule_id': '*', 'reason': 'No supported change'}], 'rationale': 'Keep'}
    assert arms.apply_rules(plan, {'edits': []}) == []
    plan = {'actions': [{'action': 'add', 'rule_id': 'new1', 'reason': 'Observed syntax errors'}], 'rationale': 'Improve syntax'}
    value = {'edits': [{'rule_id': 'new1', 'text': 'Use the command syntax exactly and preserve observed entity names.'}]}
    assert arms.apply_rules(plan, value)[0]['id'] == 'r001'
    value['edits'][0]['text'] = 'Find the requested object inside cabinet 1 and then pick it up.'
    with pytest.raises(ValueError, match='memorize'): arms.apply_rules(plan, value)


def test_training_analysis_requires_exactly_eight_samples_per_train_task(tmp_path, monkeypatch):
    monkeypatch.setattr(arms, 'load_benchmark_tasks', lambda split: [SimpleNamespace(task_id='train:a')])
    for sample in range(1, 9):
        folder = tmp_path / f'tasks/a/sample{sample:02d}'
        write(folder / 'result.json', {'task_id': 'train:a', 'split': 'train', 'sample_index': sample,
            'passed': False, 'error': None})
        write(folder / 'attempt.json', {'actions': [{'action': 'look', 'observation': 'Native room'}]})
    assert len(arms.training_evidence(tmp_path)['train:a']) == 8
    write(tmp_path / 'tasks/a/sample08/result.json', {'task_id': 'test:a', 'split': 'test', 'sample_index': 8,
        'passed': True, 'error': None})
    with pytest.raises(ValueError, match='train trajectories'): arms.training_evidence(tmp_path)


def test_collapsed_train_sampler_is_rejected_before_evolution(tmp_path):
    for index in range(6):
        write(tmp_path / f'tasks/case{index}/sample01/attempt.json',
              {'actions': [{'action': 'look'} for _ in range(50)]})
    with pytest.raises(ValueError, match='action collapse'):
        arms.validate_training_actions(tmp_path)
    report = read(tmp_path / 'action_audit.json')
    assert report['total_steps'] == 300 and report['actions'] == {'look': 300}


def test_sampler_audit_does_not_require_success_or_replace_failed_actions(tmp_path):
    for index in range(6):
        write(tmp_path / f'tasks/case{index}/sample01/attempt.json',
              {'actions': [{'action': 'go to desk 1', 'reward': 0.}] * 50})
    report = arms.validate_training_actions(tmp_path)
    assert report['total_steps'] == 300
    assert report['actions'] == {'go to desk 1': 300}


@pytest.mark.asyncio
async def test_independent_layers_and_rl_are_serial_after_baseline(tmp_path, monkeypatch):
    baseline = tmp_path / 'baseline'
    root = tmp_path / 'arms'
    write(baseline / 'summary.json', {'errors': 0})
    write(baseline / 'baseline_test/summary.json', {'total': 134, 'passed': 3})
    write(baseline / 'manifest.json', {
        'protocol_version': arms.PROTOCOL_VERSION,
        'observation_template_sha256': hashlib.sha256(arms.OBSERVATION_TEMPLATE.encode()).hexdigest(),
        'prompt_sha256': hashlib.sha256(arms.system_prompt().encode()).hexdigest(),
        'initial_skill_sha256': hashlib.sha256(arms.INITIAL_SKILL.read_bytes()).hexdigest(),
        'split_sha256': hashlib.sha256(Path('benchmarks/alfworld/split.json').read_bytes()).hexdigest(),
        'jobs': arms.baseline_jobs(baseline), 'api_model': 'qwen35-raw', 'adapter': None,
        'max_output_tokens': 4096, 'temperature': 1., 'thinking': False, 'concurrency': 16})
    events = []
    class Backend:
        def __init__(self, *args, **kwargs): pass
        async def ensure(self, adapter): assert adapter is None
    async def sample(output, split, state, samples):
        events.append((output.parent.name, split))
        if split == 'train':
            assert state == arms.RAW and samples == 8
        else:
            assert samples == 1 and state['adapter'] is None
            if output.parent.name == 'L1': assert state['workflow'] == {}
            else: assert state['skills'] == ''
        return {'total': 312 if split == 'train' else 134, 'passed': 0, 'errors': 0}
    async def analyses(*args): return []
    async def evolve(layer, *args):
        return {**arms.RAW, **({'skills': 'Evolved general rule'} if layer == 'L1' else {'workflow': {'history_turns': 16}})}
    async def rl(root, baseline):
        events.append(('L3_RL', 'train_and_test'))
        return {'total': 134, 'passed': 1}
    monkeypatch.setattr(arms, 'DualBackend', Backend)
    monkeypatch.setattr(arms, 'sample', sample)
    monkeypatch.setattr(arms, 'analyses', analyses)
    monkeypatch.setattr(arms, 'evolve', evolve)
    monkeypatch.setattr(arms, 'rl', rl)
    monkeypatch.setattr(arms, 'ModelSelfReflector', lambda **kwargs: None)
    monkeypatch.setattr(arms, 'validate_training_actions', lambda *args: None)
    await arms.run(root, baseline)
    assert events == [('L1', 'train'), ('L1', 'test'), ('L2', 'train'), ('L2', 'test'), ('L3_RL', 'train_and_test')]
    assert read(root / 'status.json')['state'] == 'complete'
    manifest = read(root / 'manifest.json')
    assert manifest['total_train_trajectories'] == manifest['train_tasks'] * manifest['samples_per_train_task'] * len(manifest['arms']) == 1248


@pytest.mark.asyncio
async def test_old_baseline_cannot_be_reused_after_skill_or_partition_change(tmp_path):
    baseline = tmp_path / 'baseline'
    write(baseline / 'summary.json', {'errors': 0})
    write(baseline / 'manifest.json', {'prompt_sha256': 'old-no-skill-prompt'})
    with pytest.raises(ValueError, match='same ALFWorld protocol'):
        await arms.run(tmp_path / 'arms', baseline)


@pytest.mark.asyncio
@pytest.mark.parametrize('mismatch', ['samples', 'adapter_model'])
async def test_four_arm_comparison_rejects_wrong_sample_budget_or_lora_baseline(tmp_path, mismatch):
    baseline = tmp_path / 'baseline'
    manifest = {
        'protocol_version': arms.PROTOCOL_VERSION,
        'observation_template_sha256': hashlib.sha256(arms.OBSERVATION_TEMPLATE.encode()).hexdigest(),
        'prompt_sha256': hashlib.sha256(arms.system_prompt().encode()).hexdigest(),
        'initial_skill_sha256': hashlib.sha256(arms.INITIAL_SKILL.read_bytes()).hexdigest(),
        'split_sha256': hashlib.sha256(Path('benchmarks/alfworld/split.json').read_bytes()).hexdigest(),
        'jobs': arms.baseline_jobs(baseline), 'api_model': 'qwen35-raw', 'adapter': None,
        'max_output_tokens': 4096, 'temperature': 1., 'thinking': False, 'concurrency': 16,
    }
    if mismatch == 'samples':
        manifest['jobs'][0]['samples'] = 1
        expected = 'eight times'
    else:
        manifest['api_model'] = 'qwen3.5-4b'
        expected = 'original Qwen'
    write(baseline / 'summary.json', {'errors': 0})
    write(baseline / 'manifest.json', manifest)
    with pytest.raises(ValueError, match=expected):
        await arms.run(tmp_path / 'arms', baseline)


def test_rl_native_environment_counts_invalid_actions_and_uses_same_public_observation(monkeypatch):
    record = {'task_id': 'train:a', 'game_file': 'game', 'observation': grpo_adapter.public_observation(SimpleNamespace(admissible_commands=['look']), 'Native room and goal')}
    monkeypatch.setattr(grpo_adapter, 'catalog', lambda path: {'train:a': record})
    actions = []
    class Session:
        def __init__(self, path):
            self.n_steps = 0
            self.won = False
            self.admissible_commands = ['look']
        def reset(self): return 'Native room and goal'
        def step(self, action):
            actions.append(action)
            self.n_steps += 1
            self.won = self.n_steps == 50
            return 'Native feedback', float(self.won), self.n_steps == 50
        def close(self): pass
    monkeypatch.setattr(grpo_adapter, 'OfficialSession', Session)
    messages = [{'role': 'system', 'content': grpo_adapter.system_prompt()}, {'role': 'user', 'content': record['observation']}]
    env = grpo_adapter.TextEnvironment(messages, {'catalog_path': 'private', 'task_id': 'train:a'})
    for _ in range(49):
        assert not env.step('<action>a freely generated invalid command</action>')['done']
        assert env.score()['reward'] == 0
    assert env.step('<action>look</action>')['done'] and env.score()['reward'] == 1
    assert len(actions) == 50 and actions[0] == 'a freely generated invalid command'
    assert 'Admissible commands:' in env.conversation[-1]['content']
    assert 'expert_plan' not in str(env.conversation)
    env.truncated = True
    assert env.score()['reward'] == 0


def test_verl_one_prompt_batch_covers_all39_games_without_dropping_or_padding(tmp_path, monkeypatch):
    from recipe.verl import prepare
    import yaml
    rows = [{'task_id': f'train:{i}', 'prompt': [{'role': 'user', 'content': 'Native room and goal'}]} for i in range(39)]
    data = tmp_path / 'train.jsonl'
    data.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    config = {'adapter_module': 'fake', 'base_model': '/model', 'train': str(data), 'world_size': 2,
        'train_batch_size': 1, 'max_context': 32768, 'max_action_tokens': 4096, 'max_rounds': 50}
    write(tmp_path / 'config.json', config)
    real_import = prepare.importlib.import_module
    fake = SimpleNamespace(load_training_rows=lambda source: rows, training_metadata=lambda source: {'heldout_used': False})
    monkeypatch.setattr(prepare.importlib, 'import_module', lambda name, *args, **kwargs:
        fake if name == 'fake' else real_import(name, *args, **kwargs))
    monkeypatch.setattr(prepare.subprocess, 'check_output', lambda *args, **kwargs: 'revision\n')
    prepare.prepare(tmp_path / 'config.json', tmp_path)
    result = yaml.safe_load((tmp_path / 'train.yaml').read_text())
    receipt = read(tmp_path / 'prepared.json')
    assert result['trainer']['nnodes'] == 2 and result['trainer']['total_training_steps'] == 39
    assert result['data']['train_batch_size'] == 1
    assert receipt['planned_episodes'] == 312 and receipt['training_tasks'] == 39


@pytest.mark.parametrize('finish', ['stop', 'length'])
def test_reflection_requests_json_and_non_thinking_sampling_and_rejects_truncation(monkeypatch, finish):
    from recipe.alfworld.reflector import StructuredReflector
    captured = {}
    def create(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason=finish,
            message=SimpleNamespace(content='{"diagnosis":"short","reusable_rules":[]}'))])
    reflector = StructuredReflector(base_url='http://localhost/v1', model='qwen35-raw', api_key='EMPTY',
                                    temperature=1., max_tokens=4096)
    monkeypatch.setattr(reflector, '_client', lambda: SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=create))))
    if finish == 'length':
        with pytest.raises(ValueError, match='output cap'): reflector._ask_json_once('Train evidence')
    else:
        value, _, _ = reflector._ask_json_once('Train evidence')
        assert value['diagnosis'] == 'short'
    assert captured['response_format'] == {'type': 'json_object'}
    assert captured['presence_penalty'] == 2. and captured['max_tokens'] == 4096
    assert not captured['extra_body']['chat_template_kwargs']['enable_thinking']
