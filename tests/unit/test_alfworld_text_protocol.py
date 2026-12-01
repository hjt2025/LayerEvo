from types import SimpleNamespace
import asyncio

import pytest

from recipe.alfworld import text_baseline as runner
from recipe.agent_benchmarks.run_suite import write


@pytest.mark.asyncio
@pytest.mark.parametrize('win_step', [None, 2])
async def test_free_text_no_tools_one_attempt_and_exact_action_budget(tmp_path, monkeypatch, win_step):
    sessions = []
    class Session:
        def __init__(self, path):
            self.n_steps = 0
            self.done = self.won = False
            self.admissible_commands = ['freely generated action']
            sessions.append(self)
        def reset(self): return 'Native room and task.'
        def step(self, action):
            assert action == 'freely generated action'
            self.n_steps += 1
            self.won = self.n_steps == win_step
            self.done = self.won or self.n_steps == 50
            return 'Native feedback.', float(self.won), self.done
        def close(self): pass
    class Provider:
        async def complete(self, messages, tools):
            assert tools == []
            assert 'Admissible commands:' in messages[-1].content
            assert 'freely generated action' in messages[-1].content
            assert 'expert_plan' not in repr(messages)
            assert all(message.role != 'tool' for message in messages)
            return SimpleNamespace(content='<think>Inspect the current state.</think>\n<action>freely generated action</action>', finish_reason='stop')
    monkeypatch.setattr(runner, 'OfficialSession', Session)
    task = SimpleNamespace(task_id='case', task_type='pick', game_file='fake')
    result = await runner.run_one(task, Provider(), tmp_path)
    assert result['attempts'] == 1 and result['env_steps'] == (win_step or 50)
    assert result['passed'] == (win_step is not None)
    assert await runner.run_one(task, Provider(), tmp_path) == result
    assert len(sessions) == 1


@pytest.mark.asyncio
async def test_interrupted_attempt_is_never_reset_or_resampled(tmp_path, monkeypatch):
    write(tmp_path / 'attempt.json', {'actions': [{}, {}], 'resets': 1})
    def unexpected(*args, **kwargs): raise AssertionError('Must not start a second attempt')
    monkeypatch.setattr(runner, 'OfficialSession', unexpected)
    task = SimpleNamespace(task_id='case', task_type='pick')
    result = await runner.run_one(task, None, tmp_path)
    assert result['attempts'] == 1 and result['exit_reason'] == 'interrupted_attempt'
    assert result['env_steps'] == 2 and not result['passed']


def test_action_parser_strips_format_only_and_never_repairs_commands():
    assert runner.extract_action('Brief model reasoning.\nAction: go to desk 1') == 'go to desk 1'
    assert runner.extract_action('Action: look around your current location') == 'look around your current location'
    assert runner.extract_action('Action: go to (desk 1)') == 'go to (desk 1)'
    assert runner.extract_action('Action: look\nAction: inventory') == ''
    assert runner.extract_action('Only reasoning\nwithout an action') == ''
    assert runner.extract_action('look') == 'look'


@pytest.mark.parametrize('raw', [
    'Action: go to desk 1\r\n',
    'Thought: a short sentence\r\nAction: go to desk 1\r\n',
    '  action: go to desk 1',
    '`go to desk 1`',
    'Action: `go to desk 1`',
    '```text\ngo to desk 1\n```',
    '```\nAction: go to desk 1\n```',
])
def test_action_parser_normalizes_presentation_without_changing_command(raw):
    assert runner.extract_action(raw) == 'go to desk 1'


@pytest.mark.parametrize('raw', [
    'Thought: I need to decide.', 'Observation: a room', 'Action:',
    '```text\nlook\ninventory\n```', 'Action: look\r\nAction: inventory',
])
def test_non_actions_and_ambiguous_output_are_not_guessed(raw):
    assert runner.extract_action(raw) == ''


@pytest.mark.parametrize('raw,expected', [
    ('<think>First inspect a surface.\nUse its native name.</think>\n<action>go to desk 1</action>', 'go to desk 1'),
    ('Reasoning removed by the serving parser.\n<action>take mug 1 from desk 1</action>', 'take mug 1 from desk 1'),
    ('<action>look</action><action>inventory</action>', ''),
    ('<action>look</action><action>unfinished', ''),
    ('<think>No complete command yet.</think><action>look', ''),
    ('<action>look\ninventory</action>', ''),
])
def test_xml_action_transport_preserves_complete_actions_without_guessing(raw, expected):
    assert runner.extract_action(raw) == expected


@pytest.mark.asyncio
async def test_format_errors_consume_calls_without_retry_or_semantic_repair(tmp_path, monkeypatch):
    received = []
    class Session:
        def __init__(self, path):
            self.n_steps = 0
            self.done = self.won = False
        def reset(self): return 'Native task and room.'
        def step(self, action):
            received.append(action)
            self.n_steps += 1
            self.done = self.n_steps == 50
            return 'Nothing happens.', 0., self.done
        def close(self): pass
    class Provider:
        async def complete(self, messages, tools):
            assert tools == []
            raw = 'Thought: no command' if not received else '<action>go to (desk 1)</action>'
            return SimpleNamespace(content=raw, finish_reason='stop')
    monkeypatch.setattr(runner, 'OfficialSession', Session)
    task = SimpleNamespace(task_id='case', task_type='pick', game_file='fake')
    result = await runner.run_one(task, Provider(), tmp_path)
    assert received == [''] + ['go to (desk 1)'] * 49
    assert result['env_steps'] == 50 and result['format_errors'] == 1


def test_prompt_uses_upstream_xml_contract_without_expert_solution():
    prompt = runner.system_prompt()
    assert runner.initial_skill() in prompt
    assert '<think>...</think>' in prompt and '<action>...</action>' in prompt
    assert 'admissible commands' in prompt
    assert 'single line' not in prompt
    assert 'expert_plan' not in prompt
    assert 'trial_T' not in prompt


@pytest.mark.asyncio
async def test_eight_independent_samples_with_sixteen_episode_concurrency_and_4096_output(tmp_path, monkeypatch):
    tasks = [SimpleNamespace(task_id=f'task:{index}', task_type=f'kind{index}') for index in range(6)]
    seeds, folders = [], []
    active = maximum = 0
    class Provider:
        def __init__(self, max_tokens, seed):
            assert max_tokens == 4096
            self.kwargs = {}
            self.seed = seed
            seeds.append(seed)
    def load(split):
        assert split == 'train'
        return tasks
    async def one(task, provider, folder):
        nonlocal active, maximum
        active += 1
        maximum = max(maximum, active)
        assert 'stop' not in provider.kwargs
        assert provider.kwargs['temperature'] == 1.0
        assert provider.kwargs['max_tokens'] == 4096 and provider.kwargs['seed'] == provider.seed
        assert provider.kwargs['extra_body']['chat_template_kwargs']['enable_thinking'] is False
        assert provider.model == 'openai/qwen35-raw'
        folders.append(str(folder))
        await asyncio.sleep(0)
        active -= 1
        return {'task_id': task.task_id, 'task_type': task.task_type, 'split': 'train',
                'passed': provider.seed != 6003, 'env_steps': 50, 'error': None, 'attempts': 1}
    monkeypatch.setattr(runner, 'load_benchmark_tasks', load)
    monkeypatch.setattr(runner, 'ToolProvider', Provider)
    monkeypatch.setattr(runner, 'run_one', one)
    await runner.evaluate(tmp_path, train_check=True, shared=True, samples_per_task=8)
    from recipe.agent_benchmarks.run_suite import read
    summary = read(tmp_path / 'summary.json')
    rows = read(tmp_path / 'results.json')
    assert seeds == list(range(6000, 6008))
    assert maximum == 16 and len(set(folders)) == 48
    assert summary['total'] == 48 and summary['tasks'] == 6 and summary['samples_per_task'] == 8
    assert summary['passed'] == 42 and summary['accuracy'] == 42/48
    assert summary['tasks_solved_at_least_once'] == 6
    assert all(row['attempts'] == 1 for row in rows)
    assert len(list(tmp_path.glob('tasks/*/sample*/result.json'))) == 48


@pytest.mark.asyncio
async def test_train_sampling_finishes_eight_trajectories_before_next_task_and_resumes(tmp_path, monkeypatch):
    from recipe.agent_benchmarks.run_suite import read
    tasks = [SimpleNamespace(task_id=f'task:{index}', task_type=f'kind{index}') for index in range(6)]
    completed, active, resumed = set(), set(), []
    maximum = 0
    class Provider:
        def __init__(self, **kwargs): self.kwargs = {}
    async def one(task, provider, folder):
        nonlocal maximum
        index = tasks.index(task)
        assert all((previous.task_id, sample) in completed for previous in tasks[:index] for sample in range(8))
        sample = provider.kwargs['seed'] - runner.SEED
        saved = folder / 'result.json'
        if saved.exists():
            resumed.append((task.task_id, sample))
            completed.add((task.task_id, sample))
            return read(saved)
        active.add((task.task_id, sample))
        maximum = max(maximum, len(active))
        assert {key for key, _ in active} == {task.task_id}
        await asyncio.sleep(0)
        active.remove((task.task_id, sample))
        completed.add((task.task_id, sample))
        return {'task_id': task.task_id, 'task_type': task.task_type, 'split': 'train',
                'passed': False, 'env_steps': 50, 'error': None, 'attempts': 1}
    monkeypatch.setattr(runner, 'load_benchmark_tasks', lambda split: tasks)
    monkeypatch.setattr(runner, 'ToolProvider', Provider)
    monkeypatch.setattr(runner, 'run_one', one)
    await runner.evaluate(tmp_path, train_check=True, shared=True, samples_per_task=8, task_serial=True)
    assert maximum == 8 and len(completed) == 48
    schedule = read(tmp_path / 'sampling_schedule.json')
    assert schedule['task_order'] == 'sequential' and schedule['episode_concurrency_limit'] == 8
    completed.clear()
    await runner.evaluate(tmp_path, train_check=True, shared=True, samples_per_task=8, task_serial=True)
    assert len(resumed) == 48 and len(completed) == 48


def test_upstream_initial_skill_is_pinned_and_preserved_verbatim():
    import hashlib
    import json
    source = json.loads(runner.INITIAL_SKILL.with_name('skillopt_initial.source.json').read_text())
    raw = runner.INITIAL_SKILL.read_text()
    assert hashlib.sha256(runner.INITIAL_SKILL.read_bytes()).hexdigest() == source['sha256']
    assert source['repository'] == 'https://github.com/microsoft/SkillOpt'
    assert '<think>...</think>' in raw and '<action>...</action>' in raw
    assert runner.initial_skill() == raw.strip()
    assert runner.initial_skill() in runner.system_prompt()


@pytest.mark.asyncio
@pytest.mark.parametrize('split,count,samples,selected', [('train', 39, 8, True), ('val', 18, 1, False)])
async def test_single_task_sampling_and_complete_validation_use_separate_catalogs(tmp_path, monkeypatch, split, count, samples, selected):
    from recipe.agent_benchmarks.run_suite import read
    tasks = [SimpleNamespace(task_id=f'{split}:{i}', task_type=f'kind{i % 6}') for i in range(count)]
    calls = []
    class Provider:
        def __init__(self, **kwargs): self.kwargs = {}
    async def one(task, provider, folder):
        calls.append(task.task_id)
        return {'task_id': task.task_id, 'task_type': task.task_type, 'split': split,
                'passed': True, 'env_steps': 1, 'error': None, 'attempts': 1}
    monkeypatch.setattr(runner, 'load_benchmark_tasks', lambda requested: tasks if requested == split else [])
    monkeypatch.setattr(runner, 'ToolProvider', Provider)
    monkeypatch.setattr(runner, 'run_one', one)
    ids = [tasks[5].task_id] if selected else None
    await runner.evaluate(tmp_path, shared=True, split=split, samples_per_task=samples, task_ids=ids)
    summary = read(tmp_path / 'summary.json')
    assert summary['tasks'] == (1 if selected else 18)
    assert summary['total'] == (8 if selected else 18)
    assert set(calls) == (set(ids) if selected else {task.task_id for task in tasks})
    with pytest.raises(ValueError, match='unique members'):
        await runner.evaluate(tmp_path, shared=True, split=split, task_ids=['another-split:invalid'])
