import asyncio
import dataclasses
import hashlib
import json
from pathlib import Path

import pytest

from benchmarks.alfworld.env import AlfWorldSession, task_type_of
from benchmarks.alfworld.prepare_data import check_data, install_archive, load_split
from benchmarks.alfworld.run import run_batch, run_episode, summarize, task_directory
from benchmarks.alfworld.runtime import make_alfworld_runtime
from benchmarks.alfworld.task import load_alfworld_tasks, load_benchmark_tasks
from benchmarks.alfworld.tools import Act, bind_session, get_active_session
from benchmarks.alfworld.tools import format_observation


def test_action_observation_exposes_legal_commands_without_oracle_data():
    from types import SimpleNamespace
    session = SimpleNamespace(done=False, admissible_commands=['look', 'put apple 1 in table 1'],
                              expert_plan=['oracle-secret'], walkthrough=['oracle-secret'])
    text = format_observation('There is a table.', session)
    assert 'put apple 1 in table 1' in text and 'oracle-secret' not in text
    session.admissible_commands = ['take apple 1 from table 1']
    text = format_observation('Apple placed.', session)
    assert 'take apple 1 from table 1' in text and 'put apple' not in text
    session.done = True
    assert format_observation('Goal satisfied.', session) == 'Goal satisfied.'
from layerevo import RuntimeConfig
from layerevo.core.model_config import ModelConfig
from tests.fixtures.mock_provider import MockProvider


@pytest.fixture
def data_root(tmp_path):
    root = tmp_path / "data"
    hashes = {}
    for split in ("train", "val", "test"):
        for row in load_split()[split]:
            path = root / row["gamefile"]
            path.parent.mkdir(parents=True, exist_ok=True)
            raw = json.dumps({"solvable": True, "pddl_domain": "domain", "pddl_problem": "problem",
                              "grammar": "grammar", "walkthrough": ["oracle-secret"]}).encode()
            path.write_bytes(raw)
            hashes[row["gamefile"]] = hashlib.sha256(raw).hexdigest()
    (root / "data_manifest.json").write_text(json.dumps({"game_sha256": hashes}))
    return root


class FakeSession:
    instances = []

    def __init__(self, game_file, max_episode_steps=50):
        self.game_file = game_file
        self.max_episode_steps = max_episode_steps
        self.n_steps = 0
        self.won = self.done = self.closed = False
        self.instances.append(self)

    def reset(self):
        return "You are in a room. Your task is to put an apple on the table."

    def step(self, action):
        self.n_steps += 1
        self.won = action == "put apple 1 in/on table 1"
        self.done = self.won or self.n_steps >= self.max_episode_steps
        return "Goal reached" if self.won else "Nothing happens", float(self.won), self.done

    def outcome(self):
        return {"won": self.won, "score": float(self.won), "n_steps": self.n_steps,
                "last_reward": float(self.won), "game_file": self.game_file, "task_type": task_type_of(self.game_file)}

    def close(self):
        self.closed = True


def test_skillopt_39_train_18_val_134_test_partition():
    split = load_split()
    assert split["counts"] == {"train": 39, "val": 18, "test": 134}
    assert len(split["train"]) == 39 and len(split["test"]) == 134
    assert len(split["val"]) == 18
    train = {row["gamefile"] for row in split["train"]}
    test = {row["gamefile"] for row in split["test"]}
    assert not train & test
    assert len({row["task_type"] for row in split["train"]}) == 6
    assert all("/valid_unseen/" in name for name in test)
    val = {row["gamefile"] for row in split["val"]}
    assert not train & val and not test & val
    assert all("/train/" in name for name in train)
    assert all("/valid_seen/" in name for name in val)


@pytest.mark.parametrize("corruption", ["overlap", "traversal", "duplicate", "wrong_type"])
def test_reject_invalid_partition(tmp_path, corruption):
    split = load_split()
    if corruption == "overlap":
        split["test"][0]["gamefile"] = split["train"][0]["gamefile"]
    elif corruption == "traversal":
        split["train"][0]["gamefile"] = "../outside/game.tw-pddl"
    elif corruption == "duplicate":
        split["train"][0] = split["train"][1]
    else:
        split["train"][0]["task_type"] = "other"
    path = tmp_path / "split.json"
    path.write_text(json.dumps(split))
    with pytest.raises(ValueError):
        load_split(path)


def test_data_integrity_and_canonical_loader(data_root):
    assert check_data(data_root)["ready"]
    train = load_alfworld_tasks("train", data_dir=data_root)
    test = load_alfworld_tasks("test", data_dir=data_root)
    val = load_alfworld_tasks("val", data_dir=data_root)
    assert len(train) == 39 and len(test) == 134
    assert len(val) == 18 and all(task.split == 'val' for task in val)
    assert len({task.game_file for task in train + val + test}) == 191
    assert len({task.task_id for task in train + test}) == 173
    assert all(task.task_type in {row["task_type"] for row in load_split()["train"]} for task in train)
    assert len(load_alfworld_tasks("train", max_tasks=0, data_dir=data_root)) == 0
    assert "oracle-secret" not in json.dumps(dataclasses.asdict(train[0]))
    path = Path(train[0].game_file)
    path.write_text("broken")
    report = check_data(data_root)
    assert not report["ready"] and report["hash_mismatches"] and report["invalid"]
    path.unlink()
    assert check_data(data_root)["missing"]
    with pytest.raises(FileNotFoundError):
        load_benchmark_tasks("train", data_root)


def test_reject_untrusted_archive(tmp_path):
    path = tmp_path / "bad.zip"
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="checksum"):
        install_archive(path, tmp_path)


def test_session_step_semantics_without_native_backend():
    class Backend:
        def step(self, action):
            return ["Nothing happens"], [0.0], [False], {"won": [False], "admissible_commands": ["look"]}

        def close(self):
            pass

    session = AlfWorldSession("fake/game.tw-pddl", max_episode_steps=2)
    session._env = Backend()
    assert session.step("look") == ("Nothing happens", 0.0, False)
    assert not session.won  # bool([False]) must never become a win.
    assert session.step("look")[2] and session.n_steps == 2
    session.step("look")
    assert session.n_steps == 2
    session.close()


def test_done_is_not_a_win_and_multiline_actions_rejected():
    class Backend:
        def close(self):
            pass

    session = AlfWorldSession("fake/game.tw-pddl")
    session._env = Backend()
    with pytest.raises(ValueError):
        session.step("look\ninventory")
    observation, reward, done = session.step("done")
    assert done and reward == 0 and not session.won and session.n_steps == 0
    session.close()


@pytest.mark.asyncio
async def test_task_completion_and_roundtrip_runtime(data_root, tmp_path):
    task = load_benchmark_tasks("train", data_root)[0]
    provider = MockProvider([{"tool_calls": [{"name": "Act", "input": {"action": "put apple 1 in/on table 1"}}]}])
    config = RuntimeConfig.from_yaml(make_alfworld_runtime(str(tmp_path / "logs")).to_yaml())
    before = dataclasses.asdict(task)
    record, result = await run_episode(task, ModelConfig(main=provider), config, tmp_path / "run",
                                       session_factory=FakeSession)
    assert record["passed"] and record["env_steps"] == 1 and provider._call_count == 1
    assert result.eval_result.score == 1 and all(step.reward == 1 for step in result.trajectory.steps)
    assert dataclasses.asdict(task) == before
    assert (task_directory(tmp_path / "run", task) / "training_records.json").is_file()
    assert list(Path(record["trace_dir"]).rglob("*_trace.jsonl"))
    assert FakeSession.instances[-1].closed


@pytest.mark.asyncio
async def test_final_text_cannot_claim_a_win(data_root, tmp_path):
    task = load_benchmark_tasks("test", data_root)[0]
    model = ModelConfig(main=MockProvider(["I completed the task successfully."]))
    config = make_alfworld_runtime(str(tmp_path / "logs"))
    record, _ = await run_episode(task, model, config, tmp_path / "run", session_factory=FakeSession)
    assert not record["passed"] and record["env_steps"] == 0
    assert not list((tmp_path / "run").rglob("training_records.json"))


@pytest.mark.asyncio
async def test_resume_and_failure_denominator(data_root, tmp_path):
    tasks = load_benchmark_tasks("test", data_root)[:2]
    model = ModelConfig(main=MockProvider(["Not done yet"]))
    config = make_alfworld_runtime(str(tmp_path / "logs"))
    output = tmp_path / "batch"
    report = await run_batch(tasks, model, config, output, session_factory=FakeSession, concurrency=2)
    assert report["completed"] == 2 and report["complete"] and report["success_rate"] == 0
    calls = model.main._call_count
    resumed = await run_batch(tasks, model, config, output, session_factory=FakeSession, resume=True)
    assert report == resumed and model.main._call_count == calls
    with pytest.raises(ValueError, match="already exists"):
        await run_batch(tasks, model, config, output)
    with pytest.raises(ValueError, match="Cannot resume"):
        await run_batch(tasks, model, config, output, resume=True, max_env_steps=100)


@pytest.mark.asyncio
async def test_parallel_sessions_are_isolated():
    first = FakeSession("one/game.tw-pddl")
    second = FakeSession("two/game.tw-pddl")

    async def step(session, action):
        with bind_session(session):
            await asyncio.sleep(0)
            await asyncio.to_thread(Act.fn, action)
            assert get_active_session() is session

    await asyncio.gather(step(first, "look"), step(second, "put apple 1 in/on table 1"))
    assert not first.won and second.won and get_active_session() is None


def test_skill_snapshot_and_summary(data_root, tmp_path):
    directory = tmp_path / "skills"
    directory.mkdir()
    path = directory / "SKILL.md"
    path.write_text("Close the fridge after cooling an object.")
    before = make_alfworld_runtime(skills_dir=directory).to_yaml()
    assert "Close the fridge" in before
    path.write_text("Remember which receptacles have been searched.")
    assert before != make_alfworld_runtime(skills_dir=directory).to_yaml()
    summary = summarize([{"passed": True, "exit_reason": "done", "task_type": "pick", "env_steps": 4},
                         {"passed": False, "exit_reason": "error", "task_type": "heat", "env_steps": 0}], 3)
    assert summary["success_rate"] == 0.5 and summary["errors"] == 1
    assert summary["pending"] == 1 and not summary["complete"]


@pytest.mark.asyncio
async def test_evolution_uses_fixed_partition(data_root, tmp_path, monkeypatch):
    from benchmarks.alfworld.evaluator import AlfWorldEvolutionEvaluator
    from layerevo.evolution.host import LocalHost
    import benchmarks.alfworld.run as runner

    original = runner.run_episode

    async def fake_episode(*args, **kwargs):
        return await original(*args, session_factory=FakeSession, **kwargs)

    monkeypatch.setattr(runner, "run_episode", fake_episode)
    model = ModelConfig(main=MockProvider(["No solution"]))
    host = LocalHost(model, make_alfworld_runtime(str(tmp_path / "logs")), archive_root=tmp_path / "archive")
    evaluator = AlfWorldEvolutionEvaluator(host, output_dir=tmp_path / "evolution")
    tasks = load_benchmark_tasks("train", data_root)[:1]
    traces = await evaluator.evaluate(host.snapshot(), tasks)
    assert len(traces) == 1 and traces[0].split == "evolve" and traces[0].score == 0
    assert traces[0].trajectory_ref and traces[0].extras["env_steps"] == 0
    with pytest.raises(ValueError, match="partition"):
        await evaluator.evaluate(host.snapshot(), tasks, split="test")
    with pytest.raises(ValueError, match="validation"):
        await evaluator.evaluate(host.snapshot(), tasks, split="gate")
