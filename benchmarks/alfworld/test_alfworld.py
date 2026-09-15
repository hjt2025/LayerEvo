"""ALFWorld adapter tests.

Environment-dependent tests skip when alfworld / ALFWORLD_DATA are absent;
the contextvar tool plumbing and task bookkeeping are always exercised.
"""

from __future__ import annotations

import pytest

from benchmarks.alfworld.env import AlfWorldSession, clean_observation, task_type_of
from benchmarks.alfworld.task import AlfWorldTask
from benchmarks.alfworld.tools import Act, bind_session, get_active_session


class TestTools:
    def test_act_requires_session(self):
        with pytest.raises(RuntimeError):
            Act.fn(action="look")

    def test_bind_session(self):
        class _FakeSession:
            def step(self, action):
                return f"obs for {action}", 0.0, False

        with bind_session(_FakeSession()):
            assert get_active_session() is not None
            out = Act.fn(action="go to drawer 1")
        assert "obs for go to drawer 1" in out
        assert get_active_session() is None

    def test_act_reports_success(self):
        class _WonSession:
            def step(self, action):
                return "the room", 1.0, True

        with bind_session(_WonSession()):
            out = Act.fn(action="done")
        assert "completed successfully" in out


class TestTask:
    def test_requires_game_file(self):
        with pytest.raises(ValueError):
            AlfWorldTask(game_file="")

    def test_task_id_and_type(self, tmp_path):
        game = tmp_path / "valid_unseen" / "pick_and_place_simple" / "scene_1" / "traj_data.json"
        game.parent.mkdir(parents=True)
        game.write_text("{}")
        task = AlfWorldTask(game_file=str(game))
        assert task.task_type == "pick_and_place_simple"
        assert "alfworld:" in task.metadata["task_id"]
        assert task.max_steps == 40

    def test_task_type_of_unknown(self):
        assert task_type_of("traj_data.json") == "unknown"


class TestObservation:
    def test_clean_observation_strips_boilerplate(self):
        obs = "-= Welcome to TextWorld, ALFRED! =-\n\nYou are in a room."
        assert clean_observation(obs) == "You are in a room."

    def test_clean_observation_plain(self):
        assert clean_observation("plain text") == "plain text"


class TestSession:
    def test_session_outcome_before_reset(self):
        session = AlfWorldSession("some/traj_data.json")
        outcome = session.outcome()
        assert outcome["won"] is False
        assert outcome["score"] == 0.0
        assert outcome["n_steps"] == 0

    def test_step_before_reset_raises(self):
        session = AlfWorldSession("some/traj_data.json")
        with pytest.raises(RuntimeError):
            session.step("look")

    def test_reset_requires_alfworld(self):
        pytest.importorskip("alfworld")
        session = AlfWorldSession("nonexistent/traj_data.json")
        with pytest.raises(FileNotFoundError):
            session.reset()