"""WebShop adapter tests.

Environment-dependent tests skip when WebShop/gym are absent; the contextvar
tool plumbing, task bookkeeping, and instruction parsing are always exercised.
"""

from __future__ import annotations

import pytest

from benchmarks.webshop.env import WebShopSession, extract_instruction
from benchmarks.webshop.task import WebShopTask, load_webshop_tasks, make_task_groups_by_difficulty
from benchmarks.webshop.tools import Act, bind_session, get_active_session


class TestTools:
    def test_act_requires_session(self):
        with pytest.raises(RuntimeError):
            Act.fn(action="search[shoes]")

    def test_bind_session(self):
        class _FakeSession:
            def step(self, action):
                return f"page for {action}", 0.0, False

        with bind_session(_FakeSession()):
            out = Act.fn(action="search[shoes]")
        assert "page for search[shoes]" in out
        assert get_active_session() is None

    def test_act_reports_episode_end(self):
        class _DoneSession:
            def step(self, action):
                return "page", 0.62, True

        with bind_session(_DoneSession()):
            out = Act.fn(action="click[buy now]")
        assert "Episode ended" in out
        assert "0.620" in out


class TestTask:
    def test_requires_session_or_instruction(self):
        with pytest.raises(ValueError):
            WebShopTask(session_id="", instruction="")

    def test_task_id(self):
        task = WebShopTask(session_id="1_1")
        assert task.task_id == "webshop:1_1"
        assert task.metadata["task_id"] == "webshop:1_1"
        assert task.max_steps == 15

    def test_instruction_description(self):
        task = WebShopTask(session_id="2_3", instruction="a red velvet sofa under $300")
        assert "red velvet sofa" in task.description

    def test_bind_observation(self):
        task = WebShopTask(session_id="1_1")
        task.bind_observation("Instruction: find a blue toothbrush [SEP] WebShop landing page")
        assert task.instruction == "find a blue toothbrush"
        assert "WebShop landing page" in task.description

    def test_load_tasks(self):
        tasks = load_webshop_tasks(session_ids=["1_1", "2_2"], max_tasks=1)
        assert len(tasks) == 1
        assert tasks[0].session_id == "1_1"

    def test_difficulty_groups(self):
        tasks = [
            WebShopTask(session_id=f"{i}_1", instruction=("word " * n).strip())
            for i, n in enumerate([5, 20, 40])
        ]
        groups = make_task_groups_by_difficulty(tasks)
        assert set(groups) == {"short", "medium", "long"}
        assert len(groups["short"]) == 1


class TestInstruction:
    def test_extract_with_sep(self):
        obs = "Instruction: buy a cheap lamp [SEP] Welcome to WebShop!"
        assert extract_instruction(obs) == "buy a cheap lamp"

    def test_extract_without_sep(self):
        assert extract_instruction("Instruction: buy tea") == "buy tea"

    def test_extract_plain(self):
        assert extract_instruction("nothing here") == "nothing here"


class TestSession:
    def test_outcome_before_reset(self):
        session = WebShopSession("1_1")
        outcome = session.outcome()
        assert outcome["won"] is False
        assert outcome["session_id"] == "1_1"
        assert outcome["n_steps"] == 0

    def test_step_before_reset_raises(self):
        session = WebShopSession("1_1")
        with pytest.raises(RuntimeError):
            session.step("search[shoes]")

    def test_reset_requires_webshop(self):
        pytest.importorskip("gym")
        pytest.importorskip("web_agent_site.envs")
        session = WebShopSession("definitely_not_a_real_session")
        with pytest.raises(Exception):
            session.reset()
