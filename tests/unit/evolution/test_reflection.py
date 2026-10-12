from __future__ import annotations

import json

import pytest

from layerevo.evolution.reflection import QwenSelfReflector, ReflectionTrace, select_four_traces


class _RecordingCompletions:
    """OpenAI-compatible stub that answers by inspecting the prompt."""

    def __init__(self, compress=None):
        self.calls = []
        self._compress = compress

    def create(self, **kwargs):
        self.calls.append(kwargs)
        prompt = kwargs["messages"][1]["content"]
        if "compressing agent trajectories" in prompt:
            if self._compress is None:
                raise RuntimeError("compression endpoint unavailable")
            payload = self._compress
        elif "layer-routing stage" in prompt:
            payload = {"selected_layer": "L1", "success_pattern": "p", "failure_pattern": "f",
                       "rationale": "atomic", "evidence_task_ids": []}
        else:
            payload = {"layer": "L1", "operator_family": "prompt_revision", "patch": {"prompt_append": "x"}}
        message = type("Message", (), {"content": json.dumps(payload)})()
        choice = type("Choice", (), {"message": message})()
        return type("Response", (), {"choices": [choice], "usage": None})()


def _reflector(completions: _RecordingCompletions) -> QwenSelfReflector:
    client = type("Client", (), {"chat": type("Chat", (), {"completions": completions})()})()
    return QwenSelfReflector(client=client)


def _trace(task_id: str, passed: bool, score: float, trajectory: dict | None = None) -> ReflectionTrace:
    return ReflectionTrace(
        task_id=task_id, passed=passed, score=score, trajectory=trajectory or {"events": [task_id]}
    )


def test_seeded_sampling_varies_rounds_and_avoids_previous_ids() -> None:
    pool = (
        [_trace(f"p{i}", True, 1.0) for i in range(4)]
        + [_trace(f"f{i}", False, 0.0) for i in range(4)]
    )
    first = select_four_traces(pool, seed=1)
    assert [t.task_id for t in select_four_traces(pool, seed=1)] == [t.task_id for t in first]
    assert sum(t.passed for t in first) == 2 and sum(not t.passed for t in first) == 2

    used = {t.task_id for t in first}
    second = select_four_traces(pool, seed=2, exclude_task_ids=used)
    assert not (used & {t.task_id for t in second})
    assert sum(t.passed for t in second) == 2 and sum(not t.passed for t in second) == 2


def test_sampling_reuses_excluded_ids_only_when_a_group_runs_out() -> None:
    pool = [_trace("p1", True, 1.0), _trace("f1", False, 0.0), _trace("f2", False, 0.0), _trace("f3", False, 0.0)]
    selected = select_four_traces(pool, seed=3, exclude_task_ids=["p1", "f1"])
    assert len(selected) == 4
    assert [t.task_id for t in selected].count("p1") == 1


def test_long_trajectory_is_compressed_by_the_served_model() -> None:
    long_trace = _trace("long", True, 1.0, {"conversation": ["x" * 6000, "y" * 2000]})
    completions = _RecordingCompletions({"long": "agent tried A, failed with ValueError, then succeeded"})
    artifact = _reflector(completions).reflect(
        [long_trace, _trace("p2", True, 1.0), _trace("f1", False, 0.0), _trace("f2", False, 0.0)],
        host_capabilities={"layers": ["L1"]}, current_agent_state={}, sampling_seed=7,
    )
    assert artifact["compression"]["compressed_task_ids"] == ["long"]
    assert artifact["compression"]["fallback_task_ids"] == []
    assert artifact["compression"]["raw_response"]
    assert "failed with ValueError" in artifact["router_prompt"]
    assert "trajectory_summary" in artifact["router_prompt"]
    # One compression call serves both prompts of the round.
    assert sum("compressing agent trajectories" in call["messages"][1]["content"] for call in completions.calls) == 1


def test_compression_failure_keeps_mechanical_excerpt() -> None:
    long_trace = _trace("long", True, 1.0, {"conversation": ["x" * 6000, "y" * 2000]})
    artifact = _reflector(_RecordingCompletions()).reflect(
        [long_trace, _trace("p2", True, 1.0), _trace("f1", False, 0.0), _trace("f2", False, 0.0)],
        host_capabilities={"layers": ["L1"]}, current_agent_state={},
    )
    assert artifact["compression"]["fallback_task_ids"] == ["long"]
    assert artifact["compression"]["compressed_task_ids"] == []
    assert "trajectory_excerpt" in artifact["router_prompt"]


def test_select_four_is_exact_and_balanced() -> None:
    selected = select_four_traces([
        _trace("p1", True, 1.0), _trace("p2", True, 1.0), _trace("p3", True, 1.0),
        _trace("f1", False, 0.0), _trace("f2", False, 0.0), _trace("f3", False, 0.0),
    ])
    assert len(selected) == 4
    assert sum(t.passed for t in selected) == 2
    assert sum(not t.passed for t in selected) == 2


def test_reflector_records_exactly_four_model_input() -> None:
    class _Completions:
        calls = []

        def create(self, **kwargs):
            self.calls.append(kwargs)
            payload = (
                {"selected_layer": "L1", "success_pattern": "p1", "failure_pattern": "f1", "rationale": "atomic", "evidence_task_ids": ["p1", "f1"]}
                if len(self.calls) == 1
                else {"layer": "L1", "operator_family": "prompt_revision", "patch": {"prompt_append": "x"}}
            )
            message = type("Message", (), {"content": json.dumps(payload)})()
            choice = type("Choice", (), {"message": message})()
            return type("Response", (), {"choices": [choice], "usage": None})()

    completions = _Completions()
    client = type("Client", (), {"chat": type("Chat", (), {"completions": completions})()})()
    reflector = QwenSelfReflector(client=client)
    artifact = reflector.reflect(
        [_trace("p1", True, 1), _trace("p2", True, 1), _trace("f1", False, 0), _trace("f2", False, 0)],
        host_capabilities={"layers": ["L1"]}, current_agent_state={},
    )
    assert artifact["sample_size"] == 4
    assert artifact["sampled_task_ids"] == ["p1", "p2", "f1", "f2"]
    assert artifact["plan"]["routing"]["selected_layer"] == "L1"
    assert artifact["plan"]["candidates"][0]["layer"] == "L1"
    assert len(completions.calls) == 2
    assert "exactly four scored agent" in completions.calls[0]["messages"][1]["content"]
    assert "routing stage has selected L1" in completions.calls[1]["messages"][1]["content"]


class _FlakyCompletions:
    """Answers with broken JSON first, then a valid object."""

    def __init__(self, broken: str, good: str):
        self.calls = []
        self._broken, self._good = broken, good

    def create(self, **kwargs):
        self.calls.append(kwargs)
        content = self._broken if len(self.calls) == 1 else self._good
        message = type("Message", (), {"content": content})()
        choice = type("Choice", (), {"message": message})()
        return type("Response", (), {"choices": [choice], "usage": None})()


def test_ask_json_retries_a_malformed_reply_once() -> None:
    """One truncated reply must not end a run that has hours behind it."""

    completions = _FlakyCompletions('{"layer": "L1", "edits": [', '{"layer": "L1", "edits": []}')
    reflector = _reflector(completions)
    payload, raw, _ = reflector._ask_json("synthesise something")
    assert payload == {"layer": "L1", "edits": []}
    assert len(completions.calls) == 2
    assert "not a single valid JSON object" in completions.calls[1]["messages"][1]["content"]


def test_ask_json_gives_up_after_the_retry() -> None:
    completions = _FlakyCompletions('{"layer": "L1", "edits": [', '{"layer": "L1", "edits": [')
    reflector = _reflector(completions)
    with pytest.raises(ValueError, match="no parseable JSON"):
        reflector._ask_json("synthesise something")
    assert len(completions.calls) == 2


def test_trace_record_carries_the_answer_key_only_when_present() -> None:
    """Evolution trajectories may carry their answer key; held-out ones do not.

    The key is supervision for the analysis stage - it turns "this run failed"
    into "it wrote X where the task wanted Y" - and it has to survive the
    character bound, since it is small and it is what makes the contrast
    checkable.
    """

    from layerevo.evolution.reflection import _bounded_prompt_record

    plain = ReflectionTrace(task_id="t1", score=0.0, passed=False, trajectory={"instruction": "x"})
    assert "ground_truth" not in plain.to_prompt_record()

    keyed = ReflectionTrace(
        task_id="t2", score=0.0, passed=False, trajectory={"instruction": "x" * 400},
        ground_truth={"answer_position": "P2:P3", "expected_values": {"Sheet1!P2": "MMX"}},
    )
    assert keyed.to_prompt_record()["ground_truth"]["expected_values"]["Sheet1!P2"] == "MMX"
    bounded = _bounded_prompt_record(keyed, 80)
    assert bounded["ground_truth"]["answer_position"] == "P2:P3"
