from __future__ import annotations

import json

import pytest

from layerevo.evolution.trajectory_analysis import (
    TrajectoryInsight,
    analyze_trajectory,
    apply_edits,
    render_l1_rules,
    render_l1_tools,
    render_l2_policy,
    render_rule_set_for_prompt,
    route_layer,
    summarise_pool,
    PROMPT_FULL_RULES,
    sample_insights,
    synthesize_rules,
)
from layerevo.evolution.reflection import QwenSelfReflector, ReflectionTrace


class _ScriptedCompletions:
    """OpenAI-compatible stub that answers by inspecting the prompt."""

    def __init__(self, *, compress=None, analysis=None, synthesis=None):
        self.calls = []
        self._compress = compress
        self._analysis = analysis
        self._synthesis = synthesis

    def create(self, **kwargs):
        self.calls.append(kwargs)
        prompt = kwargs["messages"][1]["content"]
        if "compressing agent trajectories" in prompt:
            payload = self._compress
        elif "per-trajectory analysis stage" in prompt:
            payload = self._analysis
        else:
            payload = self._synthesis
        message = type("Message", (), {"content": json.dumps(payload)})()
        choice = type("Choice", (), {"message": message})()
        return type("Response", (), {"choices": [choice], "usage": None})()


def _reflector(completions: _ScriptedCompletions) -> QwenSelfReflector:
    client = type("Client", (), {"chat": type("Chat", (), {"completions": completions})()})()
    return QwenSelfReflector(client=client)


def _rule(rule_id: str, layer: str, text: str) -> dict:
    return {"id": rule_id, "layer": layer, "operator_family": "prompt_revision", "text": text}


def test_apply_edits_keeps_untouched_rules_verbatim() -> None:
    rules = [_rule("R1", "L1", "always inspect the workbook first"), _rule("R2", "L1", "avoid pandas rebuilds")]
    edited, rejected = apply_edits(rules, [
        {"op": "replace", "rule_id": "R1", "layer": "L1", "operator_family": "prompt_revision",
         "text": "always inspect sheet names and ranges first"},
        {"op": "add", "rule_id": "R3", "layer": "L1", "operator_family": "prompt_revision",
         "text": "verify the answer range after saving", "evidence_task_ids": ["t7"]},
        {"op": "remove", "rule_id": "R2", "layer": "L1", "operator_family": "prompt_revision", "text": ""},
    ], operator_families={"L1": ["prompt_revision"], "L2": ["workflow_graph"]})
    assert rejected == []
    assert [rule["id"] for rule in edited] == ["R1", "R3"]
    assert edited[0]["text"] == "always inspect sheet names and ranges first"


def test_apply_edits_rejects_non_independent_or_unexecutable_edits() -> None:
    rules = [_rule("R1", "L1", "rule one"), _rule("R2", "L1", "rule two")]
    edited, rejected = apply_edits(rules, [
        {"op": "add", "rule_id": "R1", "layer": "L1", "operator_family": "prompt_revision", "text": "dup id"},
        {"op": "replace", "rule_id": "R9", "layer": "L1", "operator_family": "prompt_revision", "text": "unknown"},
        {"op": "remove", "rule_id": "R1", "layer": "L1", "operator_family": "prompt_revision", "text": ""},
        {"op": "replace", "rule_id": "R1", "layer": "L1", "operator_family": "prompt_revision", "text": "same batch"},
        {"op": "add", "rule_id": "R4", "layer": "L3", "operator_family": "lora_sft", "text": "train"},
        {"op": "add", "rule_id": "R5", "layer": "L2", "operator_family": "prompt_revision", "text": "wrong family"},
        {"op": "add", "rule_id": "R6", "layer": "L1", "operator_family": "prompt_revision",
         "text": "rule two", "depends_on": ["R2"]},
        {"op": "add", "rule_id": "R7", "layer": "L1", "operator_family": "prompt_revision", "text": "rule one"},
        {"op": "add", "rule_id": "R8", "layer": "L2", "operator_family": "workflow_graph",
         "text": "Add a pre-execution check to every task"},
    ], operator_families={"L1": ["prompt_revision"], "L2": ["workflow_graph"]})
    reasons = [item["reason"] for item in rejected]
    assert len(rejected) == 8
    assert any("reuses the existing id" in reason for reason in reasons)
    assert any("unknown rule" in reason for reason in reasons)
    assert any("already touches" in reason for reason in reasons)
    assert any("not executable here" in reason for reason in reasons)
    assert any("not executable in L2" in reason for reason in reasons)
    assert any("declared dependent" in reason for reason in reasons)
    assert any("duplicates the text" in reason for reason in reasons)
    assert any("not a JSON policy object" in reason for reason in reasons)
    assert [rule["id"] for rule in edited] == ["R2"]


def test_l2_policy_may_arrive_as_a_parsed_object() -> None:
    edited, rejected = apply_edits([], [
        {"op": "add", "rule_id": "R1", "layer": "L2", "operator_family": "workflow_graph",
         "text": {"add_step": "pre_execution_logic_check"}},
    ], operator_families={"L1": ["prompt_revision"], "L2": ["workflow_graph"]})
    assert rejected == []
    assert json.loads(edited[0]["text"]) == {"add_step": "pre_execution_logic_check"}
    assert render_l2_policy(edited) == {"steps": [{"add_step": "pre_execution_logic_check", "id": "R1"}]}


def test_l1_rule_text_must_be_prose() -> None:
    edited, rejected = apply_edits([], [
        {"op": "add", "rule_id": "R1", "layer": "L1", "operator_family": "prompt_revision",
         "text": {"not": "prose"}},
    ], operator_families={"L1": ["prompt_revision"]})
    assert edited == [] and "must be prose" in rejected[0]["reason"]


def test_no_op_replace_is_refused() -> None:
    edited, rejected = apply_edits([_rule("R1", "L1", "inspect first")], [
        {"op": "replace", "rule_id": "R1", "layer": "L1", "operator_family": "prompt_revision",
         "text": "inspect first"},
    ], operator_families={"L1": ["prompt_revision"]})
    assert edited == [_rule("R1", "L1", "inspect first")]
    assert any("unchanged" in item["reason"] for item in rejected)


def test_batch_layer_locks_the_round_to_one_layer() -> None:
    edited, rejected = apply_edits([], [
        {"op": "add", "rule_id": "R1", "layer": "L1", "operator_family": "prompt_revision", "text": "keep"},
        {"op": "add", "rule_id": "R2", "layer": "L2", "operator_family": "workflow_graph",
         "text": json.dumps({"add_step": "syntax_validation"})},
    ], operator_families={"L1": ["prompt_revision"], "L2": ["workflow_graph"]}, batch_layer="L1")
    assert [rule["id"] for rule in edited] == ["R1"]
    assert any("outside the layer this batch committed to" in item["reason"] for item in rejected)


def test_render_l1_rules_and_l2_policy() -> None:
    rules = [
        _rule("R1", "L1", "inspect first"),
        {"id": "R2", "layer": "L2", "operator_family": "workflow_graph",
         "text": json.dumps({"add_step": "syntax_validation"})},
        {"id": "R3", "layer": "L2", "operator_family": "workflow_graph", "text": "not json"},
    ]
    assert render_l1_rules(rules).splitlines()[0].startswith("### Accumulated skills")
    assert "1. inspect first" in render_l1_rules(rules)
    policy = render_l2_policy(rules)
    assert policy == {"steps": [{"add_step": "syntax_validation", "id": "R2"}]}
    assert render_l1_rules([]) == "" and render_l2_policy([]) == {}


def test_sampling_is_seeded_and_rounds_differ() -> None:
    insights = [{"task_id": f"t{i}"} for i in range(40)]
    first = sample_insights(insights, batch_size=16, seed=1001)
    assert [item["task_id"] for item in sample_insights(insights, batch_size=16, seed=1001)] == [
        item["task_id"] for item in first
    ]
    second = sample_insights(insights, batch_size=16, seed=1002)
    assert [item["task_id"] for item in first] != [item["task_id"] for item in second]
    assert len(first) == 16
    assert len(sample_insights(insights[:5], batch_size=16, seed=1)) == 5


def test_insight_payload_validation() -> None:
    insight = TrajectoryInsight.from_payload(
        {"task_id": "t1", "outcome": "pass", "summary": "did X then Y", "reusable_pattern": "do X"},
        fallback_task_id="fallback",
    )
    assert insight.task_id == "t1" and insight.outcome == "pass"
    with pytest.raises(ValueError):
        TrajectoryInsight.from_payload({"outcome": "maybe", "summary": "x"}, fallback_task_id="t")
    with pytest.raises(ValueError):
        TrajectoryInsight.from_payload({"outcome": "fail", "summary": ""}, fallback_task_id="t")


def test_analyze_trajectory_compresses_long_traces_before_analysing() -> None:
    completions = _ScriptedCompletions(
        compress={"long": "agent tried A, hit a value mismatch, then fixed the range"},
        analysis={"task_id": "long", "outcome": "pass", "summary": "inspected then wrote",
                  "reusable_pattern": "inspect before writing", "failure_cause": "", "evidence": "no error"},
    )
    reflector = _reflector(completions)
    trace = ReflectionTrace(task_id="long", score=1.0, passed=True,
                            trajectory={"conversation": ["x" * 8000, "y" * 3000]})
    insight, step = analyze_trajectory(reflector, trace)
    assert insight.reusable_pattern == "inspect before writing"
    assert step["compression"] and "usage" in step["compression"]
    prompts = [call["messages"][1]["content"] for call in completions.calls]
    assert any("compressing agent trajectories" in prompt for prompt in prompts)
    assert "agent tried A" in "".join(prompts)


def test_synthesize_rules_requires_an_edit_list() -> None:
    completions = _ScriptedCompletions(synthesis={"notes": "nothing to do"})
    reflector = _reflector(completions)
    with pytest.raises(ValueError):
        synthesize_rules(reflector, [{"task_id": "t1"}], [], host_capabilities={"layers": ["L1"]})


def test_synthesize_rules_passes_capabilities_and_rules() -> None:
    completions = _ScriptedCompletions(synthesis={"batch_task_ids": ["t1"], "edits": [], "notes": "ok"})
    reflector = _reflector(completions)
    payload, step = synthesize_rules(
        reflector, [{"task_id": "t1", "summary": "s"}], [_rule("R1", "L1", "existing")],
        host_capabilities={"layers": ["L1"], "executable_l2_steps": {"add_step": ["syntax_validation"]}},
        locked_layer="L1",
    )
    assert payload["notes"] == "ok" and step["raw_response"]
    prompt = step["prompt"]
    assert "existing" in prompt and "syntax_validation" in prompt and "t1" in prompt
    assert "previous_batches" in prompt


def test_synthesis_receives_rejected_rounds_as_counterevidence() -> None:
    completions = _ScriptedCompletions(synthesis={"layer": "L1", "batch_task_ids": [], "edits": [], "notes": "ok"})
    reflector = _reflector(completions)
    _, step = synthesize_rules(
        reflector, [{"task_id": "t1"}], [],
        host_capabilities={"layers": ["L1"]},
        locked_layer="L1",
        previous_batches=[{"batch": "epoch1_batch1", "layer": "L2", "verdict": "rejected",
                          "proposed_edits": [{"op": "add", "rule_id": "R9", "layer": "L2",
                                              "text": {"add_step": "pre_execution_logic_check"}}]}],
    )
    assert "pre_execution_logic_check" in step["prompt"]
    assert "rejected" in step["prompt"]


def test_l1_tool_rules_install_a_module_and_announce_it() -> None:
    edited, rejected = apply_edits([], [
        {"op": "add", "rule_id": "row_guard", "layer": "L1", "kind": "tool",
         "operator_family": "tool_addition", "doc": "safe row deletion helpers",
         "text": "def delete_rows_reverse(ws, rows):\n    for row in sorted(rows, reverse=True):\n        ws.delete_rows(row)\n"},
    ], operator_families={"L1": ["tool_addition"]})
    assert rejected == []
    assert render_l1_tools(edited) == {"row_guard": edited[0]["text"]}
    prose = render_l1_rules(edited)
    assert "/mnt/data/tools/row_guard.py" in prose and "sys.path.insert" in prose
    assert "### Helper modules installed" in prose


def test_l1_tool_needs_a_doc_and_python_body() -> None:
    _, rejected = apply_edits([], [
        {"op": "add", "rule_id": "t1", "layer": "L1", "kind": "tool",
         "operator_family": "tool_addition", "text": "def f(): pass"},
        {"op": "add", "rule_id": "t2", "layer": "L1", "kind": "tool",
         "operator_family": "tool_addition", "doc": "helper", "text": "always inspect first"},
    ], operator_families={"L1": ["tool_addition"]})
    reasons = [item["reason"] for item in rejected]
    assert any("one-line doc" in reason for reason in reasons)
    assert any("does not look like Python" in reason for reason in reasons)


def test_insight_carries_the_semantic_contrast() -> None:
    insight = TrajectoryInsight.from_payload({
        "task_id": "t9", "outcome": "fail", "failure_class": "wrong_answer",
        "summary": "ran clean, wrote the wrong column",
        "required_vs_actual": "required column J, agent wrote column I",
        "reusable_rule": "resolve the target column from the instruction before writing",
        "evidence": "output column I holds the expected values",
    }, fallback_task_id="t9")
    assert insight.failure_class == "wrong_answer"
    assert "column J" in insight.required_vs_actual
    assert insight.reusable_rule
    # An unknown class on a failure falls back to the shallow label.
    loose = TrajectoryInsight.from_payload({"outcome": "fail", "summary": "x", "failure_class": "??"}, "t1")
    assert loose.failure_class == "crash"


def test_apply_edits_accepts_step_name_as_l2_family() -> None:
    """Naming the workflow node instead of the family is not a defect.

    A synthesiser writes ``pre_execution_logic_check`` far more often than
    ``workflow_graph``; the first L1,L1,L2,L2 line lost every one of its L2
    edits to that wording, so the host advertises both names and the check
    keeps refusing only families it cannot run at all.
    """

    edited, rejected = apply_edits([], [
        {"op": "add", "rule_id": "l2_precheck", "layer": "L2",
         "operator_family": "pre_execution_logic_check",
         "text": {"add_step": "pre_execution_logic_check",
                  "only_instruction_types": ["Cell-Level Manipulation"]}},
        {"op": "add", "rule_id": "l2_retrain", "layer": "L2",
         "operator_family": "retrain_everything",
         "text": {"add_step": "pre_execution_logic_check"}},
    ], operator_families={"L1": ["prompt_revision"],
                          "L2": ["workflow_graph", "pre_execution_logic_check"]})
    assert [rule["id"] for rule in edited] == ["l2_precheck"]
    assert len(rejected) == 1
    assert "not executable in L2" in rejected[0]["reason"]


def test_sample_insights_skips_analyses_the_epoch_already_read() -> None:
    """An epoch walks the pool instead of resampling it.

    Once every analysis is excluded the batch is empty, which the driver treats
    as "this epoch is done" rather than as a broken pool.
    """

    insights = [{"task_id": f"t{i}"} for i in range(5)]
    first = sample_insights(insights, batch_size=2, seed=1)
    read = {item["task_id"] for item in first}
    second = sample_insights(insights, batch_size=2, seed=2, exclude=read)
    assert len(second) == 2
    assert not ({item["task_id"] for item in second} & read)
    assert sample_insights(insights, batch_size=2, seed=3,
                           exclude={item["task_id"] for item in insights}) == []


def test_rule_set_in_the_prompt_is_bounded() -> None:
    """A long rule set must not push the synthesis request past the window.

    48 rules of ~700 characters each is 37 kB, which is what killed a run on a
    32k-token server; ids stay visible so edits can still address every rule.
    """

    rules = [{"id": f"R{i}", "layer": "L1", "text": "x" * 800} for i in range(40)]
    rendered = render_rule_set_for_prompt(rules)
    full = json.dumps(rules, ensure_ascii=False)
    assert len(rendered) < len(full) / 2
    assert all(f'"R{i}"' in rendered for i in range(40))
    assert rendered.count("…") == len(rules) - PROMPT_FULL_RULES
    assert '"R39"' in rendered and "x" * 800 in rendered


def test_synthesis_prompt_takes_the_layer_as_given() -> None:
    """The batch knows its layer, so the schema stops asking for it.

    Routing is a separate, pool-wide question; a batch that had to redeclare the
    layer could drift out of the epoch's commitment for no reason.
    """

    completions = _ScriptedCompletions(synthesis={"batch_task_ids": [], "edits": [], "notes": "ok"})
    _, step = synthesize_rules(
        _reflector(completions), [{"task_id": "t1"}], [],
        host_capabilities={"layers": ["L1", "L2"]}, locked_layer="L2",
    )
    prompt = step["prompt"]
    assert "works in L2" in prompt
    assert '"layer": "L1" | "L2"' not in prompt
    assert "Declare the one layer" not in prompt


def test_edits_need_no_layer_field_of_their_own() -> None:
    edited, rejected = apply_edits([], [
        {"op": "add", "rule_id": "R1", "operator_family": "prompt_revision", "text": "inspect first"},
    ], operator_families={"L1": ["prompt_revision"]}, batch_layer="L1")
    assert rejected == []
    assert edited[0]["layer"] == "L1"


def test_global_summary_counts_and_router_pick() -> None:
    """The router reads a picture of the whole pool, not a batch of sixteen."""

    class _TextCompletions:
        def __init__(self):
            self.calls = []

        def create(self, **kwargs):
            self.calls.append(kwargs)
            content = '{"layer": "L2", "rationale": "checks dominate"}'
            if "global-analysis stage" in kwargs["messages"][1]["content"]:
                content = "Most failures are wrong_answer about ranges."
            message = type("Message", (), {"content": content})()
            choice = type("Choice", (), {"message": message})()
            return type("Response", (), {"choices": [choice], "usage": None})()

    completions = _TextCompletions()
    reflector = _reflector(completions)
    insights = [
        {"task_id": "a", "outcome": "fail", "failure_class": "wrong_answer", "summary": "s"},
        {"task_id": "b", "outcome": "fail", "failure_class": "wrong_answer", "summary": "s"},
        {"task_id": "c", "outcome": "pass", "failure_class": "none", "summary": "s"},
    ]
    summary, step = summarise_pool(reflector, insights)
    assert step["counts"] == {"analysed": 3, "outcomes": {"fail": 2, "pass": 1},
                              "failure_classes": {"wrong_answer": 2, "none": 1}}
    assert summary.startswith("Most failures")

    layer, route = route_layer(reflector, global_summary=summary,
                              host_capabilities={"layers": ["L1", "L2"]}, rules=[])
    assert layer == "L2" and route["rationale"] == "checks dominate"
