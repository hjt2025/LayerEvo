"""Unit tests for all six benchmark adapters, contracts, and evaluators."""

from __future__ import annotations

from benchmarks.alfworld.text_baseline import extract_action
from benchmarks.docvqa.evaluator import evaluate as eval_docvqa
from benchmarks.livemathematicianbench.vendor.evaluator import evaluate as eval_livemath
from benchmarks.officeqa.vendor.skillopt.evaluator import evaluate as eval_officeqa
from benchmarks.registry import native
from benchmarks.searchqa.evaluator import evaluate as eval_searchqa
from layerevo.protocol import ALL_BENCHMARKS


def test_all_six_adapters_define_valid_contracts():
    for bmk in ALL_BENCHMARKS:
        mod = native(bmk)
        contract = mod.l1_contract()
        assert isinstance(contract, dict)
        assert contract.get('interface')
        assert contract.get('completion')
        assert isinstance(mod.PROTOCOL, str) and mod.PROTOCOL.strip()


def test_evaluators_basic_scoring():
    assert eval_docvqa('<answer>Invoice 2024</answer>', ['Invoice 2024'])['anls'] == 1.0
    assert eval_searchqa('<answer>Abraham Lincoln</answer>', ['Abraham Lincoln'])['em'] == 1.0
    assert eval_officeqa('42.5%', '42.5%')['em'] == 1.0
    choices = [{'label': 'A', 'text': '1'}, {'label': 'B', 'text': '2'}]
    assert eval_livemath('<answer>B</answer>', choices[1], choices)['em'] == 1.0


def test_alfworld_xml_action_extraction():
    assert extract_action('<think>go</think><action>go to desk 1</action>', xml_only=True) == 'go to desk 1'
    assert extract_action('go to desk 1', xml_only=True) == ''
    assert extract_action('<action>a</action><action>b</action>', xml_only=True) == ''
