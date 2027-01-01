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


def test_livemath_catalog_checks_pinned_ids_and_shortcut():
    import pytest
    from benchmarks.livemathematicianbench import adapter
    from layerevo.protocol import load_splits

    splits, _ = load_splits('livemathematicianbench')
    adapter.validate_splits(splits)
    ids = [task for group in splits.values() for task in group]
    rows = [{'id': task, 'choices': [{'text': 'Answer'}], 'correct_choice': {'text': 'Answer'}} for task in ids]
    assert list(adapter.clean_catalog([{'id': 'unlisted'}, *reversed(rows)])) == ids
    with pytest.raises(ValueError, match='Missing'):
        adapter.clean_catalog(rows[1:])
    with pytest.raises(ValueError, match='Duplicate'):
        adapter.clean_catalog(rows + [rows[0]])
    shortcut = {'text': ' One of the remaining options is CORRECT,   but a stronger result can be proven. '}
    for field, value in [('correct_choice', shortcut), ('choices', [shortcut])]:
        with pytest.raises(ValueError, match='contaminated'):
            adapter.clean_catalog([{**rows[0], field: value}, *rows[1:]])
