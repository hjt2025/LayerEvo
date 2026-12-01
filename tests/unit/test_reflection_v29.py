import asyncio
import json
from types import SimpleNamespace

import pytest

from recipe.agent_benchmarks import isolated_l1
from recipe.agent_benchmarks.run_suite import read, write
from recipe.officeqa import v17 as office


def test_contract_guard_rejects_hallucinated_tools_and_absence_completion():
    contract = office.l1_contract()
    valid = {
        'applicability': 'Searching Treasury Bulletins for fiscal figures.',
        'steps': ['Use glob to list candidate files.', 'Call grep with literal keywords.', 'Call read around the matched line.'],
        'completion': 'Extract the matching numerical value and submit inside <answer>...</answer>.',
    }
    isolated_l1.validate_against_contract(valid, contract, is_success=True)

    with pytest.raises(ValueError, match='Hallucinated non-contract tool'):
        isolated_l1.validate_against_contract(
            {**valid, 'steps': ['Call read_instrument(path) to inspect table.']},
            contract, is_success=True,
        )

    with pytest.raises(ValueError, match='Hallucinated non-contract tool'):
        isolated_l1.validate_against_contract(
            {**valid, 'steps': ['{action: gparse_table_cell, context: table}']},
            contract, is_success=True,
        )

    with pytest.raises(ValueError, match='absence'):
        isolated_l1.validate_against_contract(
            {**valid, 'completion': 'Confirm data does not exist and verify absence.'},
            contract, is_success=True,
        )

    with pytest.raises(ValueError, match='unavailable tool'):
        isolated_l1.validate_against_contract(
            {**valid, 'steps': ['Run python to compute the ratio.']},
            contract, is_success=True,
        )


def test_v29_reflect_per_trajectory_separates_success_other_uses_full_mode_and_merges(tmp_path, monkeypatch):
    phase = tmp_path / 'train'
    for sample in range(1, 9):
        passed = sample <= 2
        if passed:
            steps = [{
                'action': json.dumps({'tool_calls': [{'function': {'name': 'grep', 'arguments': '{"pattern":"total"}'}}]}),
                'observation': json.dumps([{'command': 'grep', 'result': f'line {sample}: total 100'}]),
            }]
        else:
            steps = [{
                'action': json.dumps({'tool_calls': [{'function': {'name': 'grep', 'arguments': '{"pattern":"bad.*regex"}'}}]}),
                'observation': json.dumps([{'command': 'grep', 'result': '[no matches]'}]),
            }]
        write(phase / f'sample{sample:02d}.json', [{
            'task_id': 'UID0001',
            'sample': sample,
            'passed': passed,
            'initial_observation': 'Find total figure.',
            'steps': steps,
        }])

    monkeypatch.setattr(isolated_l1, 'tokenizer', lambda: SimpleNamespace(encode=lambda text: text.split()))
    calls = []

    async def fake_ask(model, prompt, path, validate):
        calls.append((path.name, prompt))
        if path.name.startswith('success'):
            payload = {
                'applicability': 'Searching local bulletin tables.',
                'steps': [f'Use grep literally ({path.name}).'],
                'completion': 'Return verified numeric answer inside <answer>...</answer>.',
            }
        else:
            payload = {
                'observed_problems': [f'Literal grep failed on regex ({path.name}).'],
                'unverified_suggestions': ['Use shorter literal keywords.'],
            }
        validate(payload)
        write(path, payload)
        return payload

    monkeypatch.setattr(isolated_l1, 'ask', fake_ask)

    model = SimpleNamespace(
        base_protocol=office.PROTOCOL,
        l1_environment_contract=office.l1_contract(),
        reflection_concurrency=4,
    )
    out = tmp_path / 'analyses'
    results = asyncio.run(isolated_l1.reflect_per_trajectory(model, phase, ['UID0001'], out))
    assert len(results) == 1
    row = results[0]
    assert row['reflection_format'] == isolated_l1.VERSION
    assert row['reflection_method'] == 'per-trajectory-mapreduce-v29'
    assert row['successful_procedure'] is not None
    assert row['other_reflection']['observed_problems']

    # Verify per-trajectory receipts used verbatim full mode (no unnecessary summarization).
    task_dir = out / 'UID0001'
    assert read(task_dir / 'success_s01/receipt.json')['mode'] == 'full'
    assert read(task_dir / 'success_s02/receipt.json')['mode'] == 'full'
    assert read(task_dir / 'other_s03/receipt.json')['mode'] == 'full'
    assert read(task_dir / 'other_s08/receipt.json')['mode'] == 'full'

    # 2 per-traj success + 1 success merge + 6 per-traj other + 1 other merge = 10 calls.
    names = [name for name, _ in calls]
    assert names.count('success.json') == 1
    assert names.count('other.json') == 1
    assert 'success_s01.json' in names and 'success_s02.json' in names
    assert 'other_s03.json' in names and 'other_s08.json' in names
    # Verify strict isolation: success prompts never see failed sample03..08 content.
    for name, prompt in calls:
        if name.startswith('success_s'):
            assert 'bad.*regex' not in prompt
