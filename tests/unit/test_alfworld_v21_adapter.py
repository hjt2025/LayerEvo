"""Unit tests for ALFWorld unified SkillOpt v2.1-v2.9 adapter."""

from pathlib import Path

from recipe.agent_benchmarks import isolated_l1, skillopt_v21
from recipe.agent_benchmarks.run_suite import read
from recipe.alfworld import v21_adapter as alfworld


def test_alfworld_registered_in_skillopt_v21_adapters():
    assert 'alfworld' in skillopt_v21.ADAPTERS
    assert skillopt_v21.ADAPTERS['alfworld'] is alfworld
    assert 'alfworld' in skillopt_v21.DEFAULT_SOURCES


def test_alfworld_items_splits_and_contract():
    all_items = alfworld.items()
    assert len(all_items) == 191
    splits = {s: [tid for tid, row in all_items.items() if row['split'] == s] for s in ('train', 'val', 'test')}
    alfworld.validate_splits(splits)
    sample = next(iter(all_items.values()))
    assert sample['question'].startswith('Your task is to:')
    contract = alfworld.l1_contract()
    assert contract['budget']['max_turns'] == 50
    assert 'no external tools' in contract['unavailable'].lower()
    # v2.9 contract validator accepts valid ALFWorld success reflection and rejects false-absence claims.
    isolated_l1.validate_against_contract(
        {'steps': ['Inspect receptacles to locate target object', 'Move object to destination'], 'completion': 'Environment reports reward 1.0'},
        contract,
        is_success=True,
    )


def test_alfworld_operation_views_isolates_valid_commands_from_noops_and_format_errors():
    rows = [
        {
            'sample': 1,
            'passed': True,
            'initial_observation': 'Your task is to: put mug on desk.',
            'steps': [
                {'action': 'go to table 1', 'observation': 'On the table 1, you see a mug 1.', 'environment_action': True, 'format_error': False},
                {'action': 'take cup 1 from table 1', 'observation': 'Nothing happens.', 'environment_action': True, 'format_error': False},
                {'action': '', 'observation': 'Nothing happens.', 'environment_action': True, 'format_error': True},
                {'action': 'take mug 1 from table 1', 'observation': 'You pick up the mug 1 from the table 1.', 'environment_action': True, 'format_error': False},
            ],
        },
        {
            'sample': 2,
            'passed': False,
            'initial_observation': 'Your task is to: put mug on desk.',
            'steps': [
                {'action': 'go to sofa 1', 'observation': 'On the sofa 1, you see nothing.', 'environment_action': True, 'format_error': False},
            ],
        },
    ]
    successful, other, provenance = isolated_l1.operation_views(rows)
    assert len(successful) == 1
    assert [s['action'] for s in successful[0]['steps']] == ['go to table 1', 'take mug 1 from table 1']
    assert len(other) == 2
    assert len(other[0]['steps']) == 2  # Nothing happens + format error isolated into other
    assert provenance[0]['included_original_steps'] == [1, 4]


def test_alfworld_prepare_source_and_skillopt_v21_prepare(tmp_path):
    source = alfworld.prepare_source(tmp_path / 'source')
    assert (source / 'splits.json').exists()
    assert (source / 'manifest.json').exists()
    after = tmp_path / 'ready.json'
    after.write_text('{"state":"complete"}')
    for variant in ('v2.1', 'v2.4', 'v2.6', 'v2.9'):
        out = tmp_path / f'run_{variant}'
        manifest = skillopt_v21.prepare(out, 'alfworld', source, after, variant)
        assert manifest['version'] == f'L1 {variant}'
        assert len(read(out / 'splits.json')['test']) == 134
        if variant in ('v2.6', 'v2.9'):
            assert (out / 'l1_environment_contract.json').exists()
