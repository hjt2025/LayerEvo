import json

import pytest

from recipe.math_evolution.run_six_suite import ARMS, decision_prompt, normalize_rules
from recipe.math_evolution.suite_supervisor import complete
from recipe.math_evolution.train_lora_dual import global_groups


class Tokenizer:
    def encode(self, text):
        return list(range(len(text) // 3))


def test_six_requested_final_epochs():
    assert set(ARMS) == {(mode, layer, 5 if layer == 'free' else 3)
                         for mode in ['frozen', 'on_policy'] for layer in ['free', 'L1', 'L2']}


def test_all_256_records_reach_the_decision_without_subsampling():
    rows = [{'task_id': f'dapo:{i:05d}', 'outcome': 'failed', 'failure_class': 'arithmetic',
             'failure_cause': 'A' * 4000} for i in range(256)]
    prompt = decision_prompt(rows, {'rules': []}, [], 'Choose a layer', Tokenizer())
    assert all(row['task_id'] in prompt for row in rows)
    assert len(Tokenizer().encode(prompt)) <= 27000
    with pytest.raises(AssertionError):
        decision_prompt(rows[:16], {'rules': []}, [], 'Choose a layer', Tokenizer())


def test_l2_replacement_preserves_l1_and_rejects_unsupported_third_call():
    l1 = {'id': 'skill', 'layer': 'L1', 'kind': 'skill', 'text': 'Check domain constraints.'}
    state = {'rules': [l1]}
    payload = {'rules': [{'layer': 'L2', 'text': {'steps': [{'add_step': 'verify_answer'}]}}]}
    rules = normalize_rules(payload, state, 'L2', Tokenizer())
    assert rules[0] == l1
    payload['rules'][0]['text']['steps'] *= 3
    with pytest.raises(ValueError, match='at most two'):
        normalize_rules(payload, state, 'L2', Tokenizer())


@pytest.mark.parametrize('count', [1, 7, 8, 9, 255, 256])
def test_dual_training_covers_each_example_once_with_global_normalization(count):
    seen = []
    for group in global_groups(count):
        shards = [group[rank::2] for rank in range(2)]
        assert not set(shards[0]) & set(shards[1])
        assert sum(len(shard) / len(group) for shard in shards) == 1
        seen.extend(sorted(shards[0] + shards[1]))
    assert seen == list(range(count))


def test_supervisor_requires_both_complete_aime_years_and_final_epoch(tmp_path):
    for year in ['aime2024', 'aime2025']:
        path = tmp_path / 'arms/frozen_l1' / year / 'summary.json'
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({'total': 30, 'total_samples': 360}))
    assert not complete(tmp_path, 'frozen_l1')
    (tmp_path / 'arms/frozen_l1/status.json').write_text(json.dumps({'state': 'complete'}))
    assert complete(tmp_path, 'frozen_l1')
    (tmp_path / 'arms/frozen_l1/aime2025/summary.json').write_text(json.dumps({'total': 30, 'total_samples': 359}))
    assert not complete(tmp_path, 'frozen_l1')
