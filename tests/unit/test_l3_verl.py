"""Unit tests for Layer 3 VERL sampling hygiene and episode-equal GRPO loss."""

from __future__ import annotations

import pytest

from layerevo.l3.agent_loop import resolve_sampling_params


def test_resolve_sampling_params_default_clean():
    params = resolve_sampling_params({'temperature': 0.7, 'max_new_tokens': 1024})
    assert 'max_new_tokens' not in params
    assert params['temperature'] == 1.0
    assert params['top_p'] == 1.0
    assert params['presence_penalty'] == 0.0
    assert params['top_k'] == -1


def test_verl_preserves_seed_and_disables_sampling_filters():
    params = resolve_sampling_params({'seed': 42, 'top_k': 40, 'presence_penalty': 2.0, 'min_p': 0.5})
    assert params == {'seed': 42, 'top_k': -1, 'temperature': 1.0, 'top_p': 1.0, 'presence_penalty': 0.0}


def test_dense_packing_preserves_every_sample():
    pytest.importorskip('torch')
    from layerevo.l3.dense_packing import plan_dense_groups, reconcile_group_count

    lengths = [7, 2, 8, 2, 7, 3]
    groups = plan_dense_groups(lengths, token_budget=16)
    groups = reconcile_group_count(groups, lengths, target_count=5)
    assert len(groups) == 5
    assert sorted(i for group in groups for i in group) == list(range(len(lengths)))
    assert all(max(lengths[i] for i in group) * len(group) <= 16 for group in groups)


def test_episode_equal_token_weights_and_zero_advantage_filtering():
    torch = pytest.importorskip('torch')
    from layerevo.l3.episode_loss import compute_episode_token_weights

    # Group A (zero variance: both episodes reward=1.0 -> filtered out)
    # Group B (mixed: ep1 len=2 reward=1.0, ep2 len=4 reward=0.0 -> active, equal episode weight 0.5 each)
    batch_keys = ['grpA_s0_0', 'grpA_s1_0', 'grpB_s0_0', 'grpB_s1_0']
    response_masks = [
        torch.tensor([1, 1, 0, 0], dtype=torch.float32),
        torch.tensor([1, 1, 0, 0], dtype=torch.float32),
        torch.tensor([1, 1, 0, 0], dtype=torch.float32),
        torch.tensor([1, 1, 1, 1], dtype=torch.float32),
    ]
    rm_scores = [
        torch.tensor([0.0, 1.0, 0.0, 0.0]),
        torch.tensor([0.0, 1.0, 0.0, 0.0]),
        torch.tensor([0.0, 1.0, 0.0, 0.0]),
        torch.tensor([0.0, 0.0, 0.0, 0.0]),
    ]
    filtered, weights, stats = compute_episode_token_weights(batch_keys, response_masks, rm_scores)
    assert stats['active_groups'] == 1
    assert stats['filtered_zero_advantage_groups'] == 1
    assert stats['active_episodes'] == 2
    assert float(weights[0].sum()) == pytest.approx(0.0)
    assert float(weights[1].sum()) == pytest.approx(0.0)
    assert float(weights[2].sum()) == pytest.approx(0.5)
    assert float(weights[3].sum()) == pytest.approx(0.5)
    assert float(filtered[0].sum()) == 0.0
    assert float(filtered[2].sum()) == 2.0
    assert float(filtered[3].sum()) == 4.0
