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


def test_installed_ppo_loss_weights_actions_and_backpropagates(monkeypatch):
    """Exercise both worker entry points with real CPU tensors and isolated VERL interfaces."""
    import sys
    from types import SimpleNamespace

    torch = pytest.importorskip('torch')
    from layerevo.l3.episode_loss import install

    class Batch(dict):
        def select(self, *keys):
            return Batch({key: self[key] for key in keys})

        def to_padded_tensor(self):
            return self

    def original_ppo_loss(config, model_output, data, dp_group=None):
        raise AssertionError('Weighted actor updates must use the episode loss')

    losses = SimpleNamespace(ppo_loss=original_ppo_loss)
    workers = SimpleNamespace(ppo_loss=original_ppo_loss)
    modules = {
        'tensordict': dict(TensorDict=Batch),
        'verl.workers.engine.fsdp': dict(transformer_impl=SimpleNamespace()),
        'verl.trainer.ppo.core_algos': dict(kl_penalty=lambda logprob, ref_logprob, kl_penalty: logprob - ref_logprob),
        'verl.trainer.ppo.v1.trainer_base': dict(PPOTrainer=SimpleNamespace(_layerevo_episode_trainer=True)),
        'verl.utils.metric': dict(AggregationType=SimpleNamespace(SUM='sum', MEAN='mean'), Metric=SimpleNamespace),
        'verl.workers': dict(engine_workers=workers),
        'verl.workers.utils': dict(losses=losses),
        'verl.workers.utils.padding': dict(no_padding_2_padding=lambda x, data: x, response_to_nested=None),
    }
    for name, attrs in modules.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**attrs))
    monkeypatch.delenv('VERL_FILE_LOGGER_PATH', raising=False)
    monkeypatch.setenv('LAYEREVO_EPISODE_EQUAL_LOSS', '1')
    for key in ('RESPONSE_ONLY_HEAD', 'DENSE_PACK_TRAIN_TOKENS', 'DENSE_PACK_INFER_TOKENS'):
        monkeypatch.setenv('LAYEREVO_' + key, '0')

    install()
    hook = losses.ppo_loss
    install()
    assert hook is workers.ppo_loss is losses.ppo_loss
    config = SimpleNamespace(
        global_batch_info={}, loss_scale_factor=None, clip_ratio=0.2,
        use_kl_loss=True, kl_loss_type='kl', kl_loss_coef=0.2, entropy_coeff=0.05,
    )
    # Two active episodes have equal total weight despite unequal action counts.
    # The second token in row 1 is masked, and the entire last row is filtered.
    batch = Batch(
        dp_size=1, batch_num_tokens=5, global_batch_size=3,
        response_mask=torch.tensor([[1, 0], [1, 1], [1, 1]]),
        episode_token_weights=torch.tensor([[0.5, 0.5], [0.25, 0.25], [0., 0.]]),
        advantages=torch.tensor([[2., 9.], [-1., -1.], [4., 4.]]),
        old_log_probs=torch.zeros(3, 2), ref_log_prob=torch.full((3, 2), -0.5),
    )
    logp = torch.zeros(3, 2, requires_grad=True)
    entropy = torch.full((3, 2), 2., requires_grad=True)
    loss, metrics = hook(config, {'log_probs': logp, 'entropy': entropy}, batch)
    assert metrics['actor/pg_loss'].value.item() == pytest.approx(-0.5)
    assert metrics['kl_loss'].value.item() == pytest.approx(0.5)
    assert metrics['actor/entropy_loss'].value.item() == pytest.approx(2.)
    assert loss.item() == pytest.approx(-0.5 + 0.2 * 0.5 - 0.05 * 2.)
    loss.backward()
    torch.testing.assert_close(logp.grad, torch.tensor([[-0.9, 0.], [0.3, 0.3], [0., 0.]]))
    torch.testing.assert_close(entropy.grad, torch.tensor([[-0.025, 0.], [-0.0125, -0.0125], [0., 0.]]))
