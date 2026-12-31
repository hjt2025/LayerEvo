"""VERL V1 worker hook: episode-equal GRPO loss, zero-advantage filtering, and FA2 from step 0.

Key mathematical properties:
1. Zero-advantage groups (all 8 episodes in a prompt group share identical reward, e.g. all 0 or all 1)
   receive 0 token weight, contributing ZERO policy loss and ZERO KL pullback.
   When every group in a step has zero reward variance, the actor update is cleanly skipped.
2. Active episodes e in E_active (M = |E_active|) with total generated action tokens L_e receive
   per-token weight w_{e,t} = 1 / (M * L_e), so every active trajectory has identical total weight
   1 / M regardless of length (eliminating token-mean length bias).
3. FlashAttention 2 is activated via layerevo.l3.flash_attention from optimizer step 0.
"""

from collections import defaultdict
from functools import wraps
import json
import os
from pathlib import Path


def parse_episode_key(key):
    """Parse VERL V1 key '{uid}_{session}_{turn}' (or '{uid}_{session}' / '{uid}') into (uid, session, turn)."""
    parts = str(key).rsplit('_', 2)
    if len(parts) == 3 and parts[2].isdigit():
        return parts[0], parts[1], int(parts[2])
    parts2 = str(key).rsplit('_', 1)
    if len(parts2) == 2:
        return parts2[0], parts2[1], 0
    return str(key), '0', 0


def compute_episode_token_weights(batch_keys, response_masks, rm_scores, extra_fields=None,
                                  padding_flags=None, zero_var_eps=1e-12):
    """Compute filtered masks and exact episode-equal token weights for a VERL V1 batch.

    Args:
        batch_keys: sequence of length N identifying each row ('{uid}_{session}_{turn}').
        response_masks: sequence of length N of 1D torch tensors (or lists) of 0/1 masks.
        rm_scores: sequence of length N of 1D torch tensors (or floats) of episode rewards.
        extra_fields: optional sequence of length N of dicts (checked for episode_generated_tokens).
        padding_flags: optional sequence of length N of booleans marking padded rows.

    Returns:
        (filtered_masks, weights, stats) where each element matches the shape of response_masks[i].
    """
    import torch

    n = len(batch_keys)
    padding_flags = padding_flags or [False] * n
    extra_fields = extra_fields or [{}] * n

    # Group rows by (uid, session) and track episode terminal reward & total active tokens.
    row_meta = []
    episode_rows = defaultdict(list)
    episode_latest = {}
    episode_tokens = defaultdict(int)
    group_sessions = defaultdict(set)

    for i in range(n):
        if padding_flags[i]:
            row_meta.append(None)
            continue
        uid, session, turn = parse_episode_key(batch_keys[i])
        ep_key = (uid, session)
        mask_t = torch.as_tensor(response_masks[i], dtype=torch.float32)
        tok_count = int((mask_t > 0).sum().item())
        score_val = rm_scores[i]
        reward = float(score_val.sum().item() if hasattr(score_val, 'sum') else score_val)
        row_meta.append((uid, session, turn, mask_t))
        episode_rows[ep_key].append(i)
        episode_tokens[ep_key] += tok_count
        group_sessions[uid].add(session)
        prev = episode_latest.get(ep_key)
        if prev is None or turn >= prev[0]:
            episode_latest[ep_key] = (turn, reward)

    # Identify active (nonzero-variance) prompt groups vs filtered zero-advantage groups.
    active_groups = set()
    filtered_groups = set()
    group_rewards = {}
    for uid, sessions in group_sessions.items():
        ordered = sorted(sessions)
        rewards = [episode_latest[(uid, s)][1] for s in ordered]
        group_rewards[uid] = rewards
        if len(rewards) > 1 and (max(rewards) - min(rewards)) > zero_var_eps:
            active_groups.add(uid)
        else:
            filtered_groups.add(uid)

    active_episodes = {
        ep_key for ep_key in episode_rows
        if ep_key[0] in active_groups and episode_tokens[ep_key] > 0
    }
    filtered_episodes = set(episode_rows) - active_episodes
    m_active = len(active_episodes)

    filtered_masks = []
    weights = []
    active_token_total = 0
    filtered_token_total = 0

    for i in range(n):
        orig_mask = torch.as_tensor(response_masks[i])
        meta = row_meta[i]
        if meta is None:
            filtered_masks.append(torch.zeros_like(orig_mask))
            weights.append(torch.zeros_like(orig_mask, dtype=torch.float32))
            continue
        uid, session, _turn, mask_f = meta
        ep_key = (uid, session)
        active_toks = int((mask_f > 0).sum().item())
        if ep_key in active_episodes:
            w = 1.0 / (m_active * episode_tokens[ep_key])
            filtered_masks.append(orig_mask.clone())
            weights.append((mask_f > 0).to(torch.float32) * w)
            active_token_total += active_toks
        else:
            filtered_masks.append(torch.zeros_like(orig_mask))
            weights.append(torch.zeros_like(orig_mask, dtype=torch.float32))
            filtered_token_total += active_toks

    stats = {
        'total_groups': len(group_sessions),
        'active_groups': len(active_groups),
        'filtered_zero_advantage_groups': len(filtered_groups),
        'total_episodes': len(episode_rows),
        'active_episodes': m_active,
        'filtered_zero_advantage_episodes': len(filtered_episodes),
        'active_action_tokens': active_token_total,
        'filtered_action_tokens': filtered_token_total,
        'group_rewards': group_rewards,
        'episode_tokens': {f'{u}_{s}': c for (u, s), c in episode_tokens.items()},
    }
    return filtered_masks, weights, stats


def episode_equal_ppo_loss(pg_losses, response_mask, episode_token_weights, *,
                           dp_size=1, kld=None, kl_loss_coef=0.0,
                           entropy=None, entropy_coeff=0.0):
    """Aggregate PG, KL, and entropy losses with exact episode-equal weights.

    Because FSDP/DDP averages gradients across dp_size ranks, multiplying the local weighted
    sum by dp_size makes the reduced gradient equal the exact global episode mean:
      (1 / M) * sum_{e in E_active} (1 / L_e) * sum_{s,t} loss(e, s, t).
    Zero-advantage episodes have episode_token_weights == 0 and contribute exact zero loss.
    """
    mask = response_mask.to(pg_losses.dtype)
    eff_w = episode_token_weights.to(pg_losses.dtype) * mask
    pg_loss = (pg_losses * eff_w).sum() * dp_size
    total_loss = pg_loss
    kl_loss = None
    entropy_loss = None
    if entropy is not None and entropy_coeff != 0.0:
        entropy_loss = (entropy * eff_w).sum() * dp_size
        total_loss = total_loss - entropy_coeff * entropy_loss
    if kld is not None:
        kl_loss = (kld * eff_w).sum() * dp_size
        total_loss = total_loss + kl_loss_coef * kl_loss
    return total_loss, pg_loss, kl_loss, entropy_loss


def install():
    """VERL V1 worker_process_setup_hook for LayerEvo."""
    import torch
    from tensordict import TensorDict

    from layerevo.l3.cpu_activation import enable as enable_cpu_activation
    from verl.workers.engine.fsdp import transformer_impl

    transformer_impl.enable_activation_offloading = enable_cpu_activation

    if os.environ.get('LAYEREVO_RESPONSE_ONLY_HEAD', '1') == '1':
        from layerevo.l3.response_head import install as install_response_head
        install_response_head()

    def _resolve_dense_budget(env_key, h20_default, a100_default):
        raw = os.environ.get(env_key, 'auto').strip().lower()
        if raw in ('0', 'off', 'false', 'no'):
            return 0
        if raw and raw != 'auto':
            return int(raw)
        # Never touch torch.cuda.* inside Ray worker_process_setup_hook (runs before CUDA_VISIBLE_DEVICES assignment).
        try:
            import subprocess
            out = subprocess.check_output(
                ['nvidia-smi', '--query-gpu=memory.total', '--format=csv,noheader,nounits'],
                text=True, timeout=5,
            )
            first_mb = int(out.strip().splitlines()[0].strip())
            if first_mb >= 90000:
                return h20_default
        except Exception:
            pass
        return a100_default

    dense_train = _resolve_dense_budget('LAYEREVO_DENSE_PACK_TRAIN_TOKENS', 65536, 52428)
    dense_infer = _resolve_dense_budget('LAYEREVO_DENSE_PACK_INFER_TOKENS', 98304, 81920)
    if dense_train > 0 or dense_infer > 0:
        from layerevo.l3.microbatch_pairs import install_dense_packing
        audit_dir = str(Path(os.environ['VERL_FILE_LOGGER_PATH']).parent.parent / 'performance') if os.environ.get('VERL_FILE_LOGGER_PATH') else None
        install_dense_packing(
            train_token_budget=dense_train,
            infer_token_budget=dense_infer,
            max_pad_ratio=float(os.environ.get('LAYEREVO_DENSE_PACK_MAX_PAD_RATIO', '1.25')),
            audit_root=audit_dir,
        )

    pair_budget = int(os.environ.get('LAYEREVO_PAIRED_MICROBATCH_TOKENS', '0'))
    if pair_budget and os.environ.get('VERL_FILE_LOGGER_PATH'):
        import inspect
        from layerevo.l3.microbatch_pairs import install as install_pairs
        pair_kwargs = {}
        if 'sort_by_length' in inspect.signature(install_pairs).parameters:
            pair_kwargs['sort_by_length'] = os.environ.get('LAYEREVO_SORT_MICROBATCHES_BY_LENGTH') == '1'
        install_pairs(
            pair_budget,
            str(Path(os.environ['VERL_FILE_LOGGER_PATH']).parent.parent / 'performance'),
            **pair_kwargs,
        )

    if metrics_path := os.environ.get('VERL_FILE_LOGGER_PATH'):
        tuning_file = Path(metrics_path).parent / 'flash_attention_tuning.json'
        if not tuning_file.is_file():
            tuning_file.parent.mkdir(parents=True, exist_ok=True)
            tuning_file.write_text(json.dumps({'after_optimizer_step': 0}, indent=2) + '\n')
        from layerevo.l3.flash_attention import install as install_flash_attention
        install_flash_attention(tuning_file)

    if os.environ.get('LAYEREVO_EPISODE_EQUAL_LOSS', '1') != '1':
        return

    from verl.trainer.ppo.core_algos import kl_penalty
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer
    from verl.utils.metric import AggregationType, Metric
    from verl.workers import engine_workers
    from verl.workers.utils import losses as verl_losses
    from verl.workers.utils.padding import no_padding_2_padding, response_to_nested

    # 1. Patch ppo_loss so episode_token_weights replaces global token-mean for both PG & KL.
    if not getattr(verl_losses, '_layerevo_episode_loss', False):
        orig_ppo_loss = verl_losses.ppo_loss

        @wraps(orig_ppo_loss)
        def episode_equal_ppo_loss(config, model_output, data, dp_group=None):
            if 'episode_token_weights' not in data:
                if 'advantages' in data:
                    raise ValueError('Actor update is missing episode token weights')
                return orig_ppo_loss(config, model_output, data, dp_group=dp_group)

            log_prob = no_padding_2_padding(model_output['log_probs'], data)
            entropy = model_output.get('entropy', None)
            if entropy is not None:
                entropy = no_padding_2_padding(entropy, data)

            dp_size = data['dp_size']
            config.global_batch_info['dp_size'] = dp_size
            config.global_batch_info['batch_num_tokens'] = data['batch_num_tokens']
            config.global_batch_info['global_batch_size'] = data['global_batch_size']
            config.global_batch_info['loss_scale_factor'] = config.loss_scale_factor
            metric_aggregation = AggregationType.SUM

            fields = ['response_mask', 'old_log_probs', 'advantages', 'episode_token_weights']
            if 'rollout_is_weights' in data:
                fields.append('rollout_is_weights')
            if 'ref_log_prob' in data:
                fields.append('ref_log_prob')
            padded = data.select(*fields).to_padded_tensor()

            response_mask = padded['response_mask'].to(bool)
            old_log_prob = padded['old_log_probs']
            advantages = padded['advantages']
            ep_weights = padded['episode_token_weights']
            rollout_is_weights = padded.get('rollout_is_weights', None)

            # Compute per-token unaggregated PPO clipped surrogate via ratio & cliprange.
            clip_low = getattr(config, 'clip_ratio_low', None) or config.clip_ratio
            clip_high = getattr(config, 'clip_ratio_high', None) or config.clip_ratio
            negative_approx_kl = torch.clamp(log_prob - old_log_prob, min=-20.0, max=20.0)
            ratio = torch.exp(negative_approx_kl)
            pg_losses1 = -advantages * ratio
            pg_losses2 = -advantages * torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high)
            pg_losses = torch.maximum(pg_losses1, pg_losses2)
            if rollout_is_weights is not None:
                pg_losses = pg_losses * rollout_is_weights

            kld = None
            if config.use_kl_loss:
                kld = kl_penalty(
                    logprob=log_prob,
                    ref_logprob=padded['ref_log_prob'],
                    kl_penalty=config.kl_loss_type,
                )

            policy_loss, pg_loss, kl_loss, entropy_loss = episode_equal_ppo_loss(
                pg_losses=pg_losses,
                response_mask=response_mask,
                episode_token_weights=ep_weights,
                dp_size=dp_size,
                kld=kld,
                kl_loss_coef=config.kl_loss_coef if config.use_kl_loss else 0.0,
                entropy=entropy,
                entropy_coeff=config.entropy_coeff,
            )

            eff_mask = (response_mask & (ep_weights > 0)).to(pg_losses.dtype)
            denom = eff_mask.sum().clamp_min(1.0)
            pg_clipfrac = (((pg_losses2 > pg_losses1).to(pg_losses.dtype)) * eff_mask).sum() / denom
            ppo_kl = ((-negative_approx_kl) * eff_mask).sum() / denom

            metrics = {
                'actor/pg_loss': Metric(value=pg_loss, aggregation=metric_aggregation),
                'actor/pg_clipfrac': Metric(value=pg_clipfrac, aggregation=AggregationType.MEAN),
                'actor/ppo_kl': Metric(value=ppo_kl, aggregation=AggregationType.MEAN),
            }
            if entropy_loss is not None:
                metrics['actor/entropy_loss'] = Metric(value=entropy_loss, aggregation=metric_aggregation)
            if kl_loss is not None:
                metrics['kl_loss'] = Metric(value=kl_loss, aggregation=metric_aggregation)
                metrics['kl_coef'] = config.kl_loss_coef
            return policy_loss, metrics

        verl_losses.ppo_loss = episode_equal_ppo_loss
        engine_workers.ppo_loss = episode_equal_ppo_loss
        verl_losses._layerevo_episode_loss = True

    # 2. Patch PPOTrainer._compute_advantage and _update_actor for zero-advantage filtering & audit.
    if getattr(PPOTrainer, '_layerevo_episode_trainer', False):
        return

    orig_compute_adv = PPOTrainer._compute_advantage
    orig_update_actor = PPOTrainer._update_actor

    def layerevo_compute_advantage(self, batch, metrics):
        import transfer_queue as tq

        batch = orig_compute_adv(self, batch, metrics)
        data = tq.kv_batch_get(
            keys=batch.keys,
            partition_id=batch.partition_id,
            select_fields=['response_mask', 'rm_scores', 'extra_fields'],
        )
        padding_flags = [bool(tag.get('is_padding', False)) for tag in batch.tags]
        extra = [getattr(x, 'data', x) for x in data['extra_fields']]
        _, ep_weights, stats = compute_episode_token_weights(
            batch.keys,
            data['response_mask'],
            data['rm_scores'],
            extra_fields=extra,
            padding_flags=padding_flags,
        )
        if stats['total_episodes'] != len(batch) - sum(padding_flags):
            raise ValueError('LayerEvo requires one training row per episode')
        if any(len(rewards) != self.config.actor_rollout_ref.rollout.n
               for rewards in stats['group_rewards'].values()):
            raise ValueError('Received an incomplete GRPO episode group')
        for mask, fields, padding in zip(data['response_mask'], extra, padding_flags, strict=True):
            if not padding and int(mask.sum()) != fields.get('episode_generated_tokens'):
                raise ValueError('Training mask differs from the sampled action tokens')
        mini_episodes = (self.config.actor_rollout_ref.actor.ppo_mini_batch_size
                         * self.config.actor_rollout_ref.rollout.n)
        num_minibatches = max(1, len(batch) // mini_episodes) if mini_episodes > 0 and len(batch) % mini_episodes == 0 else 1
        if num_minibatches > 1:
            ep_weights = [w * num_minibatches for w in ep_weights]
        out = TensorDict(
            {
                'episode_token_weights': response_to_nested(
                    torch.nn.utils.rnn.pad_sequence(ep_weights, batch_first=True),
                    data['response_mask'],
                ),
            },
            batch_size=len(batch),
        )
        batch = tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=out)
        self._layerevo_last_stats = stats
        metrics['rl/active_groups'] = float(stats['active_groups'])
        metrics['rl/filtered_zero_advantage_groups'] = float(stats['filtered_zero_advantage_groups'])
        metrics['rl/active_episodes'] = float(stats['active_episodes'])
        metrics['rl/active_action_tokens'] = float(stats['active_action_tokens'])
        metrics['rl/filtered_action_tokens'] = float(stats['filtered_action_tokens'])
        return batch

    def layerevo_update_actor(self, batch, metrics):
        stats = getattr(self, '_layerevo_last_stats', None)
        directory = Path(self.config.trainer.default_local_dir).parent / 'episode_updates'
        directory.mkdir(parents=True, exist_ok=True)
        if stats is not None and stats['active_episodes'] == 0:
            # Skip optimizer & KL update completely when every group has zero reward variance.
            metrics['actor/pg_loss'] = 0.0
            metrics['actor/kl_loss'] = 0.0
            metrics['actor/grad_norm'] = 0.0
            metrics['rl/skipped_zero_advantage_step'] = 1.0
            audit = {
                'global_step': self.global_steps,
                'rollout_format': 'whole_trajectory',
                'loss_aggregation': 'episode_equal',
                'zero_advantage_groups_filtered': True,
                'skipped_zero_advantage_step': True,
                'optimizer_updates': 0,
                **stats,
            }
            (directory / f'step{self.global_steps:04d}.json').write_text(
                json.dumps(audit, indent=2) + '\n'
            )
            print(
                f'[LayerEvo] step {self.global_steps}: all {stats["total_groups"]} group(s) '
                'have zero reward variance; skipped actor/KL update.',
                flush=True,
            )
            return batch

        mini_episodes = (self.config.actor_rollout_ref.actor.ppo_mini_batch_size
                         * self.config.actor_rollout_ref.rollout.n)
        if mini_episodes <= 0 or len(batch) % mini_episodes != 0:
            raise ValueError('Rollout batch size must be to be a positive multiple of actor minibatch size')
        num_minibatches = len(batch) // mini_episodes
        result = orig_update_actor(self, batch, metrics)

        metrics['rl/skipped_zero_advantage_step'] = 0.0
        audit = {
            'global_step': self.global_steps,
            'rollout_format': 'whole_trajectory',
            'loss_aggregation': 'episode_equal',
            'zero_advantage_groups_filtered': True,
            'skipped_zero_advantage_step': False,
            'optimizer_updates': num_minibatches,
            **(stats or {}),
        }
        (directory / f'step{self.global_steps:04d}.json').write_text(
            json.dumps(audit, indent=2) + '\n'
        )
        return result

    PPOTrainer._compute_advantage = layerevo_compute_advantage
    PPOTrainer._update_actor = layerevo_update_actor
    PPOTrainer._layerevo_episode_trainer = True
