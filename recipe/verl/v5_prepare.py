"""Prepare unified VERL V1 + vLLM + FlashAttention 2 training config for LayerEvo v5.

No HF/PEFT training path exists in v5. Every benchmark uses VERL V1 + FSDP2 + vLLM + FA2,
clean sampling (presence_penalty=0.0, top_k=-1, enable_thinking=False), episode-equal loss,
and zero-advantage group filtering.
"""

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess

from recipe.agent_benchmarks.v5 import CONTEXT_RESERVE_TOKENS


def parquet_prompt(row):
    """Convert image placeholders to the format expanded by VERL's RLHFDataset."""
    if 'images' not in row:
        return row['prompt']
    return [
        {**message, 'content': ''.join('<image>\n' if part['type'] == 'image' else part['text']
                                      for part in message['content'])}
        if isinstance(message['content'], list) else message
        for message in row['prompt']
    ]


def prepare_v5(config_path, output):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import yaml

    source = json.loads(Path(config_path).read_text())
    if source.get('segmented_action_training'):
        raise ValueError('Segmented v5 jobs require a fresh whole-trajectory output directory')
    adapter = importlib.import_module(source.get('adapter_module', 'recipe.verl.v5_adapter'))
    rows = adapter.load_training_rows(source)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)

    data = [
        {
            'prompt': parquet_prompt(r),
            'data_source': source.get('adapter_module', 'recipe.verl.v5_adapter'),
            'agent_name': 'layerevo_v5',
            'reward_model': {'style': 'rule', 'ground_truth': ''},
            'extra_info': {'task_id': r['task_id']},
            **({'images': r['images']} if 'images' in r else {}),
        }
        for r in rows
    ]
    pq.write_table(pa.Table.from_pylist(data), output / 'train.parquet')

    world_size = int(source.get('world_size', 2))
    single_node = bool(source.get('single_node', False))
    nnodes = int(source.get('nnodes', 1 if single_node else world_size))
    n_gpus_per_node = int(source.get('n_gpus_per_node', world_size if single_node else 1))
    offload = bool(source.get('offload', not single_node))
    batch = int(source.get('train_batch_size', 1))
    if batch < 1:
        raise ValueError('Training prompt batch must be positive')
    if len(rows) % batch:
        raise ValueError('Training data must divide evenly across the global prompt batch')
    mini_batch = int(source.get('ppo_mini_batch_size', batch))
    if mini_batch < 1 or batch % mini_batch:
        raise ValueError(f'ppo_mini_batch_size={mini_batch} must evenly divide train_batch_size={batch}')
    ppo_mbs = int(source.get('ppo_micro_batch_size_per_gpu', 1))
    logp_mbs = int(source.get('log_prob_micro_batch_size_per_gpu', 1))
    if ppo_mbs < 1 or logp_mbs < 1:
        raise ValueError('Micro batch sizes must be positive')
    # Ensure exact divisibility for (prompts * rollout.n) across world_size GPUs.
    if (mini_batch * 8) % (world_size * ppo_mbs):
        ppo_mbs = 1
    if (batch * 8) % (world_size * logp_mbs):
        logp_mbs = 1

    environment = {k: source[k] for k in ('max_context', 'max_action_tokens', 'max_rounds')}
    environment['reward_mode'] = source.get('reward_mode', 'native_success')
    environment.update(source.get('environment_config', {}))
    src_sampling = dict(environment.get('sampling') or {})
    if src_sampling.get('protocol_version'):
        clean_sampling = src_sampling
    else:
        # Default v5/v6 clean sampling: presence_penalty=0.0, top_k=-1, enable_thinking=False.
        clean_sampling = {'temperature': 1.0, 'top_p': 1.0, 'top_k': -1, 'presence_penalty': 0.0}
    environment['sampling'] = clean_sampling
    if environment.get('l2_selection_mode') == 'weighted-fused-compact-v1':
        environment['l2_alpha'] = float(environment.get('l2_alpha', 0.6))
        environment['l2_min_fused'] = float(environment.get('l2_min_fused', 0.40))
        environment['l2_max_failed'] = int(environment.get('l2_max_failed', 1))
    else:
        environment['l2_min_semantic'] = float(environment.get('l2_min_semantic', 0.6))
    environment['rollout_output'] = str(output / 'rollouts')
    environment['context_reserve_tokens'] = CONTEXT_RESERVE_TOKENS
    environment_path = output / 'environment.json'
    environment_path.write_text(json.dumps(environment, ensure_ascii=False, indent=2) + '\n')

    loop = [{
        'name': 'layerevo_v5',
        '_target_': 'recipe.verl.v5_agent_loop.LayerEvoV5AgentLoop',
        'adapter_module': source.get('adapter_module', 'recipe.verl.v5_adapter'),
        'environment_config': {'literal_json_path': str(environment_path)},
    }]
    (output / 'agent_loop.yaml').write_text(yaml.safe_dump(loop, sort_keys=False))

    # Enable FlashAttention 2 from step 0 on FSDP actor/ref (and vLLM uses FA2 natively).
    (output / 'flash_attention_tuning.json').write_text(
        json.dumps({'after_optimizer_step': 0, 'backend': 'flash_attention_2'}, indent=2) + '\n'
    )

    env_vars = {
        'PYTHONUNBUFFERED': '1',
        'VERL_FILE_LOGGER_PATH': str(output / 'metrics.jsonl'),
        'PYTORCH_ALLOC_CONF': 'expandable_segments:True',
        'LAYEREVO_WHOLE_TRAJECTORY': '1',
        'LAYEREVO_RESPONSE_ONLY_HEAD': '1' if source.get('response_only_head', True) else '0',
        'LAYEREVO_V5_EPISODE_EQUAL_LOSS': '1',
        'LAYEREVO_V5_FILTER_ZERO_ADV': '1',
        **({'LAYEREVO_PROTOCOL_VERSION': os.environ['LAYEREVO_PROTOCOL_VERSION']} if 'LAYEREVO_PROTOCOL_VERSION' in os.environ else {}),
        **({'LAYEREVO_MAX_MODEL_LEN': os.environ['LAYEREVO_MAX_MODEL_LEN']} if 'LAYEREVO_MAX_MODEL_LEN' in os.environ else {}),
        **({'SPREADSHEET_EXEC_PYTHON': os.environ['SPREADSHEET_EXEC_PYTHON']} if 'SPREADSHEET_EXEC_PYTHON' in os.environ else {}),
        **({'SPREADSHEET_BWRAP': os.environ['SPREADSHEET_BWRAP']} if 'SPREADSHEET_BWRAP' in os.environ else {}),
        **({'LAYEREVO_DENSE_PACK_TRAIN_TOKENS': os.environ['LAYEREVO_DENSE_PACK_TRAIN_TOKENS']} if 'LAYEREVO_DENSE_PACK_TRAIN_TOKENS' in os.environ else {}),
        **({'LAYEREVO_DENSE_PACK_INFER_TOKENS': os.environ['LAYEREVO_DENSE_PACK_INFER_TOKENS']} if 'LAYEREVO_DENSE_PACK_INFER_TOKENS' in os.environ else {}),
        **({'LAYEREVO_DENSE_PACK_MAX_PAD_RATIO': os.environ['LAYEREVO_DENSE_PACK_MAX_PAD_RATIO']} if 'LAYEREVO_DENSE_PACK_MAX_PAD_RATIO' in os.environ else {}),
        'LAYEREVO_EMBEDDING_ENDPOINT': source.get(
            'embedding_endpoint', 'http://127.0.0.1:28196/v1/embeddings'
        ),
    }
    if not single_node:
        env_vars.update({
            'GLOO_SOCKET_IFNAME': source.get('net_ifname', 'enp3s0'),
            'NCCL_SOCKET_IFNAME': source.get('net_ifname', 'enp3s0'),
            'NCCL_IB_DISABLE': '1',
            'CC': source.get('gcc_path', '/home/tsinghua/LayerEvo/.toolchain/bin/x86_64-conda-linux-gnu-gcc'),
        })
    pair_budget = int(source.get('paired_microbatch_tokens', 0))
    if pair_budget > 0:
        if pair_budget > source['max_context']:
            raise ValueError('Paired dense batches must fit within max_context')
        env_vars['LAYEREVO_PAIRED_MICROBATCH_TOKENS'] = str(pair_budget)
        if source.get('paired_microbatch_sort_by_length', True):
            env_vars['LAYEREVO_SORT_MICROBATCHES_BY_LENGTH'] = '1'

    total_epochs = int(source.get('total_epochs', 3))
    total_steps = int(source.get('total_training_steps', len(rows) // batch * total_epochs))
    config = {
        'defaults': ['ppo_trainer', '_self_'],
        'hydra': {'searchpath': ['pkg://verl.trainer.config']},
        'algorithm': {'adv_estimator': 'grpo', 'use_kl_in_reward': False},
        'data': {
            'train_files': str(output / 'train.parquet'),
            'val_files': str(output / 'train.parquet'),
            'train_batch_size': batch,
            'max_prompt_length': source['max_context'] - CONTEXT_RESERVE_TOKENS - 1,
            'max_response_length': (source['max_context'] if source['max_rounds'] > 1
                                    else source['max_action_tokens']),
            'filter_overlong_prompts': False,
            'truncation': 'error',
            'seed': source.get('seed', 42),
            'shuffle': bool(source.get('shuffle_train', False)),
            'dataloader_num_workers': 0,
            'apply_chat_template_kwargs': {'enable_thinking': False},
        },
        'actor_rollout_ref': {
            'model': {
                'path': str(Path(source['base_model']).resolve()),
                'lora_rank': int(source.get('lora_rank', 16)),
                'lora_alpha': int(source.get('lora_alpha', 32)),
                'target_modules': source.get('lora_target_modules', 'all-linear'),
                'exclude_modules': source.get('lora_exclude_modules', os.environ.get('LAYEREVO_LORA_EXCLUDE_MODULES', '.*visual.*')),
                'enable_gradient_checkpointing': True,
                'enable_activation_offload': bool(source.get('enable_activation_offload', offload)),
                'use_remove_padding': False,
                # Loaded with sdpa initially and switched to flash_attention_2 from step 0 by flash_attention.py
                # (preserving Torch log-softmax head parity on Qwen3.5 hybrid layers).
                'override_config': {'attn_implementation': source.get('init_attn_implementation', 'sdpa')},
                'use_fused_kernels': (
                    False if 'gemma' in Path(source['base_model']).name.lower()
                    else bool(source.get('use_fused_kernels', True))
                ),
                'fused_kernel_options': {'impl_backend': 'torch'},
            },
            'actor': {
                'strategy': 'fsdp2',
                'ppo_mini_batch_size': mini_batch,
                'checkpoint': {'save_lora_only': True},
                'ppo_micro_batch_size_per_gpu': ppo_mbs,
                'use_dynamic_bsz': False,
                'use_kl_loss': True,
                'kl_loss_coef': float(source.get('beta', 0.02)),
                'kl_loss_type': 'low_var_kl',
                'entropy_coeff': 0.0,
                'ppo_epochs': 1,
                'loss_agg_mode': 'token-sum',  # v5_episode_loss replaces aggregation with exact episode-equal weights
                'optim': {
                    'lr': float(source.get('learning_rate', 1e-6)),
                    'lr_warmup_steps_ratio': float(source.get('lr_warmup_steps_ratio', 0.0)),
                    'lr_scheduler_type': 'cosine',
                },
                'fsdp_config': {
                    'fsdp_size': n_gpus_per_node if single_node else 1,
                    'param_offload': offload,
                    'optimizer_offload': offload,
                    'model_dtype': 'bf16',
                    'use_torch_compile': False,
                },
            },
            'ref': {
                'strategy': 'fsdp2',
                'log_prob_micro_batch_size_per_gpu': logp_mbs,
                'log_prob_use_dynamic_bsz': False,
                'fsdp_config': {
                    'fsdp_size': n_gpus_per_node if single_node else 1,
                    'param_offload': offload,
                    'model_dtype': 'bf16',
                    'use_torch_compile': False,
                },
            },
            'rollout': {
                'name': 'vllm',
                'mode': 'async',
                'n': 8,
                'temperature': float(clean_sampling.get('temperature', 1.0)),
                'top_p': float(clean_sampling.get('top_p', 1.0)),
                'top_k': int(clean_sampling.get('top_k', -1)),
                'seed': source.get('seed', 42),
                'tensor_model_parallel_size': 1,
                'gpu_memory_utilization': float(source.get('rollout_gpu_memory_utilization', 0.60)),
                'max_model_len': int(source['max_context']),
                'max_num_seqs': int(source.get('rollout_max_num_seqs', 16)),
                'max_num_batched_tokens': int(source.get('max_num_batched_tokens', 8192)),
                'load_format': 'safetensors',
                'enforce_eager': bool(source.get('enforce_eager', False)),
                'enable_sleep_mode': True,
                'enable_prefix_caching': True,
                'free_cache_engine': True,
                'log_prob_micro_batch_size_per_gpu': logp_mbs,
                'log_prob_use_dynamic_bsz': False,
                'multi_turn': {'enable': True},
                'agent': {
                    'num_workers': world_size,
                    'default_agent_loop': 'layerevo_v5',
                    'agent_loop_config_path': str(output / 'agent_loop.yaml'),
                },
            },
        },
        'trainer': {
            'nnodes': nnodes,
            'n_gpus_per_node': n_gpus_per_node,
            'total_epochs': total_epochs,
            'total_training_steps': total_steps,
            'logger': ['console', 'file'],
            'project_name': source.get('project_name', f'layerevo_v5_{environment.get("benchmark", "bmk")}_verl'),
            'experiment_name': output.name,
            'default_local_dir': str(output / 'checkpoints'),
            'max_actor_ckpt_to_keep': int(source.get('max_actor_ckpt_to_keep', 3)),
            'save_freq': int(source.get('save_freq', len(rows) // batch)),
            'test_freq': -1,
            'val_before_train': False,
            'use_v1': True,
        },
        'ray_kwargs': {
            'ray_init': {
                **({} if single_node and not source.get('ray_address') else {'address': source.get('ray_address', 'auto')}),
                'runtime_env': {
                    'py_executable': None,
                    'env_vars': env_vars,
                    'worker_process_setup_hook': 'recipe.verl.v5_episode_loss.install',
                },
            }
        },
    }
    if source.get('initial_adapter'):
        config['actor_rollout_ref']['model']['lora_adapter_path'] = source['initial_adapter']
    if source.get('stop_after_step'):
        config['trainer']['checkpoint_callback_class'] = 'recipe.verl.epoch_boundary.EpochBoundary'

    (output / 'train.yaml').write_text(yaml.safe_dump(config, sort_keys=False))

    repo = Path(__file__).resolve().parents[2]
    verl_dir = repo / '.external/verl'
    revision = (
        subprocess.check_output(['git', '-C', str(verl_dir), 'rev-parse', 'HEAD'], text=True).strip()
        if (verl_dir / '.git').exists()
        else 'unknown'
    )
    receipt = {
        'version': 'v5',
        'executor': 'verl_v1_vllm_fa2',
        'rollout_format': 'whole_trajectory',
        'hf_peft_forbidden': True,
        'verl_revision': revision,
        'source_config': str(Path(config_path).resolve()),
        'train_sha256': hashlib.sha256(Path(source['train']).read_bytes()).hexdigest(),
        'training_tasks': len(rows),
        'heldout_used': False,
        'world_size': world_size,
        'prompts_per_step': batch,
        'generations_per_prompt': 8,
        'planned_updates': total_steps,
        'planned_episodes': total_steps * batch * 8,
        'total_epochs': total_epochs,
        'sampling': clean_sampling,
        'attention_backend': 'flash_attention_2',
        'flash_attention_after_step': 0,
        'loss_aggregation': 'episode_equal',
        'filter_zero_advantage_groups': True,
        **(
            {
                'l2_selection_mode': environment['l2_selection_mode'],
                'l2_alpha': environment['l2_alpha'],
                'l2_min_fused': environment['l2_min_fused'],
                'l2_max_failed': environment['l2_max_failed'],
            }
            if environment.get('l2_selection_mode') == 'weighted-fused-compact-v1'
            else {'l2_min_semantic': environment['l2_min_semantic']}
        ),
        'max_context': source['max_context'],
        'max_action_tokens': source['max_action_tokens'],
        'max_rounds': source['max_rounds'],
        'training_started': False,
        'protocol': adapter.training_metadata(source),
    }
    (output / 'prepared.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    print(json.dumps(prepare_v5(args.config, args.output), indent=2))


if __name__ == '__main__':
    main()
