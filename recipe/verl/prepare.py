"""Prepare answer-free data and a task-injected verl configuration."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import subprocess


def prepare(config_path, output):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import yaml

    source = json.loads(Path(config_path).read_text())
    adapter = importlib.import_module(source['adapter_module'])
    rows = adapter.load_training_rows(source)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    data = [
        {
            'prompt': r['prompt'],
            'data_source': source['adapter_module'],
            'agent_name': 'layerevo',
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
    # One distinct prompt per rank, each expanded into the same eight-member GRPO group.
    batch = int(source.get('train_batch_size', world_size))
    if batch < 1:
        raise ValueError('Training prompt batch must be positive')
    if len(rows) % batch:
        raise ValueError('Training data must divide evenly across the global prompt batch')
    environment = {k: source[k] for k in ['max_context', 'max_action_tokens', 'max_rounds']}
    environment['reward_mode'] = source.get('reward_mode', 'progress')
    environment.update(source.get('environment_config', {}))
    environment['rollout_output'] = str(output / 'rollouts')
    environment_path = output / 'environment.json'
    environment_path.write_text(json.dumps(environment, ensure_ascii=False, indent=2) + '\n')
    loop = [{'name': 'layerevo', '_target_': 'recipe.verl.agent_loop.LayerEvoAgentLoop',
             'adapter_module': source['adapter_module'],
             'environment_config': {'literal_json_path': str(environment_path)}}]
    (output / 'agent_loop.yaml').write_text(yaml.safe_dump(loop, sort_keys=False))
    config = {
        'defaults': ['ppo_trainer', '_self_'],
        'hydra': {'searchpath': ['pkg://verl.trainer.config']},
        'algorithm': {'adv_estimator': 'grpo', 'use_kl_in_reward': False},
        # verl constructs both loaders unconditionally; the second loader is unused.
        'data': {'train_files': str(output / 'train.parquet'), 'val_files': str(output / 'train.parquet'),
                 'train_batch_size': batch, 'max_prompt_length': source.get('max_prompt_length', 1536),
                 'max_response_length': source.get('max_response_length', 8192), 'filter_overlong_prompts': False,
                 'truncation': 'error', 'seed': source.get('seed', 2026),
                 'dataloader_num_workers': 0, 'apply_chat_template_kwargs': {'enable_thinking': False}},
        'actor_rollout_ref': {
            'model': {'path': str(Path(source['base_model']).resolve()), 'lora_rank': 16, 'lora_alpha': 32,
                      'exclude_modules': '.*visual.*', 'enable_gradient_checkpointing': True,
                      'enable_activation_offload': source.get('enable_activation_offload', False),
                      'use_remove_padding': False, 'override_config': {'attn_implementation': 'sdpa'},
                      'use_fused_kernels': True, 'fused_kernel_options': {'impl_backend': 'torch'}},
            'actor': {'strategy': 'fsdp2', 'ppo_mini_batch_size': batch,
                      'checkpoint': {'save_lora_only': True},
                      'ppo_micro_batch_size_per_gpu': 1, 'use_dynamic_bsz': False,
                      'use_kl_loss': True, 'kl_loss_coef': source.get('beta', 0.02),
                      'kl_loss_type': 'low_var_kl', 'entropy_coeff': 0.0, 'ppo_epochs': 1,
                      'optim': {'lr': source.get('learning_rate', 1e-6), 'lr_warmup_steps_ratio': source.get('lr_warmup_steps_ratio',0.05),
                                'lr_scheduler_type': 'cosine'},
                      'fsdp_config': {'fsdp_size': n_gpus_per_node if single_node else 1, 'param_offload': offload,
                                      'optimizer_offload': offload, 'model_dtype': 'bf16',
                                      'use_torch_compile': False}},
            'ref': {'strategy': 'fsdp2', 'log_prob_micro_batch_size_per_gpu': 1,
                    'log_prob_use_dynamic_bsz': False,
                    'fsdp_config': {'fsdp_size': n_gpus_per_node if single_node else 1, 'param_offload': offload,
                                    'model_dtype': 'bf16', 'use_torch_compile': False}},
            'rollout': {'name': 'vllm', 'mode': 'async', 'n': 8, 'temperature': 1.0,
                        'seed': source.get('seed', 2026), 'tensor_model_parallel_size': 1,
                        'gpu_memory_utilization': source.get('rollout_gpu_memory_utilization', 0.60),
                        'max_model_len': source['max_context'],
                        'max_num_seqs': source.get('rollout_max_num_seqs', 16),
                        'max_num_batched_tokens': source.get('max_num_batched_tokens', 8192),
                        'load_format': 'safetensors', 'enforce_eager': bool(source.get('enforce_eager', True)),
                        'enable_sleep_mode': True, 'enable_prefix_caching': True,
                        'free_cache_engine': True, 'log_prob_micro_batch_size_per_gpu': 1,
                        'log_prob_use_dynamic_bsz': False,
                        'agent': {'num_workers': world_size, 'default_agent_loop': 'layerevo',
                                  'agent_loop_config_path': str(output / 'agent_loop.yaml')}}},
        'trainer': {'nnodes': nnodes, 'n_gpus_per_node': n_gpus_per_node, 'total_epochs': int(source.get('total_epochs', 1)),
                    'total_training_steps': len(rows) // batch * int(source.get('total_epochs', 1)), 'logger': ['console', 'file'],
                    'project_name': source.get('project_name', 'layerevo_spreadsheet_grpo'), 'experiment_name': output.name,
                    'default_local_dir': str(output / 'checkpoints'), 'max_actor_ckpt_to_keep': source.get('max_actor_ckpt_to_keep', 2),
                    'save_freq': 10, 'test_freq': -1, 'val_before_train': False},
        'ray_kwargs': {'ray_init': {
            **({} if single_node and not source.get('ray_address') else {'address': source.get('ray_address', 'auto')}),
            'runtime_env': {
                'py_executable': None,
                'env_vars': (
                    {'PYTHONUNBUFFERED': '1', 'VERL_FILE_LOGGER_PATH': str(output / 'metrics.jsonl')}
                    if single_node else {
                        'GLOO_SOCKET_IFNAME': 'enp3s0', 'NCCL_SOCKET_IFNAME': 'enp3s0', 'NCCL_IB_DISABLE': '1',
                        'CC': '/home/tsinghua/LayerEvo/.toolchain/bin/x86_64-conda-linux-gnu-gcc',
                        'PYTHONUNBUFFERED': '1', 'VERL_FILE_LOGGER_PATH': str(output / 'metrics.jsonl'),
                    }
                ),
            },
        }},
    }
    config['actor_rollout_ref']['model']['target_modules'] = source.get('lora_target_modules', 'all-linear')
    if 'shuffle_train' in source:
        config['data']['shuffle']=source['shuffle_train']
    if source.get('initial_adapter'):
        settings = json.loads((Path(source['initial_adapter']) / 'adapter_config.json').read_text())
        if (config['actor_rollout_ref']['model']['target_modules'] == 'all-linear'
                and set(settings.get('target_modules', [])) <= {'q_proj', 'v_proj'}):
            raise ValueError('Cannot continue a q/v-only adapter as all-linear; use a new training lineage')
        config['actor_rollout_ref']['model']['lora_adapter_path'] = source['initial_adapter']
    if source.get('total_training_steps'):
        config['trainer']['total_training_steps'] = int(source['total_training_steps'])
    config['trainer']['save_freq'] = source.get('save_freq', 10)
    if source.get('activation_offload_backend') == 'torch':
        config['actor_rollout_ref']['model']['enable_activation_offload'] = True
        config['ray_kwargs']['ray_init']['runtime_env']['worker_process_setup_hook'] = 'recipe.verl.cpu_activation.install'
    if source.get('segmented_action_training'):
        if source.get('activation_offload_backend')!='torch':
            config['ray_kwargs']['ray_init']['runtime_env']['worker_process_setup_hook']='recipe.verl.native_segments.install'
        config['ray_kwargs']['ray_init']['runtime_env']['env_vars']['LAYEREVO_SEGMENTED_ROLLOUT']='1'
        if source.get('response_only_head', True):
            config['ray_kwargs']['ray_init']['runtime_env']['env_vars']['LAYEREVO_RESPONSE_ONLY_HEAD']='1'
        pair_budget=int(source.get('paired_microbatch_tokens',min(16384,source['max_context'])))
        if pair_budget<0:
            raise ValueError('Paired dense batch token budget must be nonnegative')
        if pair_budget:
            if pair_budget>source['max_context']:
                raise ValueError('Paired dense batches must fit within the original context token budget')
            config['ray_kwargs']['ray_init']['runtime_env']['env_vars']['LAYEREVO_PAIRED_MICROBATCH_TOKENS']=str(pair_budget)
        config['ray_kwargs']['ray_init']['runtime_env']['env_vars']['PYTORCH_ALLOC_CONF']='expandable_segments:True'
        config['ray_kwargs']['ray_init']['runtime_env']['env_vars']['LAYEREVO_EMBEDDING_ENDPOINT']=source.get(
            'embedding_endpoint','http://127.0.0.1:28196/v1/embeddings')
        config['actor_rollout_ref']['rollout']['multi_turn']={'enable':True}
        config['actor_rollout_ref']['actor']['loss_agg_mode']='token-mean'
        config['trainer']['use_v1']=True
    if source.get('stop_after_step'):
        config['trainer']['checkpoint_callback_class'] = 'recipe.verl.epoch_boundary.EpochBoundary'
    (output / 'train.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    repo = Path(__file__).resolve().parents[2]
    revision = subprocess.check_output(['git', '-C', str(repo / '.external/verl'),
                                        'rev-parse', 'HEAD'], text=True).strip()
    receipt = {'verl_revision': revision, 'source_config': str(Path(config_path).resolve()),
               'train_sha256': hashlib.sha256(Path(source['train']).read_bytes()).hexdigest(),
               'training_tasks': len(rows), 'heldout_used': False, 'world_size': world_size,
               'prompts_per_step': batch, 'generations_per_prompt': 8,
               'planned_updates': config['trainer']['total_training_steps'],
               'planned_episodes': config['trainer']['total_training_steps'] * batch * 8,
               'total_epochs': config['trainer']['total_epochs'],
               'max_context': source['max_context'], 'max_action_tokens': source['max_action_tokens'],
               'max_rounds': source['max_rounds'], 'attention': 'sdpa', 'remove_padding': False,
               'base_precision': 'bf16', 'training_started': False, 'validation_enabled': False,
               'unused_validation_loader': 'same evolution data; never evaluated',
               'protocol': adapter.training_metadata(source),
               'comparison_notes': ['BF16 base replaces TRL NF4 base',
                                    f'{batch} distinct prompts per update, each expanded to eight trajectories',
                                    'visual modules excluded from LoRA']}
    (output / 'prepared.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    prepare(args.config, args.output)


if __name__ == '__main__':
    main()
