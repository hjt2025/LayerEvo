"""Import and protocol checks that do not load a model onto either GPU."""

import importlib
from importlib import metadata
import json
from pathlib import Path


def validate_config(path):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    import pyarrow.parquet as pq
    from verl.utils.config import omega_conf_to_dataclass
    from verl.utils.dataset.rl_dataset import RLHFDataset, collate_fn
    from torchdata.stateful_dataloader import StatefulDataLoader

    path = Path(path).resolve()
    with initialize_config_dir(config_dir=str(path.parent), version_base=None):
        config = compose(config_name=path.stem)
    OmegaConf.resolve(config)
    actor = omega_conf_to_dataclass(config.actor_rollout_ref.actor)
    model = omega_conf_to_dataclass(config.actor_rollout_ref.model)
    rollout = omega_conf_to_dataclass(config.actor_rollout_ref.rollout)
    actor.validate(config.trainer.nnodes * config.trainer.n_gpus_per_node,
                   config.data.train_batch_size, config.actor_rollout_ref.model)
    rows = pq.read_table(config.data.train_files).to_pylist()
    lengths = []
    for row in rows:
        tokens = model.tokenizer.apply_chat_template(row['prompt'], tokenize=True,
                                                     add_generation_prompt=True, enable_thinking=False)
        lengths.append(len(getattr(tokens, 'input_ids', tokens)))
    if max(lengths) > config.data.max_prompt_length:
        raise ValueError('Prompt exceeds configured limit')
    dataset = RLHFDataset(config.data.train_files, model.tokenizer, config.data, model.processor)
    loader = StatefulDataLoader(dataset, batch_size=config.data.train_batch_size,
                               num_workers=0, collate_fn=collate_fn, drop_last=True)
    next(iter(loader))
    if len(loader) != config.trainer.total_training_steps:
        raise ValueError('Data loader/optimizer step count mismatch')
    OmegaConf.save(config, path.parent / 'resolved.yaml')
    return {'tasks': len(rows), 'max_prompt_tokens': max(lengths),
            'rollout_backend': rollout.name, 'training_strategy': actor.strategy,
            'optimizer_steps': config.trainer.total_training_steps,
            'config_validated': True}


def main():
    for name in ['verl.trainer.main_ppo', 'verl.workers.engine.fsdp.transformer_impl',
                 'vllm', 'recipe.verl.agent_loop', 'benchmarks.spreadsheetbench.grpo.adapter']:
        importlib.import_module(name)
    report = {'packages': {name: metadata.version(name) for name in
                          ['verl', 'torch', 'vllm', 'transformers', 'ray', 'peft',
                           'flash-linear-attention', 'liger-kernel']},
              'imports_passed': True, 'gpu_model_loaded': False,
              'gpu_training_verified': False, 'attention': 'sdpa', 'remove_padding': False}
    config = Path('runs/spreadsheetbench_verl_qwen35_200_20261015/train.yaml')
    if config.exists():
        report['training_config'] = validate_config(config)
    path = Path('runs/verl_setup_20261015/preflight.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
