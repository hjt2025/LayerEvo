"""Task-independent GRPO+QLoRA trainer; task semantics enter through an adapter."""

import argparse
from dataclasses import asdict
from functools import partial
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path

from layerevo.rl.grpo import GRPOTrainingConfig, environment_reward
from recipe.trl.rollout import TRLGRPORollout


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def make_config(config):
    from trl import GRPOConfig
    settings = GRPOTrainingConfig.from_mapping(config)
    return GRPOConfig(output_dir=str(Path(settings.output).resolve()), max_steps=settings.max_steps,
            per_device_train_batch_size=settings.batch_size, gradient_accumulation_steps=settings.grad_accum,
            generation_batch_size=settings.effective_batch, num_generations=settings.num_generations,
            max_completion_length=settings.max_action_tokens, learning_rate=settings.learning_rate,
            warmup_steps=math.ceil(settings.max_steps * settings.warmup_ratio), lr_scheduler_type='cosine',
            temperature=settings.temperature, beta=settings.beta, loss_type='grpo', scale_rewards='group',
            chat_template_kwargs={'enable_thinking': settings.enable_thinking}, use_vllm=False,
            bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
            logging_steps=1, save_steps=settings.save_steps, save_total_limit=2, report_to='none',
            use_liger_kernel=settings.use_liger_kernel,
            ddp_backend='nccl', ddp_find_unused_parameters=True, ddp_timeout=3600,
            remove_unused_columns=False, seed=settings.seed)


def main(default_config=None, default_workdir=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=default_config, required=default_config is None)
    parser.add_argument('--workdir', type=Path, default=default_workdir or Path.cwd())
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--resume-from', type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.resolve().read_text())
    os.chdir(args.workdir)
    if importlib.metadata.version('trl') != '1.14.1':
        raise RuntimeError('Custom rollout API is tested with TRL 1.14.1; use the pinned GRPO environment')
    settings = GRPOTrainingConfig.from_mapping(config)
    if not args.preflight and settings.world_size != int(os.environ.get('WORLD_SIZE', '1')):
        raise ValueError('Configured world_size does not match the distributed launcher')
    adapter = importlib.import_module(config['adapter_module'])
    rows = adapter.load_training_rows(config)
    if not rows or any('prompt' not in row for row in rows):
        raise ValueError('Task adapter must return nonempty prompt rows')
    options = make_config(config)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(settings.base_model, trust_remote_code=True, padding_side='left')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    for row in rows:
        ids = tokenizer.apply_chat_template(row['prompt'], tokenize=True, add_generation_prompt=True,
                                            enable_thinking=settings.enable_thinking)
        ids = getattr(ids, 'input_ids', ids)
        if len(ids) >= settings.max_context:
            raise ValueError('Task prompt exceeds context; no truncation')
    metadata = adapter.training_metadata(config) if hasattr(adapter, 'training_metadata') else {}
    manifest = {'config': config, 'common_settings': asdict(settings), 'training_tasks': len(rows),
                'thinking': settings.enable_thinking, 'environment_tokens_supervised': False,
                'history_tokenization': 'preserve_sampled_ids; no retokenization of prior actions',
                'dataset_sha256': hashlib.sha256(Path(settings.train).read_bytes()).hexdigest(),
                'task_metadata': metadata,
                'packages': {p: importlib.metadata.version(p) for p in ['torch', 'transformers', 'trl', 'peft', 'accelerate', 'bitsandbytes']}}
    if args.preflight:
        print(json.dumps({'preflight': 'passed', **manifest}, indent=2))
        return
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for QLoRA training')
    output = Path(settings.output)
    if output.exists() and any(output.iterdir()) and not args.resume_from:
        raise ValueError('Output exists; use a new directory or explicit --resume-from')
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForMultimodalLM, BitsAndBytesConfig
    from trl import GRPOTrainer
    from transformers import TrainerCallback
    import time

    class ProgressCallback(TrainerCallback):
        started = time.time()

        def on_step_end(self, args, state, control, **kwargs):
            rank = int(os.environ.get('RANK', '0'))
            path = output / f'progress_rank{rank}.json'
            write_json(path, {'stage': 'training', 'rank': rank, 'step': state.global_step,
                             'max_steps': state.max_steps, 'epoch': state.epoch,
                             'elapsed_seconds': time.time() - self.started})

        def on_log(self, args, state, control, logs=None, **kwargs):
            if int(os.environ.get('RANK', '0')) == 0:
                write_json(output / 'latest_metrics.json', {'step': state.global_step, **(logs or {})})
    architecture = AutoConfig.from_pretrained(settings.base_model, trust_remote_code=True)
    loader = AutoModelForMultimodalLM if hasattr(architecture, 'vision_config') else AutoModelForCausalLM
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                    bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True
                    ) if settings.quantization == 'nf4' else None
    model = loader.from_pretrained(settings.base_model, trust_remote_code=True,
                dtype=torch.bfloat16, device_map={'': 0}, quantization_config=quantization)
    lora = LoraConfig(r=settings.rank, lora_alpha=settings.alpha, lora_dropout=settings.dropout,
                      target_modules='all-linear', task_type='CAUSAL_LM')
    trainer = GRPOTrainer(model=model, args=options, train_dataset=Dataset.from_list(rows),
                processing_class=tokenizer, peft_config=lora, reward_funcs=environment_reward,
                callbacks=[ProgressCallback()],
                rollout_func=TRLGRPORollout(output / 'rollouts', max_context=settings.max_context,
                    max_rounds=settings.max_rounds, enable_thinking=settings.enable_thinking,
                    env_factory=partial(adapter.create_environment, config=config)))
    for parameter in trainer.model.parameters():
        if not parameter.requires_grad and parameter.dtype == torch.float32:
            parameter.data = parameter.data.to(torch.bfloat16)
    if trainer.is_world_process_zero():
        write_json(output / 'protocol.json', manifest)
    trainer.train(resume_from_checkpoint=str(args.resume_from) if args.resume_from else None)
    trainer.save_model(str(output / 'adapter'))
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(output / 'adapter')
        write_json(output / 'completed.json', {'global_step': trainer.state.global_step})
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
