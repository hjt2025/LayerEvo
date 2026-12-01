"""Two-node LoRA SFT with global example weighting and atomic resumable steps."""

import argparse
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path


def global_groups(count, batch=8):
    return [list(range(start, min(start + batch, count))) for start in range(0, count, batch)]


def main():
    import torch
    import torch.distributed as dist
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration, get_cosine_schedule_with_warmup
    from recipe.math_evolution.train_lora import encode_example, assistant_loss, collate_examples
    from recipe.math_evolution.run_experiment import write
    from recipe.math_evolution.lora import target_modules

    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--initial-adapter', default='')
    parser.add_argument('--target-modules-json', default=None)
    parser.add_argument('--max-length', type=int, default=4096)
    parser.add_argument('--keep-step-checkpoints', type=int, default=0)
    args = parser.parse_args()
    targets = target_modules(args.output, json.loads(args.target_modules_json) if args.target_modules_json else None)
    rank = int(os.environ['RANK'])
    torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', 0)))
    dist.init_process_group('nccl', timeout=timedelta(minutes=15))
    assert dist.get_world_size() == 2
    torch.manual_seed(6000)
    model_path = Path('/home/tsinghua/LayerEvo/.models/Qwen3.5-4B')
    args.output.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    examples, excluded = [], []
    with args.data.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get('encoding') == 'tool_step':
                from recipe.agent_benchmarks.training import encode_step
                encoded = encode_step(tokenizer, record, args.max_length)
            else:
                encoded = encode_example(tokenizer, record, args.max_length)
            if encoded is None:
                excluded.append(record['task_id'])
            else:
                examples.append((record['task_id'], encoded))
    if not examples:
        raise ValueError(f'No complete verified solutions fit {args.max_length} tokens')
    digest = hashlib.sha256(json.dumps(examples).encode()).hexdigest()
    hashes = [None, None]
    dist.all_gather_object(hashes, digest)
    assert len(set(hashes)) == 1, 'Training tokenization differs between GPU nodes'
    groups = global_groups(len(examples))
    model = Qwen3_5ForConditionalGeneration.from_pretrained(model_path, local_files_only=True,
                                                          dtype=torch.bfloat16, attn_implementation='sdpa')
    if args.initial_adapter:
        model = PeftModel.from_pretrained(model, args.initial_adapter, is_trainable=True)
        if targets == 'all-linear' and set(model.peft_config['default'].target_modules) <= {'q_proj', 'v_proj'}:
            raise ValueError('Cannot continue a q/v-only adapter as all-linear; use a new training lineage')
    else:
        model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=16, lora_alpha=32,
                                               lora_dropout=0, target_modules=targets,
                                               exclude_modules='.*visual.*' if targets == 'all-linear' else None,
                                               bias='none'))
    model.to('cuda')
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    model.train()
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    assert params and all('lora_' in name for name in params)
    optimizer = torch.optim.AdamW(params.values(), lr=1e-5)
    warmup = min(len(groups) - 1, max(1, math.ceil(len(groups) * .05)))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup, len(groups))
    manifest = {'data_sha256': hashlib.sha256(args.data.read_bytes()).hexdigest(),
                'encoded_sha256': digest, 'initial_adapter': args.initial_adapter,
                'rank': 16, 'alpha': 32, 'learning_rate': 1e-5, 'epochs': 1,
                'effective_batch': 8, 'micro_batch_per_gpu': 1, 'world_size': 2,
                'dropout': 0, 'warmup_ratio': .05, 'scheduler': 'cosine',
                'max_length': args.max_length, 'overlength_policy': 'discard whole examples; no truncation',
                'train_ids': [key for key, _ in examples], 'excluded_ids': excluded,
                'loss_mask': 'assistant tokens only', 'target_modules': targets}
    manifest_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    existing = sorted(args.output.glob(f'step_*_rank{rank}.pt'))
    available = [int(p.name.split('_')[1]) for p in existing]
    steps_per_rank = [None, None]
    dist.all_gather_object(steps_per_rank, available)
    common = set(steps_per_rank[0]) & set(steps_per_rank[1])
    completed = max(common, default=0)
    if completed:
        state = torch.load(args.output / f'step_{completed:04d}_rank{rank}.pt', map_location='cpu', weights_only=False)
        assert state['manifest_hash'] == manifest_hash, 'Resume configuration changed'
        for name, p in params.items():
            p.data.copy_(state['parameters'][name].to(p.device))
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        torch.set_rng_state(state['cpu_rng'])
        torch.cuda.set_rng_state(state['cuda_rng'])
    if rank == 0:
        write(args.output / 'manifest.json', manifest)
    initial = {name: p.detach().cpu().clone() for name, p in params.items()}
    for index in range(completed, len(groups)):
        group = groups[index]
        optimizer.zero_grad(set_to_none=True)
        loss_value = torch.zeros((), device='cuda')
        for position in group[rank::2]:
            inputs, labels, mask = collate_examples([examples[position]], tokenizer.pad_token_id or 0, 'cuda')
            loss = assistant_loss(model, inputs, labels, mask)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite SFT loss')
            (loss / len(group)).backward()
            loss_value += loss.detach() / len(group)
            del inputs, labels, mask, loss
        for p in params.values():
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        dist.all_reduce(loss_value, op=dist.ReduceOp.SUM)
        torch.nn.utils.clip_grad_norm_(params.values(), 1.0)
        optimizer.step()
        scheduler.step()
        state = {'manifest_hash': manifest_hash,
                 'parameters': {name: p.detach().cpu() for name, p in params.items()},
                 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                 'cpu_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state()}
        checkpoint = args.output / f'step_{index + 1:04d}_rank{rank}.pt'
        tmp = checkpoint.with_suffix('.tmp')
        torch.save(state, tmp)
        tmp.replace(checkpoint)
        if args.keep_step_checkpoints:
            for old in sorted(args.output.glob(f'step_*_rank{rank}.pt'))[:-args.keep_step_checkpoints]:
                old.unlink()
        if rank == 0:
            write(args.output / 'progress.json', {'step': index + 1, 'total_steps': len(groups),
                                                 'loss': float(loss_value), 'world_size': 2})
            print(json.dumps({'stage': 'dual_l3_training', 'step': index + 1,
                              'total_steps': len(groups), 'loss': float(loss_value)}), flush=True)
    checksum = hashlib.sha256()
    for p in params.values():
        checksum.update(p.detach().float().cpu().numpy().tobytes())
    final_hashes = [None, None]
    dist.all_gather_object(final_hashes, checksum.hexdigest())
    assert final_hashes[0] == final_hashes[1], 'The GPU replicas diverged'
    changed = sum(not torch.equal(initial[name], p.detach().cpu()) for name, p in params.items())
    if completed < len(groups) and not changed:
        raise RuntimeError('SFT did not update LoRA parameters')
    if rank == 0:
        adapter = args.output / 'adapter'
        model.save_pretrained(adapter)
        tokenizer.save_pretrained(adapter)
        write(args.output / 'result.json', {'trained': True, 'world_size': 2, 'train_steps': len(groups),
                                           'examples': len(examples), 'adapter': str(adapter.resolve()),
                                           'replica_hashes': final_hashes, 'manifest_hash': manifest_hash})
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
