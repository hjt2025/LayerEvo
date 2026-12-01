"""Train a QLoRA adapter on verified SpreadsheetBench assistant completions."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from contextlib import nullcontext
from pathlib import Path


def tokenize_record(tokenizer, row: dict, max_length: int) -> dict | None:
    if row.get("verification", {}).get("hard_restriction") != 1 or row.get(
        "verification", {}
    ).get("test_case_results") != [1]:
        raise ValueError(f"unverified training record: {row.get('task_id')}")
    prompt = row["prompt_messages"]
    full = [*prompt, {"role": "assistant", "content": row["completion"]}]
    prompt_ids = tokenizer.apply_chat_template(prompt, tokenize=True,
                                                add_generation_prompt=True,
                                                enable_thinking=False)
    full_ids = tokenizer.apply_chat_template(full, tokenize=True,
                                              add_generation_prompt=False,
                                              enable_thinking=False)
    prompt_ids = getattr(prompt_ids, "input_ids", prompt_ids)
    full_ids = getattr(full_ids, "input_ids", full_ids)
    if full_ids[:len(prompt_ids)] != prompt_ids or len(full_ids) <= len(prompt_ids):
        raise ValueError(f"assistant completion is not a target suffix: {row['task_id']}")
    if len(full_ids) > max_length:
        return None
    return {"task_id": row["task_id"], "example_id": row.get("example_id", row["task_id"]),
            "input_ids": full_ids,
            "labels": [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]}


def collate_records(records, pad_token_id):
    width = max(len(record["input_ids"]) for record in records)
    return {
        "input_ids": [[pad_token_id] * (width - len(r["input_ids"])) + r["input_ids"] for r in records],
        "labels": [[-100] * (width - len(r["labels"])) + r["labels"] for r in records],
        "attention_mask": [[0] * (width - len(r["input_ids"])) + [1] * len(r["input_ids"]) for r in records],
    }


def pack_records(records, batch_size, max_batch_tokens):
    if not max_batch_tokens:
        return [records[i:i + batch_size] for i in range(0, len(records), batch_size)]
    batches, current = [], []
    for record in sorted(records, key=lambda r: len(r['input_ids']), reverse=True):
        width = max([len(r['input_ids']) for r in current] + [len(record['input_ids'])])
        if current and (len(current) >= batch_size or width * (len(current) + 1) > max_batch_tokens):
            batches.append(current)
            current = []
        current.append(record)
    if current:
        batches.append(current)
    return batches


def chunked_causal_loss(logits, labels, chunk_tokens=256):
    import torch
    from torch.utils.checkpoint import checkpoint

    targets = labels[:, 1:]
    count = (targets != -100).sum().item()
    if not count:
        raise ValueError('Causal loss has no supervised target tokens')

    def summed_loss(values, expected):
        return torch.nn.functional.cross_entropy(
            values.float().reshape(-1, values.shape[-1]), expected.reshape(-1),
            ignore_index=-100, reduction='sum')

    losses = []
    for start in range(0, targets.shape[1], chunk_tokens):
        end = min(start + chunk_tokens, targets.shape[1])
        expected = targets[:, start:end]
        if not (expected != -100).any():
            continue
        values = logits[:, start:end, :]
        losses.append(checkpoint(summed_loss, values, expected, use_reentrant=False))
    return torch.stack(losses).sum() / count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--initial-adapter", type=Path,
                        help="Continue training an existing LoRA adapter")
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--lr-scheduler", choices=("cosine", "linear"), default="cosine")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-batch-tokens", type=int, default=0)
    parser.add_argument("--activation-offload", action="store_true")
    parser.add_argument("--require-all-records", action="store_true")
    parser.add_argument("--save-each-epoch", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--quantization", choices=("nf4", "bf16"), default="nf4")
    args = parser.parse_args()
    if (args.max_length < 128 or args.rank < 1 or args.epochs < 1 or args.grad_accum < 1 or args.batch_size < 1
            or args.max_steps < 0 or not math.isfinite(args.learning_rate)
            or args.learning_rate <= 0 or not 0 <= args.lora_dropout < 1
            or not 0 <= args.warmup_ratio < 1):
        parser.error("invalid training hyperparameters")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error(f"output directory is not empty: {args.output}")

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForMultimodalLM, AutoTokenizer, BitsAndBytesConfig, get_scheduler

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    rows = [json.loads(line) for line in args.train.open(encoding="utf-8")
            if line.strip()]
    ids = [str(row.get("example_id", row["task_id"])) for row in rows]
    if not rows or len(set(ids)) != len(ids):
        raise ValueError("training data is empty or has duplicate example IDs")
    records = [item for row in rows if (item := tokenize_record(tokenizer, row, args.max_length))]
    from benchmarks.spreadsheetbench.supervision import filter_complete_trajectories
    lengths = {record['example_id']: len(record['input_ids']) for record in records}
    ready_rows = [{**row, 'tokens': {'total': lengths[row.get('example_id', row['task_id'])]}}
                  for row in rows if row.get('example_id', row['task_id']) in lengths]
    validated, _ = filter_complete_trajectories(ready_rows, args.max_length, max_rounds=5)
    if len(validated) != len(ready_rows):
        raise ValueError('Training data contains failed targets or a trajectory without its verified final program')
    if not records:
        raise RuntimeError("no verified examples fit within --max-length")
    if args.require_all_records and len(records) != len(rows):
        raise RuntimeError('Full-trajectory training must retain every record without truncation')
    random.Random(args.seed).shuffle(records)
    quantization = (BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                      bnb_4bit_compute_dtype=torch.bfloat16,
                                      bnb_4bit_use_double_quant=True)
                    if args.quantization == "nf4" else None)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.base_model, quantization_config=quantization, device_map="auto",
        dtype=torch.bfloat16, trust_remote_code=True, low_cpu_mem_usage=True)
    model.config.use_cache = False
    if args.quantization == "nf4":
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False})
        # K-bit preparation promotes frozen embeddings/head/norm parameters to
        # float32. A float32 embedding stream also promotes every residual,
        # which is too costly for complete long trajectories on a 24 GB GPU.
        for parameter in model.parameters():
            if not parameter.requires_grad and parameter.dtype == torch.float32:
                parameter.data = parameter.data.to(torch.bfloat16)
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    if args.initial_adapter:
        if not (args.initial_adapter / "adapter_config.json").is_file():
            parser.error(f"initial adapter is missing: {args.initial_adapter}")
        adapter_config = LoraConfig.from_pretrained(args.initial_adapter)
        adapter_config.lora_dropout = args.lora_dropout
        model = PeftModel.from_pretrained(model, args.initial_adapter, is_trainable=True,
                                         config=adapter_config)
    else:
        model = get_peft_model(model, LoraConfig(
            r=args.rank, lora_alpha=args.rank * 2, lora_dropout=args.lora_dropout,
            target_modules="all-linear", task_type="CAUSAL_LM"))
    model.train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=args.learning_rate)
    batches = pack_records(records, args.batch_size, args.max_batch_tokens)
    batches_per_epoch = len(batches)
    def accumulation_plan(batch_list):
        groups, current, count = [], [], 0
        limit = args.batch_size * args.grad_accum
        for index, batch in enumerate(batch_list):
            if current and count + len(batch) > limit:
                groups.append(current)
                current, count = [], 0
            current.append(index)
            count += len(batch)
        if current:
            groups.append(current)
        return {index: (group[-1], sum(len(batch_list[i]) for i in group)) for group in groups for index in group}, len(groups)

    epoch_batches = [list(batches) for _ in range(args.epochs)]
    for epoch in range(1, args.epochs):
        random.Random(args.seed + epoch).shuffle(epoch_batches[epoch])
    epoch_plans = [accumulation_plan(items) for items in epoch_batches]
    total_steps = sum(count for _, count in epoch_plans)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = min(math.ceil(total_steps * args.warmup_ratio), total_steps - 1)
    scheduler = get_scheduler(args.lr_scheduler, optimizer=optimizer,
                              num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    print(json.dumps({"training_config": {"learning_rate": args.learning_rate,
                     "lora_dropout": args.lora_dropout, "lr_scheduler": args.lr_scheduler,
                     "warmup_ratio": args.warmup_ratio, "warmup_steps": warmup_steps,
                     "total_steps": total_steps, "quantization": args.quantization,
                     "batch_size": args.batch_size, "grad_accum": args.grad_accum,
                     "effective_batch_size": args.batch_size * args.grad_accum}}), flush=True)
    optimizer.zero_grad(set_to_none=True)
    steps = examples_seen = tokens_seen = 0
    losses = []
    update_losses = []
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    for epoch in range(args.epochs):
        batches = epoch_batches[epoch]
        plan = epoch_plans[epoch][0]
        for index, batch_records in enumerate(batches):
            record = batch_records[-1]
            batch = collate_records(batch_records, pad_token_id)
            input_ids = torch.tensor(batch["input_ids"], device="cuda")
            labels = torch.tensor(batch["labels"], device="cuda")
            attention_mask = torch.tensor(batch["attention_mask"], device="cuda")
            target_tokens = max(sum(label != -100 for label in r["labels"]) for r in batch_records)
            # The prompt receives no loss. Qwen3.5 can restrict its large
            # vocabulary projection to the final target tokens, plus the
            # preceding prompt token that predicts the first target token.
            logits_to_keep = target_tokens + 1
            group_end, group_examples = plan[index]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16), \
                    torch.autograd.graph.save_on_cpu(pin_memory=True) if args.activation_offload else nullcontext():
                output = model(input_ids=input_ids, attention_mask=attention_mask,
                               logits_to_keep=logits_to_keep)
                loss = chunked_causal_loss(output.logits, labels[:, -logits_to_keep:])
                (loss * len(batch_records) / group_examples).backward()
            loss_value = float(loss.detach())
            if not math.isfinite(loss_value):
                raise RuntimeError(f'Non-finite training loss at epoch {epoch + 1}, microbatch {index + 1}')
            print(json.dumps({"epoch": epoch + 1, "microbatch": index + 1,
                              "microbatch_loss": loss_value, "batch_size": len(batch_records),
                              "sequence_length": len(batch["input_ids"][0]),
                              "task_ids": [r["task_id"] for r in batch_records]}), flush=True)
            # The multimodal wrapper also returns full vocabulary logits. Keep
            # neither those nor the previous graph alive during the next pass.
            del loss, output, input_ids, labels, attention_mask
            examples_seen += len(batch_records)
            tokens_seen += sum(len(r["input_ids"]) for r in batch_records)
            losses.append(loss_value)
            update_losses.append(loss_value)
            if index == group_end:
                learning_rate = optimizer.param_groups[0]["lr"]
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                steps += 1
                print(json.dumps({"epoch": epoch + 1, "step": steps,
                                  "task_id": record["task_id"], "example_id": record["example_id"],
                                  "length": len(batch["input_ids"][0]), "batch_size": len(batch_records),
                                  "task_ids": [r["task_id"] for r in batch_records],
                                  "loss": sum(update_losses) / len(update_losses),
                                  "learning_rate": learning_rate,
                                  "peak_gpu_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}),
                      flush=True)
                update_losses.clear()
                if args.max_steps and steps >= args.max_steps:
                    break
        if args.save_each_epoch and index + 1 == len(batches):
            checkpoint = args.output / f"epoch{epoch + 1}"
            model.save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)
            checkpoint_manifest = {
                "base_model": args.base_model, "initial_adapter": str(args.initial_adapter) if args.initial_adapter else None,
                "train": str(args.train), "checkpoint_epoch": epoch + 1,
                "planned_epochs": args.epochs, "learning_rate": args.learning_rate,
                "lr_scheduler": args.lr_scheduler, "warmup_ratio": args.warmup_ratio,
                "warmup_steps": warmup_steps, "planned_total_steps": total_steps,
                "completed_steps": steps, "examples_seen": examples_seen,
                "batch_size": args.batch_size, "grad_accum": args.grad_accum,
                "effective_batch_size": args.batch_size * args.grad_accum,
                "lora_rank": model.peft_config["default"].r, "lora_alpha": model.peft_config["default"].lora_alpha,
                "max_length": args.max_length, "seed": args.seed,
                "mean_loss_so_far": sum(losses) / len(losses),
                "same_optimizer_and_scheduler_trajectory": True,
            }
            (checkpoint / "checkpoint_manifest.json").write_text(json.dumps(checkpoint_manifest, indent=2) + "\n")
            print(json.dumps({"saved_epoch_checkpoint": str(checkpoint), **checkpoint_manifest}), flush=True)
        if args.max_steps and steps >= args.max_steps:
            break
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    manifest = {"base_model": args.base_model, "initial_adapter": str(args.initial_adapter)
                if args.initial_adapter else None, "train": str(args.train),
                "max_length": args.max_length, "quantization": "nf4_double_quant"
                if args.quantization == "nf4" else "bf16",
                "seed": args.seed, "lora_rank": model.peft_config["default"].r,
                "lora_alpha": model.peft_config["default"].lora_alpha,
                "learning_rate": args.learning_rate, "lora_dropout": args.lora_dropout,
                "batch_size": args.batch_size, "grad_accum": args.grad_accum,
                "effective_batch_size": args.batch_size * args.grad_accum, "epochs": args.epochs,
                "max_batch_tokens": args.max_batch_tokens, "batches_per_epoch": batches_per_epoch,
                "activation_offload": args.activation_offload,
                "autocast_dtype": "bfloat16",
                "frozen_float_parameter_dtype": "bfloat16",
                "actual_microbatch_sizes": sorted(set(map(len, batches))),
                "loss_aggregation": "mean of microbatch token-mean losses",
                "lr_scheduler": args.lr_scheduler, "warmup_ratio": args.warmup_ratio,
                "warmup_steps": warmup_steps, "total_steps": total_steps,
                "examples_available": len(records), "examples_used": examples_seen,
                "examples_skipped_length": len(rows) - len(records),
                "steps": steps, "tokens": tokens_seen,
                "mean_loss": sum(losses) / len(losses),
                "peak_gpu_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    (args.output / "training_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "trained", "adapter": str(args.output), **manifest}), flush=True)


if __name__ == "__main__":
    main()
