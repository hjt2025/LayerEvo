"""Train a LoCoMo QA LoRA adapter from labeled evolution-set rolls only."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from benchmarks.locomo.runtime import _LOCOMO_SYSTEM


def make_examples(roll: Path, *, allowed_question_ids: set[str], prompt_append: str = "") -> list[dict]:
    examples = []
    seen = set()
    for line in roll.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        question_id = row.get("question_id")
        if not question_id or question_id in seen:
            raise ValueError("training roll has missing or duplicate question_id")
        if question_id not in allowed_question_ids:
            raise ValueError(f"question is outside the evolution split: {question_id}")
        seen.add(question_id)
        if "gold" not in row or "memory_excerpt" not in row:
            raise ValueError("training roll must contain gold and memory_excerpt")
        memory = row["memory_excerpt"]
        context = f"Retrieved Memories:\n{memory}" if memory.strip() else "(No relevant memories found)"
        examples.append({
            "question_id": question_id,
            "system": _LOCOMO_SYSTEM + ("\n\n" + prompt_append if prompt_append else ""),
            "user": f"{context}\n\nQuestion: {row['question']}\n\nAnswer:",
            "memory": memory,
            "question": row["question"],
            "answer": str(row["gold"]),
        })
    if not examples:
        raise ValueError("empty training roll")
    return examples


def tokenize_example(tokenizer, example: dict, max_length: int) -> dict | None:
    memory = example["memory"]
    limit = len(memory)
    while True:
        recalled = memory[:limit]
        context = f"Retrieved Memories:\n{recalled}" if recalled.strip() else "(No relevant memories found)"
        user = f"{context}\n\nQuestion: {example['question']}\n\nAnswer:"
        prompt = [{"role": "system", "content": example["system"]},
                  {"role": "user", "content": user}]
        full = [*prompt, {"role": "assistant", "content": example["answer"]}]
        prompt_tokens = tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True,
                                                      enable_thinking=False)
        full_tokens = tokenizer.apply_chat_template(full, tokenize=True, add_generation_prompt=False,
                                                    enable_thinking=False)
        prompt_ids = getattr(prompt_tokens, "input_ids", prompt_tokens)
        full_ids = getattr(full_tokens, "input_ids", full_tokens)
        if len(full_ids) <= max_length:
            if len(full_ids) <= len(prompt_ids) or full_ids[:len(prompt_ids)] != prompt_ids:
                raise ValueError("chat template prompt is not a prefix of the labeled example")
            return {"input_ids": full_ids,
                    "labels": [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]}
        if limit == 0:
            return None
        limit = max(0, limit - max(128, limit // 4))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roll", type=Path, required=True)
    parser.add_argument("--train-split", type=Path, required=True,
                        help="the 154-question evolution JSON; held-out IDs are rejected")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--parent-adapter", type=Path)
    parser.add_argument("--prompt-append", type=Path)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--grad-accum", type=int, default=4)
    args = parser.parse_args()
    if args.rank < 1 or args.epochs < 1 or args.max_length < 128 or args.grad_accum < 1:
        parser.error("invalid training hyperparameters")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error(f"output directory is not empty: {args.output}")
    prompt_append = args.prompt_append.read_text(encoding="utf-8") if args.prompt_append else ""
    split = json.loads(args.train_split.read_text(encoding="utf-8"))
    allowed = {f"{row['sample_id']}:{qa['_source_index']}" for row in split for qa in row["qa"]}
    if len(allowed) != 154:
        raise ValueError(f"expected 154 unique evolution questions, found {len(allowed)}")
    examples = make_examples(args.roll, allowed_question_ids=allowed, prompt_append=prompt_append)

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForMultimodalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; LoRA training requires a GPU")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    records = [record for example in examples if (record := tokenize_example(tokenizer, example, args.max_length))]
    if not records:
        raise RuntimeError("all training examples exceed --max-length")
    random.Random(2026).shuffle(records)
    model = AutoModelForMultimodalLM.from_pretrained(args.base_model, dtype=torch.bfloat16,
                                                     trust_remote_code=True, low_cpu_mem_usage=True)
    model.to("cuda")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if args.parent_adapter:
        model = PeftModel.from_pretrained(model, args.parent_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.rank * 2,
                                                lora_dropout=0.05, target_modules="all-linear",
                                                task_type="CAUSAL_LM"))
    model.train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.learning_rate)
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    step = 0
    tokens = 0
    examples_seen = 0
    losses = []
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(args.epochs):
        for index, record in enumerate(records):
            ids = torch.tensor([record["input_ids"]], device="cuda")
            labels = torch.tensor([record["labels"]], device="cuda")
            # The whole prompt is a condition. Only assistant answer tokens receive loss.
            output = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels)
            (output.loss / args.grad_accum).backward()
            tokens += len(record["input_ids"])
            examples_seen += 1
            losses.append(float(output.loss.detach()))
            if (index + 1) % args.grad_accum == 0 or index + 1 == len(records):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                print(json.dumps({"epoch": epoch + 1, "step": step, "loss": losses[-1]}), flush=True)
                if args.max_steps and step >= args.max_steps:
                    break
        if args.max_steps and step >= args.max_steps:
            break
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    manifest = {"base_model": args.base_model, "parent_adapter": str(args.parent_adapter) if args.parent_adapter else None,
                "train_question_ids": [item["question_id"] for item in examples],
                "examples_available": len(records), "examples_used": examples_seen,
                "examples_skipped_length": len(examples) - len(records),
                "steps": step, "tokens": tokens, "mean_loss": sum(losses) / len(losses),
                "pad_token_id": pad_id}
    (args.output / "training_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "trained", "adapter": str(args.output),
                      "examples_used": examples_seen, "steps": step,
                      "tokens": tokens, "mean_loss": manifest["mean_loss"]}), flush=True)


if __name__ == "__main__":
    main()
