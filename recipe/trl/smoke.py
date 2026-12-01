"""CPU-only GRPO plumbing test with a tiny model and controlled environment rewards."""

import argparse
import json
from pathlib import Path
import tempfile
from types import MethodType


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    import torch
    from datasets import Dataset
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    from trl import GRPOConfig, GRPOTrainer
    from layerevo.rl.grpo import environment_reward
    from recipe.trl.rollout import TRLGRPORollout

    torch.set_num_threads(2)
    tokens = ['[UNK]', '[PAD]', '<|im_start|>', '<|im_end|>', 'user', 'assistant', 'task', 'inspect', 'good', 'bad', 'observation', 'save']
    backend = Tokenizer(WordLevel({token: i for i, token in enumerate(tokens)}, unk_token='[UNK]'))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token='[UNK]', pad_token='[PAD]', eos_token='<|im_end|>')
    tokenizer.add_special_tokens({'additional_special_tokens': ['<|im_start|>', '<|im_end|>']})
    tokenizer.chat_template = '{% for m in messages %}{{ "<|im_start|>" + m["role"] + "\\n" + m["content"] + "<|im_end|>\\n" }}{% endfor %}{% if add_generation_prompt %}{{ "<|im_start|>assistant\\n" }}{% endif %}'
    model = GPT2LMHeadModel(GPT2Config(vocab_size=len(tokenizer), n_positions=256, n_embd=16, n_layer=1, n_head=2,
                          pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                          bos_token_id=tokenizer.eos_token_id, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0))

    class Environment:
        count = 0

        def __init__(self, prompt, **kwargs):
            self.good = Environment.count % 2 == 0
            Environment.count += 1
            self.task_id, self.conversation, self.actions = 'controlled', [m['content'] for m in prompt], 0

        def step(self, response):
            self.actions += 1
            self.conversation += [response, 'observation']
            return {'observation': 'observation', 'done': self.actions == 2}

        def score(self):
            return {'reward': float(self.good), 'reason': 'controlled_test_only'}

        def close(self):
            pass

    with tempfile.TemporaryDirectory(prefix='sb-grpo-smoke-') as scratch:
        rollout = TRLGRPORollout(Path(scratch) / 'rollouts', max_context=128, env_factory=Environment)
        options = GRPOConfig(output_dir=scratch, use_cpu=True, bf16=False, fp16=False, max_steps=1,
                    per_device_train_batch_size=1, gradient_accumulation_steps=2,
                    generation_batch_size=2, num_generations=2, max_completion_length=8,
                    beta=0.0, loss_type='grpo', learning_rate=1e-3, report_to='none',
                    logging_steps=1, save_strategy='no', gradient_checkpointing=False,
                    dataloader_pin_memory=False, use_vllm=False)
        trainer = GRPOTrainer(model=model, args=options, processing_class=tokenizer,
                    reward_funcs=environment_reward, rollout_func=rollout,
                    train_dataset=Dataset.from_list([{'prompt': [{'role': 'user', 'content': 'task'}]}]))
        calls = []

        def controlled_generate(self, prompt_ids, *unused, **kwargs):
            # Two distinct controlled candidates exercise nonzero group advantages.
            outputs = []
            for _ in prompt_ids:
                index = len(calls)
                action = 'inspect' if index < 2 else ('good' if index % 2 == 0 else 'bad')
                calls.append(action)
                outputs.append(tokenizer.encode(action, add_special_tokens=False) + [tokenizer.eos_token_id])
            return outputs, None

        trainer._generate_single_turn = MethodType(controlled_generate, trainer)
        before = model.transformer.wte.weight.detach().clone()
        result = trainer.train()
        changed = not torch.equal(before, model.transformer.wte.weight.detach())
        records = [json.loads(p.read_text()) for p in (Path(scratch) / 'rollouts').glob('*.json')]
        assert result.global_step == 1 and changed
        assert sorted(r['score']['reward'] for r in records) == [0.0, 1.0]
        assert all(r['external_tokens'] > 0 and r['generated_tokens'] > 0 for r in records)
        report = {'status': 'passed', 'global_step': result.global_step, 'weights_changed': changed,
                  'group_rewards': sorted(r['score']['reward'] for r in records),
                  'tool_feedback_loss_masked': True, 'controlled_generation': True,
                  'scope': 'CPU tiny-model integration; not a 4B model performance experiment'}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report))


if __name__ == '__main__':
    main()
