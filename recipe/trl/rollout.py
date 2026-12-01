"""Bind the common sampler to TRL's versioned generation API."""

from layerevo.rl.grpo import MultiTurnGRPORollout


class TRLPolicy:
    def __init__(self, trainer):
        self.trainer = trainer
        self.tokenizer = trainer.processing_class
        self.max_action_tokens = trainer.generation_config.max_new_tokens
        self.version = trainer.state.global_step

    def generate(self, prompt_ids, max_new_tokens):
        return self.generate_batch([prompt_ids], max_new_tokens)[0]

    def generate_batch(self, prompt_ids, max_new_tokens):
        previous = self.trainer.generation_config.max_new_tokens
        try:
            self.trainer.generation_config.max_new_tokens = max_new_tokens
            generated, _ = self.trainer._generate_single_turn(prompt_ids, None, {}, num_generations=1)
            return generated
        finally:
            self.trainer.generation_config.max_new_tokens = previous


class TRLGRPORollout:
    def __init__(self, output, env_factory, max_context=8192, max_rounds=5, enable_thinking=False):
        self.sampler = MultiTurnGRPORollout(output, env_factory=env_factory, max_context=max_context,
                                          max_rounds=max_rounds, enable_thinking=enable_thinking)

    def __call__(self, prompts, trainer):
        # TRL 1.14.1's dataloader has already repeated each group prompt.
        return self.sampler(prompts, TRLPolicy(trainer))
