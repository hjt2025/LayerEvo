"""recipe/slime — LayerEvo + Slime RL training integration.

Implements Slime's custom generate() / reward_func() interfaces using
LayerEvo tool execution infrastructure.

Entry points for Slime (--custom-generate-function-path / --custom-rm-path):
    --custom-generate-function-path recipe.slime.runtime_rollout.generate
    --custom-rm-path                recipe.slime.runtime_rollout.reward_func

Task registry (add new tasks here, no runtime_rollout.py changes needed):
    recipe/slime/registry.py  → RUNTIME_CONFIGS dict + load_runtime_config()

Task domains:
    recipe/slime/math/  → MathTaskBuilder, MathBoxedEvaluator, RetoolCompatPRM, …
"""
