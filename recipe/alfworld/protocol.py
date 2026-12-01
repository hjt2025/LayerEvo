"""Shared settings for the four independent ALFWorld experiment arms."""

import json


ARMS = ('baseline', 'L1', 'L2', 'L3_RL')
L1_EPOCHS = 3
TRAIN_TASKS = 39
TEST_TASKS = 134
SAMPLES_PER_TASK = 8
MAX_ENV_STEPS = 50
MAX_OUTPUT_TOKENS = 4096
TEMPERATURE = 1.0
THINKING = False
CONCURRENCY = 16
SEED = 6000
API_MODEL = 'qwen35-raw'
PROTOCOL_VERSION = 7
OBSERVATION_TEMPLATE = (
    '{task_reminder}Your current observation is: {observation}\n\n'
    'Admissible commands:\n{commands}\n\n'
    "Now it's your turn to take an action. First reason about the current situation "
    'within <think> </think> tags, then choose one admissible command and output it '
    'within <action> </action> tags. Keep the written rationale brief.'
)


def sampling_kwargs(seed=SEED, max_tokens=MAX_OUTPUT_TOKENS):
    return {
        'temperature': TEMPERATURE, 'max_tokens': max_tokens, 'seed': seed,
        'top_p': 1., 'presence_penalty': 2.,
        'extra_body': {'top_k': 40, 'chat_template_kwargs': {'enable_thinking': THINKING}},
    }


def settings():
    return {
        'protocol_version': PROTOCOL_VERSION, 'model': 'Qwen3.5-4B', 'api_model': API_MODEL,
        'train_split': 'SkillOpt released ALFWorld train split',
        'train_tasks': TRAIN_TASKS, 'samples_per_train_task': SAMPLES_PER_TASK,
        'arms': list(ARMS), 'train_trajectories_per_arm': TRAIN_TASKS * SAMPLES_PER_TASK,
        'total_train_trajectories': TRAIN_TASKS * SAMPLES_PER_TASK * len(ARMS),
        'test_tasks': TEST_TASKS, 'test_attempts_per_task': 1,
        'max_env_steps': MAX_ENV_STEPS, 'max_output_tokens': MAX_OUTPUT_TOKENS,
        'temperature': TEMPERATURE, 'thinking': THINKING, 'concurrency': CONCURRENCY,
        'inference_gpus': 2, 'seed': SEED,
        'initial_skill': 'recipe/alfworld/upstream/skillopt_initial.md',
        'transport': 'SkillOpt XML action tags and native admissible commands; no expert plan',
    }


if __name__ == '__main__':
    print(json.dumps(settings(), indent=2))
