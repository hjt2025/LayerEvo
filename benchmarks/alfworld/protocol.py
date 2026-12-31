"""Shared ALFWorld interaction constants."""

from __future__ import annotations

TRAIN_TASKS = 39
TEST_TASKS = 134
SAMPLES_PER_TASK = 8
MAX_ENV_STEPS = 50
MAX_OUTPUT_TOKENS = 4096
TEMPERATURE = 1.0
THINKING = False
CONCURRENCY = 16
OBSERVATION_TEMPLATE = (
    '{task_reminder}Your current observation is: {observation}\n\n'
    'Admissible commands:\n{commands}\n\n'
    "Now it's your turn to take an action. First reason about the current situation "
    'within <think> </think> tags, then choose one admissible command and output it '
    'within <action> </action> tags. Keep the written rationale brief.'
)
