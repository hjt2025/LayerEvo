"""Unified VERL V1 + vLLM environment adapter for all six LayerEvo v5 benchmarks.

Supports:
- Dynamic multi-turn (append-only L2, one training sequence per episode):
    alfworld, spreadsheetbench (official PROMPT_NO_DF_RCT_FORMAT), officeqa (40 turns + tools)
- Static single-turn (train-only frozen L2 min_semantic=0.6):
    docvqa (multimodal images + continuous ANLS), livemathematicianbench, searchqa
"""

import json
from pathlib import Path

from recipe.agent_benchmarks.run_suite import read
from recipe.agent_benchmarks.skillopt_rl_adapter import (
    BudgetTracking,
    DocVQAEnvironment,
    LiveMathEnvironment,
    OfficeEnvironment,
    SearchQAEnvironment,
)


def load_training_rows(config):
    benchmark = config['environment_config']['benchmark']
    if benchmark == 'alfworld':
        from recipe.alfworld.grpo_adapter import load_training_rows as load_alf_rows
        return load_alf_rows(config)
    from recipe.agent_benchmarks.skillopt_rl_adapter import load_training_rows as load_skillopt_rows
    return load_skillopt_rows(config)


def dynamic_cases_enabled(config):
    timing = config.get('l2_timing', 'dynamic')
    if timing == 'off':
        return False
    state = config['dynamic_case_state']
    if (timing not in {'static', 'dynamic'}
            or (timing == 'dynamic') != bool(state.get('_case_memory_dynamic'))
            or not state.get('_case_memory_file')):
        raise ValueError('v5 training retrieval does not match the pinned L2 timing and lookup')
    return timing == 'dynamic'


class V5SpreadsheetEnvironment(BudgetTracking):
    """VERL V1 SpreadsheetBench environment using official PROMPT_NO_DF_RCT_FORMAT + LocalSpreadsheetEnvironment."""

    def __init__(self, messages, config):
        from recipe.spreadsheet_evolution.local_backend import LocalSpreadsheetEnvironment, benchmark_root

        row = read(Path(config['catalog_path']))[config['task_id']]
        if messages != row['prompt'] or len(messages) != 1 or messages[0].get('role') != 'user':
            raise ValueError('v5 SpreadsheetBench RL prompt must be a single official user prompt')
        prompt = messages[0]['content']
        if '### instruction_type' not in prompt:
            raise ValueError('v5 SpreadsheetBench prompt must preserve official instruction_type field')
        self.task_id = str(config['task_id'])
        self.row = row
        self.bench = Path(config.get('spreadsheet_bench_root') or benchmark_root())
        self.max_rounds = int(config.get('max_rounds', 30))
        self.inner = LocalSpreadsheetEnvironment(prompt, row['task'], self.bench, max_rounds=self.max_rounds)
        self.conversation = list(messages)
        self.truncated = False
        self.truncation_reason = None
        self.append_dynamic_cases = dynamic_cases_enabled(config)
        self.dynamic_case_state = config.get('dynamic_case_state') if self.append_dynamic_cases else None

    def mark_truncated(self, reason):
        self.truncated = True
        self.truncation_reason = self.truncation_reason or reason

    def step(self, response):
        result = self.inner.step(response)
        self.conversation.extend([
            {'role': 'assistant', 'content': response},
            {'role': 'user', 'content': result['observation']},
        ])
        return result

    def score(self):
        return self.inner.score(truncated=self.truncated)

    def close(self):
        self.inner.close()


class V5OfficeEnvironment(OfficeEnvironment):
    """VERL V1 OfficeQA environment with online dynamic L2 and 40-round tool budget."""

    def __init__(self, messages, config):
        super().__init__(messages, config)
        self.max_rounds = int(config.get('max_rounds', 40))
        self.append_dynamic_cases = dynamic_cases_enabled(config)
        self.dynamic_case_state = config.get('dynamic_case_state') if self.append_dynamic_cases else None


def create_environment(messages, config):
    benchmark = config['benchmark']
    if benchmark == 'alfworld':
        from recipe.alfworld.grpo_adapter import TextEnvironment
        dynamic = dynamic_cases_enabled(config)
        if not config.get('omit_initial_skill'):
            raise ValueError('v5 requires omit_initial_skill=True (S_0 = empty)')
        environment = TextEnvironment(messages, config)
        environment.append_dynamic_cases = dynamic
        environment.dynamic_case_state = config.get('dynamic_case_state') if dynamic else None
        environment.segmented_rollout = False
        return environment
    if benchmark == 'spreadsheetbench':
        return V5SpreadsheetEnvironment(messages, config)
    if benchmark == 'officeqa':
        return V5OfficeEnvironment(messages, config)
    if benchmark == 'docvqa':
        return DocVQAEnvironment(messages, config)
    if benchmark == 'livemathematicianbench':
        return LiveMathEnvironment(messages, config)
    if benchmark == 'searchqa':
        return SearchQAEnvironment(messages, config)
    raise ValueError(f'Unsupported v5 benchmark: {benchmark}')


def training_metadata(config):
    env = config['environment_config']
    benchmark = env['benchmark']
    return {
        'version': 'v5',
        'benchmark': benchmark,
        'heldout_used': False,
        'executor': 'verl_v1_vllm_fa2',
        'rollout_format': 'whole_trajectory',
        'loss_aggregation': 'episode_equal',
        'filter_zero_advantage_groups': True,
        **(
            {
                'l2_selection_mode': env['l2_selection_mode'],
                'l2_alpha': env.get('l2_alpha', 0.6),
                'l2_min_fused': env.get('l2_min_fused', 0.40),
                'l2_max_failed': env.get('l2_max_failed', 1),
            }
            if env.get('l2_selection_mode') == 'weighted-fused-compact-v1'
            else {'l2_min_semantic': env.get('l2_min_semantic', 0.6)}
        ),
        'sampling': env.get('sampling', {}),
        'reward': 'continuous DocVQA ANLS in [0, 1]' if benchmark == 'docvqa' else 'native terminal correctness: 1 or 0',
        'observations_masked_from_loss': True,
    }
