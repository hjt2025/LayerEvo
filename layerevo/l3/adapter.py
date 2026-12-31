"""Unified VERL V1 + vLLM environment adapter for all six LayerEvo benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
import re

from benchmarks.docvqa.adapter import resized_image_bytes
from benchmarks.docvqa.evaluator import evaluate as eval_docvqa
from benchmarks.livemathematicianbench.vendor.evaluator import evaluate as eval_livemath
from benchmarks.officeqa.rl_env import parse_call
from benchmarks.officeqa.vendor.skillopt import offline, tool_runtime
from benchmarks.officeqa.vendor.skillopt.evaluator import evaluate as eval_officeqa
from benchmarks.searchqa.evaluator import evaluate as eval_searchqa
from benchmarks.spreadsheetbench.local_backend import LocalSpreadsheetEnvironment, benchmark_root
from layerevo.io import read_json


def load_training_rows(config: dict) -> list[dict]:
    env = config['environment_config']
    benchmark = env['benchmark']
    if benchmark == 'alfworld':
        from benchmarks.alfworld.rl_env import load_training_rows as load_alf_rows

        return load_alf_rows(config)

    with Path(config['train']).open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    catalog = read_json(Path(env['catalog_path']))
    if set(catalog) != set(config['training_task_ids']) or (set(catalog) & set(config['test_task_ids'])):
        raise ValueError('Training catalog includes held-out identities')
    if len(rows) != len(catalog) or {r['task_id'] for r in rows} != set(catalog):
        raise ValueError('RL must contain exactly the training identities')
    for row in rows:
        allowed = {'task_id', 'prompt', 'images'} if 'images' in row else {'task_id', 'prompt'}
        if set(row) != allowed or row['prompt'] != catalog[row['task_id']]['prompt']:
            raise ValueError('Training rows differ from private training catalog')
        if benchmark == 'docvqa' and 'images' not in row:
            row['images'] = [{'bytes': resized_image_bytes(catalog[row['task_id']]['image_path'])}]
    return rows


def dynamic_cases_enabled(config: dict) -> bool:
    timing = config.get('l2_timing', 'dynamic')
    if timing == 'off':
        return False
    state = config['dynamic_case_state']
    if (
        timing not in {'static', 'dynamic'}
        or (timing == 'dynamic') != bool(state.get('_case_memory_dynamic'))
        or not state.get('_case_memory_file')
    ):
        raise ValueError('Training retrieval does not match the pinned L2 timing and lookup')
    return timing == 'dynamic'


class BudgetTracking:
    def observe_generation(self, ids, budget, eos, stop_reason):
        endings = set(eos if isinstance(eos, (list, tuple)) else [eos])
        self.truncated |= stop_reason == 'aborted' or (len(ids) >= budget and ids[-1] not in endings)


def _parse_gemma4_tool_calls(response: str) -> list[dict]:
    raw_blocks = re.findall(r'<\|tool_call>\s*call:([A-Za-z0-9_.-]+)\s*(\{.*?\})\s*<tool_call\|>', response, re.S)
    if not raw_blocks:
        return []
    calls = []
    for name, body in raw_blocks:
        s = re.sub(r'<\|"\|>(.*?)<\|"\|>', lambda m: json.dumps(m.group(1), ensure_ascii=False), body, flags=re.S)
        s = re.sub(r'([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)\s*:', r'\1"\2":', s)
        try:
            args = json.loads(s)
        except ValueError:
            args = {}
        calls.append({'name': name, 'arguments': args})
    return calls


class SpreadsheetRLEnvironment(BudgetTracking):
    def __init__(self, messages: list[dict], config: dict):
        row = read_json(Path(config['catalog_path']))[config['task_id']]
        if messages != row['prompt'] or len(messages) != 1 or messages[0].get('role') != 'user':
            raise ValueError('SpreadsheetBench RL prompt must be a single official user prompt')
        prompt = messages[0]['content']
        if '### instruction_type' not in prompt:
            raise ValueError('SpreadsheetBench prompt must preserve official instruction_type field')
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

    def mark_truncated(self, reason: str) -> None:
        self.truncated = True
        self.truncation_reason = self.truncation_reason or reason

    def step(self, response: str) -> dict:
        result = self.inner.step(response)
        self.conversation.extend([
            {'role': 'assistant', 'content': response},
            {'role': 'user', 'content': result['observation']},
        ])
        return result

    def score(self) -> dict:
        return self.inner.score(truncated=self.truncated)

    def close(self) -> None:
        self.inner.close()


class OfficeRLEnvironment(BudgetTracking):
    def __init__(self, messages: list[dict], config: dict):
        self.item = read_json(Path(config['catalog_path']))[config['task_id']]
        if messages != self.item['prompt']:
            raise ValueError('OfficeQA RL prompt mismatch')
        self.task_id = config['task_id']
        self.tools = offline._TOOL_SCHEMAS
        self.conversation = list(messages)
        self.docs = [config['docs_dir']]
        self.max_rounds = int(config.get('max_rounds', 40))
        self.rounds = 0
        self.done = False
        self.answer = ''
        self.truncated = False
        self.append_dynamic_cases = dynamic_cases_enabled(config)
        self.dynamic_case_state = config.get('dynamic_case_state') if self.append_dynamic_cases else None

    def mark_truncated(self, reason: str) -> None:
        self.truncated = True

    def step(self, response: str) -> dict:
        self.rounds += 1
        self.conversation.append({'role': 'assistant', 'content': response})
        matches = re.findall(r'<tool_call>\s*(.*?)\s*</tool_call>', response, re.S)
        gemma_calls = [] if matches else _parse_gemma4_tool_calls(response)
        feedback = []
        if matches or gemma_calls:
            items = [(raw, None) for raw in matches] if matches else [(None, gc) for gc in gemma_calls]
            for i, (raw, gc) in enumerate(items):
                call_name = gc['name'] if gc is not None else ''
                try:
                    call = gc if gc is not None else parse_call(raw, self.tools)
                    call_name = call['name']
                    args = call['arguments']
                    if isinstance(args, str):
                        args = json.loads(args)
                    _, output = tool_runtime.run_tool(
                        call_name,
                        args,
                        allowed_roots=self.docs,
                        allowed_files=self.item['source_files'],
                    )
                except (ValueError, TypeError, KeyError, OSError) as error:
                    output = f'Tool error: {error}'
                feedback.append({
                    'role': 'tool',
                    'name': call_name,
                    'tool_call_id': f'call_{self.rounds}_{i}',
                    'content': output,
                })
        else:
            if '<answer>' in response.lower():
                self.answer = offline._extract_answer(response)
            self.done = True
        self.done |= self.rounds >= self.max_rounds
        self.conversation.extend(feedback)
        return {'done': self.done, 'observation': feedback}

    def score(self) -> dict:
        verdict = eval_officeqa(self.answer, self.item['answer']) if self.answer else {'em': 0.0}
        passed = bool(verdict['em']) and not self.truncated
        return {
            'reward': float(passed),
            'passed': passed,
            'prediction': self.answer,
            'truncated': self.truncated,
            'reason': 'OfficeQA normalized exact match',
        }

    def close(self) -> None:
        pass


class LiveMathRLEnvironment(BudgetTracking):
    def __init__(self, messages: list[dict], config: dict):
        self.item = read_json(Path(config['catalog_path']))[config['task_id']]
        if messages != self.item['prompt']:
            raise ValueError('LiveMath RL prompt mismatch')
        self.task_id = config['task_id']
        self.conversation = list(messages)
        self.response = ''
        self.done = False
        self.truncated = False

    def mark_truncated(self, reason: str) -> None:
        self.truncated = True

    def step(self, response: str) -> dict:
        self.response = response or ''
        self.conversation.append({'role': 'assistant', 'content': self.response})
        self.done = True
        return {'done': True, 'observation': []}

    def score(self) -> dict:
        verdict = eval_livemath(self.response, self.item['correct_choice'], self.item['choices'])
        passed = bool(verdict['em']) and not self.truncated
        return {
            'reward': float(passed),
            'passed': passed,
            'prediction': verdict.get('predicted_label', ''),
            'truncated': self.truncated,
            'reason': 'LiveMathematicianBench shuffled-choice exact match',
        }

    def close(self) -> None:
        pass


class SearchQARLEnvironment(BudgetTracking):
    def __init__(self, messages: list[dict], config: dict):
        self.item = read_json(Path(config['catalog_path']))[config['task_id']]
        if messages != self.item['prompt']:
            raise ValueError('SearchQA RL prompt mismatch')
        self.task_id = config['task_id']
        self.conversation = list(messages)
        self.response = ''
        self.done = False
        self.truncated = False

    def mark_truncated(self, reason: str) -> None:
        self.truncated = True

    def step(self, response: str) -> dict:
        self.response = response or ''
        self.conversation.append({'role': 'assistant', 'content': self.response})
        self.done = True
        return {'done': True, 'observation': []}

    def score(self) -> dict:
        verdict = eval_searchqa(self.response, self.item.get('answers', []))
        passed = bool(float(verdict['em']) >= 1.0) and not self.truncated
        return {
            'reward': float(passed),
            'passed': passed,
            'em': float(verdict['em']),
            'f1': float(verdict['f1']),
            'prediction': verdict.get('predicted_answer', ''),
            'truncated': self.truncated,
            'reason': 'SQuAD normalized EM 0/1 reward',
        }

    def close(self) -> None:
        pass


class DocVQARLEnvironment(BudgetTracking):
    def __init__(self, messages: list[dict], config: dict):
        self.item = read_json(Path(config['catalog_path']))[config['task_id']]
        self.task_id = config['task_id']
        self.conversation = list(messages)
        self.response = ''
        self.done = False
        self.truncated = False

    def mark_truncated(self, reason: str) -> None:
        self.truncated = True

    def step(self, response: str) -> dict:
        self.response = response or ''
        self.conversation.append({'role': 'assistant', 'content': self.response})
        self.done = True
        return {'done': True, 'observation': []}

    def score(self) -> dict:
        verdict = eval_docvqa(self.response, self.item.get('answers', []))
        anls = 0.0 if self.truncated else float(verdict['anls'])
        passed = bool(anls >= 0.999) and not self.truncated
        return {
            'reward': anls,
            'anls': anls,
            'passed': passed,
            'prediction': verdict.get('predicted_answer', ''),
            'truncated': self.truncated,
            'reason': 'DocVQA continuous ANLS reward',
        }

    def close(self) -> None:
        pass


def create_environment(messages: list[dict], config: dict):
    benchmark = config['benchmark']
    if benchmark == 'alfworld':
        from benchmarks.alfworld.rl_env import TextEnvironment

        dynamic = dynamic_cases_enabled(config)
        if not config.get('omit_initial_skill'):
            raise ValueError('LayerEvo requires omit_initial_skill=True (empty initial skill)')
        environment = TextEnvironment(messages, config)
        environment.append_dynamic_cases = dynamic
        environment.dynamic_case_state = config.get('dynamic_case_state') if dynamic else None
        environment.segmented_rollout = False
        return environment
    if benchmark == 'spreadsheetbench':
        return SpreadsheetRLEnvironment(messages, config)
    if benchmark == 'officeqa':
        return OfficeRLEnvironment(messages, config)
    if benchmark == 'docvqa':
        return DocVQARLEnvironment(messages, config)
    if benchmark == 'livemathematicianbench':
        return LiveMathRLEnvironment(messages, config)
    if benchmark == 'searchqa':
        return SearchQARLEnvironment(messages, config)
    raise ValueError(f'Unsupported benchmark: {benchmark}')


def training_metadata(config: dict) -> dict:
    env = config['environment_config']
    benchmark = env['benchmark']
    return {
        'benchmark': benchmark,
        'heldout_used': False,
        'executor': 'verl_vllm_fa2',
        'rollout_format': 'whole_trajectory',
        'loss_aggregation': 'episode_equal',
        'filter_zero_advantage_groups': True,
        'l2_selection_mode': env.get('l2_selection_mode', 'weighted_fusion'),
        'l2_alpha': env.get('l2_alpha', 0.6),
        'l2_min_fused': env.get('l2_min_fused', 0.40),
        'l2_max_failed': env.get('l2_max_failed', 1),
        'sampling': env.get('sampling', {}),
        'reward': 'continuous DocVQA ANLS in [0, 1]' if benchmark == 'docvqa' else 'native terminal correctness: 1 or 0',
        'observations_masked_from_loss': True,
    }
