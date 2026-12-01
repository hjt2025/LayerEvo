"""Isolated spreadsheet rollouts; judge results are terminal rewards, never observations."""

import json
from pathlib import Path
import shutil
import tempfile
import zipfile

from openpyxl import load_workbook

from benchmarks.spreadsheetbench.build_sft import BENCH, _field, _messages, _mount_relative, extract_code
from benchmarks.spreadsheetbench.repair_teacher_backtrack import IMAGE, RUNNER, Session
from benchmarks.spreadsheetbench.verify_training_cases import verify_case
from benchmarks.spreadsheetbench.grpo.reward import workbook_reward
from evaluation import available_case_indexes
from open_spreadsheet import find_libreoffice


class SpreadsheetEnvironment:
    def __init__(self, prompt, max_rounds=5, reward_mode='hard', catalog=None):
        if not 1 <= max_rounds <= 5 or reward_mode not in ('hard', 'soft', 'progress'):
            raise ValueError('Invalid action budget or reward mode')
        self.prompt = prompt
        self.input_rel = _mount_relative(_field(prompt, 'spreadsheet_path'), prefix='spreadsheet')
        self.output_rel = _mount_relative(_field(prompt, 'output_path'), prefix='outputs')
        self.task_id = self.input_rel.parent.name
        if catalog is None:
            catalog = {str(r['id']): r for r in json.loads((BENCH / 'data/all_data_912_v0.1/dataset.json').read_text())}
        self.catalog = catalog[self.task_id]
        self.soffice = find_libreoffice()
        if not self.soffice:
            raise RuntimeError('LibreOffice is required for environment rewards')
        self.max_rounds, self.reward_mode = max_rounds, reward_mode
        self.conversation = [prompt]
        self.done = False
        self.rounds = 0
        self._score = None
        self.scratch = tempfile.TemporaryDirectory(prefix='sb-grpo-')
        self.root = Path(self.scratch.name)
        try:
            shutil.copytree(BENCH / 'data/spreadsheetbench_verified_400' / self.input_rel.parent,
                            self.root / self.input_rel.parent,
                            ignore=shutil.ignore_patterns('*golden*', '*answer*'))
            tools = BENCH / 'data/spreadsheetbench_verified_400/tools'
            if tools.is_dir():
                shutil.copytree(tools, self.root / 'tools')
            (self.root / self.output_rel).parent.mkdir(parents=True, exist_ok=True)
            (self.root / 'action_runner.py').write_text(RUNNER)
            self.session = Session(self.root)
        except BaseException:
            self.scratch.cleanup()
            raise

    def step(self, response):
        if self.done:
            raise RuntimeError('Cannot act after terminal output or action budget')
        code = extract_code(response)
        feedback = self.session.execute(code) if code.strip() else {'ok': False, 'feedback': 'No executable Python program was returned. Return a complete Python program.'}
        self.rounds += 1
        self.conversation += [response, feedback['feedback']]
        # Match the native benchmark: file existence ends the episode even if
        # later statements in that action raised an exception.
        self.done = (self.root / self.output_rel).is_file() or self.rounds >= self.max_rounds
        return {'observation': feedback['feedback'], 'done': self.done, 'execution_ok': feedback['ok']}

    def score(self):
        if self._score is not None:
            return self._score
        if not (self.root / self.output_rel).is_file():
            self._score = {'reward': 0.0, 'cases': [], 'reason': 'missing_output', 'rounds': self.rounds}
            return self._score
        try:
            workbook = load_workbook(self.root / self.output_rel, read_only=True)
            workbook.close()
        except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile):
            self._score = {'reward': 0.0, 'cases': [], 'reason': 'invalid_workbook', 'rounds': self.rounds}
            return self._score
        if not self.done:
            raise RuntimeError('Reward can only be computed after termination')
        row = {'task_id': self.task_id, 'prompt_messages': _messages(self.conversation[:-2]),
               'completion': self.conversation[-2]}
        original = verify_case(row, 1, self.catalog, IMAGE, self.soffice, original_input=True)
        indexes = available_case_indexes(str(BENCH / 'data/all_data_912_v0.1'), self.task_id,
                                        ('{idx}_{id}_answer.xlsx',), 3,
                                        str(BENCH / 'data/all_data_912_v0.1_gt'))
        if not indexes:
            raise RuntimeError(f'Missing reward cases for {self.task_id}')
        full = [verify_case(row, index, self.catalog, IMAGE, self.soffice,
                            standalone=True, benchmark_layout=True) for index in indexes]
        cases = [original, *full]
        infrastructure_markers = ('Cannot connect to the Docker daemon', 'docker: Error response',
                                  'formula recalculation failed', 'missing case input')
        if any(any(marker in str(case.get('reason', '')) for marker in infrastructure_markers) for case in cases):
            raise RuntimeError('Reward infrastructure failed; refusing to label this as model failure')
        passed = sum(bool(case['passed']) for case in cases)
        components = workbook_reward(cases, True, self.reward_mode)
        self._score = {**components, 'cases': cases, 'rounds': self.rounds,
                       'reason': 'verified' if passed == len(cases) else 'incorrect_output',
                       'reward_scope': 'original_input_and_all_available_full_cases'}
        return self._score

    def close(self):
        try:
            self.session.close()
        finally:
            self.scratch.cleanup()
