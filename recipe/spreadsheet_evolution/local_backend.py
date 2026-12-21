"""Verified-400 spreadsheet rollouts without a nested Docker daemon."""

import asyncio
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import zipfile

from openpyxl import load_workbook
from openpyxl.utils.cell import get_column_letter, range_boundaries
from openpyxl.utils.exceptions import InvalidFileException

from recipe.spreadsheet_evolution.local_executor import LocalSession


def benchmark_root():
    return Path(os.environ.get('LAYEREVO_SPREADSHEET_BENCH',
                              str(Path(__file__).resolve().parents[2] / '.external/SpreadsheetBench')))


def load_source(bench, relative, name):
    spec = importlib.util.spec_from_file_location(name, bench / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prompt_field(prompt, name, prefix):
    match = re.search(rf'^### {re.escape(name)}\s*\n([^\n]+)', prompt, re.MULTILINE)
    if not match:
        raise ValueError(f'Task prompt has no {name}')
    absolute = Path(match.group(1).strip())
    root = Path('/mnt/data')
    if not absolute.is_absolute() or root not in absolute.parents:
        raise ValueError(f'Path is outside /mnt/data: {absolute}')
    relative = absolute.relative_to(root)
    if '..' in relative.parts or relative.parts[0] != prefix:
        raise ValueError(f'Unexpected {prefix} path: {absolute}')
    return relative


def extract_code(response):
    if '```python' in response:
        code = response.split('```python', 1)[1]
        return code[:code.find('```')].lstrip('\n').rstrip('\n')
    return response


def _parse_sheet_name(raw_sheet_name, available_sheets):
    """Preserve Excel-quoted spaces and doubled quotes; strip unquoted whitespace only as fallback."""
    if raw_sheet_name in available_sheets:
        return raw_sheet_name
    trimmed = raw_sheet_name.strip()
    if len(trimmed) >= 2 and trimmed[0] == "'" and trimmed[-1] == "'":
        unquoted = trimmed[1:-1].replace("''", "'")
        if unquoted in available_sheets:
            return unquoted
        return unquoted
    if trimmed in available_sheets:
        return trimmed
    return raw_sheet_name


def compare_workbooks(bench, gold, output, instruction_type, answer_position):
    scorer = load_source(bench, 'evaluation/evaluation.py', 'verified400_native_scorer')
    original_compare = scorer.cell_level_compare

    def compare_range(wb_gt, wb_proc, sheet_name, cell_range):
        cell_range = cell_range.strip()
        if sheet_name in wb_proc and re.fullmatch(r'\$?[A-Za-z]+:\$?[A-Za-z]+|\$?\d+:\$?\d+', cell_range):
            bounds = range_boundaries(cell_range)
            if None in bounds:
                ws_gt, ws_proc = wb_gt[sheet_name], wb_proc[sheet_name]
                min_col, min_row, max_col, max_row = bounds
                min_col, min_row = min_col or 1, min_row or 1
                max_col = max_col or max(ws_gt.max_column, ws_proc.max_column)
                max_row = max_row or max(ws_gt.max_row, ws_proc.max_row)
                cell_range = (f'{get_column_letter(min_col)}{min_row}:'
                              f'{get_column_letter(max_col)}{max_row}')
        return original_compare(wb_gt, wb_proc, sheet_name, cell_range)

    scorer.cell_level_compare = compare_range
    try:
        wb_gt = load_workbook(gold, data_only=True)
        wb_proc = load_workbook(output, data_only=True)
    except Exception as error:
        return False, str(error)
    try:
        results = []
        for region in re.split(r",(?=(?:[^']*'[^']*')*[^']*$)", answer_position):
            if '!' in region:
                sheet_name, cell_range = region.rsplit('!', 1)
            else:
                sheet_name, cell_range = wb_gt.sheetnames[0], region
            sheet_name = _parse_sheet_name(sheet_name, wb_gt.sheetnames)
            cell_range = cell_range.strip().strip("'")
            passed, _ = compare_range(wb_gt, wb_proc, sheet_name, cell_range)
            results.append(passed)
        return all(results), ''
    finally:
        wb_gt.close()
        wb_proc.close()


def ground_truth_file(bench, task):
    root = bench / 'data/spreadsheetbench_verified_400_gt' / task['spreadsheet_path']
    for path in (root / f'1_{task["id"]}_golden.xlsx', root / 'golden.xlsx'):
        if path.is_file():
            return path
    candidates = list(root.glob('*_golden.xlsx'))
    return candidates[0] if len(candidates) == 1 else None


class LocalSpreadsheetEnvironment:
    def __init__(self, prompt, task, bench=None, max_rounds=30, session_factory=LocalSession):
        self.bench = Path(bench or benchmark_root())
        self.prompt = prompt
        self.input_rel = prompt_field(prompt, 'spreadsheet_path', 'spreadsheet')
        self.output_rel = prompt_field(prompt, 'output_path', 'outputs')
        self.task_id = str(task['id'])
        if self.input_rel.parent.name != self.task_id:
            raise ValueError('Spreadsheet task and input path differ')
        self.task = task
        self.max_rounds = max_rounds
        self.rounds = 0
        self.done = False
        self.execution_timed_out = False
        self.conversation = [prompt]
        self._score = None
        self.scratch = tempfile.TemporaryDirectory(prefix='sb-local-')
        self.root = Path(self.scratch.name)
        try:
            source = self.bench / 'data/spreadsheetbench_verified_400'
            shutil.copytree(source / self.input_rel.parent, self.root / self.input_rel.parent,
                            ignore=shutil.ignore_patterns('*golden*', '*answer*'))
            if not (self.root / self.input_rel).is_file():
                raise RuntimeError(f'Missing Verified-400 input workbook: {self.task_id}')
            tools = source / 'tools'
            if tools.is_dir():
                shutil.copytree(tools, self.root / 'tools')
            (self.root / self.output_rel).parent.mkdir(parents=True, exist_ok=True)
            self.session = session_factory(self.root)
        except BaseException:
            self.scratch.cleanup()
            raise

    def step(self, response):
        if self.done:
            raise RuntimeError('Cannot act after terminal output or action budget')
        code = extract_code(response)
        try:
            feedback = self.session.execute(code) if code.strip() else {
                'ok': False,
                'feedback': 'No executable Python program was returned. Return a complete Python program.'}
        except TimeoutError as error:
            self.execution_timed_out = True
            feedback = {'ok': False, 'feedback': f'Python action execution budget exhausted: {error}. Episode terminated.'}
        self.rounds += 1
        self.conversation += [response, feedback['feedback']]
        self.done = (self.execution_timed_out or feedback.get('environment_terminated', False)
                     or self.output_file() is not None or self.rounds >= self.max_rounds)
        return {'observation': feedback['feedback'], 'done': self.done, 'execution_ok': feedback['ok']}

    def output_file(self):
        output = self.root / self.output_rel
        if output.is_symlink() or not output.resolve().is_relative_to(self.root):
            return None
        return output if output.is_file() else None

    def score(self, truncated=False):
        if self._score is not None:
            return self._score
        output = self.output_file()
        passed = False
        if output is not None and not truncated:
            try:
                workbook = load_workbook(output, read_only=True)
                workbook.close()
            except (zipfile.BadZipFile, InvalidFileException, KeyError, ValueError, IndexError, TypeError, SyntaxError):
                self._score = {'reward': 0.0, 'passed': False, 'truncated': False,
                               'execution_timeout': self.execution_timed_out,
                               'reason': 'Model produced an invalid workbook'}
                return self._score
            soffice = shutil.which('libreoffice') or shutil.which('soffice')
            if not soffice:
                raise RuntimeError('LibreOffice is required for native spreadsheet rewards')
            with tempfile.TemporaryDirectory(prefix='sb-local-recalc-') as folder:
                temp = Path(folder)
                converted = temp / 'out'
                converted.mkdir()
                library_dir = str(Path(soffice).resolve().parent)
                environment = {**os.environ, 'LD_LIBRARY_PATH': library_dir + (
                    ':' + os.environ['LD_LIBRARY_PATH'] if os.environ.get('LD_LIBRARY_PATH') else '')}
                proc = subprocess.run([soffice, f'-env:UserInstallation={(temp / "profile").as_uri()}',
                                       '--headless', '--convert-to', 'xlsx:Calc MS Excel 2007 XML',
                                       '--outdir', str(converted), str(output)],
                                      env=environment, capture_output=True, text=True, timeout=120)
                recalculated = converted / output.name
                if proc.returncode or not recalculated.is_file():
                    detail = (proc.stderr + proc.stdout)[-1200:]
                    raise RuntimeError(f'Formula recalculation failed; refuse false reward: {detail}')
                gold = ground_truth_file(self.bench, self.task)
                if gold is None:
                    raise RuntimeError('Missing Verified-400 ground truth')
                passed, _ = compare_workbooks(self.bench, gold, recalculated,
                                               self.task['instruction_type'], self.task['answer_position'])
        self._score = {'reward': float(passed), 'passed': bool(passed), 'truncated': bool(truncated),
                       'execution_timeout': self.execution_timed_out,
                       'reason': 'Verified 400 original case only; hard success'}
        return self._score

    def close(self):
        try:
            self.session.close()
        finally:
            self.scratch.cleanup()


def initial_prompt(task, tag, bench=None):
    bench = Path(bench or benchmark_root())
    source = bench / 'data/spreadsheetbench_verified_400' / task['spreadsheet_path']
    tid = str(task['id'])
    names = [f'1_{tid}_init.xlsx', 'initial.xlsx', f'1_{tid}_input.xlsx']
    name = next((n for n in names if (source / n).is_file()), None)
    if name is None:
        raise RuntimeError(f'Missing Verified-400 input workbook: {tid}')
    template = load_source(bench, 'inference/prompt_format.py', 'verified400_native_prompt')
    return template.PROMPT_NO_DF_RCT_FORMAT.format_map({
        **task, 'spreadsheet_path': f'/mnt/data/{task["spreadsheet_path"]}/{name}',
        'output_path': f'/mnt/data/outputs/multi_react_exec_{tag}/1_{tid}_output.xlsx',
        'max_turn_num': 30})


async def phase(root, ids, state, samples, label, client=None, token_counter=None):
    from recipe.agent_benchmarks.run_suite import read, write
    from recipe.agent_benchmarks.concurrency import limit
    from recipe.agent_benchmarks.provider import tokenizer
    from openai import AsyncOpenAI

    root = Path(root)
    descriptor = {'ids': ids, 'policy': state, 'samples': samples, 'rounds': 30,
                  'temperature': 1.0, 'thinking': False, 'execution_backend': 'bubblewrap'}
    if (root / 'input.json').exists() and read(root / 'input.json') != descriptor:
        raise ValueError('Cached phase uses different policy or tasks')
    write(root / 'input.json', descriptor)
    if (root / 'summary.json').exists():
        return read(root / 'summary.json')
    bench = benchmark_root()
    catalog = {str(r['id']): r for r in read(bench / 'data/spreadsheetbench_verified_400/dataset.json')}
    if len(set(ids)) != len(ids) or any(str(tid) not in catalog for tid in ids):
        raise ValueError('Evaluation identities must be unique Verified-400 tasks')
    from recipe.agent_benchmarks.case_retrieval import for_task
    if state.get('_case_memory_dynamic'):
        raise ValueError('Local spreadsheet evaluation requires the exported static case memory')
    owns_client = client is None
    client = client or AsyncOpenAI(base_url='http://127.0.0.1:18092/v1', api_key='EMPTY',
                                   timeout=3300, max_retries=2)
    token_counter = token_counter or (lambda messages: len(tokenizer().apply_chat_template(
        messages, tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False)))
    semaphore = asyncio.Semaphore(limit('spreadsheetbench', int(os.environ.get('SPREADSHEET_CONCURRENCY', '16')), 48))
    completed = 0
    rows = []

    async def episode(tid, sample):
        nonlocal completed
        saved = root / 'tasks' / f'sample{sample:02d}' / f'{tid}.json'
        if saved.exists():
            result = read(saved)
            if result['task_id'] != tid or result['sample'] != sample:
                raise ValueError('Cached spreadsheet result has different identity')
        else:
            async with semaphore:
                prompt = initial_prompt(catalog[tid], f'{label}-s{sample:02d}', bench)
                if state.get('skills'):
                    prompt += '\n\n### Frozen execution strategy for this experiment\n' + state['skills']
                prompt += for_task(state, tid)
                env = await asyncio.to_thread(LocalSpreadsheetEnvironment, prompt, catalog[tid], bench)
                try:
                    for _ in range(30):
                        messages = [{'role': 'user' if i % 2 == 0 else 'assistant', 'content': text}
                                    for i, text in enumerate(env.conversation)]
                        budget = min(4096, 32768 - token_counter(messages) - 512)
                        if budget <= 0:
                            break
                        response = await client.chat.completions.create(
                            model='qwen3.5-4b' if state.get('adapter') else 'qwen35-raw', messages=messages,
                            max_completion_tokens=budget, temperature=1.0, top_p=1.0, presence_penalty=2.0,
                            extra_body={'top_k': 40, 'chat_template_kwargs': {'enable_thinking': False}})
                        step = await asyncio.to_thread(env.step, response.choices[0].message.content or '')
                        if step['done']:
                            break
                    score = await asyncio.to_thread(env.score)
                    result = {'task_id': tid, 'sample': sample, 'passed': score['passed'],
                              'initial_observation': prompt, 'score': score,
                              'steps': [{'action': env.conversation[i], 'observation': env.conversation[i + 1]}
                                        for i in range(1, len(env.conversation), 2)]}
                    write(saved, result)
                finally:
                    await asyncio.to_thread(env.close)
        rows.append(result)
        completed += 1
        write(root / 'status.json', {'state': 'running', 'completed': completed,
              'total': len(ids) * samples, 'passed': sum(r['passed'] for r in rows)})

    try:
        for sample in range(1, samples + 1):
            tasks = [asyncio.create_task(episode(str(tid), sample)) for tid in ids]
            try:
                await asyncio.gather(*tasks)
            except BaseException:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
            write(root / f'sample{sample:02d}.json', [r for r in rows if r['sample'] == sample])
    finally:
        if owns_client:
            await client.close()
    if len(rows) != len(ids) * samples:
        raise ValueError('Missing spreadsheet task evaluations')
    summary = {'state': 'complete', 'total': len(rows), 'passed': sum(r['passed'] for r in rows),
               'accuracy': sum(r['passed'] for r in rows) / len(rows), 'errors': 0,
               'execution_backend': 'bubblewrap'}
    write(root / 'summary.json', summary)
    return summary
