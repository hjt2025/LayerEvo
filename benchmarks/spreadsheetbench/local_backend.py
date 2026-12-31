"""Verified-400 spreadsheet rollouts inside an isolated bubblewrap + LibreOffice sandbox."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time
import zipfile
import zlib

from openpyxl import load_workbook
from openpyxl.utils.cell import get_column_letter, range_boundaries
from openpyxl.utils.exceptions import InvalidFileException

from benchmarks.spreadsheetbench.local_executor import LocalSession
from layerevo.io import REPO_ROOT
from layerevo.protocol import truncate_observation_text


def benchmark_root() -> Path:
    return Path(os.environ.get('LAYEREVO_SPREADSHEET_BENCH', str(REPO_ROOT / '.external' / 'SpreadsheetBench')))


def load_source(bench: Path, relative: str, name: str):
    spec = importlib.util.spec_from_file_location(name, bench / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prompt_field(prompt: str, name: str, prefix: str) -> Path:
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


def extract_code(response: str) -> str:
    if '```python' in response:
        code = response.split('```python', 1)[1]
        return code[: code.find('```')].lstrip('\n').rstrip('\n')
    return response


def _parse_sheet_name(raw_sheet_name: str, available_sheets: list[str]) -> str:
    """Preserve Excel-quoted spaces and doubled quotes; strip unquoted whitespace only as fallback."""
    if raw_sheet_name in available_sheets:
        return raw_sheet_name
    trimmed = raw_sheet_name.strip()
    if len(trimmed) >= 2 and trimmed[0] == "'" and trimmed[-1] == "'":
        unquoted = trimmed[1:-1].replace("''", "'")
        return unquoted
    if trimmed in available_sheets:
        return trimmed
    return raw_sheet_name


def compare_workbooks(bench: Path, gold: Path, output: Path, instruction_type: str, answer_position: str):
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
                cell_range = f'{get_column_letter(min_col)}{min_row}:{get_column_letter(max_col)}{max_row}'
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


def ground_truth_file(bench: Path, task: dict) -> Path | None:
    root = bench / 'data' / 'spreadsheetbench_verified_400_gt' / task['spreadsheet_path']
    for path in (root / f'1_{task["id"]}_golden.xlsx', root / 'golden.xlsx'):
        if path.is_file():
            return path
    candidates = list(root.glob('*_golden.xlsx'))
    return candidates[0] if len(candidates) == 1 else None


_SOFFICE_SEM = threading.Semaphore(int(os.environ.get('LAYEREVO_SOFFICE_CONCURRENCY', '16')))


class LocalSpreadsheetEnvironment:
    def __init__(self, prompt: str, task: dict, bench=None, max_rounds: int = 30, session_factory=LocalSession):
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
            source = self.bench / 'data' / 'spreadsheetbench_verified_400'
            shutil.copytree(
                source / self.input_rel.parent,
                self.root / self.input_rel.parent,
                ignore=shutil.ignore_patterns('*golden*', '*answer*'),
            )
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

    def step(self, response: str) -> dict:
        if self.done:
            raise RuntimeError('Cannot act after terminal output or action budget')
        code = extract_code(response)
        try:
            feedback = (
                self.session.execute(code)
                if code.strip()
                else {
                    'ok': False,
                    'feedback': 'No executable Python program was returned. Return a complete Python program.',
                }
            )
        except TimeoutError as error:
            self.execution_timed_out = True
            feedback = {'ok': False, 'feedback': f'Python action execution budget exhausted: {error}. Episode terminated.'}
        obs_text = truncate_observation_text(str(feedback['feedback']))
        self.rounds += 1
        self.conversation += [response, obs_text]
        self.done = (
            self.execution_timed_out
            or feedback.get('environment_terminated', False)
            or self.output_file() is not None
            or self.rounds >= self.max_rounds
        )
        return {'observation': obs_text, 'done': self.done, 'execution_ok': feedback['ok']}

    def output_file(self) -> Path | None:
        output = self.root / self.output_rel
        if output.is_symlink() or not output.resolve().is_relative_to(self.root):
            return None
        return output if output.is_file() else None

    def score(self, truncated: bool = False) -> dict:
        if self._score is not None:
            return self._score
        output = self.output_file()
        passed = False
        if output is not None and not truncated:
            try:
                workbook = load_workbook(output, read_only=True)
                workbook.close()
            except (
                zipfile.BadZipFile,
                zlib.error,
                InvalidFileException,
                KeyError,
                ValueError,
                IndexError,
                TypeError,
                SyntaxError,
                OSError,
            ):
                self._score = {
                    'reward': 0.0,
                    'passed': False,
                    'truncated': False,
                    'execution_timeout': self.execution_timed_out,
                    'reason': 'Model produced an invalid workbook',
                }
                return self._score
            soffice = os.environ.get('LAYEREVO_SOFFICE') or shutil.which('libreoffice') or shutil.which('soffice')
            if not soffice:
                raise RuntimeError('LibreOffice is required for native spreadsheet rewards')
            with tempfile.TemporaryDirectory(prefix='sb-local-recalc-') as folder:
                temp = Path(folder)
                converted = temp / 'out'
                converted.mkdir()
                library_dir = str(Path(soffice).resolve().parent)
                environment = {
                    **os.environ,
                    'LD_LIBRARY_PATH': library_dir + (
                        ':' + os.environ['LD_LIBRARY_PATH'] if os.environ.get('LD_LIBRARY_PATH') else ''
                    ),
                }
                recalculated = converted / output.name
                proc = None
                timed_out_all = True
                with _SOFFICE_SEM:
                    for attempt, lo_timeout in enumerate((120, 150, 180)):
                        cmd = [
                            soffice,
                            f'-env:UserInstallation={(temp / f"profile_{attempt}").as_uri()}',
                            '--headless',
                            '--convert-to',
                            'xlsx:Calc MS Excel 2007 XML',
                            '--outdir',
                            str(converted),
                            str(output),
                        ]
                        try:
                            proc = subprocess.run(cmd, env=environment, capture_output=True, text=True, timeout=lo_timeout)
                            timed_out_all = False
                        except subprocess.TimeoutExpired:
                            proc = None
                            continue
                        if proc.returncode == 0 and recalculated.is_file():
                            break
                        time.sleep(1.0)
                if proc is None and timed_out_all:
                    self._score = {
                        'reward': 0.0,
                        'passed': False,
                        'truncated': False,
                        'execution_timeout': True,
                        'reason': 'Model produced a workbook whose formula recalculation timed out in LibreOffice',
                    }
                    return self._score
                if proc is None or proc.returncode or not recalculated.is_file():
                    rc = proc.returncode if proc is not None else 'timeout'
                    detail = ((proc.stderr or '') + (proc.stdout or ''))[-1200:] if proc is not None else 'timeout'
                    if (
                        'source file could not be loaded' in detail.lower()
                        or not output.stat().st_size
                        or (
                            proc is not None
                            and proc.returncode == 0
                            and not recalculated.is_file()
                            and ('SfxBaseModel::impl_store' in detail or 'Please verify input parameters' in detail)
                        )
                    ):
                        self._score = {
                            'reward': 0.0,
                            'passed': False,
                            'truncated': False,
                            'execution_timeout': self.execution_timed_out,
                            'reason': 'Model produced a workbook that LibreOffice Calc could not load or save as valid xlsx',
                        }
                        return self._score
                    raise RuntimeError(
                        f'Formula recalculation failed (rc={rc}, exists={recalculated.is_file()}); '
                        f'refuse false reward: {detail}'
                    )
                gold = ground_truth_file(self.bench, self.task)
                if gold is None:
                    raise RuntimeError('Missing Verified-400 ground truth')
                passed, _ = compare_workbooks(
                    self.bench,
                    gold,
                    recalculated,
                    self.task['instruction_type'],
                    self.task['answer_position'],
                )
        self._score = {
            'reward': float(passed),
            'passed': bool(passed),
            'truncated': bool(truncated),
            'execution_timeout': self.execution_timed_out,
            'reason': 'Verified 400 original case only; hard success',
        }
        return self._score

    def close(self) -> None:
        try:
            self.session.close()
        finally:
            self.scratch.cleanup()


def initial_prompt(task: dict, tag: str, bench=None) -> str:
    bench = Path(bench or benchmark_root())
    source = bench / 'data' / 'spreadsheetbench_verified_400' / task['spreadsheet_path']
    tid = str(task['id'])
    names = [f'1_{tid}_init.xlsx', 'initial.xlsx', f'1_{tid}_input.xlsx']
    name = next((n for n in names if (source / n).is_file()), None)
    if name is None:
        raise RuntimeError(f'Missing Verified-400 input workbook: {tid}')
    template = load_source(bench, 'inference/prompt_format.py', 'verified400_native_prompt')
    return template.PROMPT_NO_DF_RCT_FORMAT.format_map({
        **task,
        'spreadsheet_path': f'/mnt/data/{task["spreadsheet_path"]}/{name}',
        'output_path': f'/mnt/data/outputs/multi_react_exec_{tag}/1_{tid}_output.xlsx',
        'max_turn_num': 30,
    })
