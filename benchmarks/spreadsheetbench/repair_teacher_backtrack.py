import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import selectors
import shutil
import subprocess
import tempfile

from anthropic import Anthropic
from transformers import AutoTokenizer

from benchmarks.spreadsheetbench.build_sft import (
    BENCH, _field, _messages, _mount_relative, _training_token_counts, extract_code,
)
from benchmarks.spreadsheetbench.verify_training_cases import verify_case
from benchmarks.spreadsheetbench.supervision import filter_complete_trajectories
from open_spreadsheet import find_libreoffice
from evaluation import available_case_indexes


ROOT = Path('runs/spreadsheetbench_teacher_repaired_success')
TERMINAL_POLICY = 'first_output_file_v1'
IMAGE = 'layerevo/spreadsheetbench-api:latest'
RUNNER = '''import ast, contextlib, io, json, sys, traceback
namespace = {"__name__": "__main__"}
input_stream, output_stream = sys.stdin, sys.stdout
for line in input_stream:
    capture = io.StringIO()
    ok = True
    with contextlib.redirect_stdout(capture), contextlib.redirect_stderr(capture):
        try:
            code = json.loads(line)["code"]
            tree = ast.parse(code)
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                last = tree.body.pop()
                exec(compile(tree, "<action>", "exec"), namespace)
                value = eval(compile(ast.Expression(last.value), "<action>", "eval"), namespace)
                if value is not None: print(repr(value))
            else:
                exec(compile(tree, "<action>", "exec"), namespace)
        except BaseException:
            ok = False
            traceback.print_exc()
    output_stream.write(json.dumps({"ok": ok, "feedback": capture.getvalue()}) + "\\n")
    output_stream.flush()
'''


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def complete(client, config, messages, system):
    response = client.messages.create(model=config['model'], messages=messages,
                                     system=system, max_tokens=config.get('max_output_tokens', 8192),
                                     thinking={'type': 'disabled'},
                                     extra_body={'temperature': config.get('temperature', 1.0)})
    return '\n'.join(part.text for part in response.content if part.type == 'text')


def locate(client, config, trajectory, previous):
    prompt = ('Locate the earliest decisive erroneous assistant action in this failed '
              'SpreadsheetBench trajectory. Inspection is not automatically an error. '
              'Choose the action that must be replaced, keeping only its preceding prefix. '
              'Return JSON {"error_round": integer, "reason": string, "evidence": string}. '
              'Rounds count assistant Python actions starting at 1. No golden workbook is available.\n'
              + json.dumps(trajectory['conversation'], ensure_ascii=False)
              + '\nPrevious rejected continuation, if any:\n' + json.dumps(previous, ensure_ascii=False))
    rounds = (len(trajectory['conversation']) - 1) // 2
    for _ in range(2):
        text = complete(client, config, [{'role': 'user', 'content': prompt}],
                        'Diagnose the critical error round using only task and execution evidence.')
        decision = parse_localization(text, rounds)
        if decision is not None:
            return decision
        prompt += ('\nYour previous localization was not valid JSON or had an invalid round. '
                   f'Return only JSON with error_round between 1 and {min(rounds, 5)}, '
                   'reason, and evidence. No markdown or code.')
    # Localization uncertainty must not discard a task. Restarting at round 1
    # preserves the five-action limit and requires the same environment checks.
    return {'error_round': 1, 'reason': 'Invalid localization; restart from task',
            'evidence': text, 'localization_fallback': True}


def parse_localization(text, rounds):
    decoder = json.JSONDecoder()
    for match in re.finditer(r'\{', text):
        try:
            decision, _ = decoder.raw_decode(text[match.start():])
        except ValueError:
            continue
        if not isinstance(decision, dict):
            continue
        pivot = decision.get('error_round')
        if (isinstance(pivot, int) and not isinstance(pivot, bool)
                and 1 <= pivot <= min(rounds, 5)
                and isinstance(decision.get('reason'), str)
                and isinstance(decision.get('evidence'), str)):
            return decision
    return None


def action_is_supervisable(report, index):
    action = report['actions'][index]
    if not action['ok'] or action.get('environment_verified') is False:
        return False
    feedback = report['conversation'][2 * index + 2]
    return 'Environment validation failed.' not in feedback


class Session:
    def __init__(self, folder):
        self.cidfile = folder / '.execution_container.cid'
        self.process = subprocess.Popen(
            ['docker', 'run', '--rm', '-i', '--network', 'none', '--cpus', '2', '--memory', '4g',
             '--cidfile', str(self.cidfile),
             '--pids-limit', '128', '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges',
             '--user', f'{os.getuid()}:{os.getgid()}',
             '--mount', f'type=bind,src={folder},dst=/mnt/data', '--workdir', '/mnt/data',
             '--entrypoint', 'python', IMAGE, '-u', '/mnt/data/action_runner.py'],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.process.stdout, selectors.EVENT_READ)

    def execute(self, code):
        self.process.stdin.write(json.dumps({'code': code}) + '\n')
        self.process.stdin.flush()
        if not self.selector.select(120):
            raise TimeoutError('Action execution exceeded 120 seconds')
        line = self.process.stdout.readline()
        if not line:
            self.process.wait(timeout=5)
            detail = self.process.stderr.read()[-2000:]
            raise RuntimeError(f'Isolated execution exited ({self.process.returncode}): {detail}')
        return json.loads(line)

    def close(self):
        self.selector.close()
        self.process.stdin.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            if self.cidfile.exists():
                subprocess.run(['docker', 'rm', '-f', self.cidfile.read_text().strip()],
                               capture_output=True, timeout=15, check=False)
            self.process.kill()
            self.process.wait()


def repair(trajectory, config, catalog, soffice, attempts):
    task = str(trajectory['task_id'])
    path = ROOT / 'backtrack_checks' / f'{task}.json'
    if path.exists():
        cached = json.loads(path.read_text())
        cached_rounds = max([cached.get('total_rounds', 0)] + [len(attempt.get('actions', [])) for attempt in cached.get('attempts', [])])
        if cached.get('terminal_policy') == TERMINAL_POLICY and cached_rounds <= 5 and (cached.get('passed') or not any('execution_service_error' in attempt
                                            for attempt in cached.get('attempts', []))):
            return cached
        if cached_rounds > 5:
            save(path.with_name(path.stem + '_legacy_over5.json'), cached)
    client = Anthropic(base_url=config['ANTHROPIC_BASE_URL'],
                       api_key=config['ANTHROPIC_AUTH_TOKEN'], max_retries=config.get('max_retries', 6), timeout=300)
    original = trajectory['conversation']
    if (len(original) - 1) // 2 > 5:
        raise ValueError('Original teacher trajectory exceeds five rounds')
    prompt = original[0]
    input_rel = _mount_relative(_field(prompt, 'spreadsheet_path'), prefix='spreadsheet')
    output_rel = _mount_relative(_field(prompt, 'output_path'), prefix='outputs')
    indexes = available_case_indexes(str(BENCH / 'data/all_data_912_v0.1'), task,
                                    ('{idx}_{id}_answer.xlsx',), 3,
                                    str(BENCH / 'data/all_data_912_v0.1_gt'))
    if not indexes:
        raise ValueError(f'No training cases: {task}')
    reports = []
    for attempt in range(1, attempts + 1):
        decision = locate(client, config, trajectory, reports)
        pivot = decision['error_round']
        with tempfile.TemporaryDirectory(prefix='sb-backtrack-') as scratch:
            folder = Path(scratch)
            source = BENCH / 'data/spreadsheetbench_verified_400' / input_rel.parent
            shutil.copytree(source, folder / input_rel.parent,
                            ignore=shutil.ignore_patterns('*golden*', '*answer*'))
            tools = BENCH / 'data/spreadsheetbench_verified_400/tools'
            if tools.is_dir():
                shutil.copytree(tools, folder / 'tools')
            (folder / output_rel).parent.mkdir(parents=True, exist_ok=True)
            (folder / 'action_runner.py').write_text(RUNNER)
            conversation, actions = [prompt], []
            session = Session(folder)
            try:
                for round_number in range(1, pivot):
                    code = extract_code(original[2 * round_number - 1])
                    feedback = session.execute(code)
                    action = f'```python\n{code}\n```'
                    actions.append({'round': round_number, 'origin': 'replayed_prefix', **feedback})
                    conversation += [action, feedback['feedback']]
                    if (folder / output_rel).is_file():
                        break
                if (folder / output_rel).is_file():
                    reports.append({'attempt': attempt, 'diagnosis': decision,
                                    'reason': 'retained prefix already reached terminal output',
                                    'actions': actions})
                    continue
                system = ('You are a spreadsheet expert. Continue this Python-tool conversation '
                          'from the current replayed state. Return one executable Python fenced '
                          'action per turn. Inspect the workbook when needed, then produce the '
                          'required output. Do not access golden answers. You have at most five '
                          'total actions including the preceding replayed actions. Use only '
                          'the task and observations present in this conversation. The first '
                          'output file ends the trajectory even if incorrect. When writing it, '
                          'return a complete standalone program with imports, workbook loading '
                          'and all transformations: only that final program is rerun on other '
                          'workbooks. Do not depend on earlier variables or modified files.')
                for round_number in range(pivot, 6):
                    response = complete(client, config, _messages(conversation), system)
                    code = extract_code(response)
                    action = f'```python\n{code}\n```'
                    feedback = session.execute(code)
                    actions.append({'round': round_number, 'origin': 'regenerated', **feedback})
                    conversation += [action, feedback['feedback']]
                    if not (folder / output_rel).is_file():
                        continue
                    row = {'task_id': task, 'prompt_messages': _messages(conversation[:-2]),
                           'completion': action, 'source': 'reflected_environment_pass'}
                    original_case = verify_case(row, 1, catalog[task], IMAGE, soffice, original_input=True)
                    cases = [verify_case(row, index, catalog[task], IMAGE, soffice,
                                         standalone=True, benchmark_layout=True) for index in indexes]
                    actions[-1]['environment_verified'] = bool(original_case['passed'] and all(case['passed'] for case in cases))
                    if original_case['passed'] and all(case['passed'] for case in cases):
                        report = {'task_id': task, 'passed': True, 'attempt': attempt,
                                  'diagnosis': decision, 'actions': actions,
                                  'conversation': conversation, 'original_case': original_case,
                                  'cases': cases, 'total_rounds': len(actions),
                                  'terminal_policy': TERMINAL_POLICY,
                                  'heldout_case_execution': 'standalone_final_benchmark_layout',
                                  'original_conversation_sha256': hashlib.sha256(json.dumps(original).encode()).hexdigest()}
                        save(path, report)
                        print(json.dumps({'task_id': task, 'passed': True, 'pivot': pivot, 'rounds': len(actions)}), flush=True)
                        return report
                    reports.append({'attempt': attempt, 'round': round_number,
                                    'diagnosis': decision, 'original_case': original_case, 'cases': cases})
                    # The benchmark stops at the first output, even if it is wrong.
                    # Keep judge results outside model observations and retry only
                    # as a separate trajectory from a fresh environment.
                    break
            except (RuntimeError, TimeoutError, BrokenPipeError) as exc:
                reports.append({'attempt': attempt, 'diagnosis': decision,
                                'execution_service_error': str(exc), 'actions': actions})
            finally:
                session.close()
        reports.append({'attempt': attempt, 'diagnosis': decision, 'actions': actions,
                        'conversation': conversation, 'reason': 'No verified continuation within five actions'})
    report = {'task_id': task, 'passed': False, 'attempts': reports,
              'terminal_policy': TERMINAL_POLICY}
    save(path, report)
    print(json.dumps({'task_id': task, 'passed': False}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--attempts', type=int, default=2)
    args = parser.parse_args()
    config = json.loads(Path('/home/tsinghua/.layerevo/glm_distill.json').read_text())
    with (ROOT / 'complete_teacher_trajectories.jsonl').open() as handle:
        raw = [json.loads(line) for line in handle if line.strip()]
    assert len(raw) == 14 and all(row['repaired'] for row in raw)
    split = json.loads(Path('runs/spreadsheetbench_teacher_full_trajectory/train_splits.json').read_text())
    allowed = set(map(str, split['evolve']))
    assert all(str(row['task_id']) in allowed for row in raw)
    catalog = {str(row['id']): row for row in json.loads((BENCH / 'data/all_data_912_v0.1/dataset.json').read_text())}
    soffice = find_libreoffice()
    if not soffice:
        raise RuntimeError('LibreOffice missing')
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        reports = list(pool.map(lambda row: repair(row, config, catalog, soffice, args.attempts), raw))
    successful = [row for row in reports if row['passed']]
    tokenizer = AutoTokenizer.from_pretrained('.models/Qwen3.5-4B', trust_remote_code=True)
    examples = []
    for report in successful:
        turns = report['conversation']
        assert (len(turns) - 1) // 2 <= 5
        for index, action in enumerate(report['actions']):
            if not action_is_supervisable(report, index):
                continue
            position = 2 * index + 1
            row = {'task_id': report['task_id'], 'teacher_model': 'glm-5.3',
                   'source': 'reflected_environment_pass' if position == len(turns) - 2 else 'environment_pass_intermediate',
                   'prompt_messages': _messages(turns[:position]), 'completion': turns[position],
                   'example_id': f'glm-backtrack:{report["task_id"]}:round-{index + 1}',
                   'trajectory_action_kind': 'verified_final' if position == len(turns) - 2 else 'successful_trajectory_action',
                   'action_feedback': turns[position + 1],
                   'action_verification': {'execution_ok': action['ok'], 'environment_passed': action.get('environment_verified')},
                   'verification': {'hard_restriction': 1, 'test_case_results': [1]},
                   'training_case_verification': {'passed': True, 'cases': report['cases'], 'prefix_replayed': True},
                   'lineage': {'error_round': report['diagnosis']['error_round'], 'backtrack': True}}
            total, target = _training_token_counts(tokenizer, row)
            row['tokens'] = {'total': total, 'assistant_target': target}
            examples.append(row)
    examples, rejected = filter_complete_trajectories(examples, 8192, max_rounds=5)
    save(ROOT / 'trajectory_filter.json', rejected)
    if not examples:
        raise RuntimeError('No backtracked trajectories passed validation')
    path = ROOT / 'data/train_40960.jsonl'
    shutil.copy2(path, ROOT / 'data/legacy_final_append_train.jsonl')
    temporary = path.with_suffix('.tmp')
    temporary.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in examples))
    temporary.replace(path)
    save(ROOT / 'backtracked_success_trajectories.json', successful)
    protocol = json.loads((ROOT / 'protocol.json').read_text())
    protocol.update({'task_ids': [row['task_id'] for row in successful], 'teacher_tasks': len(successful),
                     'training_examples': len(examples), 'repair_method': 'locate critical error, replay prefix, regenerate suffix',
                     'max_total_actions': 5, 'replay_feedback_refreshed': True,
                     'max_repair_attempts': args.attempts,
                     'dataset_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                     'target_counts': {'verified_final': len(successful), 'successful_trajectory_action': len(examples) - len(successful)}})
    save(ROOT / 'protocol.json', protocol)
    save(ROOT / 'backtrack_ready.json', {'tasks_attempted': len(raw), 'tasks_passed': len(successful), 'training_examples': len(examples)})


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        save(ROOT / 'backtrack_failed.json', {'error_type': type(exc).__name__, 'message': str(exc)})
        raise
