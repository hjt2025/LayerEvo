import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from transformers import AutoTokenizer

from benchmarks.spreadsheetbench.build_sft import (
    BENCH, REPO, _messages, _training_token_counts, _write_json,
    successful_example, successful_turn_examples,
)
from benchmarks.spreadsheetbench import repair_teacher_backtrack as backtrack
from benchmarks.spreadsheetbench.supervision import filter_complete_trajectories
from open_spreadsheet import find_libreoffice


PY = str(REPO / '.venv/bin/python')
ROOT = REPO / 'runs/spreadsheetbench_qwenflash_distillation'
TEACHER_API = 'layerevo-spreadsheetbench-teacher-api'
SOURCE = REPO / 'runs/spreadsheetbench_glm_distillation'
EVOLUTION_SPLIT = REPO / 'runs/spreadsheetbench_deepseek_v3_verified/splits.json'
ARMS = ('from_zero', 'after_l1x3')
TRAIN_MAX_LENGTH = 8192
REPAIRED_ONLY = False


def run(command, env=None):
    subprocess.run(list(map(str, command)), check=True, cwd=REPO, env=env)


def active(unit):
    return subprocess.run(['systemctl', '--user', 'is-active', '--quiet', unit]).returncode == 0


def rollout(arm, config):
    root = ROOT / arm
    root.mkdir(parents=True, exist_ok=True)
    tag = f'qwenflash5plain{"-repairedonly" if REPAIRED_ONLY else ""}-teacher-{arm}'
    evaluation = BENCH / f'outputs/eval_react_exec_{tag}.json'
    split = json.loads((root / 'train_splits.json').read_text())
    expected = set(map(str, split['evolve']))
    if evaluation.exists():
        cached = json.loads(evaluation.read_text())
        if len(cached) != len(expected) or {str(row['id']) for row in cached} != expected:
            evaluation.rename(evaluation.with_name(f'{evaluation.stem}_previous_{len(cached)}_{time.time_ns()}.json'))
    env = os.environ.copy()
    env.update({key: value for key, value in config.items() if key.startswith('ANTHROPIC_')})
    env.update(PROVIDER='anthropic', MODEL=config['model'], BASE_URL=config['ANTHROPIC_BASE_URL'],
               MAX_TOKENS='4096', CONCURRENCY='8', DISABLE_THINKING='1',
               EXEC_URL='http://127.0.0.1:8083/execute', EXEC_API_CONTAINER=TEACHER_API,
               CONV_ID_PREFIX='spreadsheetbench-qwenflash5-teacher',
               RUNNER_LOCK='/tmp/layerevo-sb-teacher-runner.lock',
               DATASET='spreadsheetbench_verified_400', TEST_CASES='1',
               INPUT_NAME='{idx}_{id}_init.xlsx,initial.xlsx,{idx}_{id}_input.xlsx',
               GOLDEN_NAME='{idx}_{id}_golden.xlsx,golden.xlsx',
               MAX_SERVICE_ERRORS_PCT='0', MAX_SERVICE_REPAIR_CYCLES='5',
               SPLITS=str(root / 'train_splits.json'))
    if not evaluation.exists():
        backup = root / 'api_config_before_teacher.json'
        run(['docker', 'cp', f'{TEACHER_API}:/app/config.json', backup])
        config_path = root / 'api_config_teacher.json'
        _write_json(config_path, {'volumes_path': str(BENCH / 'data/spreadsheetbench_verified_400')})
        try:
            run(['docker', 'cp', config_path, f'{TEACHER_API}:/app/config.json'])
            run(['docker', 'restart', TEACHER_API])
            command = ['bash', REPO / 'scripts/run_spreadsheetbench_agent.sh', tag, '--temperature', '1.0']
            if arm == 'after_l1x3':
                command += ['--strategy-file', root / 'strategy.md']
            run(command, env)
        finally:
            run(['docker', 'cp', backup, f'{TEACHER_API}:/app/config.json'])
            run(['docker', 'restart', TEACHER_API])
    scores = json.loads(evaluation.read_text())
    split = json.loads((root / 'train_splits.json').read_text())
    expected = set(map(str, split['evolve']))
    assert len(scores) == len(expected) and {str(row['id']) for row in scores} == expected
    scores = {str(row['id']): row for row in scores}
    with (BENCH / f'inference/outputs/conv_multi_react_exec_{tag}.jsonl').open() as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    assert len(rows) == len(expected) and {str(row['id']) for row in rows} == expected
    if any((len(row['conversation']) - 1) // 2 > 5 for row in rows):
        raise ValueError('Teacher generation exceeded five action rounds')
    return rows, scores


def prepare_data(arm, config):
    root = ROOT / arm
    ready = root / 'data_ready.json'
    if ready.exists():
        previous = json.loads(ready.read_text())
        expected = len(json.loads((root / 'train_splits.json').read_text())['evolve'])
        if (previous['teacher_rollout_tasks'] == expected and previous['max_length'] == TRAIN_MAX_LENGTH
                and previous.get('max_trajectory_rounds') == 5
                and previous.get('supervision_policy') == 'complete_verified_first_output_v4'
                and previous.get('round_reminders') is False
                and previous.get('terminal_policy') == backtrack.TERMINAL_POLICY
                and previous.get('repaired_only', False) == REPAIRED_ONLY):
            return
        ready.rename(root / f'data_ready_previous_{previous["teacher_rollout_tasks"]}_{time.time_ns()}.json')
    _write_json(ROOT / 'status.json', {'arm': arm, 'stage': 'teacher_rollout'})
    rows, scores = rollout(arm, config)
    passing = [row for row in rows if scores[str(row['id'])]['hard_restriction']]
    failing = [row for row in rows if not scores[str(row['id'])]['hard_restriction']]
    candidates = []
    for row in ([] if REPAIRED_ONLY else passing):
        example = successful_example(row, scores[str(row['id'])], source_run=f'qwenflash-{arm}')
        example['teacher_model'] = config['model']
        example['example_id'] = f'qwenflash:{arm}:{row["id"]}:final'
        candidates.append(example)
    direct_path = root / 'direct_final_candidates.jsonl'
    direct_path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in candidates))
    if candidates:
        run([PY, '-m', 'benchmarks.spreadsheetbench.verify_training_cases', '--input', direct_path,
             '--splits', root / 'train_splits.json', '--output-dir', root / 'direct_checked_first_output',
             '--standalone-final', '--benchmark-layout', '--workers', '2'])
        with (root / 'direct_checked_first_output/verified.jsonl').open() as handle:
            direct = [json.loads(line) for line in handle if line.strip()]
    else:
        direct = []
    direct_by_id = {str(row['task_id']): row for row in direct}
    _write_json(ROOT / 'status.json', {'arm': arm, 'stage': 'repair', 'failed_tasks': len(failing)})
    backtrack.ROOT = root / 'repair'
    backtrack.ROOT.mkdir(parents=True, exist_ok=True)
    catalog = {str(row['id']): row for row in json.loads((BENCH / 'data/all_data_912_v0.1/dataset.json').read_text())}
    soffice = find_libreoffice()
    if not soffice:
        raise RuntimeError('LibreOffice missing')
    reports, errors = [], []
    with ThreadPoolExecutor(max_workers=config.get('repair_workers', 4)) as pool:
        futures = {pool.submit(backtrack.repair, {'task_id': str(row['id']), 'conversation': row['conversation']},
                               config, catalog, soffice, 2): str(row['id']) for row in failing}
        for done, future in enumerate(as_completed(futures), 1):
            try:
                reports.append(future.result())
            except Exception as exc:
                message = getattr(exc, 'message', str(exc))
                if type(exc).__name__ == 'BadRequestError' and 'Range of input length should be' in message:
                    report = {'task_id': futures[future], 'passed': False,
                              'excluded_reason': 'teacher_context_limit_exceeded',
                              'terminal_policy': backtrack.TERMINAL_POLICY,
                              'message': message[:1500]}
                    backtrack.save(backtrack.ROOT / 'backtrack_checks' / f'{futures[future]}.json', report)
                    reports.append(report)
                else:
                    errors.append({'task_id': futures[future], 'service_error_type': type(exc).__name__,
                                   'message': message[:1500]})
            _write_json(root / 'repair_status.json', {'completed': done, 'total': len(failing),
                                                     'passed': sum(row['passed'] for row in reports),
                                                     'service_errors': errors})
    if errors:
        raise RuntimeError('Teacher repair service errors remain; resume to retry before training')
    _write_json(root / 'repair_exclusions.json', [row for row in reports if row.get('excluded_reason')])
    tokenizer = AutoTokenizer.from_pretrained(str(REPO / '.models/Qwen3.5-4B'), trust_remote_code=True)
    examples, preserved = [], []
    for row in passing:
        task = str(row['id'])
        if task not in direct_by_id:
            continue
        preserved.append({'task_id': task, 'source': 'direct_success', 'conversation': row['conversation']})
        for example in successful_turn_examples(row, scores[task], source_run=f'qwenflash-{arm}'):
            example['training_case_verification'] = direct_by_id[task]['training_case_verification']
            example['trajectory_group'] = 'direct_success'
            examples.append(example)
    successful_repairs = [report for report in reports if report['passed']]
    for report in successful_repairs:
        turns = report['conversation']
        assert (len(turns) - 1) // 2 <= 5
        preserved.append({'task_id': report['task_id'], 'source': 'repaired_success', **report})
        for index, action in enumerate(report['actions']):
            if not backtrack.action_is_supervisable(report, index):
                continue
            position = 2 * index + 1
            final = position == len(turns) - 2
            examples.append({'task_id': report['task_id'], 'source': 'reflected_environment_pass' if final else 'environment_pass_intermediate',
                             'prompt_messages': _messages(turns[:position]), 'completion': turns[position],
                             'trajectory_group': 'repaired_success',
                             'action_feedback': turns[position + 1],
                             'action_verification': {'execution_ok': action['ok'], 'environment_passed': action.get('environment_verified')},
                             'verification': {'hard_restriction': 1, 'test_case_results': [1]},
                             'training_case_verification': {'passed': True, 'cases': report['cases'], 'prefix_replayed': True},
                             'lineage': {'error_round': report['diagnosis']['error_round'], 'backtrack': True}})
    if not examples:
        raise RuntimeError('No validated full teacher trajectories')
    for index, example in enumerate(examples):
        example['teacher_model'] = config['model']
        example['example_id'] = f'qwenflash:{arm}:{example["task_id"]}:action-{index}'
        total, target = _training_token_counts(tokenizer, example)
        example['tokens'] = {'total': total, 'assistant_target': target}
    original_examples = examples
    examples, rejected = filter_complete_trajectories(examples, TRAIN_MAX_LENGTH, max_rounds=5)
    _write_json(root / 'data_filter_audit.json', rejected)
    if not examples:
        raise RuntimeError('No verified samples remain within the 8192-token limit')
    if REPAIRED_ONLY:
        assert all(row['trajectory_group'] == 'repaired_success' for row in examples)
    max_tokens = max(row['tokens']['total'] for row in examples)
    max_length = TRAIN_MAX_LENGTH
    data = root / 'data/train_8192.jsonl'
    data.parent.mkdir(exist_ok=True)
    (data.parent / 'full_context_samples.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in original_examples))
    (data.parent / 'excluded_overlength.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in original_examples if row['tokens']['total'] > TRAIN_MAX_LENGTH))
    data.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in examples))
    (root / 'complete_teacher_trajectories.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in preserved))
    manifest = {'teacher_model': config['model'], 'teacher_rollout_tasks': len(rows),
                'direct_success_tasks': len(direct), 'repaired_success_tasks': len(successful_repairs),
                'teacher_tasks': len({row['task_id'] for row in examples}),
                'verified_teacher_tasks_before_filter': len(preserved),
                'training_examples': len(examples), 'max_tokens': max_tokens,
                'max_length': max_length, 'full_context_preserved': True, 'qwen_student_samples': 0,
                'training_examples_before_length_filter': len(original_examples),
                'excluded_overlength_examples': sum(row['tokens']['total'] > TRAIN_MAX_LENGTH for row in original_examples),
                'excluded_samples': len(original_examples) - len(examples),
                'length_filter': 'discard total prompt plus target above 8192; no truncation',
                'training_tasks_retained': len({row['task_id'] for row in examples}),
                'failed_actions_supervised': False, 'hidden_thinking_available': False, 'max_trajectory_rounds': 5,
                'supervision_policy': 'complete_verified_first_output_v4', 'round_reminders': False,
                'terminal_policy': backtrack.TERMINAL_POLICY,
                'repaired_only': REPAIRED_ONLY,
                'initial_direct_success_tasks': len(passing),
                'retained_trajectory_groups': sorted({row['trajectory_group'] for row in examples}),
                'all_case_verified': True, 'dataset_sha256': hashlib.sha256(data.read_bytes()).hexdigest()}
    _write_json(root / 'data_ready.json', manifest)
    print(json.dumps({'arm': arm, **manifest}), flush=True)


def main():
    global ROOT, REPAIRED_ONLY
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--repaired-only', action='store_true')
    args = parser.parse_args()
    ROOT = args.root.resolve()
    REPAIRED_ONLY = args.repaired_only
    if REPAIRED_ONLY and not args.prepare_only:
        parser.error('--repaired-only requires --prepare-only; use its dedicated training runner')
    config = json.loads(Path('/home/tsinghua/.layerevo/qwen_flash_distill.json').read_text())
    config['max_output_tokens'] = 4096
    if REPAIRED_ONLY:
        config['repair_workers'] = 2
        config['max_retries'] = 12
    ROOT.mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        root = ROOT / arm
        root.mkdir(parents=True, exist_ok=True)
        shutil.copy2(EVOLUTION_SPLIT, root / 'train_splits.json')
        shutil.copy2(REPO / 'runs/spreadsheetbench_teacher_epoch_series/full512_unselected_ids.json', root / 'full512_unselected_ids.json')
        strategy = root / 'strategy.md'
        if arm == 'after_l1x3':
            shutil.copy2(REPO / 'runs/spreadsheetbench_deepseek_v3_verified/analysis_v19_qwen35_roll_t09/epoch3/batch3/strategy.md', strategy)
        else:
            strategy.write_text('')
        _write_json(root / 'branches.json', [{'id': 'b02', 'lr': 5e-6, 'effective_batch': 16}])
        _write_json(root / 'protocol.json', {'teacher': config['model'], 'student': 'Qwen3.5-4B',
            'initial_student': 'original base model; no previous adapter', 'l1_source': '#11b three L1 epochs' if arm == 'after_l1x3' else None,
            'l1_rule_sha256': hashlib.sha256(strategy.read_bytes()).hexdigest(),
            'training_tasks': 200, 'evaluation_tasks': 200,
            'data': ('validated repaired-success trajectories only' if REPAIRED_ONLY else 'validated direct and repaired trajectories') + '; complete context; discard above 8192 tokens',
            'repaired_only': REPAIRED_ONLY,
            'training_max_length': TRAIN_MAX_LENGTH,
            'l3_rounds': 1, 'training_epochs': 3, 'lr': 5e-6, 'rank': 16, 'alpha': 32,
            'effective_batch': 16, 'dropout': 0, 'warmup': 0.05, 'scheduler': 'cosine',
            'max_generation_rounds': 5, 'max_repair_trajectory_rounds': 5,
            'teacher_max_output_tokens': 4096, 'round_reminders': False,
            'teacher_temperature': 1.0, 'evaluation_temperature': 1.0, 'thinking': False,
            'checkpoint_selection': 'fixed epoch3; no evaluation-based selection'})
    waits = ['layerevo-teacher-repaired-success-resume.service', 'layerevo-teacher-source-comparison.service']
    while any(active(unit) for unit in waits):
        _write_json(ROOT / 'status.json', {'stage': 'queued', 'waiting_for': waits})
        time.sleep(30)
    for arm in ARMS:
        prepare_data(arm, config)
    if not args.prepare_only:
        student_env = os.environ.copy()
        for key in ('ANTHROPIC_AUTH_TOKEN', 'ANTHROPIC_API_KEY', 'ANTHROPIC_BASE_URL'):
            student_env.pop(key, None)
        student_env['PROVIDER'] = 'openai'
        for arm in ARMS:
            _write_json(ROOT / 'status.json', {'stage': 'student_train_and_evaluate', 'arm': arm})
            run(['bash', REPO / f'benchmarks/spreadsheetbench/run_qwenflash_{arm}.sh'], student_env)
    _write_json(ROOT / 'status.json', {'stage': 'complete', 'arms': list(ARMS)})


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        _write_json(ROOT / 'failed.json', {'error_type': type(exc).__name__})
        raise
