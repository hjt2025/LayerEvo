"""Replay teacher actions with the benchmark's first-output termination rule."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from benchmarks.spreadsheetbench.build_sft import BENCH, REPO, _field, _mount_relative, _write_json, extract_code
from benchmarks.spreadsheetbench.repair_teacher_backtrack import IMAGE, RUNNER, Session, TERMINAL_POLICY
from benchmarks.spreadsheetbench.supervision import JUDGE_FEEDBACK_MARKERS, filter_complete_trajectories
from benchmarks.spreadsheetbench.verify_training_cases import verify_case
from evaluation import available_case_indexes
from open_spreadsheet import find_libreoffice


def check_trajectory(samples, soffice, catalog):
    final = next(row for row in samples if row['source'] == 'reflected_environment_pass')
    task = str(final['task_id'])
    messages = final['prompt_messages']
    if any(marker in m['content'] for m in messages if m['role'] == 'user' for marker in JUDGE_FEEDBACK_MARKERS):
        return {'task_id': task, 'passed': False, 'reason': 'judge_feedback_in_context'}
    prompt = messages[0]['content']
    input_rel = _mount_relative(_field(prompt, 'spreadsheet_path'), prefix='spreadsheet')
    output_rel = _mount_relative(_field(prompt, 'output_path'), prefix='outputs')
    codes = [extract_code(m['content']) for m in messages if m['role'] == 'assistant'] + [extract_code(final['completion'])]
    with tempfile.TemporaryDirectory(prefix='sb-first-output-audit-') as scratch:
        root = Path(scratch)
        shutil.copytree(BENCH / 'data/spreadsheetbench_verified_400' / input_rel.parent,
                        root / input_rel.parent, ignore=shutil.ignore_patterns('*golden*', '*answer*'))
        tools = BENCH / 'data/spreadsheetbench_verified_400/tools'
        if tools.is_dir():
            shutil.copytree(tools, root / 'tools')
        (root / output_rel).parent.mkdir(parents=True, exist_ok=True)
        (root / 'action_runner.py').write_text(RUNNER)
        session = Session(root)
        try:
            for index, code in enumerate(codes, 1):
                session.execute(code)
                if (root / output_rel).is_file():
                    if index != len(codes):
                        return {'task_id': task, 'passed': False, 'reason': 'output_before_final_action', 'first_output_round': index}
                    break
            else:
                return {'task_id': task, 'passed': False, 'reason': 'no_output_after_replay'}
        finally:
            session.close()
    original = verify_case(final, 1, catalog, IMAGE, soffice, original_input=True)
    indexes = available_case_indexes(str(BENCH / 'data/all_data_912_v0.1'), task,
                                    ('{idx}_{id}_answer.xlsx',), 3, str(BENCH / 'data/all_data_912_v0.1_gt'))
    if not indexes:
        raise RuntimeError(f'No available full cases for {task}')
    cases = [verify_case(final, index, catalog, IMAGE, soffice, standalone=True, benchmark_layout=True) for index in indexes]
    passed = original['passed'] and all(case['passed'] for case in cases)
    return {'task_id': task, 'passed': bool(passed), 'reason': 'passed' if passed else 'fresh_execution_verification_failed',
            'original_case': original, 'cases': cases, 'terminal_policy': TERMINAL_POLICY,
            'heldout_case_execution': 'standalone_final_benchmark_layout'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve() or args.workers < 1 or args.limit < 0:
        parser.error('Use a distinct output directory and valid worker/limit values')
    soffice = find_libreoffice()
    if not soffice:
        raise RuntimeError('LibreOffice is required')
    catalog = {str(r['id']): r for r in json.loads((BENCH / 'data/all_data_912_v0.1/dataset.json').read_text())}
    for arm in ['from_zero', 'after_l1x3']:
        source, output = args.source / arm, args.output / arm
        with (source / 'data/train_8192.jsonl').open() as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        split = json.loads((source / 'train_splits.json').read_text())
        allowed, heldout = set(map(str, split['evolve'])), set(map(str, split['test']))
        if allowed & heldout or any(str(row['task_id']) not in allowed for row in rows):
            raise ValueError('Training/heldout split violation')
        grouped = {}
        for row in rows:
            grouped.setdefault(str(row['task_id']), []).append(row)
        groups = list(grouped.values())[:args.limit or None]
        reports = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {}
            for group in groups:
                digest = hashlib.sha256(json.dumps(group, sort_keys=True).encode()).hexdigest()
                path = output / 'checks' / f'{group[0]["task_id"]}-{digest[:16]}.json'
                if path.exists():
                    reports.append(json.loads(path.read_text()))
                else:
                    futures[pool.submit(check_trajectory, group, soffice, catalog[str(group[0]['task_id'])])] = path
            for future in as_completed(futures):
                report = future.result()
                _write_json(futures[future], report)
                reports.append(report)
                _write_json(args.output / 'status.json', {'arm': arm, 'completed': len(reports), 'total': len(groups), 'passed': sum(r['passed'] for r in reports)})
        checks = {r['task_id']: r for r in reports}
        kept = [row for row in rows if str(row['task_id']) in checks and checks[str(row['task_id'])]['passed']]
        for row in kept:
            row['terminal_policy'] = TERMINAL_POLICY
            row['training_case_verification'] = checks[str(row['task_id'])]
        kept, rejected = filter_complete_trajectories(kept, 8192, max_rounds=5)
        data = output / 'data/train_8192.jsonl'
        data.parent.mkdir(parents=True, exist_ok=True)
        data.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in kept))
        for name in ['strategy.md', 'train_splits.json', 'branches.json']:
            shutil.copy2(source / name, output / name)
        manifest = {'source': str(source), 'terminal_policy': TERMINAL_POLICY,
                    'tasks_checked': len(reports), 'tasks_retained': len({r['task_id'] for r in kept}),
                    'training_examples': len(kept), 'exclusion_reasons': dict(Counter(r['reason'] for r in reports if not r['passed'])),
                    'round_reminders': False, 'repaired_only': True, 'max_length': 8192,
                    'max_trajectory_rounds': 5, 'full_audit': not args.limit,
                    'heldout_case_execution': 'standalone_final_benchmark_layout',
                    'heldout_used': False, 'dataset_sha256': hashlib.sha256(data.read_bytes()).hexdigest()}
        _write_json(output / 'audit_manifest.json', manifest)
        if not args.limit and kept:
            ready = {**json.loads((source / 'data_ready.json').read_text()), **manifest,
                     'training_tasks_retained': manifest['tasks_retained'],
                     'teacher_tasks': manifest['tasks_retained'],
                     'max_tokens': max(row['tokens']['total'] for row in kept),
                     'supervision_policy': 'complete_verified_first_output_v4',
                     'all_case_verified': True, 'failed_actions_supervised': False}
            _write_json(output / 'data_ready.json', ready)
        _write_json(output / 'filter_rejections.json', rejected)
        print(json.dumps({'arm': arm, **manifest}), flush=True)
    _write_json(args.output / 'status.json', {'stage': 'complete'})


if __name__ == '__main__':
    main()
