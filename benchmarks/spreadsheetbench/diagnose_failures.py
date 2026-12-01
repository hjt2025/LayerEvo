"""Classify missing workbooks from completed native benchmark trajectories."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from benchmarks.spreadsheetbench.build_sft import BENCH, _field, _mount_relative, extract_code


ERRORS = (
    ('dependency_missing', r'(?:ModuleNotFoundError|ImportError):'),
    ('input_or_path_error', r'(?:FileNotFoundError|NotADirectoryError|PermissionError):'),
    ('syntax_error', r'(?:SyntaxError|IndentationError|TabError):'),
    ('runtime_error', r'(?:NameError|UnboundLocalError|KeyError|IndexError|ValueError|TypeError|AttributeError|ZeroDivisionError|RuntimeError|AssertionError|OSError):'),
)


def classify(row, output_exists, max_rounds=5):
    turns = row['conversation']
    codes = [extract_code(turns[i]) for i in range(1, len(turns), 2)]
    observations = turns[2::2]
    last = observations[-1] if observations else ''
    all_feedback = '\n'.join(observations)
    exhausted = len(codes) >= max_rounds
    tags = [label for label, pattern in ERRORS if re.search(pattern, all_feedback)]
    if output_exists:
        return {'category': 'output_exists', 'error_tags': tags, 'rounds': len(codes), 'exhausted': exhausted}
    if 'Error occur when running code.' in all_feedback:
        category = 'execution_service_error'
    elif 'No executable Python program was returned.' in last:
        category = 'no_executable_program'
    else:
        category = None
        for label, pattern in ERRORS:
            if re.search(pattern, last):
                category = label
                break
        if category is None and ('Traceback' in last or re.search(r'\b\w+Error:', last)):
            category = 'other_execution_error'
        if category is None:
            syntax = False
            for code in codes[-1:]:
                try:
                    compile(code, '<final-action>', 'exec')
                except (SyntaxError, ValueError):
                    syntax = True
            if syntax:
                category = 'syntax_error'
            elif not any(re.search(r'\.save\s*\(|\.to_excel\s*\(|ExcelWriter\s*\(|shutil\.(?:copy|move)|os\.rename|\.write_bytes\s*\(', code) for code in codes):
                category = 'no_detectable_write_attempt'
            else:
                category = 'write_attempt_without_expected_output'
    return {'category': category, 'error_tags': tags, 'rounds': len(codes), 'exhausted': exhausted,
            'last_feedback_tail': last[-1200:]}


def diagnose(tag, dataset):
    path = BENCH / f'inference/outputs/conv_multi_react_exec_{tag}.jsonl'
    with path.open() as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    scores_path = BENCH / f'outputs/eval_react_exec_{tag}.json'
    scores = {str(r['id']): r for r in json.loads(scores_path.read_text())} if scores_path.exists() else {}
    reports = []
    for row in rows:
        relative = _mount_relative(_field(row['conversation'][0], 'output_path'), prefix='outputs')
        result = classify(row, (dataset / relative).is_file())
        score = scores.get(str(row['id']))
        result.update(task_id=str(row['id']), output_path=str(relative),
                      hard_pass=score.get('hard_restriction') if score else None)
        reports.append(result)
    if len({r['task_id'] for r in reports}) != len(reports):
        raise ValueError('Duplicate task IDs')
    missing = [r for r in reports if r['category'] != 'output_exists']
    return {'tag': tag, 'tasks': len(reports), 'missing_outputs': len(missing),
            'categories': dict(Counter(r['category'] for r in missing)),
            'missing_output_rounds_exhausted': sum(r['exhausted'] for r in missing),
            'error_tags_across_all_tasks': dict(Counter(t for r in reports for t in r['error_tags'])),
            'classification_note': 'Primary category uses final feedback; write detection is heuristic. Wrong path, conditional write and non-persistence require individual replay.',
            'tasks_detail': reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tags', nargs='+', required=True)
    parser.add_argument('--dataset', type=Path, default=BENCH / 'data/spreadsheetbench_verified_400')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    reports = [diagnose(tag, args.dataset) for tag in args.tags]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'diagnosis.json').write_text(json.dumps(reports, ensure_ascii=False, indent=2) + '\n')
    lines = ['# 未生成输出文件的诊断', '', '| 实验 | 总题数 | 无输出 | 无输出且耗尽轮数 |', '|---|---:|---:|---:|']
    for report in reports:
        lines.append(f'| {report["tag"]} | {report["tasks"]} | {report["missing_outputs"]} | {report["missing_output_rounds_exhausted"]} |')
    for report in reports:
        lines += ['', f'## {report["tag"]}', '', '| 主要原因 | 题数 |', '|---|---:|']
        lines += [f'| {key} | {count} |' for key, count in sorted(report['categories'].items(), key=lambda item: -item[1])]
        lines += ['', report['classification_note']]
        print(json.dumps({k: v for k, v in report.items() if k != 'tasks_detail'}, ensure_ascii=False))
    (args.output / 'diagnosis.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
