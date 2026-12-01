"""Check final SFT targets on all available inputs of evolution training tasks."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from benchmarks.spreadsheetbench.build_sft import (
    BENCH, _field, _mount_relative, compare_workbooks, extract_code, resolve_golden_file,
)
from evaluation import available_case_indexes
from open_spreadsheet import find_libreoffice, just_open_libreoffice


def replay_program(row):
    actions = [extract_code(m['content']) for m in row['prompt_messages']
               if m['role'] == 'assistant']
    actions.append(extract_code(row['completion']))
    return (
        'import json\nnamespace = {"__name__": "__main__"}\n'
        f'actions = json.loads({json.dumps(json.dumps(actions))})\n'
        'for action in actions[:-1]:\n'
        '    try:\n'
        '        exec(compile(action, "<prior-action>", "exec"), namespace)\n'
        '    except Exception:\n'
        '        pass\n'
        'exec(compile(actions[-1], "<final-target>", "exec"), namespace)\n'
    )


def case_input_name(first_name, index):
    if index == 1:
        return first_name
    if first_name.startswith('1_'):
        return f'{index}_' + first_name[2:]
    return f'{index}_{first_name}'


def verify_case(row, index, catalog, image, soffice, original_input=False, standalone=False,
                benchmark_layout=False):
    task_id = str(row['task_id'])
    prompt = row['prompt_messages'][0]['content']
    input_rel = _mount_relative(_field(prompt, 'spreadsheet_path'), prefix='spreadsheet')
    output_rel = _mount_relative(_field(prompt, 'output_path'), prefix='outputs')
    source = (BENCH / 'data/spreadsheetbench_verified_400' / input_rel if original_input
              else BENCH / f'data/all_data_912_v0.1/spreadsheet/{task_id}/{index}_{task_id}_input.xlsx')
    if not source.is_file():
        return {'case': index, 'passed': False, 'reason': 'missing case input'}
    dataset_name = 'spreadsheetbench_verified_400' if original_input else 'all_data_912_v0.1'
    templates = ('{idx}_{id}_golden.xlsx', 'golden.xlsx') if original_input else ('{idx}_{id}_answer.xlsx',)
    golden = resolve_golden_file(str(BENCH / f'data/{dataset_name}'), task_id,
                                templates, index, str(BENCH / f'data/{dataset_name}_gt'))
    with tempfile.TemporaryDirectory(prefix='sb-train-cases-') as scratch:
        root = Path(scratch)
        (root / input_rel).parent.mkdir(parents=True, exist_ok=True)
        if benchmark_layout:
            folder = BENCH / f'data/all_data_912_v0.1/spreadsheet/{task_id}'
            for case in (1, 2, 3):
                path = folder / f'{case}_{task_id}_input.xlsx'
                if path.is_file():
                    shutil.copy2(path, root / input_rel.parent / case_input_name(input_rel.name, case))
            output_name = f'{index}_{task_id}_output.xlsx'
            program = extract_code(row['completion']).replace(input_rel.name,
                        case_input_name(input_rel.name, index)).replace(output_rel.name, output_name)
            output_rel = output_rel.parent / output_name
        else:
            shutil.copy2(source, root / input_rel)
            program = extract_code(row['completion']) if standalone else replay_program(row)
        tools = BENCH / 'data/spreadsheetbench_verified_400/tools'
        if tools.is_dir():
            shutil.copytree(tools, root / 'tools')
        output = root / output_rel
        output.parent.mkdir(parents=True, exist_ok=True)
        (root / 'replay.py').write_text(program)
        command = ['docker', 'run', '--rm', '--network', 'none', '--cpus', '2',
                   '--memory', '4g', '--pids-limit', '128', '--cap-drop', 'ALL',
                   '--security-opt', 'no-new-privileges', '--user', f'{os.getuid()}:{os.getgid()}',
                   '--mount', f'type=bind,src={root},dst=/mnt/data', '--workdir', '/mnt/data',
                   '--entrypoint', 'python', image, '/mnt/data/replay.py']
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=120)
        except subprocess.TimeoutExpired:
            return {'case': index, 'passed': False, 'reason': 'execution timeout'}
        # Native inference terminates on file existence and scores that file,
        # including actions that raise after saving it.
        if not output.is_file():
            return {'case': index, 'passed': False, 'reason': (result.stderr or 'missing output')[-1200:]}
        if not just_open_libreoffice(str(output), soffice):
            return {'case': index, 'passed': False, 'reason': 'formula recalculation failed'}
        try:
            passed, detail = compare_workbooks(golden, str(output), catalog['instruction_type'],
                                               catalog['answer_position'])
        except Exception as exc:
            return {'case': index, 'passed': False, 'reason': f'comparator: {exc}'}
        return {'case': index, 'passed': bool(passed), 'reason': detail,
                'execution_exit_code': result.returncode}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--splits', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--image', default='layerevo/spreadsheetbench-api:latest')
    parser.add_argument('--original-input-only', action='store_true')
    parser.add_argument('--standalone-final', action='store_true')
    parser.add_argument('--benchmark-layout', action='store_true')
    args = parser.parse_args()
    if args.benchmark_layout and (args.original_input_only or not args.standalone_final):
        parser.error('benchmark layout requires standalone full-input verification')
    splits = json.loads(args.splits.read_text())
    allowed, heldout = set(map(str, splits['evolve'])), set(map(str, splits['test']))
    if not allowed or allowed & heldout or args.workers < 1:
        parser.error('invalid training split or worker count')
    rows = [json.loads(line) for line in args.input.open() if line.strip()]
    for row in rows:
        if str(row['task_id']) not in allowed or str(row['task_id']) in heldout:
            raise ValueError('training-case verifier received a held-out task')
        if row['source'] not in ('environment_pass', 'environment_pass_standalone',
                                 'reflected_environment_pass'):
            raise ValueError('only final verified targets are allowed')
        if row['source'] == 'environment_pass_standalone' and not row['verification'].get('standalone_pass'):
            raise ValueError('standalone source requires successful isolated verification')
        if row['verification'].get('hard_restriction') != 1 or row['verification'].get('test_case_results') != [1]:
            raise ValueError('unverified training target')
    dataset_name = 'spreadsheetbench_verified_400' if args.original_input_only else 'all_data_912_v0.1'
    catalog = {str(r['id']): r for r in json.loads((BENCH / f'data/{dataset_name}/dataset.json').read_text())}
    soffice = find_libreoffice()
    if not soffice:
        raise RuntimeError('LibreOffice is required for parity with benchmark scoring')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'checks').mkdir(exist_ok=True)

    def check(row):
        task = str(row['task_id'])
        indexes = [1] if args.original_input_only else available_case_indexes(str(BENCH / 'data/all_data_912_v0.1'), task,
                                         ('{idx}_{id}_answer.xlsx',), 3,
                                         str(BENCH / 'data/all_data_912_v0.1_gt'))
        digest = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
        path = args.output_dir / 'checks' / f'{task}-{digest[:16]}.json'
        if path.exists():
            report = json.loads(path.read_text())
        else:
            cases = [verify_case(row, index, catalog[task], args.image, soffice,
                                 args.original_input_only, args.standalone_final,
                                 args.benchmark_layout) for index in indexes]
            report = {'task_id': task, 'example_id': row['example_id'], 'source_sha256': digest,
                      'passed': bool(cases) and all(c['passed'] for c in cases), 'cases': cases}
            path.write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps({'task_id': task, 'passed': report['passed']}), flush=True)
        return row, report

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        checks = list(pool.map(check, rows))
    kept = []
    for row, report in checks:
        if report['passed']:
            row['training_case_verification'] = report
            kept.append(row)
    (args.output_dir / 'verified.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in kept))
    manifest = {'input': str(args.input), 'examples_checked': len(checks), 'all_case_passes': len(kept),
                'verification_scope': 'original input' if args.original_input_only else 'all available full inputs',
                'benchmark_file_layout': args.benchmark_layout,
                'unique_tasks': len({r['task_id'] for r in kept}), 'heldout_used': False,
                'formula_recalculation': 'LibreOffice', 'prefix_replayed_for_state_only': not args.standalone_final,
                'supervise_intermediate_actions': False}
    (args.output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest), flush=True)


if __name__ == '__main__':
    main()
