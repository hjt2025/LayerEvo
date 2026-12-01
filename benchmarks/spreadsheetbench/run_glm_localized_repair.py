import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

from benchmarks.spreadsheetbench.build_sft import (
    BENCH, REPO, _locate_error, _reflect, _write_json,
    load_evolution_roll, repair_preflight, repair_trajectory, verify_repair,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch', choices=['pilot', 'remaining'], default='pilot')
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    config = json.loads(Path('/home/tsinghua/.layerevo/glm_distill.json').read_text())
    os.environ.update({key: value for key, value in config.items() if key.startswith('ANTHROPIC_')})
    model_config = dict(model=config['model'], provider='anthropic',
                        base_url=config['ANTHROPIC_BASE_URL'], temperature=1.0, max_tokens=8192)
    root = REPO / f'runs/spreadsheetbench_glm_localized_repair/{args.batch}'
    root.mkdir(parents=True, exist_ok=True)
    split = REPO / f'runs/spreadsheetbench_glm_distillation/{args.batch}/splits.json'
    tag = f'glm53-teacher-{args.batch}'
    rows, scores = load_evolution_roll(
        BENCH / f'inference/outputs/conv_multi_react_exec_{tag}.jsonl',
        BENCH / f'outputs/eval_react_exec_{tag}.json', split)
    dataset = BENCH / 'data/spreadsheetbench_verified_400'
    golden = BENCH / 'data/spreadsheetbench_verified_400_gt'
    image = 'layerevo/spreadsheetbench-api:latest'
    failures = [row for row in rows if not scores[str(row['id'])]['hard_restriction']]
    eligible = [row for row in failures if not repair_preflight(row, dataset, golden)]
    _write_json(root / 'protocol.json', {
        'model': config['model'], 'batch': args.batch, 'failed_tasks': len(failures),
        'eligible_tasks': len(eligible), 'max_trajectory_rounds': 5, 'workers': args.workers,
        'repair_protocol': 'error-localized-v1', 'temperature': 1.0,
        'thinking': False, 'source_tag': tag, 'training_data_only': True})

    def repair(row):
        task = str(row['id'])
        feedback = json.dumps({'hard_restriction': 0,
                               'test_case_results': scores[task]['test_case_results']})
        print(json.dumps({'task_id': task, 'stage': 'localize_and_repair'}), flush=True)
        try:
            result = repair_trajectory(
                {**row, 'repair_evaluation_feedback': feedback},
                diagnose=lambda current, evaluation: _locate_error(current, evaluation, **model_config),
                generate=lambda current, observation: _reflect(current, observation, **model_config),
                verify=lambda current, code: verify_repair(current, code, dataset=dataset,
                                                           golden_root=golden, image=image),
                artifact_dir=root / 'corrections' / task,
                model=config['model'], provider='anthropic', max_rounds=5, max_attempts=5)
            if result:
                result['teacher_model'] = config['model']
                result['example_id'] = f'glm-localized:{task}:{result["lineage"]["completion_sha256"]}'
            _write_json(root / 'tasks' / f'{task}.json', {'task_id': task, 'passed': bool(result), 'example': result})
            return result
        except Exception as exc:
            # Keep credentials and raw provider responses out of public logs.
            _write_json(root / 'tasks' / f'{task}.json', {'task_id': task, 'passed': False,
                                                       'service_error_type': type(exc).__name__})
            print(json.dumps({'task_id': task, 'service_error_type': type(exc).__name__}), flush=True)
            return None

    examples = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for done, result in enumerate(pool.map(repair, eligible), 1):
            if result:
                examples.append(result)
            path = root / 'verified.jsonl'
            temporary = path.with_suffix('.tmp')
            temporary.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in examples))
            temporary.replace(path)
            _write_json(root / 'status.json', {'stage': 'repair', 'completed': done,
                                              'total': len(eligible), 'verified_repairs': len(examples)})
            print(json.dumps({'completed': done, 'total': len(eligible), 'verified_repairs': len(examples)}), flush=True)
    if examples:
        subprocess.run([sys.executable, '-m', 'benchmarks.spreadsheetbench.verify_training_cases',
                        '--input', str(root / 'verified.jsonl'), '--splits', str(split),
                        '--output-dir', str(root / 'all_case_checked'), '--workers', str(args.workers),
                        '--standalone-final', '--benchmark-layout'], check=True, cwd=REPO)
    errors = [path for path in (root / 'tasks').glob('*.json')
              if 'service_error_type' in json.loads(path.read_text())]
    _write_json(root / 'status.json', {'stage': 'complete' if not errors else 'complete_with_service_errors',
                                      'completed': len(eligible), 'total': len(eligible),
                                      'verified_repairs': len(examples), 'service_errors': len(errors)})
    print(json.dumps({'stage': 'complete', 'verified_repairs': len(examples),
                      'service_errors': len(errors)}), flush=True)


if __name__ == '__main__':
    main()
