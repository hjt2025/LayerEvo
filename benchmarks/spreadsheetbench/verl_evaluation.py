"""Freeze held-out evaluation IDs and validate complete post-GRPO results."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil


def prepare(root):
    import yaml
    repo = Path(__file__).resolve().parents[2]
    config = yaml.safe_load((root / 'train.yaml').read_text())
    source = json.loads((root / 'prepared.json').read_text())
    training = json.loads(Path(source['source_config']).read_text())
    splits = json.loads(Path(training['splits']).read_text())
    evolve, vrf = set(map(str, splits['evolve'])), set(map(str, splits['test']))
    full = json.loads((repo / '.external/SpreadsheetBench/data/all_data_912_v0.1/dataset.json').read_text())
    full_ids = {str(row['id']) for row in full} - evolve
    if len(evolve) != 200 or len(vrf) != 200 or len(full_ids) != 712 or evolve & vrf or evolve & full_ids:
        raise ValueError('Unexpected evaluation split or training/test overlap')
    directory = root / 'evaluation'
    directory.mkdir(parents=True, exist_ok=True)
    api = directory / 'executor_api'
    api.mkdir(exist_ok=True)
    for name in ['api.py', 'jupyter.py']:
        shutil.copyfile(repo / '.external/SpreadsheetBench/code_exec_docker' / name, api / name)
    for name, ids in [('vrf', vrf), ('full', full_ids)]:
        payload = {'role': 'heldout_evaluation_only', 'evolve': sorted(ids),
                   'excluded_training_ids': sorted(evolve)}
        (directory / f'{name}_splits.json').write_text(json.dumps(payload, indent=2) + '\n')
    protocol = {'training_root': str(root), 'checkpoint_step': config['trainer']['total_training_steps'],
                'base_model': config['actor_rollout_ref']['model']['path'], 'adapter_model': 'verl-final',
                'lora_rank': 16, 'lora_alpha': 32, 'temperature': 1.0, 'thinking': False,
                'max_action_tokens': 4096, 'max_action_rounds': 5, 'max_model_len': 32768,
                'concurrency': 48, 'inference_gpus': 2, 'concurrency_per_gpu': 24,
                'inference_endpoints': ['http://127.0.0.1:18086/v1', 'http://127.0.0.1:18084/v1'],
                'l1': False, 'l2': False, 'l3': 'GRPO',
                'expected_vrf_tasks': 200, 'expected_full_tasks': 712, 'expected_full_cases': 2131,
                'training_ids_excluded': True,
                'training_prompt_sha256': source['train_sha256'],
                'inference_source_sha256': hashlib.sha256(
                    (repo / '.external/SpreadsheetBench/inference/inference_multiple.py').read_bytes()).hexdigest(),
                'prompt_source_sha256': hashlib.sha256(
                    (repo / '.external/SpreadsheetBench/inference/prompt_format.py').read_bytes()).hexdigest()}
    if training.get('strategy_file'):
        strategy = Path(training['strategy_file']).resolve()
        if not strategy.read_text().strip():
            raise ValueError('L1 strategy is empty')
        protocol.update(l1=True, l1_epochs=training['l1_epochs'], strategy_file=str(strategy),
                        strategy_sha256=hashlib.sha256(strategy.read_bytes()).hexdigest(),
                        tag_prefix=root.name)
    (directory / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    action = {'command': ['bash', str(repo / 'benchmarks/spreadsheetbench/run_verl_final_evaluate.sh'), str(root)]}
    (root / 'after_train_action.json').write_text(json.dumps(action, indent=2) + '\n')
    print(json.dumps(protocol, indent=2))


def score(root, suite, result_file):
    directory = root / 'evaluation'
    protocol = json.loads((directory / 'protocol.json').read_text())
    ids = set(json.loads((directory / f'{suite}_splits.json').read_text())['evolve'])
    rows = json.loads(result_file.read_text())
    if len(rows) != len(ids) or {str(row['id']) for row in rows} != ids:
        raise RuntimeError('Incomplete/duplicate/unexpected evaluated task IDs')
    cases = sum(len(row['test_case_results']) for row in rows)
    if (len(rows), cases) != ((200, 200) if suite == 'vrf' else (712, 2131)):
        raise RuntimeError('Incomplete evaluation case coverage')
    if any(not isinstance(value, (bool, int)) or value not in (0, 1)
           for row in rows for value in row['test_case_results']):
        raise RuntimeError('Nonbinary test case result')
    if any(bool(row['hard_restriction']) != all(row['test_case_results']) for row in rows):
        raise RuntimeError('Hard score does not match all-case success')
    soft = sum(sum(row['test_case_results']) for row in rows)
    hard = sum(bool(row['hard_restriction']) for row in rows)
    result = {'suite': suite, 'tasks': len(rows), 'cases': cases, 'soft_passes': soft,
              'hard_passes': hard, 'soft_rate': soft / cases, 'hard_rate': hard / len(rows),
              'result_file': str(result_file), 'result_sha256': hashlib.sha256(result_file.read_bytes()).hexdigest(),
              'protocol': protocol}
    previous = directory / f'{suite}_result.json'
    if previous.exists():
        old = json.loads(previous.read_text())
        if old.get('result_sha256') == result['result_sha256']:
            result['protocol'] = old['protocol']
    (directory / f'{suite}_result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


def summarize(root):
    directory = root / 'evaluation'
    vrf = json.loads((directory / 'vrf_result.json').read_text())
    full = json.loads((directory / 'full_result.json').read_text())
    result = {'checkpoint_step': vrf['protocol']['checkpoint_step'],
              'vrf': {'passes': vrf['hard_passes'], 'total': 200, 'rate': vrf['hard_rate']},
              'soft': {'passes': full['soft_passes'], 'total': 2131, 'rate': full['soft_rate']},
              'hard': {'passes': full['hard_passes'], 'total': 712, 'rate': full['hard_rate']},
              'protocol': json.loads((directory / 'protocol.json').read_text()),
              'vrf_protocol': vrf['protocol'], 'full_protocol': full['protocol']}
    (directory / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    with (directory / 'summary.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['metric', 'passes', 'total', 'percent'])
        for name in ['vrf', 'soft', 'hard']:
            row = result[name]
            writer.writerow([name, row['passes'], row['total'], f'{row["rate"] * 100:.2f}'])
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('operation', choices=['prepare', 'score', 'summarize'])
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--suite', choices=['vrf', 'full'])
    parser.add_argument('--result', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.operation == 'prepare':
        prepare(root)
    elif args.operation == 'score':
        if not args.suite or not args.result:
            parser.error('score requires --suite and --result')
        score(root, args.suite, args.result)
    else:
        summarize(root)


if __name__ == '__main__':
    main()
