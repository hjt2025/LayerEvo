import json
import os
from pathlib import Path
import shutil
import subprocess


REPO = Path('/home/tsinghua/LayerEvo')
ROOT = REPO / 'runs/spreadsheetbench_glm_distillation'
BASE = REPO / '.external/SpreadsheetBench'
PY = str(REPO / '.venv/bin/python')


def run(args, env=None):
    subprocess.run(list(map(str, args)), cwd=REPO, env=env, check=True)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    config = json.loads(Path('/home/tsinghua/.layerevo/glm_distill.json').read_text())
    env = os.environ.copy()
    env.update({k: v for k, v in config.items() if k.startswith('ANTHROPIC_')})
    env.update(PROVIDER='anthropic', MODEL=config['model'],
               BASE_URL=config['ANTHROPIC_BASE_URL'], MAX_TOKENS='16384',
               CONCURRENCY='8', DISABLE_THINKING='0',
               DATASET='spreadsheetbench_verified_400', TEST_CASES='1',
               INPUT_NAME='{idx}_{id}_init.xlsx,initial.xlsx,{idx}_{id}_input.xlsx',
               GOLDEN_NAME='{idx}_{id}_golden.xlsx,golden.xlsx',
               MAX_SERVICE_ERRORS_PCT='0', MAX_SERVICE_REPAIR_CYCLES='5')
    old = REPO / 'runs/spreadsheetbench_l3_search'
    for name in ('train_splits.json', 'dev_splits.json', 'strategy.md'):
        shutil.copy2(old / name, ROOT / name)
    split = json.loads((ROOT / 'train_splits.json').read_text())
    assert len(split['evolve']) == 160
    assert not set(map(str, split['evolve'])) & set(map(str, split['test']))
    raw = []
    for batch, ids in [('pilot', split['evolve'][:16]), ('remaining', split['evolve'][16:])]:
        batch_root = ROOT / batch
        batch_root.mkdir(exist_ok=True)
        batch_split = dict(split, evolve=ids)
        split_path = batch_root / 'splits.json'
        split_path.write_text(json.dumps(batch_split, indent=2) + '\n')
        env['SPLITS'] = str(split_path)
        tag = f'glm53-teacher-{batch}'
        print(f'Teacher batch {batch}: {len(ids)} training tasks, model={config["model"]}', flush=True)
        evaluation = BASE / f'outputs/eval_react_exec_{tag}.json'
        if evaluation.exists():
            scores = json.loads(evaluation.read_text())
            assert {str(r['id']) for r in scores} == set(map(str, ids))
        else:
            run(['bash', REPO / 'scripts/run_spreadsheetbench_agent.sh', tag,
                 '--strategy-file', ROOT / 'strategy.md', '--temperature', '1.0'], env)
        manifest = batch_root / 'sft/manifest.json'
        if manifest.exists():
            saved = json.loads(manifest.read_text())
            assert saved['reflection_model'] == config['model']
            assert saved['reflection_provider'] == 'anthropic'
            if saved.get('repair_protocol') != 'error-localized-v1':
                raise ValueError('Cached teacher dataset uses the old repair protocol; use a fresh run directory for localized repair')
            assert saved['evolution_tasks'] == len(ids)
            assert saved['all_eligible_failures_processed']
            assert not saved['supervise_successful_turns']
        else:
            run([PY, '-m', 'benchmarks.spreadsheetbench.build_sft',
             '--conversations', BASE / f'inference/outputs/conv_multi_react_exec_{tag}.jsonl',
             '--evaluation', BASE / f'outputs/eval_react_exec_{tag}.json',
             '--splits', split_path, '--output-dir', batch_root / 'sft',
             '--reflection-model', config['model'], '--reflection-provider', 'anthropic',
             '--reflection-base-url', config['ANTHROPIC_BASE_URL'],
             '--max-tokens', '8192', '--max-repair-attempts', '5', '--max-repair-rounds', '5', '--repair-workers', '8',
                 '--max-seq-length', '7168', '--verify-success-standalone'], env)
        rows = [json.loads(line) for line in (batch_root / 'sft/verified.jsonl').open() if line.strip()]
        print(f'Teacher batch {batch}: {len(rows)} verified final targets', flush=True)
        raw.extend(rows)
    data = ROOT / 'data'
    data.mkdir(exist_ok=True)
    for row in raw:
        row['example_id'] = f'glm:{row["task_id"]}:{row["lineage"]["completion_sha256"]}'
        row['teacher_model'] = config['model']
    (data / 'teacher_raw.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in raw))
    run([PY, '-m', 'benchmarks.spreadsheetbench.verify_training_cases',
         '--input', data / 'teacher_raw.jsonl', '--splits', ROOT / 'train_splits.json',
         '--output-dir', data / 'teacher_checked', '--workers', '2',
         '--standalone-final', '--benchmark-layout'])
    rows = [json.loads(line) for line in (data / 'teacher_checked/verified.jsonl').open() if line.strip()]
    if not rows:
        raise RuntimeError('No teacher programs pass fresh standalone verification on all training cases')
    # Standalone verification justifies matching the initial student input.
    for row in rows:
        row['original_prompt_message_count'] = len(row['prompt_messages'])
        row['prompt_messages'] = row['prompt_messages'][:1]
    teacher = data / 'teacher'
    teacher.mkdir(exist_ok=True)
    (teacher / 'source.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    mixed = data / 'mixed'
    mixed.mkdir(exist_ok=True)
    qwen = [json.loads(line) for line in (old / 'data/layout_cases/normalized/verified.jsonl').open() if line.strip()]
    for row in qwen:
        row['prompt_messages'] = row['prompt_messages'][:1]
    (mixed / 'source.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in [*rows, *qwen]))
    for name in ('teacher', 'mixed'):
        run([PY, '-m', 'benchmarks.spreadsheetbench.normalize_sft',
             '--input', data / name / 'source.jsonl', '--output-dir', data / name / 'normalized',
             '--splits', ROOT / 'train_splits.json', '--source-model', config['model'], '--allow-overlength'])
    candidates = [
        {'id': 'g01', 'data': 'teacher', 'lr': 1e-5, 'rank': 4, 'epochs': 1},
        {'id': 'g02', 'data': 'mixed', 'lr': 1e-5, 'rank': 4, 'epochs': 1},
        {'id': 'g03', 'data': 'teacher', 'lr': 2.5e-5, 'rank': 4, 'epochs': 1,
         'quantization': 'bf16', 'max_lengths': [7168, 6656, 6144, 5632, 4096]},
    ]
    (ROOT / 'candidates.json').write_text(json.dumps(candidates, indent=2) + '\n')
    (ROOT / 'protocol.json').write_text(json.dumps({
        'teacher_model': config['model'], 'student_model': 'Qwen3.5-4B',
        'teacher_training_tasks': 160, 'internal_dev_tasks': 40,
        'teacher_verified_examples': len(raw), 'teacher_all_case_examples': len(rows),
        'supervise_intermediate_actions': False, 'train_hidden_reasoning': False,
        'heldout_used_for_training': False, 'fresh_base_each_trial': True,
        'teacher_max_tokens': 16384, 'student_eval_temperature': 1.0,
        'student_eval_thinking': False,
    }, indent=2) + '\n')
    # Do not forward teacher credentials or provider selection to student evaluation.
    student_env = os.environ.copy()
    student_env['PROVIDER'] = 'openai'
    student_env.pop('ANTHROPIC_AUTH_TOKEN', None)
    student_env.pop('ANTHROPIC_API_KEY', None)
    run(['bash', REPO / 'benchmarks/spreadsheetbench/run_glm_student_search.sh'], student_env)


if __name__ == '__main__':
    main()
