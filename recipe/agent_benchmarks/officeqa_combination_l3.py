"""Three fixed-policy combination repeats, followed by independent RL and SFT."""

import argparse
import asyncio
from copy import deepcopy
import fcntl
import hashlib
import json
import logging
from pathlib import Path
import subprocess
import time

from recipe.agent_benchmarks.provider import MODEL, tokenizer
from recipe.agent_benchmarks.run_suite import read, write, phase, load_tasks
from recipe.agent_benchmarks.training import collect_examples
from recipe.math_evolution.dual_backend import DualBackend, REPO, REMOTE


RAW = {'skills': '', 'workflow': {}, 'adapter': None}


def combined_policy(l1, l2):
    a, b = read(l1)['output_state'], read(l2)['output_state']
    if a['adapter'] or b['adapter'] or a['workflow'] or b['skills']:
        raise ValueError('Expected independent raw-weight L1 and L2 policies')
    return {'skills': a['skills'], 'workflow': b['workflow'], 'adapter': None}


def prepare(root, source):
    l1, l2 = source / 'l1/epoch0005/complete.json', source / 'l2/epoch0006/complete.json'
    policy = combined_policy(l1, l2)
    protocol = read(source / 'l1/manifest.json')
    protocol.update(layer='fixed L1 epoch5 + L2 epoch6; then independent pure L3',
        selection='Three fixed-policy test repeats; report all and explicitly identify best-of-three',
        baseline_reference='User-selected original paper reproduction baseline; not the 30/172 rerun',
        target_modules='all-linear')
    for key in ['evolution_layer', 'evolution_protocol']:
        protocol.pop(key, None)
    write(root / 'manifest.json', protocol)
    write(root / 'sources.json', {'l1': str(l1), 'l2': str(l2), 'combined_policy': policy,
        'source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [l1, l2]},
        'seeds': [6000, 6001, 6002], 'l3_initial_policy': RAW,
        'l3_order': ['GRPO one epoch', 'SFT one epoch, independently from raw model']})
    if (source / 'l1/adaptive_scheduling.json').exists():
        write(root / 'adaptive_scheduling.json', read(source / 'l1/adaptive_scheduling.json'))
    return policy, protocol


async def combination(root, policy, protocol):
    if (root / 'combination/comparison.json').exists() and all(
        (root / f'combination/repeat{index}/test/summary.json').exists()
        and read(root / f'combination/repeat{index}/test/summary.json').get('complete')
        and not read(root / f'combination/repeat{index}/test/summary.json').get('errors')
        for index in [1, 2, 3]
    ):
        return
    backend = DualBackend(root, tool_calling=True)
    await backend.ensure(None)
    summaries = []
    for index, seed in enumerate([6000, 6001, 6002], 1):
        run = root / f'combination/repeat{index}'
        descriptor = deepcopy(protocol)
        descriptor['generation']['seed'] = seed
        write(run / 'manifest.json', descriptor)
        write(run / 'adaptive_scheduling.json', read(root / 'adaptive_scheduling.json'))
        write(root / 'status.json', {'state': 'running', 'stage': 'combination', 'repeat': index,
                                    'seed': seed, 'time': time.time()})
        await phase(run, 'officeqa', 'test', policy, run / 'test', concurrency=24)
        summary = read(run / 'test/summary.json')
        if summary['errors']:
            raise RuntimeError('Combination test contains infrastructure errors')
        summaries.append({'repeat': index, 'seed': seed, **summary})
        write(root / 'combination/comparison.json', {'repeats': summaries,
            'best': max(summaries, key=lambda row: row['passed']),
            'mean_passed': sum(row['passed'] for row in summaries) / len(summaries),
            'interpretation': 'Exploratory best-of-three; every repeat retained; no baseline30 comparison'})


async def rl(root, source, protocol):
    output = root / 'pure_l3_rl'
    if (output / 'test/summary.json').exists():
        summary = read(output / 'test/summary.json')
        if summary.get('complete') and not summary.get('errors'):
            return
    result_file = output / 'train/result.json'
    write(output / 'manifest.json', {**protocol, 'layer': 'pure L3 GRPO, one epoch', 'epochs': 1})
    write(output / 'adaptive_scheduling.json', read(root / 'adaptive_scheduling.json'))
    train = output / 'train'
    train.mkdir(parents=True, exist_ok=True)
    if not result_file.exists():
        write(root / 'status.json', {'state': 'running', 'stage': 'pure_l3_rl_training', 'time': time.time()})
        # Use the exact raw baseline system message and tool descriptions; no L1 hints.
        call = next((source / 'l1/baseline_train/tasks').glob('*/calls/*.json'))
        system = next(m['content'] for m in read(call)['messages'] if m['role'] == 'system')
        rows = [{'task_id': task.uid, 'prompt': [{'role': 'system', 'content': system},
                {'role': 'user', 'content': task.question}]} for task in load_tasks('officeqa', 'train')]
        data = train / 'train.jsonl'
        data.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
        settings = {'adapter_module': 'recipe.officeqa.grpo_adapter', 'base_model': MODEL,
            'initial_adapter': None, 'train': str(data), 'world_size': 2,
            'environment_config': {'system_prompt': system},
            'max_context': 32768, 'max_action_tokens': 4096, 'max_rounds': 120,
            'max_response_length': 24576, 'max_prompt_length': 4096,
            'learning_rate': 1e-6, 'beta': .02, 'lora_target_modules': 'all-linear',
            'ray_address': '219.223.187.24:6392', 'seed': 6000,
            'project_name': 'layerevo_officeqa_grpo', 'reward_mode': 'official_exact',
            'total_training_steps': len(rows) // 2, 'save_freq': 5}
        write(train / 'config.json', settings)
        # Both Ray nodes execute tools and private training rewards locally.
        for folder in ['recipe/officeqa', 'recipe/agent_benchmarks', 'benchmarks/officeqa']:
            await command(['rsync', '-az', '--exclude=__pycache__', str(REPO / folder) + '/',
                           f'{REMOTE}:{REPO / folder}/'])
        await command(['rsync', '-az', '--mkpath', str(REPO / 'data/officeqa') + '/',
                       f'{REMOTE}:{REPO / "data/officeqa"}/'])
        await command(['rsync', '-az', '--mkpath', str(REPO / '.tools/bin/rg'), f'{REMOTE}:{REPO / ".tools/bin/rg"}'])
        backend = DualBackend(root, tool_calling=True)
        await backend.stop()
        await command(['bash', str(REPO / 'recipe/verl/run_dual_job.sh'), str(train)], train / 'train.log')
        no_update = (train / 'no_update.json').exists()
        exported = None if no_update else read(train / 'final_export/export.json')
        write(result_file, {'algorithm': 'GRPO', 'trained': True, 'updated': not no_update,
            'adapter': None if no_update else exported['adapter'], 'epochs': 1, 'world_size': 2,
            'tasks': len(rows), 'train_steps': len(rows) // 2, 'generations_per_prompt': 8})
    state = {**RAW, 'adapter': read(result_file)['adapter']}
    await DualBackend(root, tool_calling=True).ensure(state['adapter'])
    write(root / 'status.json', {'state': 'running', 'stage': 'pure_l3_rl_test', 'time': time.time()})
    await phase(output, 'officeqa', 'test', state, output / 'test', concurrency=24)


async def command(argv, log_path=None):
    log = Path(log_path).open('a') if log_path else None
    try:
        process = await asyncio.create_subprocess_exec(*map(str, argv), stdout=log,
                                                        stderr=subprocess.STDOUT if log else None)
        code = await process.wait()
        if code:
            raise RuntimeError(f'Command failed ({code}): {argv[0]}')
    finally:
        if log:
            log.close()


async def sft(root, source, protocol):
    output = root / 'pure_l3_sft'
    write(output / 'manifest.json', {**protocol, 'layer': 'pure L3 SFT, one epoch', 'epochs': 1})
    write(output / 'adaptive_scheduling.json', read(root / 'adaptive_scheduling.json'))
    backend = DualBackend(root, tool_calling=True, sft_max_length=32768, keep_sft_checkpoints=2)
    # Independent raw-policy trajectories only; never use RL data or test answers.
    write(root / 'status.json', {'state': 'running', 'stage': 'pure_l3_sft_data', 'time': time.time()})
    data = output / 'sft.jsonl'
    if not data.exists():
        examples, audit = await asyncio.to_thread(collect_examples,
            [source / 'l1/baseline_train'], tokenizer(), 32768)
        write(output / 'sft_data_audit.json', {**audit, 'source': str(source / 'l1/baseline_train'),
            'max_length': 32768, 'policy': RAW, 'heldout_used': False,
            'loss': 'assistant completions only; full successful tool episodes, no partial episodes'})
        if not examples:
            raise RuntimeError('No complete successful raw training episodes available for SFT')
        data.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in examples))
    for folder in ['recipe/math_evolution', 'recipe/agent_benchmarks']:
        await command(['rsync', '-az', '--exclude=__pycache__', str(REPO / folder) + '/',
                       f'{REMOTE}:{REPO / folder}/'])
    write(root / 'status.json', {'state': 'running', 'stage': 'pure_l3_sft_training', 'time': time.time()})
    adapter = await backend.fit(data, output / 'train', adapter=None)
    await backend.ensure(adapter)
    write(root / 'status.json', {'state': 'running', 'stage': 'pure_l3_sft_test', 'time': time.time()})
    await phase(output, 'officeqa', 'test', {**RAW, 'adapter': adapter}, output / 'test', concurrency=24)


async def run(root, source):
    policy, protocol = prepare(root, source)
    await combination(root, policy, protocol)
    await rl(root, source, protocol)
    pending = root / 'post_l3_queue.json'
    if pending.exists() and read(pending).get('before_sft'):
        followup = Path(read(pending)['output'])
        while not (followup / 'epoch0001/complete.json').exists():
            layer = read(pending).get('waiting_layer', 'l1')
            write(root / 'status.json', {'state': f'waiting_for_{layer}', 'stage': f'{layer}_before_sft',
                'output': str(followup), 'time': time.time()})
            await asyncio.sleep(15)
    await sft(root, source, protocol)
    write(root / 'comparison.json', {'combination': read(root / 'combination/comparison.json'),
        'pure_l3_rl': read(root / 'pure_l3_rl/test/summary.json'),
        'pure_l3_sft': read(root / 'pure_l3_sft/test/summary.json')})
    write(root / 'status.json', {'state': 'complete', 'time': time.time()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    logging.getLogger().setLevel(logging.WARNING)
    asyncio.run(run(root, args.source.resolve()))


if __name__ == '__main__':
    main()
