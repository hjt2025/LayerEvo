"""One on-policy L2 epoch with the preceding L1 rules frozen."""

import argparse
import asyncio
import fcntl
import json
import logging
from pathlib import Path
import time

from layerevo.evolution.reflection import ModelSelfReflector
from recipe.agent_benchmarks.officeqa_onpolicy import policy_hash
from recipe.agent_benchmarks.optimize_officeqa_l1 import train_evidence, paired_test, validate_workflow
from recipe.agent_benchmarks.provider import tokenizer
from recipe.agent_benchmarks.run_suite import read, write, phase, analyze, ask, load_tasks
from recipe.math_evolution.dual_backend import DualBackend


async def run(root, source):
    directory = root / 'epoch0001'
    if (directory / 'complete.json').exists():
        return
    source_file = source / 'epoch0001/complete.json'
    while not source_file.exists():
        write(root / 'status.json', {'state': 'waiting_for_l1', 'source': str(source), 'time': time.time()})
        await asyncio.sleep(15)
    previous = read(source_file)
    current = previous['output_state']
    if current['adapter'] is not None or not current['skills']:
        raise ValueError('Expected updated L1 rules with original model weights')
    manifest = read(source / 'manifest.json')
    manifest.update(layer='L2 only, with the preceding L1 rules frozen', epochs=1,
        initial_policy=current, frozen_l1_sha256=policy_hash({'skills': current['skills']}),
        l1_source=str(source_file), evolution_protocol='Fresh full74 roll, one L2 update, full172 test',
        selection='Train evidence only; no test-guided choice, score gate, or rollback')
    manifest.pop('fixed_workflow', None)
    if (root / 'manifest.json').exists() and read(root / 'manifest.json') != manifest:
        raise ValueError('L2-after-L1 protocol changed')
    write(root / 'manifest.json', manifest)
    write(root / 'adaptive_scheduling.json', read(source / 'adaptive_scheduling.json'))
    await DualBackend(root, tool_calling=True).ensure(None)
    roll = directory / 'roll'
    write(root / 'status.json', {'state': 'running', 'stage': 'fresh_roll_with_frozen_l1', 'time': time.time()})
    await phase(root, 'officeqa', 'train', current, roll, concurrency=24)
    records = train_evidence(roll, [task.uid for task in load_tasks('officeqa', 'train')])
    if read(roll / 'run_config.json')['policy'] != current:
        raise ValueError('L2 trajectories must use exactly the preceding updated L1 policy')
    update_file = directory / 'update.json'
    if update_file.exists():
        update = read(update_file)
        if update['input_state'] != current:
            raise ValueError('Cannot resume a different L1 policy')
    else:
        write(root / 'status.json', {'state': 'running', 'stage': 'analyze_and_update_l2', 'time': time.time()})
        reflector = ModelSelfReflector(base_url='http://127.0.0.1:18092/v1', model='qwen3.5-4b',
            api_key='EMPTY', temperature=1., max_tokens=6144, timeout=1200)
        insights = await analyze(root, 'officeqa', roll, reflector)
        compact = [{key: str(row.get(key, ''))[:240] for key in
            ['task_id', 'outcome', 'failure_class', 'failure_cause', 'required_vs_actual', 'reusable_rule']}
            for row in insights]
        prompt = ('Perform one on-policy OfficeQA L2 update, adapting the workflow to the supplied '
            'FROZEN L1 rules and fresh train trajectories. Return '
            '{"layer":"L2","workflow":{"history_turns":16,"loop_threshold":5},'
            '"rationale":"train-supported reason"}. Both workflow fields are required. history_turns '
            'is 0,4,8,16,32,64 complete assistant/tool groups; 0 keeps all groups that fit context. '
            'loop_threshold is 3..10 identical consecutive tool calls before stopping; it is not a '
            'limit on distinct searches. System/task anchors always remain. Consider which historical '
            'source observations the frozen rules require. Keep the current settings if no change is '
            'supported. Do not change L1 rules, tools, budgets, model weights or sampling. '
            'Only train evidence is provided; no test outcomes may guide this update.\n'
            + json.dumps({'current_state': current, 'train_analyses': compact}, ensure_ascii=False))
        if len(tokenizer().encode(prompt)) > 24000:
            raise ValueError('L2 synthesis prompt exceeds reserved context')
        choice = await ask(reflector, prompt, directory / 'proposal.json', validate_workflow)
        output = {'skills': current['skills'], 'workflow': choice['workflow'], 'adapter': None}
        update = {'layer': 'L2', 'epoch': 1, 'input_state': current, 'output_state': output,
            'input_policy_sha256': policy_hash(current), 'output_policy_sha256': policy_hash(output),
            'rationale': choice['rationale'], 'train_source': str(roll), 'train_total': len(records),
            'train_passed': sum(row['passed'] for row in records), 'fixed_l1': True,
            'baseline_roll_reused': False, 'no_op': output['workflow'] == current['workflow'], 'time': time.time()}
        write(update_file, update)
    output = update['output_state']
    if output['skills'] != current['skills'] or output['adapter'] is not None:
        raise ValueError('L2 cannot alter the frozen L1 rules or model weights')
    write(root / 'status.json', {'state': 'running', 'stage': 'test_updated_l2_frozen_l1', 'time': time.time()})
    await phase(root, 'officeqa', 'test', output, directory / 'test', concurrency=24)
    summary = read(directory / 'test/summary.json')
    if summary['errors']:
        raise RuntimeError('L2 test contains infrastructure errors')
    comparison = paired_test(read(source / 'epoch0001/test/results.json'), read(directory / 'test/results.json'))
    write(directory / 'complete.json', {**update, 'test': summary, 'comparison_to_preceding_l1': comparison})
    write(root / 'status.json', {'state': 'complete', 'test_passed': summary['passed'],
                               'test_total': summary['total'], 'time': time.time()})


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
