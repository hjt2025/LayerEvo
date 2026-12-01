"""Resume the original arms, then run on-policy and fixed-layer extensions."""

import argparse
import asyncio
import fcntl
import hashlib
import logging
import json
from pathlib import Path
import time

from recipe.alfworld import arms
from recipe.alfworld.protocol import settings
from recipe.agent_benchmarks.run_suite import read, write
from recipe.math_evolution.dual_backend import DualBackend


def best_epoch(records):
    if not records:
        raise ValueError('No complete epoch to select')
    return max(records, key=lambda row: (row['test']['passed'], -row['epoch']))


def preserved_layers(layer, before, after):
    frozen = ('workflow', 'adapter') if layer == 'L1' else ('skills', 'adapter')
    if any(before[key] != after[key] for key in frozen):
        raise ValueError('An epoch changed a fixed layer')


def status(root, arm, epoch, stage):
    write(root / 'status.json', {'state': 'running', 'arm': arm, 'epoch': epoch,
                                 'stage': stage, 'time': time.time()})


def legacy_record(source, layer):
    output = source / layer
    return {'epoch': 1, 'source': str(output),
            'state': read(output / 'update.json')['output_state'],
            'test': read(output / 'test/summary.json')}


async def sequence(root, name, layer, initial, count, records=None, evolve_fn=None, phase_guard=None, first_train_source=None, analyses_fn=None, reflector_fn=None):
    records = list(records or [])
    current = records[-1]['state'] if records else initial
    for epoch in range(len(records) + 1, count + 1):
        output = root / name / f'epoch{epoch:02d}'
        descriptor = {'layer': layer, 'epoch': epoch, 'input_state': current,
                      'on_policy': True, 'full_roll_before_update': True}
        if (output / 'input.json').exists() and read(output / 'input.json') != descriptor:
            raise ValueError('Epoch lineage changed; refusing cached trajectory reuse')
        write(output / 'input.json', descriptor)
        if (output / 'test/summary.json').exists() and (output / 'update.json').exists():
            saved = read(output / 'update.json')
            if saved['input_state'] != current:
                raise ValueError('Saved completed epoch has a different parent')
            state = saved['output_state']
            preserved_layers(layer, current, state)
            summary = read(output / 'test/summary.json')
            if summary.get('errors'):
                raise ValueError('Completed epoch has infrastructure errors')
            records.append({'epoch': epoch, 'source': str(output), 'state': state, 'test': summary})
            current = state
            continue
        if phase_guard:
            await phase_guard()
        phase = first_train_source if epoch == 1 and first_train_source is not None else output / 'train'
        if phase != output / 'train':
            write(output / 'train_source.json', {'source': str(phase), 'reason': 'same initial policy; reuse full baseline train roll'})
        await DualBackend(root, tool_calling=True).ensure(current['adapter'])
        status(root, name, epoch, 'train_roll')
        await arms.sample(phase, 'train', current, arms.SAMPLES_PER_TASK)
        arms.validate_training_actions(phase)
        update = output / 'update.json'
        if not update.exists():
            status(root, name, epoch, 'analyze_and_update')
            reflector = (reflector_fn or arms.ModelSelfReflector)(base_url='http://127.0.0.1:18092/v1', model=arms.API_MODEL,
                api_key='EMPTY', temperature=arms.TEMPERATURE, max_tokens=arms.MAX_OUTPUT_TOKENS, timeout=1200)
            insights = await (analyses_fn or arms.analyses)(reflector, phase, output / 'analyses')
            state = await (evolve_fn or arms.evolve)(layer, reflector, insights, output, current=current)
            preserved_layers(layer, current, state)
            write(update, {'layer': layer, 'epoch': epoch, 'input_state': current,
                           'output_state': state, 'train_only': True, 'time': time.time()})
        updated = read(update)
        if updated['input_state'] != current:
            raise ValueError('Saved update has a different parent policy')
        state = updated['output_state']
        preserved_layers(layer, current, state)
        status(root, name, epoch, 'test')
        summary = await arms.sample(output / 'test', 'test', state, 1)
        records.append({'epoch': epoch, 'source': str(output), 'state': state, 'test': summary})
        write(root / name / 'epochs.json', records)
        write(root / name / 'best.json', {**best_epoch(records),
            'selection': 'maximum passed on 134 held-out tasks; earliest epoch breaks ties',
            'test_selected_exploratory': True})
        current = state
    return records


async def run(root, source, baseline):
    manifest = {'protocol': settings(), 'initial_arms': str(source), 'baseline': str(baseline),
        'independent_epochs': {'L1': 6, 'L2': 6, 'L3_RL': 3},
        'cross_epochs': {'best_L1_then_L2': 6, 'best_L2_then_L1': 6},
        'selection': '134-test maximum; earliest epoch tie break', 'test_selected_exploratory': True,
        'rl_continuation': 'previous epoch adapter, fresh online rollouts; optimizer restarts each epoch',
        'early_stopping': False,
        'prompt_sha256': hashlib.sha256(arms.system_prompt().encode()).hexdigest(),
        'observation_template_sha256': hashlib.sha256(arms.OBSERVATION_TEMPLATE.encode()).hexdigest(),
        'split_sha256': hashlib.sha256(Path('benchmarks/alfworld/split.json').read_bytes()).hexdigest()}
    if (root / 'manifest.json').exists() and read(root / 'manifest.json') != manifest:
        raise ValueError('Extended experiment protocol changed')
    write(root / 'manifest.json', manifest)
    if (root / 'comparison.json').exists() and read(root / 'status.json').get('state') == 'complete':
        return
    while not (source / 'comparison.json').exists() or read(source / 'status.json').get('state') != 'complete':
        write(root / 'status.json', {'state': 'waiting_for_initial_arms', 'source': str(source), 'time': time.time()})
        await asyncio.sleep(15)
    source_manifest = read(source / 'manifest.json')
    for key in ('prompt_sha256', 'observation_template_sha256', 'split_sha256'):
        if manifest[key] != source_manifest[key]:
            raise ValueError('Initial arms and extensions have different protocols: ' + key)
    results = {'baseline': read(baseline / 'baseline_test/summary.json')}
    for layer in ('L1', 'L2'):
        records = await sequence(root, layer, layer, arms.RAW, 6, [legacy_record(source, layer)])
        results[layer] = records
        write(root / 'comparison.json', results)
    first_rl = source / 'L3_RL'
    adapter = read(first_rl / 'train/result.json')['adapter']
    rl_records = [{'epoch': 1, 'source': str(first_rl), 'state': {**arms.RAW, 'adapter': adapter},
                   'test': read(first_rl / 'test/summary.json')}]
    for epoch in (2, 3):
        output = root / 'L3_RL' / f'epoch{epoch:02d}'
        descriptor = {'epoch': epoch, 'initial_adapter': adapter, 'fresh_online_rollouts': True}
        if (output / 'input.json').exists() and read(output / 'input.json') != descriptor:
            raise ValueError('RL continuation parent changed')
        write(output / 'input.json', descriptor)
        status(root, 'L3_RL', epoch, 'train_and_test')
        summary = await arms.rl(root, baseline, output=output, initial_adapter=adapter)
        adapter = read(output / 'train/result.json')['adapter']
        rl_records.append({'epoch': epoch, 'source': str(output), 'state': {**arms.RAW, 'adapter': adapter}, 'test': summary})
        write(root / 'L3_RL/epochs.json', rl_records)
        results['L3_RL'] = rl_records
        write(root / 'comparison.json', results)
    for fixed, layer in [('L1', 'L2'), ('L2', 'L1')]:
        name = f'best_{fixed}_then_{layer}'
        best = best_epoch(results[fixed])
        provenance = {'fixed_layer': fixed, 'optimized_layer': layer,
                      'selected_epoch': best['epoch'], 'selected_source': best['source'],
                      'selected_test': best['test'], 'initial_state': best['state'],
                      'test_selected_exploratory': True}
        if (root / name / 'selection.json').exists() and read(root / name / 'selection.json') != provenance:
            raise ValueError('Cross-arm starting policy changed')
        write(root / name / 'selection.json', provenance)
        results[name] = await sequence(root, name, layer, best['state'], 6)
        write(root / 'comparison.json', results)
    write(root / 'status.json', {'state': 'complete', 'time': time.time(),
                                 'completed_epochs': {'L1': 6, 'L2': 6, 'L3_RL': 3,
                                                      'best_L1_then_L2': 6, 'best_L2_then_L1': 6}})


def main():
    logging.getLogger().setLevel(logging.WARNING)
    for logger in ('LiteLLM', 'httpx', 'httpcore'):
        logging.getLogger(logger).setLevel(logging.WARNING)
    import litellm
    litellm.set_verbose = False
    litellm.suppress_debug_info = True
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    asyncio.run(run(root, args.source.resolve(), args.baseline.resolve()))


if __name__ == '__main__':
    main()
