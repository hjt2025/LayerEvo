"""Three no-initial-skill L1 epochs using paired evidence and structured skills."""

import argparse
import asyncio
import fcntl
import hashlib
import logging
from pathlib import Path
import time

from layerevo.evolution import skill_design
from recipe.alfworld import arms, structured_l1
from recipe.alfworld.protocol import L1_EPOCHS
from recipe.alfworld.extended import sequence
from recipe.alfworld.no_skill_suite import disk_guard
from recipe.agent_benchmarks.run_suite import read, write


async def run(root):
    initial = {**arms.RAW, 'omit_initial_skill': True, 'skill_entries': []}
    manifest = {'experiment': 'paired evidence and structured L1 skills', 'epochs': L1_EPOCHS,
                'initial_state': initial, 'train_tasks': 39, 'samples_per_task': 8,
                'test_tasks': 134, 'gpus': 2, 'temperature': 1., 'max_env_steps': 50,
                'on_policy': True, 'baseline_reference': 34, 'early_stopping': False,
                'skill_design_revision': 1,
                'skill_design_sha256': hashlib.sha256(Path(skill_design.__file__).read_bytes()).hexdigest(),
                'prompt_sha256': hashlib.sha256(arms.system_prompt(False).encode()).hexdigest(),
                'structured_l1_sha256': hashlib.sha256(Path(structured_l1.__file__).read_bytes()).hexdigest()}
    if (root / 'manifest.json').exists() and read(root / 'manifest.json') != manifest:
        raise ValueError('Structured L1 experiment changed')
    write(root / 'manifest.json', manifest)
    if (root / 'summary.json').exists():
        return
    while not (root / 'gate_entered.json').exists():
        write(root / 'status.json', {'state': 'waiting_for_fixed_L1_RL_to_finish', 'time': time.time()})
        await asyncio.sleep(5)
    results = await sequence(root, 'L1', 'L1', initial, L1_EPOCHS, analyses_fn=structured_l1.analyses,
                             evolve_fn=structured_l1.evolve, phase_guard=lambda: disk_guard(root))
    write(root / 'status.json', {'state': 'complete', 'epochs': L1_EPOCHS, 'time': time.time()})
    write(root / 'summary.json', {'state': 'complete', 'epochs': results})


def main():
    logging.getLogger().setLevel(logging.WARNING)
    import litellm
    litellm.set_verbose = False
    litellm.suppress_debug_info = True
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    root = parser.parse_args().output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    asyncio.run(run(root))


if __name__ == '__main__':
    main()
