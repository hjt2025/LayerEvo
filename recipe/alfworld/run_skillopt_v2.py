"""Three-epoch SkillOpt-style document optimization under the common protocol."""

import argparse
import asyncio
import fcntl
import hashlib
import logging
from pathlib import Path
import time

from recipe.alfworld import arms, skillopt_v2
from recipe.alfworld.upstream import skillopt_skill
from recipe.alfworld.protocol import L1_EPOCHS
from recipe.alfworld.extended import sequence
from recipe.alfworld.no_skill_suite import disk_guard
from recipe.agent_benchmarks.run_suite import read, write


async def run(root, predecessor):
    initial = {**arms.RAW, 'omit_initial_skill': True}
    manifest = {'version': 'v2', 'method': 'SkillOpt-style coarse document optimizer', 'epochs': L1_EPOCHS,
        'upstream': 'https://github.com/microsoft/SkillOpt', 'upstream_revision': skillopt_v2.UPSTREAM_REVISION,
        'initial_state': initial, 'wait_for': str(predecessor), 'train_tasks': 39, 'samples_per_task': 8,
        'test_tasks': 134, 'gpus': 2, 'temperature': 1., 'edit_budget': skillopt_v2.EDIT_BUDGET,
        'validation_gate': False, 'validation_tasks_used': 0, 'heldout_feedback_to_optimizer': False,
        'differences_from_upstream': ['one frozen on-policy collection per epoch', 'epoch-level document update',
            'same Qwen actor and optimizer', 'syntax validation and semantic-consistency rejection buffer',
            'no held-out acceptance gate, no validation-task selection', 'no upstream meta-skill optimization'],
        'optimizer_sha256': hashlib.sha256(Path(skillopt_v2.__file__).read_bytes()).hexdigest(),
        'document_edit_source_sha256': hashlib.sha256(Path(skillopt_skill.__file__).read_bytes()).hexdigest(),
        'document_operations': 'pinned official SkillOpt implementation; append, insert fallback, first-match replacement and skip semantics'}
    if (root / 'manifest.json').exists() and read(root / 'manifest.json') != manifest:
        raise ValueError('SkillOpt-style experiment changed')
    write(root / 'manifest.json', manifest)
    if (root / 'summary.json').exists():
        return
    while not (predecessor / 'summary.json').exists() or read(predecessor / 'summary.json').get('state') != 'complete':
        write(root / 'status.json', {'state': 'waiting_for_v1', 'predecessor': str(predecessor), 'time': time.time()})
        await asyncio.sleep(15)
    results = await sequence(root, 'L1', 'L1', initial, L1_EPOCHS,
        analyses_fn=skillopt_v2.analyses, evolve_fn=skillopt_v2.evolve,
        phase_guard=lambda: disk_guard(root))
    write(root / 'summary.json', {'state': 'complete', 'epochs': results})
    write(root / 'status.json', {'state': 'complete', 'epochs': L1_EPOCHS, 'time': time.time()})


def main():
    logging.getLogger().setLevel(logging.WARNING)
    import litellm
    litellm.set_verbose = False
    litellm.suppress_debug_info = True
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--wait-for', type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    asyncio.run(run(root, args.wait_for.resolve()))


if __name__ == '__main__':
    main()
