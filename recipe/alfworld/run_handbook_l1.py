import argparse
import asyncio
import fcntl
import hashlib
import logging
from pathlib import Path
import time

from layerevo.evolution import skill_design, skill_handbook, skill_memory, skill_reflection
from recipe.alfworld import arms, handbook_l1, memory_l1, structured_l1
from recipe.alfworld.extended import sequence
from recipe.alfworld.no_skill_suite import disk_guard
from recipe.alfworld.protocol import L1_EPOCHS, settings
from recipe.agent_benchmarks.run_suite import read, write
from recipe.agent_benchmarks import bounded_retry


async def run(root, predecessor, first_train_source):
    initial = {**arms.RAW, 'omit_initial_skill': True, 'skill_entries': []}
    sources = [handbook_l1, skill_handbook, skill_design, skill_memory, skill_reflection, memory_l1, structured_l1, bounded_retry]
    manifest = {'version': 'v0.1', 'method': 'v0 paired reflection with a complete task operation handbook',
        'epochs': L1_EPOCHS, 'wait_for': str(predecessor), 'initial_state': initial,
        'protocol': {**settings(), 'initial_skill': None, 'arms': ['L1'],
            'total_train_trajectories': arms.TRAIN_TASKS * arms.SAMPLES_PER_TASK},
        'first_train_source': str(first_train_source), 'on_policy': True, 'early_stopping': False,
        'initial_skill': None, 'expert_domain_skill_supplied': False,
        'validation_gate': False, 'validation_tasks_used': 0, 'heldout_feedback_to_optimizer': False,
        'baseline_reference': 34, 'guide_kinds': list(skill_handbook.KINDS),
        'max_guide_characters': skill_handbook.MAX_GUIDE_CHARS,
        'max_section_characters': skill_handbook.MAX_SECTION_CHARS,
        'generation': 'separate section materialization calls, then one combined Markdown guide',
        'reflection_output_tokens': arms.MAX_OUTPUT_TOKENS,
        'planning_output_tokens': 8192, 'planning_format': 'actions only; representative evidence IDs; full-guide content audit',
        'audit_repair': {'max_repairs': 3, 'max_audits': 4,
            'repair_input': 'current full candidate guide and failed content reviews',
            'on_exhaustion': 'retain previous guide and train-only evidence; continue next epoch',
            'resume': 'reuse latest complete legacy draft and persist each repair round'},
        'model_step_max_attempts': 5,
        'prompt_sha256': hashlib.sha256(arms.system_prompt(False).encode()).hexdigest(),
        'split_sha256': hashlib.sha256(Path('benchmarks/alfworld/split.json').read_bytes()).hexdigest(),
        'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'source_sha256': {m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in sources}}
    if (root / 'manifest.json').exists() and read(root / 'manifest.json') != manifest:
        raise ValueError('Handbook experiment protocol changed')
    write(root / 'manifest.json', manifest)
    if (root / 'summary.json').exists():
        return
    while not (predecessor / 'summary.json').exists() or read(predecessor / 'summary.json').get('state') != 'complete':
        write(root / 'status.json', {'state': 'waiting_for_predecessor', 'version': 'v0.1',
                                    'predecessor': str(predecessor), 'time': time.time()})
        await asyncio.sleep(15)
    records = await sequence(root, 'L1', 'L1', initial, L1_EPOCHS,
        analyses_fn=handbook_l1.analyses, evolve_fn=handbook_l1.evolve, reflector_fn=handbook_l1.reflector,
        phase_guard=lambda: disk_guard(root), first_train_source=first_train_source)
    write(root / 'summary.json', {'state': 'complete', 'version': 'v0.1', 'epochs': records})
    write(root / 'status.json', {'state': 'complete', 'version': 'v0.1', 'epochs': L1_EPOCHS, 'time': time.time()})


def main():
    logging.getLogger().setLevel(logging.WARNING)
    import litellm
    litellm.set_verbose = False
    litellm.suppress_debug_info = True
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--wait-for', type=Path, required=True)
    parser.add_argument('--initial-train-source', type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    asyncio.run(run(root, args.wait_for.resolve(), args.initial_train_source.resolve()))


if __name__ == '__main__':
    main()
