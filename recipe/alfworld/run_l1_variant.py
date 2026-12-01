import argparse
import asyncio
import fcntl
import hashlib
import logging
from pathlib import Path
import time

from layerevo.evolution import skill_documents, skill_memory, skill_wiki
from recipe.alfworld import arms, document_l1, memory_l1, wiki_l1
from recipe.alfworld.extended import sequence
from recipe.alfworld.l1_versions import canonical
from recipe.alfworld.no_skill_suite import disk_guard
from recipe.alfworld.protocol import L1_EPOCHS, settings
from recipe.agent_benchmarks.run_suite import read, write


async def run(root, version, predecessor, first_train_source=None):
    version = canonical(version)
    if version == 'v1.2':
        from recipe.alfworld.online_l1 import run as run_online
        return await run_online(root, version, wait_for=predecessor, epochs=L1_EPOCHS)
    module = {'v3': wiki_l1}[version]
    initial = {**arms.RAW, 'omit_initial_skill': True, 'skill_entries': []}
    sources = [module, skill_wiki] if version == 'v3' else [module, skill_documents, memory_l1, skill_memory]
    manifest = {'version': version, 'epochs': L1_EPOCHS, 'wait_for': str(predecessor),
        'method': 'WikiSkill-style persistent wiki and interactive proposer' if version == 'v3'
                  else 'v1 with per-task intermediate explanation documents',
        'initial_state': initial, 'protocol': {**settings(), 'initial_skill': None, 'arms': ['L1'],
            'total_train_trajectories': arms.TRAIN_TASKS * arms.SAMPLES_PER_TASK}, 'initial_skill': None,
        'first_train_source': str(first_train_source) if first_train_source else None,
        'first_train_reuse': 'identical initial policy and prompt, checked by sampler',
        'on_policy': True, 'early_stopping': False, 'validation_gate': False,
        'validation_tasks_used': 0, 'heldout_feedback_to_optimizer': False,
        'baseline_reference': 34,
        'split_sha256': hashlib.sha256(Path('benchmarks/alfworld/split.json').read_bytes()).hexdigest(),
        'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'prompt_sha256': hashlib.sha256(arms.system_prompt(False).encode()).hexdigest(),
        'source_sha256': {m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in sources}}
    if version == 'v3':
        manifest.update({'paper': skill_wiki.PAPER_URL, 'maintainer_max_failure_traces': 5,
            'maintainer_max_success_traces': 3, 'maintainer_trace_character_cap': 15000,
            'proposer_max_turns': wiki_l1.MAX_TURNS, 'proposer_min_complete_trace_views': 4,
            'differences_from_paper': ['common 39-task, eight-rollout training collection per epoch',
                'three epochs', 'common Qwen optimizer, actor and 32768-token context',
                'bounded JSON read_file and finish protocol with paginated complete trace access',
                '15000-character trace views retain every action step and bounded text fields; full raw traces remain readable',
                'maintainer trace views shrink when required by context budget',
                'syntax and consistency checks, train-only impact tracking, validation gate omitted']})
    if (root / 'manifest.json').exists() and read(root / 'manifest.json') != manifest:
        raise ValueError('L1 variant protocol changed')
    write(root / 'manifest.json', manifest)
    if (root / 'summary.json').exists():
        return
    while not (predecessor / 'summary.json').exists() or read(predecessor / 'summary.json').get('state') != 'complete':
        write(root / 'status.json', {'state': 'waiting_for_predecessor', 'version': version,
                                    'predecessor': str(predecessor), 'time': time.time()})
        await asyncio.sleep(15)
    records = await sequence(root, 'L1', 'L1', initial, L1_EPOCHS,
        analyses_fn=module.analyses, evolve_fn=module.evolve, reflector_fn=module.reflector,
        phase_guard=lambda: disk_guard(root), first_train_source=first_train_source)
    write(root / 'summary.json', {'state': 'complete', 'version': version, 'epochs': records})
    write(root / 'status.json', {'state': 'complete', 'version': version, 'epochs': L1_EPOCHS, 'time': time.time()})


def main():
    logging.getLogger().setLevel(logging.WARNING)
    import litellm
    litellm.set_verbose = False
    litellm.suppress_debug_info = True
    parser = argparse.ArgumentParser()
    parser.add_argument('--version', choices=['v3', 'v1.2', 'v4'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--wait-for', type=Path, required=True)
    parser.add_argument('--initial-train-source', type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    first = args.initial_train_source.resolve() if args.initial_train_source else None
    asyncio.run(run(root, args.version, args.wait_for.resolve(), first))


if __name__ == '__main__':
    main()
