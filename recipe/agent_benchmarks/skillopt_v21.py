import argparse
import asyncio
from contextlib import asynccontextmanager
import fcntl
import hashlib
import os
from pathlib import Path
import shutil

from recipe.agent_benchmarks import isolated_l1, skillopt_v20
from recipe.agent_benchmarks.run_suite import read, write
from recipe.agent_benchmarks.skillopt_followups import RUNS, SOURCES, wait_for
from recipe.alfworld import v21_adapter as alfworld
from recipe.docvqa import v17 as docvqa
from recipe.livemathematicianbench import v17 as livemath
from recipe.math_evolution.dual_backend import DualBackend
from recipe.officeqa import v17 as office
from recipe.searchqa import v17 as searchqa
from recipe.spreadsheet_evolution import v17 as sheet

ADAPTERS = {
    'alfworld': alfworld,
    'spreadsheetbench': sheet,
    'officeqa': office,
    'docvqa': docvqa,
    'livemathematicianbench': livemath,
    'searchqa': searchqa,
}
DEFAULT_SOURCES = {
    **SOURCES,
    'alfworld': alfworld.ROOT,
    'docvqa': docvqa.ROOT,
    'livemathematicianbench': livemath.ROOT,
    'searchqa': searchqa.ROOT,
}


@asynccontextmanager
async def benchmark_lock(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output/'benchmark.lock').open('a') as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                await asyncio.sleep(1)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def reuse_initial(output, source):
    phase = source/'epoch01/train'
    target = output/'epoch01/train'
    descriptor = read(phase/'input.json')
    initial = {'skills': '', 'skill_entries': [], 'omit_initial_skill': True, 'workflow': {}, 'adapter': None}
    splits = read(output/'splits.json')
    ids = splits['train'] + splits['val']
    if descriptor['policy'] != initial or descriptor['ids'] != ids or descriptor['samples'] != 8:
        raise ValueError('Reuse requires identical task identities and a no-skill initial policy')
    summary = read(phase/'summary.json')
    if summary.get('state') != 'complete' or summary.get('errors') or summary['total'] != len(ids)*8:
        raise ValueError('Reuse requires complete, error-free initial trajectories')
    files = ['input.json', 'summary.json'] + [f'sample{i:02d}.json' for i in range(1, 9)]
    hashes = {}
    for i in range(1, 9):
        rows = read(phase/f'sample{i:02d}.json')
        if (len(rows) != len(ids) or {r['task_id'] for r in rows} != set(ids)
                or any(r['sample'] != i for r in rows)):
            raise ValueError('Reuse source has missing or mismatched trajectory records')
    target.mkdir(parents=True, exist_ok=True)
    for file in files:
        old, new = phase/file, target/file
        digest = hashlib.sha256(old.read_bytes()).hexdigest()
        if new.exists():
            if hashlib.sha256(new.read_bytes()).hexdigest() != digest:
                raise ValueError('Refuse to overwrite different cached trajectories')
        else:
            try:
                os.link(old, new)
            except OSError:
                shutil.copyfile(old, new)
        hashes[file] = digest
    write(output/'trajectory_reuse.json', {'source': str(phase.resolve()), 'trajectories': summary['total'],
        'sha256': hashes, 'reuse': 'raw trajectories only; fresh isolated summaries, reflections, memory and skills'})


def prepare(output, name, source, after, variant, reuse_from=None, include_failure_lessons=False):
    include_failure_lessons = include_failure_lessons or variant in {'v2.5', 'v2.6', 'v2.7', 'v2.7.1', 'v2.8', 'v2.9'}
    if (output/'manifest.json').exists() and read(output/'manifest.json').get('version') != 'L1 '+variant:
        raise ValueError('Use a fresh output root for isolated-context reflection')
    if (output/'manifest.json').exists() and bool(read(output/'manifest.json').get('skill_uses_failure_lessons')) != (include_failure_lessons or variant == 'v2.4'):
        raise ValueError('Restart into a fresh root when changing failure-lesson eligibility')
    skillopt_v20.prepare(output, name, source, after)
    if reuse_from:
        direct = reuse_from/'epoch01/train/summary.json'
        if direct.exists():
            reuse_initial(output, reuse_from)
        else:
            previous = reuse_from.name.removeprefix('skillopt_')
            reuse_initial(output, reuse_from.parent/f'{name}_l1_{previous}')
    manifest = read(output/'manifest.json')
    manifest.update(version='L1 '+variant,
        api_enabled=False, inference_gpus=3,
        method='Partition raw operations -> separate success/other summaries and reflections -> success-only serial skill updates',
        reflection_context=isolated_l1.VERSION, model_generated_citations=False,
        success_evidence_required='success-only input isolation; source metadata assigned by program',
        formal_skill_inputs='successful procedures only; other observations retained separately',
        source_sha256={**manifest['source_sha256'], str(Path(isolated_l1.__file__)):
            hashlib.sha256(Path(isolated_l1.__file__).read_bytes()).hexdigest()})
    manifest['formal_evidence_index'] = 'no model-written citations; program records supplied input sources only'
    manifest['all_failure_experiences'] = 'separate other_reflection; never supplied for formal skill generation'
    if variant == 'v2.2':
        manifest['method'] = 'Partition raw operations -> verbatim full/chunked reflection without pre-summary -> success-only serial skill updates'
    if variant in {'v2.3', 'v2.4'}:
        from recipe.agent_benchmarks import reflection_evidence_v23
        file = Path(reflection_evidence_v23.__file__)
        manifest['source_sha256'][str(file)] = hashlib.sha256(file.read_bytes()).hexdigest()
    manifest['reflection_input_policy'] = {
        'version': variant, 'actor_context': 32768,
        'reflection_context': 131072 if variant in {'v2.2', 'v2.3', 'v2.4'} else 32768,
        'pre_summary': variant != 'v2.2',
        'oversized_raw_inputs': ('verbatim chunks then reflection; no text omitted' if variant == 'v2.2'
                                 else 'summarize then reflect; no mechanical clipping'),
        'summary_prompt': 'none' if variant == 'v2.2' else ('task-aware factual notes' if variant in {'v2.3', 'v2.4'} else 'v2.1 terse notes'),
        'epoch_summary_barrier': True}
    if variant in {'v2.3', 'v2.4'}:
        manifest['reflection_input_policy'].update(
            summary_version=reflection_evidence_v23.VERSION,
            summary_characters_per_trajectory=reflection_evidence_v23.TRAJECTORY_CHARACTERS,
            minimum_step_characters=reflection_evidence_v23.MINIMUM_STEP_CHARACTERS,
            maximum_step_characters=reflection_evidence_v23.MAXIMUM_STEP_CHARACTERS,
            input_token_limit=reflection_evidence_v23.REFLECTION_INPUT_TOKENS,
            summary_failure='retain original input; verbatim chunks for reflection, no retry reset')
    if variant == 'v2.4':
        from recipe.agent_benchmarks import short_guide_l1
        file = Path(short_guide_l1.__file__)
        manifest.update(method='Separate success/other reflection -> bounded edits to a short three-part guide using both success and observed failure lessons',
            formal_skill_inputs='successful procedures AND observed failure problems, constrained by the public tool protocol',
            success_evidence_required=False,
            all_failure_experiences='eligible for preventative guide corrections; never presented as demonstrated successful solutions',
            guide_version=short_guide_l1.VERSION, guide_maximum_characters=short_guide_l1.MAX_CHARACTERS,
            guide_sections=list(short_guide_l1.SECTIONS.values()), no_op=False)
        manifest['source_sha256'][str(file)] = hashlib.sha256(file.read_bytes()).hexdigest()
    manifest['skill_uses_failure_lessons'] = include_failure_lessons or variant == 'v2.4'
    if include_failure_lessons:
        manifest.update(formal_skill_inputs='successful procedures AND observed failure lessons',
            success_evidence_required=False,
            all_failure_experiences='eligible for rule corrections and preventative checks; unverified fixes remain hypothetical')
        manifest['method'] = manifest['method'].replace('success-only serial skill updates',
            'serial skill updates using success procedures and observed failure lessons')
    if reuse_from:
        manifest['first_epoch_trajectories'] = 'reuse same-policy no-skill trajectories; regenerate all version-specific reflection inputs'
        manifest['trajectory_reuse'] = read(output/'trajectory_reuse.json')
    if variant in {'v2.5', 'v2.6', 'v2.7', 'v2.7.1', 'v2.8', 'v2.9'}:
        from layerevo.evolution import skill_contract
        adapter = ADAPTERS[name]
        contract = adapter.l1_contract()
        path = output/'l1_environment_contract.json'
        if path.exists() and read(path) != contract:
            raise ValueError('Cannot resume with a different environment contract')
        write(path, contract)
        for file in [Path(__file__), Path(skill_contract.__file__), Path(adapter.__file__)]:
            manifest['source_sha256'][str(file)] = hashlib.sha256(file.read_bytes()).hexdigest()
        config = Path.home()/'.config/layerevo/siliconflow_supplement.json'
        manifest.update(method='v2.1 failure-aware isolated reflection + adapter-supplied environment contract + bounded failure generalization at organization, planning, generation and review',
            environment_contract=str(path.resolve()),
            environment_contract_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            actor_protocol_changed=False, training_replay_gate=False,
            unverified_corrections='retained as hypotheses; not promoted into mandatory runtime steps',
            later_epoch_trajectories='fresh on-policy rollouts under the retained v2.5 skill',
            inference_gpus=2, api_enabled=config.exists() and bool(read(config).get('enabled')))
        for key in ['supplemental_gpu', 'scheduling_weights', 'api_disabled_at', 'api_supplement']:
            manifest.pop(key, None)
    if variant == 'v2.6':
        from layerevo.evolution import skill_generalization
        from recipe.agent_benchmarks import skill_replay
        manifest.update(method=skill_generalization.VERSION, training_replay_gate=True,
            replay_tasks=16, replay_samples_per_task=2, replay_data='training only',
            maximum_skill_operations_per_update=1,
            acceptance='nondecreasing training replay in both strata AND nondecreasing test score',
            actor_protocol_changed=False,
            later_epoch_trajectories='fresh on-policy rollouts under the retained v2.6 skill')
        for file in [Path(skill_generalization.__file__), Path(skill_replay.__file__)]:
            manifest['source_sha256'][str(file)] = hashlib.sha256(file.read_bytes()).hexdigest()
    if variant == 'v2.8':
        from layerevo.evolution import skill_generalization
        manifest.update(
            method='v2.8 scoped 1-op skill evolution (12K cap) + compact contrastive relevance-gated training case memory (1 success + 1 pitfall)',
            maximum_skill_operations_per_update=1,
            max_skill_characters=12000,
            training_replay_gate=False,
            later_epoch_trajectories='fresh on-policy rollouts with retained v2.8 skill and accumulated compact training cases')
        manifest['source_sha256'][str(Path(skill_generalization.__file__))] = hashlib.sha256(
            Path(skill_generalization.__file__).read_bytes()).hexdigest()
    if variant == 'v2.9':
        manifest.update(
            method='v2.9 per-trajectory isolated success/other reflection (original full-context threshold, summarize only when single trajectory exceeds it) + separate 8-to-1 merge + contract anti-hallucination guard',
            reflection_context='per-trajectory-mapreduce-v29',
            summary_trigger_policy='original isolated_l1 threshold per trajectory (<=48K chars and <=23.5K tokens stays verbatim full)',
            later_epoch_trajectories='fresh on-policy rollouts under the retained v2.9 skill')
    write(output/'manifest.json', manifest)
    return manifest


async def run(root, after, sources=None, reuse_from=None, variant='v2.1', backend_ready=None,
              include_failure_lessons=False, benchmarks=None, child_label=None, case_seeds=None):
    if variant not in {'v2.1', 'v2.2', 'v2.3', 'v2.4', 'v2.5', 'v2.6', 'v2.7', 'v2.7.1', 'v2.8', 'v2.9'}:
        raise ValueError('Unknown isolated-context version')
    include_failure_lessons = include_failure_lessons or variant in {'v2.5', 'v2.6', 'v2.7', 'v2.7.1', 'v2.8', 'v2.9'}
    if variant in {'v2.7', 'v2.7.1', 'v2.8'} and (reuse_from or not case_seeds):
        raise ValueError('v2.7/v2.8 requires training case seeds and fresh retrieval-enabled trajectories')
    names = list(benchmarks if benchmarks is not None else ['spreadsheetbench', 'officeqa'])
    if not names or len(names) != len(set(names)) or set(names) - set(ADAPTERS):
        raise ValueError('Choose distinct supported benchmarks')
    label = child_label or root.name.removeprefix('skillopt_')
    if not label or Path(label).name != label or label in {'.', '..'}:
        raise ValueError('Child label must be a directory name')
    scope = {'benchmarks': names, 'child_label': label, 'version': variant}
    if (root/'controller_scope.json').exists() and read(root/'controller_scope.json') != scope:
        raise ValueError('Cannot change controller scope in an existing run')
    write(root/'controller_scope.json', scope)
    sources = sources or DEFAULT_SOURCES
    await wait_for(root, after)
    if (root/'summary.json').exists():
        return read(root/'summary.json')
    if backend_ready:
        write(root/'backend_state.json', backend_ready)
    if os.environ.get('LAYEREVO_EXTERNAL_BACKEND') != '1':
        await DualBackend(root, tool_calling=True).ensure(None)
    ready = read(root/'backend_state.json')
    write(root/'status.json', {'state': 'running', 'version': variant, 'epochs_per_benchmark': 3})
    async def reflect(model, phase, ids, output):
        model.skill_uses_failure_lessons = include_failure_lessons
        if variant == 'v2.2':
            model.raw_reflection = True
        if variant in {'v2.3', 'v2.4'}:
            from recipe.agent_benchmarks import reflection_evidence_v23
            model.summary_module = reflection_evidence_v23
            snapshot = output/'completed_insights.json'
            if snapshot.exists():
                return read(snapshot)
            write(output/'summary_policy.json', {
                'version': reflection_evidence_v23.VERSION,
                'trajectory_characters': reflection_evidence_v23.TRAJECTORY_CHARACTERS,
                'minimum_step_characters': reflection_evidence_v23.MINIMUM_STEP_CHARACTERS,
                'reflection_input_tokens': reflection_evidence_v23.REFLECTION_INPUT_TOKENS,
                'summary_input_tokens': 23500, 'max_attempts': 5,
                'summary_failure': 'verbatim raw input/chunks; preserve success/other isolation',
                'raw_trajectories_modified': False})
        result = await (isolated_l1.reflect_per_trajectory(model, phase, ids, output)
                        if variant == 'v2.9' else isolated_l1.reflect(model, phase, ids, output))
        if variant in {'v2.3', 'v2.4'}:
            write(output/'completed_insights.json', result)
        return result
    async def execute(name, output):
        prepare(output, name, sources[name], after, variant, reuse_from, include_failure_lessons)
        if variant in {'v2.7', 'v2.7.1', 'v2.8'}:
            from recipe.agent_benchmarks import case_retrieval
            seed = Path(case_seeds[name]).resolve()
            settings = {'seed': str(seed), 'sha256': hashlib.sha256(seed.read_bytes()).hexdigest(),
                        'embedding': 'Qwen3-Embedding-0.6B', 'retrieval': 'cosine + BM25 RRF',
                        'top_k': 2, 'same_task_excluded': True, 'test_cases_indexed': False,
                        **({'injection': 'per-model-call replacement; skill persistent'} if variant == 'v2.7.1' else {}),
                        **({'selection_mode': 'contrastive-compact-v28', 'min_semantic': 0.48, 'max_failed': 1,
                            'card_format': 'compact success card + pitfall-only failure card'} if variant == 'v2.8' else {})}
            pin = output/'case_memory_policy.json'
            if pin.exists() and read(pin) != settings:
                raise ValueError('Cannot change case memory seed on resume')
            write(pin, settings)
            manifest = read(output/'manifest.json')
            manifest.update(
                method=('v2.8 scoped 1-op skill evolution (12K cap) + compact contrastive relevance-gated training case memory'
                        if variant == 'v2.8' else 'v2.5 L1 + training-only hybrid retrieved concrete cases'),
                case_memory=settings, actor_protocol_changed=True,
                baseline='original no-skill no-case-memory baseline; retrieval is part of the intervention',
                first_epoch_trajectories='fresh independent retrieval-enabled rollouts',
                later_epoch_trajectories='fresh on-policy with retained skill and accumulated training cases')
            from layerevo.evolution import case_memory
            for file in [Path(case_retrieval.__file__), Path(case_memory.__file__),
                         Path(office.__file__), Path(sheet.__file__),
                         sheet.BENCH/'inference/inference_multiple.py',
                         sheet.BENCH/'inference/llm_api.py']:
                manifest['source_sha256'][str(file)] = hashlib.sha256(file.read_bytes()).hexdigest()
            write(output/'manifest.json', manifest)
        write(output/'backend_state.json', ready)
        adapter = ADAPTERS[name]
        options = ({'phase_runner': adapter.phase, 'split_validator': adapter.validate_splits,
                    'base_protocol': adapter.PROTOCOL} if name != 'spreadsheetbench' else {})
        reflection_options = {'reflection_base_url': 'http://127.0.0.1:28094/v1',
            'reflection_input_tokens': 122880, 'reflection_concurrency': 2} if variant == 'v2.2' else {}
        if variant in {'v2.3', 'v2.4'}:
            from recipe.agent_benchmarks import reflection_evidence_v23
            reflection_options = {'reflection_base_url': 'http://127.0.0.1:28094/v1',
                'reflection_input_tokens': reflection_evidence_v23.REFLECTION_INPUT_TOKENS,
                'reflection_concurrency': 4}
        evolution = isolated_l1.evolve
        if variant == 'v2.4':
            from recipe.agent_benchmarks import short_guide_l1
            evolution = short_guide_l1.evolve
            reflection_options['max_skill_characters'] = short_guide_l1.MAX_CHARACTERS
        restart = read(root/'restart_origin.json') if (root/'restart_origin.json').exists() else {}
        tag = output.name + restart.get('rollout_tag_suffix', '')
        if variant in {'v2.7', 'v2.7.1', 'v2.8'}:
            splits = read(output/'splits.json')
            train_ids = splits['train'] + splits['val']
            if name == 'spreadsheetbench':
                all_items = {str(row['id']): row for row in read(sheet.BENCH/'data/spreadsheetbench_verified_400/dataset.json')}
                def query(task): return all_items[task]['instruction']
            else:
                all_items = adapter.items()
                def query(task): return all_items[task]['question']
            base_phase = adapter.phase
            async def retrieved_phase(folder, ids, state, samples, label):
                from recipe.agent_benchmarks.case_retrieval import prepare_lookup
                if samples == 1:
                    state['case_memory_bank_path'] = state.get('skill_memory_path')
                else:
                    state.setdefault('case_memory_bank_path', None)
                augmented = await prepare_lookup(folder, ids, state, seed, train_ids, query,
                    RUNS/'case_memory_setup_20261126/embedding_cache', dynamic=variant == 'v2.7.1',
                    compact_contrastive=variant == 'v2.8', min_semantic=0.48)
                return await base_phase(folder, ids, augmented, samples, label)
            options['phase_runner'] = retrieved_phase
            reflection_options['retained_policy_keys'] = ('case_memory_bank_path',)
            if variant == 'v2.8':
                reflection_options['max_skill_characters'] = 12000
        if variant == 'v2.6':
            from recipe.agent_benchmarks.skill_replay import make_gate
            reflection_options['candidate_gate'] = make_gate(adapter.phase, tag)
        if os.environ.get('LAYEREVO_EXTERNAL_BACKEND') == '1':
            reflection_options['reflection_base_url'] = os.environ['LAYEREVO_INFERENCE_BASE_URL']
        async def reflect_with_contract(model, phase, ids, analysis_output):
            if variant in {'v2.6', 'v2.8'}:
                from layerevo.evolution.skill_generalization import bind_policy as bind_contract
            else:
                from layerevo.evolution.skill_contract import bind_contract
            contract = read(output/'l1_environment_contract.json')
            model.l1_environment_contract = contract
            bind_contract(model, contract)
            return await reflect(model, phase, ids, analysis_output)
        baseline_ref = sources[name]/'baseline/summary.json'
        await sheet.run(output, after, reflection_runner=reflect_with_contract if variant in {'v2.5', 'v2.6', 'v2.7', 'v2.7.1', 'v2.8', 'v2.9'} else reflect,
            evolution_runner=evolution, tag=tag,
            baseline_reference=baseline_ref if baseline_ref.exists() else None, **options, **reflection_options)
        result = read(output/'summary.json')
        return name, {'root': str(output), 'baseline': result['baseline'],
                      'selected_test_score': result['selected_test_score'], 'test_selected_exploratory': True}
    async def one(name):
        output = RUNS/f'{name}_l1_{label}'
        async with benchmark_lock(output):
            if (output/'abandoned.json').exists():
                marker = read(output/'abandoned.json')
                return name, {'state': 'abandoned', 'root': str(output), 'reason': marker['reason'],
                              'completed_epochs': marker.get('completed_epochs', [])}
            return await execute(name, output)
    results = await asyncio.gather(*(one(name) for name in names), return_exceptions=True)
    errors = [str(r) for r in results if isinstance(r, BaseException)]
    if errors:
        raise RuntimeError('; '.join(errors))
    abandoned = [name for name, result in results if result.get('state') == 'abandoned']
    summary = {'state': 'complete', 'version': variant, 'results': dict(results),
               'benchmarks': names, 'abandoned_benchmarks': abandoned}
    write(root/'summary.json', summary)
    write(root/'status.json', {'state': 'complete'})
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--after', type=Path, required=True)
    parser.add_argument('--reuse-from', type=Path)
    parser.add_argument('--version', choices=['v2.1', 'v2.2', 'v2.3', 'v2.4', 'v2.5', 'v2.6', 'v2.7', 'v2.7.1', 'v2.8', 'v2.9'], default='v2.1')
    parser.add_argument('--case-seeds', type=Path)
    parser.add_argument('--include-failure-lessons', action='store_true')
    parser.add_argument('--benchmarks', nargs='+', choices=list(ADAPTERS))
    parser.add_argument('--child-label')
    args = parser.parse_args()
    root = args.output.resolve(); root.mkdir(parents=True, exist_ok=True)
    lock = (root/'queue.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    asyncio.run(run(root, args.after.resolve(), reuse_from=args.reuse_from.resolve() if args.reuse_from else None,
                    variant=args.version, include_failure_lessons=args.include_failure_lessons,
                    benchmarks=args.benchmarks, child_label=args.child_label,
                    case_seeds=read(args.case_seeds) if args.case_seeds else None))


if __name__ == '__main__':
    main()
