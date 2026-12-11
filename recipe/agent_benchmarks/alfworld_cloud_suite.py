"""ALFWorld supplementary suite on Cloud 4090 + SiliconFlow (port 18096).

Runs completely independently of local+lab GRPO (`LAYEREVO_EXTERNAL_BACKEND=1`):
- Phase 1 (Priority 1, 2, 3 — ALFWorld L1 (v1.7) + L2-Episodic, ~30 min each):
    1. l1_v17_plus_l2_v271_dynamic     (v1.7 L1 + per-turn dynamic retrieval v2.7.1)
    2. l1_v17_plus_l2_v27_static       (v1.7 L1 + static initial retrieval v2.7)
    3. l1_v17_plus_l2_v28_contrastive  (v1.7 L1 + contrastive-compact gated v2.8, min_semantic=0.48)
- Phase 2 (ALFWorld Pure L1 3-epoch evolution):
    v2.9 -> v2.4 -> v2.6 -> v2.1
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import os
from pathlib import Path
import time
import traceback

from benchmarks.alfworld.task import load_benchmark_tasks
from layerevo.evolution.case_memory import contrastive_search, render_compact_cases
from recipe.agent_benchmarks import pure_l2_case_memory_6bmk as pure_l2
from recipe.agent_benchmarks import skillopt_v21
from recipe.agent_benchmarks.case_retrieval import QUERY_INSTRUCTION, embed
from recipe.agent_benchmarks.run_suite import read, write
from recipe.agent_benchmarks.skillopt_followups import RUNS
from recipe.alfworld import arms as alf_arms
from recipe.alfworld import v21_adapter as alfworld_v21

DEFAULT_OUTPUT = RUNS / 'alfworld_cloud_suite_20261208'
V17_SKILL_PATH = RUNS / 'alfworld_v17_best_grpo_20261115' / 'fixed_skill.md'
DEFAULT_API_BASE = 'http://127.0.0.1:18096/v1'

PHASE1_ARMS = (
    'l1_v17_plus_l2_v271_dynamic',
    'l1_v17_plus_l2_v27_static',
    'l1_v17_plus_l2_v28_contrastive',
)
PHASE2_VARIANTS = ('v2.9', 'v2.4', 'v2.6', 'v2.1')


async def prepare_alfworld_v28_case_memory(
    folder: Path, test_tasks: list, train_ids: list[str], *, min_semantic: float = 0.48,
) -> dict:
    """Retrieve contrastive-compact (v2.8) cases for each ALFWorld test task."""
    from recipe.alfworld.official_session import OfficialSession
    from recipe.alfworld.text_baseline import public_observation

    folder.mkdir(parents=True, exist_ok=True)
    cases = pure_l2.build_alfworld_cases(pure_l2.ALFWORLD_MEMORY_PATH, train_ids)
    queries = {}
    for task in test_tasks:
        def _reset(game_file=task.game_file):
            sess = OfficialSession(game_file)
            try:
                obs = sess.reset()
                return public_observation(sess, obs)
            finally:
                if hasattr(sess, 'close'):
                    sess.close()
        queries[task.task_id] = await asyncio.to_thread(_reset)

    pure_l2.EMBEDDING_CACHE.mkdir(parents=True, exist_ok=True)
    doc_vecs = []
    for start in range(0, len(cases), 16):
        batch = cases[start:start + 16]
        paths = [
            pure_l2.EMBEDDING_CACHE / (hashlib.sha256(c['search_text'].encode()).hexdigest() + '.json')
            for c in batch
        ]
        missing = [i for i, p in enumerate(paths) if not p.exists()]
        if missing:
            generated = await asyncio.to_thread(embed, [batch[i]['search_text'] for i in missing])
            for i, vec in zip(missing, generated):
                write(paths[i], vec)
        doc_vecs.extend(read(p) for p in paths)

    q_ids = [t.task_id for t in test_tasks]
    q_vecs = []
    for start in range(0, len(q_ids), 16):
        batch_texts = [f'Instruct: {QUERY_INSTRUCTION}\nQuery: {queries[tid]}' for tid in q_ids[start:start + 16]]
        q_vecs.extend(await asyncio.to_thread(embed, batch_texts))

    lookup, audit = {}, {}
    for tid, q_vec in zip(q_ids, q_vecs):
        found = contrastive_search(
            queries[tid], q_vec, cases, doc_vecs,
            exclude_task=tid, min_semantic=min_semantic, max_failed=1,
        )
        lookup[tid] = render_compact_cases(found)
        audit[tid] = [
            {k: row[k] for k in ['case_id', 'task_id', 'passed', 'source_phase',
                                 'sample', 'rrf_score', 'semantic_score', 'bm25_score', 'excerpted']}
            for row in found
        ]

    out_file = folder / 'retrieved_cases.json'
    write(out_file, {
        'lookup': lookup,
        'audit': audit,
        'top_k': 2,
        'selection_mode': 'contrastive-compact-v28',
        'min_semantic': min_semantic,
        'max_failed': 1,
        'seed_memory': str(pure_l2.ALFWORLD_MEMORY_PATH),
        'case_count': len(cases),
        'training_identities_only': True,
        'same_task_excluded': True,
    })
    return {
        'skills': '',
        'workflow': {},
        'adapter': None,
        'omit_initial_skill': False,
        '_case_memory_file': str(out_file),
        '_case_memory_sha256': hashlib.sha256(out_file.read_bytes()).hexdigest(),
    }


async def run_phase1_arm(output_root: Path, arm: str, v17_skills: str) -> dict:
    arm_dir = output_root / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    summary_path = arm_dir / 'summary.json'
    if summary_path.exists():
        existing = read(summary_path)
        if existing.get('state') == 'complete':
            return existing

    train_ids = [t.task_id for t in load_benchmark_tasks('train')]
    test_tasks = load_benchmark_tasks('test')

    if arm == 'l1_v17_plus_l2_v271_dynamic':
        eval_state = await pure_l2.prepare_alfworld_case_memory(
            arm_dir / 'case_memory', test_tasks, train_ids, dynamic=True,
        )
    elif arm == 'l1_v17_plus_l2_v27_static':
        eval_state = await pure_l2.prepare_alfworld_case_memory(
            arm_dir / 'case_memory', test_tasks, train_ids, dynamic=False,
        )
    elif arm == 'l1_v17_plus_l2_v28_contrastive':
        eval_state = await prepare_alfworld_v28_case_memory(
            arm_dir / 'case_memory', test_tasks, train_ids, min_semantic=0.48,
        )
    else:
        raise ValueError(f'Unknown Phase 1 arm: {arm}')

    eval_state['skills'] = v17_skills
    test_summary = await alf_arms.sample(arm_dir / 'test', 'test', eval_state, 1)
    result = {
        'state': 'complete',
        'arm': arm,
        **({'display_name': 'Static + Contrastive', 'retrieval_timing': 'static',
            'selection_mode': 'contrastive-compact-v28'}
           if arm == 'l1_v17_plus_l2_v28_contrastive' else {}),
        'l1_skill_source': str(V17_SKILL_PATH),
        'l1_skill_chars': len(v17_skills),
        'test': test_summary,
        'updated_at': time.time(),
    }
    write(summary_path, result)
    return result


async def ensure_alfworld_source() -> Path:
    source = alfworld_v21.ROOT
    if not (source / 'splits.json').exists():
        alfworld_v21.prepare_source(source)
    if not (source / 'baseline/summary.json').exists():
        splits = read(source / 'splits.json')
        initial = {'skills': '', 'skill_entries': [], 'omit_initial_skill': True, 'workflow': {}, 'adapter': None}
        await alfworld_v21.phase(source / 'baseline', splits['test'], initial, samples=1, label='alfworld-cloud-baseline')
    return source


async def run_suite(
    output_root: Path = DEFAULT_OUTPUT,
    api_base: str = DEFAULT_API_BASE,
    phase1_arms: tuple[str, ...] = PHASE1_ARMS,
    phase2_variants: tuple[str, ...] = PHASE2_VARIANTS,
    reuse_source: Path | None = None,
) -> dict:
    os.environ['LAYEREVO_EXTERNAL_BACKEND'] = '1'
    os.environ['LAYEREVO_INFERENCE_BASE_URL'] = api_base
    os.environ.setdefault('ALFWORLD_CONCURRENCY', '16')

    output_root = output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    v17_skills = V17_SKILL_PATH.read_text()

    status = {
        'state': 'running_phase1',
        'api_base': api_base,
        'phase1_arms': list(phase1_arms),
        'phase2_variants': list(phase2_variants),
        'phase1': {},
        'phase2': {},
        'updated_at': time.time(),
    }

    def flush() -> None:
        status['updated_at'] = time.time()
        write(output_root / 'status.json', status)

    flush()
    errors = {}

    # Phase 1: L1 (v1.7) + L2-Episodic (v2.7.1 / v2.7 / v2.8)
    for arm in phase1_arms:
        status['phase1'][arm] = {'state': 'running', 'updated_at': time.time()}
        flush()
        try:
            res = await run_phase1_arm(output_root, arm, v17_skills)
            status['phase1'][arm] = {'state': 'complete', 'test': res['test'], 'updated_at': time.time()}
            flush()
        except Exception as exc:
            err = f'{type(exc).__name__}: {exc}'
            errors[arm] = err
            status['phase1'][arm] = {'state': 'failed', 'error': err, 'updated_at': time.time()}
            flush()
            print(f'[alfworld_cloud:{arm}] failed: {err}', flush=True)
            traceback.print_exc()

    # Phase 2: Pure L1 3-epoch evolution (v2.9 -> v2.4 -> v2.6 -> v2.1)
    if phase2_variants:
        status['state'] = 'running_phase2'
        flush()
        source = await ensure_alfworld_source()
        marker = source / 'baseline/summary.json'
        first_run_root: Path | None = reuse_source
        for variant in phase2_variants:
            tag = variant.replace('.', '')
            label = f'{tag}_cloud_20261208'
            run_root = RUNS / f'alfworld_l1_{label}'
            ctrl_root = output_root / f'ctrl_{tag}'
            ctrl_root.mkdir(parents=True, exist_ok=True)
            write(ctrl_root / 'backend_state.json', {
                'adapter': '', 'tool_calling': True, 'external': True, 'api_base': api_base,
            })
            status['phase2'][variant] = {'state': 'running', 'output': str(run_root), 'updated_at': time.time()}
            flush()
            try:
                if not (run_root / 'summary.json').exists():
                    reuse = first_run_root if (first_run_root and first_run_root != run_root) else None
                    await skillopt_v21.run(
                        ctrl_root,
                        marker,
                        sources={'alfworld': source},
                        reuse_from=reuse,
                        variant=variant,
                        benchmarks=['alfworld'],
                        child_label=label,
                    )
                res = read(run_root / 'summary.json')
                if first_run_root is None:
                    first_run_root = run_root
                status['phase2'][variant] = {
                    'state': 'complete',
                    'output': str(run_root),
                    'selected_test_score': res.get('selected_test_score') if isinstance(res, dict) else None,
                    'updated_at': time.time(),
                }
                flush()
            except Exception as exc:
                err = f'{type(exc).__name__}: {exc}'
                errors[variant] = err
                status['phase2'][variant] = {'state': 'failed', 'error': err, 'updated_at': time.time()}
                flush()
                print(f'[alfworld_cloud:{variant}] failed: {err}', flush=True)
                traceback.print_exc()

    status['state'] = 'complete_with_errors' if errors else 'complete'
    summary = {
        'state': status['state'],
        'phase1': status['phase1'],
        'phase2': status['phase2'],
        'errors': errors,
        'updated_at': time.time(),
    }
    write(output_root / 'summary.json', summary)
    flush()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--api-base', type=str, default=DEFAULT_API_BASE)
    parser.add_argument('--phase1', nargs='*', default=list(PHASE1_ARMS))
    parser.add_argument('--phase2', nargs='*', default=list(PHASE2_VARIANTS))
    parser.add_argument('--reuse-source', type=Path, help='Completed no-skill training trajectory source')
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'suite.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    asyncio.run(run_suite(
        output_root=root,
        api_base=args.api_base,
        phase1_arms=tuple(args.phase1),
        phase2_variants=tuple(args.phase2),
        reuse_source=args.reuse_source,
    ))


if __name__ == '__main__':
    main()
