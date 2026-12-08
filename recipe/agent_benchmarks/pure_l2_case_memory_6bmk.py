"""Pure L2-Episodic (case_memory only, skills="") 6-benchmark inference ablation
and post-SearchQA orchestrator.

Architecture (LayerEvo updated taxonomy):
- L1 (Static Semantic Layer): cross-task plain-text skills — DISABLED here (`skills=""`).
- L2 (Dynamic Episodic Memory Layer): dynamic `case_memory` retrieval
  reusing each benchmark's best existing case-memory experience bank.
- L3 (Parametric Consolidation Layer): 3-epoch GRPO RL queue after Pure-L2 finishes.

Pipeline when launched via `--after-searchqa`:
1. Wait for the currently running `SearchQA` GRPO E3 to write its `summary.json`
   (never interrupts SearchQA mid-epoch).
2. Cleanly stop `layerevo-post-l1-grpo-queue.service` so GPUs are exclusively owned.
3. Run Pure L2-Episodic inference (skills="") across all 6 benchmarks:
   ALFWorld -> LiveMathematicianBench -> DocVQA -> SearchQA -> OfficeQA 40r -> SpreadsheetBench.
4. Run the remaining 4 GRPO RL jobs (3 epochs each, from best L1):
   OfficeQA 40r -> LiveMathematicianBench -> DocVQA -> SpreadsheetBench.
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

from layerevo.evolution.case_memory import hybrid_search, render_cases
from recipe.agent_benchmarks import post_l1_grpo_queue as grpo_q
from recipe.agent_benchmarks.case_retrieval import (
    QUERY_INSTRUCTION,
    clipped,
    embed,
    prepare_lookup,
)
from recipe.agent_benchmarks.run_suite import read, write
from recipe.agent_benchmarks.skillopt_followups import RUNS
from recipe.math_evolution.dual_backend import DualBackend

DEFAULT_OUTPUT = RUNS / 'pure_l2_case_memory_6bmk_20261207'
DEFAULT_SEARCHQA_SUMMARY = RUNS / 'searchqa_best_l1_grpo3_20261205' / 'summary.json'
EMBEDDING_CACHE = RUNS / 'case_memory_setup_20261126' / 'embedding_cache'

ALFWORLD_MEMORY_PATH = (
    RUNS / 'alfworld_l1_catalog_guide_test_gate_v193_20261114'
    / 'L1' / 'epoch03' / 'guide' / 'experience_memory.json'
)

PURE_L2_BENCHMARKS = (
    'alfworld',
    'livemathematicianbench',
    'searchqa',
    'spreadsheetbench',
    'docvqa',
    'officeqa',
)

REMAINING_GRPO_BENCHMARKS = (
    'officeqa',
    'livemathematicianbench',
    'docvqa',
    'spreadsheetbench',
)

# Best existing case_memory (v2.7 / v2.7.1 / v2.8) runs per benchmark for bank reuse.
BEST_CASE_MEMORY_SOURCES = {
    'spreadsheetbench': {
        'run_name': 'spreadsheetbench_l1_v27_20261126',
        'epoch': 2,
    },
    'officeqa': {
        'run_name': 'officeqa_l1_v28_40rounds_20261129',
        'epoch': 1,
    },
    'docvqa': {
        'run_name': 'docvqa_l1_v271_relay_20261202',
        'epoch': 1,
    },
    'livemathematicianbench': {
        'run_name': 'livemathematicianbench_l1_v271_relay_20261202',
        'epoch': 3,
    },
    'searchqa': {
        'run_name': 'searchqa_l1_v28_relay_20261202',
        'epoch': 3,
    },
}

# Per-turn dynamic retrieval (v2.7.1) sources for multi-turn benchmarks.
DYNAMIC_CASE_MEMORY_SOURCES = {
    'spreadsheetbench': {
        'run_name': 'spreadsheetbench_l1_v271_20261127',
        'epoch': 3,
    },
    'officeqa': {
        'run_name': 'officeqa_l1_v271_40rounds_20261203',
        'epoch': 2,
    },
}


def _parse_benchmark_spec(spec: str) -> tuple[str, bool]:
    if spec.endswith(':dynamic'):
        return spec[:-len(':dynamic')], True
    return spec, False


def build_alfworld_cases(memory_path: Path, train_ids: list[str]) -> list[dict]:
    """Build ALFWorld case-memory entries from existing L1 experience_memory.json."""
    allowed = set(train_ids)
    records = read(memory_path)
    cases_by_id: dict[str, dict] = {}
    for record in records:
        task_id = record.get('source_task_id')
        if not task_id or task_id not in allowed:
            continue
        phase = Path(record['source_phase']).resolve()
        task_dir = phase / 'tasks' / task_id.replace(':', '_')
        obs_text = ''
        for sample_dir in sorted(task_dir.glob('sample*')) if task_dir.exists() else []:
            io_file = sample_dir / 'initial_observation.json'
            if io_file.exists():
                obs_text = read(io_file).get('observation', '')
                if obs_text:
                    break
        proc = record.get('successful_procedure') or record.get('procedure') or ''
        passed = bool(proc and 'observed_success' in str(proc) or record.get('successful_procedure'))
        abstract = {
            'applicability': record.get('applicability', ''),
            'task_pattern': record.get('task_pattern', ''),
            'successful_procedure': record.get('successful_procedure') if passed else None,
            'failure_lessons': record.get('failure_lessons', ''),
        }
        outcome = 'environment-verified success' if passed else 'failed attempt; not a verified repair'
        context = (
            f'Case {task_id}: {outcome}\n'
            f'Task: {clipped(obs_text or record.get("task_pattern", ""), 1200)}\n'
            f'Experience notes (model-generated; may be imperfect): '
            f'{clipped(json.dumps(abstract, ensure_ascii=False), 1400)}'
        )
        query_text = clipped(
            f'{obs_text}\n{record.get("applicability", "")}\n{record.get("task_pattern", "")}',
            2000,
        )
        case_id = f'{task_id}-{int(passed)}'
        cases_by_id[case_id] = {
            'case_id': case_id,
            'task_id': task_id,
            'passed': passed,
            'source_phase': str(phase),
            'sample': 1,
            'excerpted': False,
            'search_text': query_text,
            'query_text': query_text,
            'context': context,
            'applicability': str(record.get('applicability') or ''),
        }
    if not cases_by_id:
        raise ValueError(f'No ALFWorld training cases built from {memory_path}')
    return list(cases_by_id.values())


async def prepare_alfworld_case_memory(
    folder: Path, test_tasks: list, train_ids: list[str], *, dynamic: bool = False,
) -> dict:
    """Retrieve top-2 hybrid (cosine + BM25 RRF) cases for each ALFWorld test task."""
    from recipe.alfworld.official_session import OfficialSession
    from recipe.alfworld.text_baseline import public_observation

    folder.mkdir(parents=True, exist_ok=True)
    cases = build_alfworld_cases(ALFWORLD_MEMORY_PATH, train_ids)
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

    EMBEDDING_CACHE.mkdir(parents=True, exist_ok=True)
    doc_vecs = []
    for start in range(0, len(cases), 16):
        batch = cases[start:start + 16]
        paths = [
            EMBEDDING_CACHE / (hashlib.sha256(c['search_text'].encode()).hexdigest() + '.json')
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
        found = hybrid_search(queries[tid], q_vec, cases, doc_vecs, exclude_task=tid)
        lookup[tid] = render_cases(found)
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
        'fusion': 'BM25 + cosine, reciprocal rank fusion k=60',
        'seed_memory': str(ALFWORLD_MEMORY_PATH),
        'case_count': len(cases),
        'training_identities_only': True,
        'same_task_excluded': True,
    })
    digest = hashlib.sha256(out_file.read_bytes()).hexdigest()
    state = {
        'skills': '',
        'workflow': {},
        'adapter': None,
        'omit_initial_skill': False,
        '_case_memory_file': str(out_file),
        '_case_memory_sha256': digest,
    }
    if dynamic:
        idx_file = folder / 'case_memory_index.json'
        write(idx_file, {
            'cases': cases,
            'embeddings': doc_vecs,
            'queries': queries,
            'initial_lookup': str(out_file),
        })
        state['_case_memory_dynamic'] = True
        state['_case_memory_index'] = str(idx_file)
        state['_case_memory_index_sha256'] = hashlib.sha256(idx_file.read_bytes()).hexdigest()
    return state


def load_pure_l2_source(benchmark: str, runs_root: Path | None = None, *, dynamic: bool = False) -> dict:
    """Load the best existing case_memory bank for benchmark with skills strictly emptied."""
    base_runs = runs_root or RUNS
    if benchmark == 'alfworld':
        return {
            'benchmark': 'alfworld',
            'dynamic': dynamic,
            'run_name': 'alfworld_l1_catalog_guide_test_gate_v193_20261114',
            'epoch': 3,
            'memory_path': str(ALFWORLD_MEMORY_PATH),
            'policy': {'skills': '', 'workflow': {}, 'adapter': None, 'omit_initial_skill': False},
            'case_memory_policy': {
                'seed': str(ALFWORLD_MEMORY_PATH),
                'retrieval': 'cosine + BM25 RRF',
                'injection': 'per-model-call replacement; skill persistent' if dynamic else None,
                'top_k': 2,
            },
        }
    source_table = DYNAMIC_CASE_MEMORY_SOURCES if dynamic else BEST_CASE_MEMORY_SOURCES
    spec = source_table[benchmark]
    run_dir = base_runs / spec['run_name']
    ep = spec['epoch']
    input_data = read(run_dir / f'epoch{ep:02d}' / 'test' / 'input.json')
    orig_policy = input_data.get('policy', {})
    case_policy = read(run_dir / 'case_memory_policy.json')
    # Strictly zero out L1 static skills while preserving case_memory bank path!
    pure_l2_policy = {
        'skills': '',
        'skill_entries': [],
        'omit_initial_skill': True,
        'workflow': {},
        'adapter': None,
        'case_memory_bank_path': orig_policy.get('case_memory_bank_path') or orig_policy.get('skill_memory_path'),
    }
    return {
        'benchmark': benchmark,
        'dynamic': dynamic,
        'run_name': spec['run_name'],
        'run_dir': str(run_dir.resolve()),
        'epoch': ep,
        'policy': pure_l2_policy,
        'case_memory_policy': case_policy,
    }


async def run_pure_l2_benchmark(output_root: Path, benchmark_spec: str, *, api_base: str | None = None) -> dict:
    """Run Pure L2-Episodic (case_memory only, skills='') inference on benchmark's test split."""
    benchmark, dynamic = _parse_benchmark_spec(benchmark_spec)
    dir_name = f'{benchmark}_dynamic' if dynamic else benchmark
    bmk_dir = output_root / dir_name
    bmk_dir.mkdir(parents=True, exist_ok=True)
    summary_path = bmk_dir / 'summary.json'
    if summary_path.exists():
        existing = read(summary_path)
        if existing.get('state') == 'complete':
            return existing

    src = load_pure_l2_source(benchmark, dynamic=dynamic)
    assert src['policy']['skills'] == '', 'Pure L2 ablation must have empty L1 skills'
    write(bmk_dir / 'source_spec.json', src)

    if benchmark == 'officeqa':
        os.environ['OFFICEQA_MAX_TOOL_TURNS'] = '40'

    if api_base:
        os.environ['LAYEREVO_INFERENCE_BASE_URL'] = api_base
    else:
        backend = DualBackend(output_root, tool_calling=(benchmark in {'officeqa', 'docvqa'}))
        await backend.ensure(None)

    if benchmark == 'alfworld':
        from benchmarks.alfworld.task import load_benchmark_tasks
        from recipe.alfworld import arms as alf_arms

        train_tasks = load_benchmark_tasks('train')
        test_tasks = load_benchmark_tasks('test')
        eval_state = await prepare_alfworld_case_memory(
            bmk_dir / 'case_memory', test_tasks, [t.task_id for t in train_tasks], dynamic=dynamic,
        )
        test_summary = await alf_arms.sample(bmk_dir / 'test', 'test', eval_state, 1)
    else:
        run_dir = Path(src['run_dir'])
        splits = read(run_dir / 'splits.json')
        train_ids = list(splits['train'] + splits['val'])
        test_ids = list(splits['test'])
        eval_state = await grpo_q._prepare_case_state(
            bmk_dir / 'test', test_ids, dict(src['policy']), src, train_ids,
        )
        assert eval_state.get('skills', '') == '', 'L1 skills must remain empty after case lookup'
        if dynamic:
            assert eval_state.get('_case_memory_dynamic'), f'Expected dynamic retrieval for {benchmark_spec}'
        adapter_mod = grpo_q.ADAPTERS[benchmark]
        phase_kwargs = {'api_base': api_base} if (api_base and benchmark == 'spreadsheetbench') else {}
        label = f'pure-l2-dyn-{benchmark}' if dynamic else f'pure-l2-{benchmark}'
        test_summary = await adapter_mod.phase(
            bmk_dir / 'test', test_ids, eval_state, 1, label, **phase_kwargs,
        )

    result = {
        'state': 'complete',
        'benchmark': benchmark,
        'dynamic': dynamic,
        'ablation': 'pure_l2_case_memory_dynamic' if dynamic else 'pure_l2_case_memory_only',
        'l1_skills_empty': True,
        'source_run': src['run_name'],
        'source_epoch': src['epoch'],
        'test': test_summary,
        'updated_at': time.time(),
    }
    write(summary_path, result)
    return result


def stop_legacy_grpo_queue() -> None:
    """Stop and disable layerevo-post-l1-grpo-queue.service cleanly after SearchQA completes."""
    subprocess.run(
        ['systemctl', '--user', 'disable', '--now', 'layerevo-post-l1-grpo-queue.service'],
        check=False,
        capture_output=True,
        text=True,
    )


async def run_pipeline(
    output_root: Path = DEFAULT_OUTPUT,
    wait_searchqa_summary: Path | None = DEFAULT_SEARCHQA_SUMMARY,
    pure_l2_benchmarks: tuple[str, ...] = PURE_L2_BENCHMARKS,
    grpo_benchmarks: tuple[str, ...] = REMAINING_GRPO_BENCHMARKS,
    poll_seconds: float = 30.0,
    api_base: str | None = None,
) -> dict:
    output_root = output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    status = {
        'state': 'waiting_searchqa' if wait_searchqa_summary else 'running_pure_l2',
        'wait_searchqa_summary': str(wait_searchqa_summary) if wait_searchqa_summary else None,
        'pure_l2_benchmarks': list(pure_l2_benchmarks),
        'grpo_benchmarks': list(grpo_benchmarks),
        'pure_l2': {},
        'grpo': {},
        'updated_at': time.time(),
    }

    def flush() -> None:
        status['updated_at'] = time.time()
        write(output_root / 'status.json', status)

    flush()
    if wait_searchqa_summary is not None:
        await grpo_q._wait_markers_ready([wait_searchqa_summary], on_tick=flush, poll_seconds=poll_seconds)
        if grpo_benchmarks:
            stop_legacy_grpo_queue()
            await asyncio.sleep(5.0)

    # Phase A: Pure L2-Episodic (case_memory only, skills="") across all 6 benchmarks
    status['state'] = 'running_pure_l2'
    flush()
    pure_l2_errors = {}
    for bmk in pure_l2_benchmarks:
        status['pure_l2'][bmk] = {'state': 'running', 'updated_at': time.time()}
        flush()
        try:
            res = await run_pure_l2_benchmark(output_root, bmk, api_base=api_base) if api_base else await run_pure_l2_benchmark(output_root, bmk)
            status['pure_l2'][bmk] = {
                'state': 'complete',
                'source_run': res['source_run'],
                'test': res['test'],
                'updated_at': time.time(),
            }
            flush()
        except Exception as exc:
            err = f'{type(exc).__name__}: {exc}'
            pure_l2_errors[bmk] = err
            status['pure_l2'][bmk] = {'state': 'failed', 'error': err, 'updated_at': time.time()}
            flush()
            print(f'[pure_l2:{bmk}] failed; continuing: {err}', flush=True)
            traceback.print_exc()

    # Ensure inference vLLM replicas on both GPUs are stopped before Phase B GRPO starts.
    if grpo_benchmarks:
        if not api_base:
            await DualBackend(output_root).stop()
            await asyncio.sleep(5.0)

    # Phase B: Remaining 4 GRPO RL benchmarks (3 epochs each, from best L1)
    status['state'] = 'running_grpo'
    flush()
    grpo_errors = {}
    for bmk in grpo_benchmarks:
        try:
            await grpo_q.run_benchmark_rl(output_root, bmk, status['grpo'], flush)
        except Exception as exc:
            err = f'{type(exc).__name__}: {exc}'
            grpo_errors[bmk] = err
            status['grpo'].setdefault(bmk, {})
            status['grpo'][bmk].update(state='failed', error=err, updated_at=time.time())
            flush()
            print(f'[post_l2_grpo:{bmk}] failed; continuing: {err}', flush=True)
            traceback.print_exc()

    status['state'] = 'complete_with_errors' if (pure_l2_errors or grpo_errors) else 'complete'
    summary = {
        'state': status['state'],
        'pure_l2': status['pure_l2'],
        'pure_l2_errors': pure_l2_errors,
        'grpo': status['grpo'],
        'grpo_errors': grpo_errors,
        'updated_at': time.time(),
    }
    write(output_root / 'summary.json', summary)
    flush()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--wait-searchqa', type=Path, default=DEFAULT_SEARCHQA_SUMMARY)
    parser.add_argument('--no-wait', action='store_true')
    parser.add_argument('--pure-l2-benchmarks', nargs='+', default=list(PURE_L2_BENCHMARKS))
    parser.add_argument('--grpo-benchmarks', nargs='*', default=list(REMAINING_GRPO_BENCHMARKS))
    parser.add_argument('--api-base', type=str, default=None)
    parser.add_argument('--poll-seconds', type=float, default=30.0)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'pipeline.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    wait_path = None if args.no_wait else args.wait_searchqa
    asyncio.run(run_pipeline(
        output_root=root,
        wait_searchqa_summary=wait_path,
        pure_l2_benchmarks=tuple(args.pure_l2_benchmarks),
        grpo_benchmarks=tuple(args.grpo_benchmarks),
        poll_seconds=args.poll_seconds,
        api_base=args.api_base,
    ))


if __name__ == '__main__':
    main()
