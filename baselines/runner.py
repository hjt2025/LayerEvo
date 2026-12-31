"""Unified CLI runner for isolated external skill baselines (WikiSkill, SkillOpt, Trace2Skill)."""

from __future__ import annotations

import os

if __name__ == '__main__':
    os.environ.setdefault('OFFICEQA_MAX_TOOL_TURNS', '40')

import argparse
import asyncio
import fcntl
import logging
from pathlib import Path
import random
from typing import Any

from baselines import skillopt, trace2skill, wikiskill
from baselines.common import (
    BENCHMARKS,
    CONTEXT_TOKENS,
    PRIMARY_METRIC,
    REPO_ROOT,
    BaselineBenchmark,
    BaselineInference,
    active_baselines_protocol,
    audit_method_budget,
    connect_vllm,
    default_vllm_base,
    file_sha256,
    json_text,
    token_count,
)
from layerevo.io import read_json, write_json

DEFAULT_BENCHMARK_ORDER = (
    'spreadsheetbench',
    'alfworld',
    'officeqa',
    'livemathematicianbench',
    'docvqa',
    'searchqa',
)
DEFAULT_METHODS = ('wikiskill', 'skillopt', 'trace2skill')
METHODS = {'wikiskill': wikiskill, 'skillopt': skillopt, 'trace2skill': trace2skill}

SEED = 42
INITIAL_VAL_SEED = 1420
TEST_SEED = 4200


def validate_manifest(path: Path, value: dict[str, Any]) -> None:
    if path.exists():
        existing = read_json(path)
        e_cmp = {k: v for k, v in existing.items() if k != 'runner_sha256'}
        v_cmp = {k: v for k, v in value.items() if k != 'runner_sha256'}
        if e_cmp != v_cmp:
            raise ValueError(f'Run protocol changed in {path}')
    write_json(path, value)


async def run_method(
    benchmark: BaselineBenchmark,
    model: BaselineInference,
    name: str,
    root: Path,
    initial_metrics: dict[str, Any],
    initial_val_dir: Path,
    smoke: bool,
    *,
    seed: int = SEED,
    initial_val_seed: int = INITIAL_VAL_SEED,
    test_seed: int = TEST_SEED,
) -> dict[str, Any]:
    method = METHODS[name]
    rounds = 1 if smoke else method.ROUNDS
    batch_size = (
        skillopt.BATCH_SIZE[benchmark.name]
        if name == 'skillopt'
        else len(benchmark.splits['train'])
    )
    manifest = {
        **benchmark.manifest,
        'method': name,
        'rounds': rounds,
        'seed': seed,
        'initial_val_seed': initial_val_seed,
        'test_seed': test_seed,
        'batch_size': batch_size,
        'optimizer_sha256': file_sha256(method.__file__),
        'runner_sha256': file_sha256(__file__),
        'selection': 'strict unrounded improvement on full validation main metric (Avg@8)',
        'test_policy': f'only the final validation-selected skill (Avg@8, seed={test_seed})',
        'test_used_for_selection': False,
        'rejection_feedback': 'binary rejection and train-based hypothesis only',
        'wiki_inference_access': False,
        **({'skillopt_prompt_budget': skillopt.PROMPT_BUDGET} if name == 'skillopt' else {}),
    }
    validate_manifest(root / 'manifest.json', manifest)
    if (root / 'summary.json').exists():
        existing = read_json(root / 'summary.json')
        if existing.get('state') == 'complete' and existing.get('test', {}).get('errors') == 0:
            return existing

    metric = PRIMARY_METRIC[benchmark.name]
    best_val = float(initial_metrics[metric])
    best_variant = 'initial_validation'
    best_val_summary_path = str(initial_val_dir / 'summary.json')
    incumbent = ''
    checkpoint = 0
    rejected: list[dict[str, Any]] = []
    wiki: dict[str, str] = {}
    stalled = 0
    records: list[dict[str, Any]] = []

    for epoch in range(1, rounds + 1):
        stage = root / f'round{epoch:02d}'
        ids = benchmark.splits['train']
        if name == 'skillopt':
            ids = random.Random(seed + epoch).sample(ids, min(len(ids), batch_size))

        write_json(root / 'status.json', {'stage': 'training_rollouts', 'round': epoch, 'total_rounds': rounds})
        train_rows, _train_summary, train_metrics = await benchmark.phase(
            stage / 'train',
            'train',
            incumbent,
            samples=1,
            seed=seed + epoch * 100,
            label=f'baseline-{name}-r{epoch:02d}-train',
            selected=ids,
        )
        views = benchmark.training_view(train_rows)

        write_json(root / 'status.json', {'stage': 'optimizer', 'round': epoch, 'total_rounds': rounds})
        if name == 'wikiskill':
            candidate, wiki = await wikiskill.propose(model, benchmark.contract, views, incumbent, wiki, stage)
        elif name == 'skillopt':
            candidate = await skillopt.propose(model, benchmark.contract, views, incumbent, rejected, stage, epoch)
        else:
            candidate = await trace2skill.propose(model, benchmark.contract, views, incumbent, rejected, stage, epoch)

        write_json(root / 'status.json', {'stage': 'validation', 'round': epoch, 'total_rounds': rounds})
        variants: list[tuple[str, str]] = [('proposal', candidate)]
        if name == 'skillopt' and epoch % 2 == 0:
            compressed = await skillopt.compress(model, benchmark.contract, candidate, stage)
            variants.append(('slow_compression', compressed))

        winner = incumbent
        accepted_variant: str | None = None
        accepted_summary_path: str | None = None
        before = best_val
        candidates: list[dict[str, Any]] = []
        val_seed = initial_val_seed + epoch * 10

        for label, skill in variants:
            if skill == winner:
                value = best_val
                val_metrics = None
                summary_path = best_val_summary_path
                reused_from = 'winner'
            elif skill == incumbent:
                value = before
                val_metrics = None
                summary_path = best_val_summary_path
                reused_from = 'incumbent'
            else:
                _val_rows, val_summary, val_metrics = await benchmark.phase(
                    stage / label,
                    'val',
                    skill,
                    samples=benchmark.val_samples,
                    seed=val_seed,
                    label=f'baseline-{name}-r{epoch:02d}-{label}',
                )
                value = float(val_summary[metric])
                summary_path = str((stage / label / 'summary.json').relative_to(root))
                reused_from = None
            entry: dict[str, Any] = {'variant': label, 'validation': value, 'summary_path': summary_path}
            if val_metrics is not None:
                entry['metrics'] = val_metrics
            if reused_from is not None:
                entry['reused_from'] = reused_from
            candidates.append(entry)
            if value > best_val:
                best_val = value
                winner = skill
                accepted_variant = label
                accepted_summary_path = summary_path

        accepted = accepted_variant is not None
        if accepted:
            incumbent = winner
            checkpoint = epoch
            best_variant = accepted_variant or 'proposal'
            best_val_summary_path = accepted_summary_path or best_val_summary_path
            stalled = 0
        else:
            stalled += 1

        if name == 'skillopt':
            edit = read_json(stage / 'edits.json')['payload']
            for trial in candidates:
                if trial['variant'] != accepted_variant:
                    reason = (
                        'Reconsider the edit scope using the following training-based diagnosis: '
                        + edit['diagnosis'][:600]
                    )
                    proposal = next(skill for label, skill in variants if label == trial['variant'])
                    if trial['variant'] == 'proposal' and 'edits' in edit:
                        proposal = json_text(edit['edits'])
                    rejected.append({
                        'variant': trial['variant'],
                        'proposal': proposal,
                        'gate': 'not selected',
                        'reason': reason,
                    })
            write_json(stage / 'rejected_buffer.json', rejected)

        record = {
            'round': epoch,
            'accepted': accepted,
            'accepted_variant': accepted_variant,
            'previous_best_val': before,
            'candidates': candidates,
            'best_val': best_val,
            'best_checkpoint': checkpoint,
            'train': train_metrics,
            'wiki_cards': len(wiki),
        }
        write_json(stage / 'decision.json', record)
        (stage / 'SKILL.md').write_text(incumbent, encoding='utf-8')
        records.append(record)

        if name == 'skillopt' and stalled >= skillopt.PATIENCE:
            break

    (root / 'SKILL.md').write_text(incumbent, encoding='utf-8')
    write_json(
        root / 'selection.json',
        {
            'round': checkpoint,
            'best_variant': best_variant,
            'best_val': best_val,
            'best_val_summary_path': best_val_summary_path,
            'primary_metric': metric,
            'skill': incumbent,
            'initial_validation': initial_metrics,
            'test_used_for_selection': False,
        },
    )
    write_json(root / 'status.json', {'stage': 'test_avg8', 'selected_round': checkpoint})

    _test_rows, test_summary, test_metrics = await benchmark.phase(
        root / 'test_avg8',
        'test',
        incumbent,
        samples=benchmark.test_samples,
        seed=test_seed,
        label=f'baseline-{name}-test-avg{benchmark.test_samples}',
    )
    budget = audit_method_budget(root, initial_val_dir)
    summary = {
        'state': 'complete',
        'protocol_name': active_baselines_protocol(),
        'benchmark': benchmark.name,
        'method': name,
        'seed': seed,
        'initial_val_seed': initial_val_seed,
        'test_seed': test_seed,
        'smoke': smoke,
        'context_tokens': CONTEXT_TOKENS,
        'sampling_clean': True,
        'omit_initial_skill': True,
        'test_used_for_selection': False,
        'val_samples': benchmark.val_samples,
        'test_samples': benchmark.test_samples,
        'primary_metric': metric,
        'initial_validation': initial_metrics,
        'best_val': best_val,
        'best_variant': best_variant,
        'best_checkpoint': checkpoint,
        'skill_chars': len(incumbent),
        'skill_tokens': token_count(incumbent) if incumbent else 0,
        'rounds': records,
        'test': test_metrics,
        'test_summary': test_summary,
        'budget': budget,
    }
    write_json(root / 'summary.json', summary)
    write_json(root / 'status.json', {'stage': 'complete', 'selected_round': checkpoint})
    return summary


def build_all_summary(output: Path) -> dict[str, Any]:
    """Aggregate all completed benchmark x method summaries present under output."""
    results: dict[str, dict[str, Any]] = {}
    complete_count = 0
    for bmk in BENCHMARKS:
        bmk_dir = output / bmk
        if not bmk_dir.is_dir():
            continue
        init_path = bmk_dir / 'initial_validation' / 'summary.json'
        init_val = read_json(init_path) if init_path.is_file() else None
        for method in DEFAULT_METHODS:
            sum_path = bmk_dir / method / 'summary.json'
            if not sum_path.is_file():
                continue
            s = read_json(sum_path)
            metric = PRIMARY_METRIC[bmk]
            results.setdefault(bmk, {})[method] = {
                'state': s.get('state'),
                'primary_metric': metric,
                'initial_val': s.get('initial_validation', {}).get(metric),
                'best_val': s.get('best_val'),
                'best_checkpoint': s.get('best_checkpoint'),
                'test_score': s.get('test', {}).get(metric),
                'test_accuracy': s.get('test', {}).get('accuracy'),
                'test_errors': s.get('test_summary', {}).get('errors'),
                'test_total': s.get('test_summary', {}).get('total'),
                'budget': s.get('budget'),
            }
            if s.get('state') == 'complete' and s.get('test_summary', {}).get('errors') == 0:
                complete_count += 1
        if init_val and bmk in results:
            results[bmk]['_initial_validation'] = {
                'primary_metric': PRIMARY_METRIC[bmk],
                'score': init_val.get(PRIMARY_METRIC[bmk]),
                'errors': init_val.get('errors'),
                'total': init_val.get('total'),
            }

    macro: dict[str, float | None] = {}
    for method in DEFAULT_METHODS:
        scores = [
            results[bmk][method]['test_score']
            for bmk in BENCHMARKS
            if bmk in results
            and method in results[bmk]
            and results[bmk][method].get('test_score') is not None
        ]
        macro[method] = (sum(scores) / len(scores)) if len(scores) == len(BENCHMARKS) else None

    payload = {
        'protocol_name': active_baselines_protocol(),
        'context_tokens': CONTEXT_TOKENS,
        'complete_runs': complete_count,
        'expected_runs': len(BENCHMARKS) * len(DEFAULT_METHODS),
        'macro_avg_6bmk': macro,
        'results': results,
    }
    write_json(output / 'all_summary.json', payload)
    return payload


async def _run_group(
    args: argparse.Namespace,
    benchmarks: list[str],
    vllm_base: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    output = args.output.resolve()
    client, resolved_base = connect_vllm(vllm_base)
    active: dict[str, str] = {}
    failures: dict[str, str] = {}
    results: dict[str, dict[str, Any]] = {}
    initial_tasks: dict[str, tuple[BaselineBenchmark, asyncio.Task[dict[str, Any]]]] = {}
    slots = asyncio.Semaphore(args.parallel_runs)

    async with client:
        model = BaselineInference(client, args.optimizer_concurrency, base_url=resolved_base)
        await model.preflight()

        def report(stage: str) -> None:
            status_file = output / (f'status_{args.node_tag}.json' if args.node_tag else 'status.json')
            write_json(status_file, {'stage': stage, 'benchmarks': benchmarks, 'active': active, 'failures': failures})

        async def run_initial(benchmark: BaselineBenchmark, location: Path) -> dict[str, Any]:
            validate_manifest(location / 'manifest.json', benchmark.manifest)
            _rows, init_summary, init_metrics = await benchmark.phase(
                location / 'initial_validation',
                'val',
                '',
                samples=benchmark.val_samples,
                seed=args.initial_val_seed,
                label=f'baseline-initial-val-avg{benchmark.val_samples}',
            )
            init_metrics[benchmark.metric] = float(init_summary[benchmark.metric])
            return init_metrics

        async def one(bmk_name: str, method_name: str) -> None:
            key = f'{bmk_name}/{method_name}'
            location = output / bmk_name
            async with slots:
                active[key] = 'initial_validation'
                report('running')
                try:
                    if bmk_name not in initial_tasks:
                        bmk = BaselineBenchmark(
                            bmk_name,
                            model,
                            limit=args.limit,
                            val_samples=args.val_samples,
                            test_samples=args.test_samples,
                            endpoints=[resolved_base],
                            adaptive=args.adaptive,
                        )
                        initial_tasks[bmk_name] = (bmk, asyncio.create_task(run_initial(bmk, location)))
                    bmk, init_task = initial_tasks[bmk_name]
                    initial_metrics = await init_task
                    active[key] = 'evolving'
                    report('running')
                    result = await run_method(
                        bmk,
                        model,
                        method_name,
                        location / method_name,
                        initial_metrics,
                        location / 'initial_validation',
                        args.limit is not None,
                        seed=args.seed,
                        initial_val_seed=args.initial_val_seed,
                        test_seed=args.test_seed,
                    )
                    results.setdefault(bmk_name, {})[method_name] = result
                except Exception as error:
                    failures[key] = f'{type(error).__name__}: {error}'
                    logging.exception('Experiment %s failed', key)
                finally:
                    active.pop(key, None)
                    report('running')

        await asyncio.gather(*(one(b, m) for b in benchmarks for m in args.methods))
        report('failed' if failures else 'complete')
    return results, failures


def run_with_optional_pool(args: argparse.Namespace) -> None:
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    queue_file = output / (f'queue_{args.node_tag}.json' if args.node_tag else 'queue.json')
    write_json(queue_file, {
        'protocol_name': active_baselines_protocol(),
        'benchmarks': args.benchmarks,
        'methods': args.methods,
        'limit': args.limit,
        'val_samples': args.val_samples,
        'test_samples': args.test_samples,
        'parallel_runs': args.parallel_runs,
        'optimizer_concurrency': args.optimizer_concurrency,
        'seed': args.seed,
        'initial_val_seed': args.initial_val_seed,
        'test_seed': args.test_seed,
        'context_tokens': CONTEXT_TOKENS,
    })

    if not args.manage_pool:
        vllm_base = args.vllm_base or default_vllm_base()
        _results, failures = asyncio.run(_run_group(args, args.benchmarks, vllm_base))
        build_all_summary(output)
        if failures:
            raise RuntimeError(f'{len(failures)} experiments failed: {failures}')
        return

    from layerevo.serving.vllm_pool import LocalVLLMPool

    text_bmks = [b for b in args.benchmarks if b != 'docvqa']
    mm_bmks = [b for b in args.benchmarks if b == 'docvqa']
    groups: list[tuple[list[str], bool, bool]] = []
    if text_bmks:
        need_tools = any(b in {'officeqa', 'alfworld'} for b in text_bmks)
        groups.append((text_bmks, need_tools, False))
    if mm_bmks:
        groups.append((mm_bmks, False, True))

    proxy_port = os.environ.get('LAYEREVO_LOCAL_VLLM_PROXY_PORT', '28102')
    pool_root = output / f'_local_vllm_pool_{proxy_port}'
    all_failures: dict[str, str] = {}
    active_pool: LocalVLLMPool | None = None
    try:
        for group_bmks, tool_calling, multimodal in groups:
            active_pool = LocalVLLMPool(
                pool_root,
                tool_calling=tool_calling,
                multimodal=multimodal,
                max_model_len=CONTEXT_TOKENS,
            )
            url = active_pool.ensure_sync(adapter=None)
            os.environ['LAYEREVO_VLLM_BASE'] = url
            _res, failures = asyncio.run(_run_group(args, group_bmks, url))
            all_failures.update(failures)
            build_all_summary(output)
    finally:
        if active_pool is not None and not args.keep_pool:
            active_pool.stop_sync()

    if all_failures:
        raise RuntimeError(f'{len(all_failures)} experiments failed: {all_failures}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmarks', default=','.join(DEFAULT_BENCHMARK_ORDER))
    parser.add_argument('--methods', default=','.join(DEFAULT_METHODS))
    parser.add_argument('--output', type=Path, default=REPO_ROOT / 'runs' / 'baselines')
    parser.add_argument('--vllm-base', default=None, help='Override LAYEREVO_VLLM_BASE')
    parser.add_argument('--optimizer-concurrency', type=int, default=64)
    parser.add_argument('--parallel-runs', type=int, default=1)
    parser.add_argument('--val-samples', type=int, default=8)
    parser.add_argument('--test-samples', type=int, default=8)
    parser.add_argument('--seed', type=int, default=SEED, help='Base random seed (default: 42).')
    parser.add_argument('--initial-val-seed', type=int, default=None)
    parser.add_argument('--test-seed', type=int, default=None)
    parser.add_argument('--limit', type=int, default=None, help='Smoke only: cap each split and run 1 round.')
    parser.add_argument('--adaptive', action='store_true', help='Enable adaptive rollout concurrency.')
    parser.add_argument('--manage-pool', action='store_true', help='Start/manage LocalVLLMPool automatically.')
    parser.add_argument('--keep-pool', action='store_true', help='Keep LocalVLLMPool running on exit.')
    parser.add_argument('--node-tag', default='', help='Optional tag for multi-node status/queue files.')
    args = parser.parse_args()

    if args.initial_val_seed is None:
        args.initial_val_seed = 1000 + args.seed * 10
    if args.test_seed is None:
        args.test_seed = args.seed * 100

    args.benchmarks = [x.strip() for x in args.benchmarks.split(',') if x.strip()]
    args.methods = [x.strip() for x in args.methods.split(',') if x.strip()]

    for values, allowed, label in [
        (args.benchmarks, BENCHMARKS, 'benchmarks'),
        (args.methods, DEFAULT_METHODS, 'methods'),
    ]:
        if not values or set(values) - set(allowed) or len(set(values)) != len(values):
            parser.error(f'Choose unique {label} from: {", ".join(allowed)}')
    for val, name in [
        (args.optimizer_concurrency, '--optimizer-concurrency'),
        (args.parallel_runs, '--parallel-runs'),
        (args.val_samples, '--val-samples'),
        (args.test_samples, '--test-samples'),
        (args.limit, '--limit'),
    ]:
        if val is not None and val < 1:
            parser.error(f'{name} must be positive')

    args.output.mkdir(parents=True, exist_ok=True)
    lock_handles = []
    try:
        for bmk in sorted(args.benchmarks):
            bmk_dir = args.output / bmk
            bmk_dir.mkdir(parents=True, exist_ok=True)
            fh = (bmk_dir / '.baseline.lock').open('a')
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            lock_handles.append(fh)
        run_with_optional_pool(args)
    finally:
        for fh in lock_handles:
            fh.close()


if __name__ == '__main__':
    main()
