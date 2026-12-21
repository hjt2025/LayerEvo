"""Validation-selected v5 controller (VERL V1 + vLLM + FlashAttention 2).

Key v5 upgrades over v4:
- Decoding: removes presence_penalty=2.0 (sets 0.0) and removes top_k=40 everywhere.
- Validation: avg@8 (8 samples per validation task) for every candidate evaluation.
- L2 gating: min_semantic=0.6 across all six benchmarks (no static fallback on dynamic tasks).
- L1 guards: repair_outline_coverage=True, l1_contract() + validate_against_contract,
  generalization policy, and tightened single-skill (1200 chars) / library (6000 chars) limits.
- RL executor: unified VERL V1 + vLLM + FlashAttention 2 (no HF/PEFT trainer),
  episode-equal normalization, and zero-advantage group filtering.
- Final selection: chooses the best avg@8 candidate across all non-no_skill tiers
  (RL, L1+L2 including C0 and J1..J3, and L1-only), breaking ties by RL > L1+L2 > L1,
  then earlier round, then stable node ID.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import fcntl
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import uuid

REPO = Path(__file__).resolve().parents[2]
MAX_CONTEXT_TOKENS = 49152
CONTEXT_RESERVE_TOKENS = 512
COUNTS = {
    'alfworld': [39, 18, 134],
    'spreadsheetbench': [80, 40, 280],
    'officeqa': [50, 24, 172],
    'docvqa': [107, 53, 374],
    'livemathematicianbench': [35, 17, 125],
    'searchqa': [400, 200, 1400],
}
SINGLE_TURN = {'docvqa', 'livemathematicianbench', 'searchqa'}
L2_TIMING_ENV = 'LAYEREVO_V5_L2_TIMING'
L1_IMPLEMENTATION_ENV = 'LAYEREVO_L1_IMPLEMENTATION'
TIER_PRIORITY = {'RL': 0, 'L1+L2': 1, 'L1': 2}
FORBIDDEN_TIERS = {'no_skill', 'baseline', 'raw'}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def specification(benchmark):
    if benchmark not in COUNTS:
        raise ValueError(f'Unknown benchmark: {benchmark}')
    splits = read(REPO / 'configs/v4/splits' / (benchmark + '.json'))
    groups = [splits[k] for k in ('train', 'val', 'test')]
    if [len(x) for x in groups] != COUNTS[benchmark]:
        raise ValueError('Unexpected split sizes')
    ids = [str(x) for group in groups for x in group]
    if len(ids) != len(set(ids)):
        raise ValueError('Splits overlap or contain duplicate IDs')
    l2_timing = os.environ.get(L2_TIMING_ENV, 'static' if benchmark in SINGLE_TURN else 'dynamic')
    if l2_timing not in {'static', 'dynamic'} or (benchmark in SINGLE_TURN and l2_timing == 'dynamic'):
        raise ValueError(f'Unsupported v5 L2 timing for {benchmark}: {l2_timing}')
    l1_implementation = os.environ.get(L1_IMPLEMENTATION_ENV, 'v5')
    if l1_implementation not in {'v5', 'v6', 'v6.1'}:
        raise ValueError(f'Unsupported L1 implementation: {l1_implementation}')
    return {
        'version': 'v5',
        'benchmark': benchmark,
        'splits': splits,
        'cold_start_rounds': 1,
        'joint_depth': 3,
        'rl_epochs': 3,
        'rollouts_per_train_task': 8,
        'val_samples': 8,
        'test_samples': 1,
        'seed': 42,
        'max_context_tokens': MAX_CONTEXT_TOKENS,
        'sampling': {
            'temperature': 1.0,
            'top_p': 1.0,
            'presence_penalty': 0.0,
            'top_k': None,
            'enable_thinking': False,
        },
        'l1': {
            'method': 'v5 unified contract-validated success-only isolated evolution',
            'repair_outline_coverage': True,
            'contract_validation': True,
            'generalization_policy': True,
            'max_skill_characters': 6000,
            'max_single_skill_characters': 1200,
            'max_skill_actions': 1,
            'success_only': True,
            **({'implementation': l1_implementation,
                'method': ('v6.1 epoch-level global outline with parallel per-section skill materialization'
                           if l1_implementation == 'v6.1'
                           else 'v6 domain-neutral reflection and capability-scoped skill edits'),
                'max_skill_characters': 8000} if l1_implementation in {'v6', 'v6.1'} else {}),
        },
        'l2': {
            'timing': l2_timing,
            'injection': 'initial' if l2_timing == 'static' else 'append_to_feedback',
            'selection': 'contrastive-compact-v28',
            'min_semantic': 0.6,
            'same_task_excluded': True,
            'static_fallback_allowed': False,
            'embedding_model': 'Qwen/Qwen3-Embedding-0.6B',
        },
        'rl': {
            'executor': 'verl_v1_vllm_fa2',
            'rollout_format': 'whole_trajectory',
            'hf_peft_forbidden': True,
            'attention_backend': 'flash_attention_2',
            'loss_aggregation': 'episode_equal',
            'filter_zero_advantage_groups': True,
            'freeze_l1_l2': True,
            'rollback': False,
            'epochs': 3,
            'learning_rate': 1e-6,
            'beta': 0.02,
            'lora_rank': 16,
            'lora_alpha': 32,
            'lora_target_modules': 'all-linear',
            'lora_exclude_modules': '.*visual.*',
        },
        'spreadsheet_prompt': {
            'official_template': 'PROMPT_NO_DF_RCT_FORMAT',
            'include_instruction_type': True,
            'max_context_tokens': MAX_CONTEXT_TOKENS,
            'max_completion_tokens': 4096,
        },
        'validation_metric': 'mean_anls' if benchmark == 'docvqa' else 'accuracy',
        'validation_aggregation': 'avg@8',
        'selection': (
            'unrounded avg@8 validation score across all non-no_skill candidates; '
            'ties prefer RL > L1+L2 > L1, then earlier round, then stable node ID'
        ),
    }


def score(summary, spec, split, samples=None):
    expected_samples = samples
    if expected_samples is None:
        expected_samples = spec['val_samples'] if split == 'val' else spec['test_samples']
    expected_total = len(spec['splits'][split]) * expected_samples
    if (summary.get('state') != 'complete'
            or summary.get('errors') != 0
            or summary.get('total') != expected_total):
        raise ValueError(
            f'Evaluation incomplete or contains infrastructure errors '
            f'(split={split}, expected_total={expected_total}, got={summary.get("total")}, '
            f'errors={summary.get("errors")})'
        )
    value = summary[spec['validation_metric']]
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not 0 <= value <= 1):
        raise ValueError('Metric must be finite and on the 0..1 scale')
    return float(value)


def validate_state(state, spec, *, rl=False, require_l2=True):
    train = set(spec['splits']['train'])
    skills = state.get('skills', '')
    if not skills.strip():
        raise ValueError('Nonempty L1 skill is mandatory; no_skill state is forbidden')
    max_chars = spec['l1']['max_skill_characters']
    if len(skills) > max_chars:
        raise ValueError(f'L1 skill exceeds v5 budget ({len(skills)} > {max_chars})')
    if not state.get('skill_memory_path'):
        raise ValueError('Training case bank path is mandatory')
    for key in ('l1_training_task_ids', 'bank_task_ids'):
        ids = state.get(key)
        if not ids or not set(ids) <= train:
            raise ValueError('Missing provenance or held-out task in ' + key)
    if rl:
        rl_ids = state.get('rl_training_task_ids')
        if not rl_ids or not set(rl_ids) <= train:
            raise ValueError('Missing provenance or held-out task in rl_training_task_ids')
    if require_l2:
        if state.get('l2_timing') != spec['l2']['timing']:
            raise ValueError('L2 timing mismatch; static fallback is forbidden')
        if state.get('embedding_model') != spec['l2']['embedding_model']:
            raise ValueError('Qwen3-Embedding-0.6B is mandatory')
        if state.get('l2_min_semantic') is not None and not math.isclose(
                float(state['l2_min_semantic']), float(spec['l2']['min_semantic']), rel_tol=0, abs_tol=1e-9):
            raise ValueError(f'L2 min_semantic must be {spec["l2"]["min_semantic"]}')
        digest_keys = ('skill_sha256', 'bank_sha256', 'index_sha256')
    else:
        digest_keys = ('skill_sha256', 'bank_sha256')
    for key in digest_keys:
        value = state.get(key, '')
        if len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError('Missing frozen asset digest: ' + key)
    if rl:
        no_update = (state.get('rl_no_effective_update') is True
                     and state.get('verl_boundary_step') is not None
                     and state.get('verl_export_receipt', {}).get('step') == state['verl_boundary_step'])
        if not state.get('adapter') and not no_update:
            raise ValueError('RL checkpoint must identify its adapter')
        if state.get('rl_executor') != spec['rl']['executor']:
            raise ValueError(f'RL must use {spec["rl"]["executor"]}; got {state.get("rl_executor")!r}')


def l1_only_state(state):
    """Strip runtime L2 bindings so evaluation runs pure L1 without case retrieval."""
    cleaned = deepcopy(state)
    cleaned['adapter'] = None
    cleaned['use_l2'] = False
    for key in (
        '_case_memory_file',
        '_case_memory_sha256',
        '_case_memory_dynamic',
        '_case_memory_index',
        '_case_memory_index_sha256',
        '_v4_frozen_index',
        '_v5_frozen_index',
        '_v4_actor_model',
        '_v5_actor_model',
    ):
        cleaned.pop(key, None)
    return cleaned


def choose_l1_l2(nodes):
    if not nodes:
        raise ValueError('No L1+L2 candidates to select from')
    for node in nodes:
        if node.get('tier', 'L1+L2') != 'L1+L2':
            raise ValueError('Intermediate L1+L2 selection accepts L1+L2 nodes only')
    return min(nodes, key=lambda n: (-n['val_score'], n['round'], n['id']))


def choose_final(nodes):
    """Select the final winner from all non-no_skill candidates.

    Highest unrounded avg@8 val_score wins.
    Ties strictly prefer RL > L1+L2 > L1, then earlier round, then stable node ID.
    """
    if not nodes:
        raise ValueError('No final candidates to select from')
    for node in nodes:
        tier = node.get('tier')
        if tier in FORBIDDEN_TIERS or tier not in TIER_PRIORITY:
            raise ValueError(f'Invalid or forbidden candidate tier for final selection: {tier!r}')
        if not node.get('state', {}).get('skills', '').strip():
            raise ValueError(f'Candidate {node.get("id")} has empty skills (no_skill is forbidden)')
    return min(
        nodes,
        key=lambda n: (-n['val_score'], TIER_PRIORITY[n['tier']], n['round'], n['id']),
    )


def successors(parent, child, depth):
    if depth == 3:
        return []
    continued = {'id': child['id'] + '-keep', 'source': child}
    if child['val_score'] < parent['val_score']:
        return [{'id': child['id'] + '-retry', 'source': parent}, continued]
    return [continued]


def run(root, spec, backend):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'v5.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pinned = root / 'specification.json'
        if pinned.exists() and read(pinned) != spec:
            raise ValueError('Changed v5 specification requires a fresh output root')
        write(pinned, spec)

        def call(operation, name, **payload):
            folder = root / name
            request = {
                'operation': operation,
                'benchmark': spec['benchmark'],
                'workdir': str(folder.resolve()),
                'protocol': deepcopy(spec),
                **deepcopy(payload),
            }
            folder.mkdir(parents=True, exist_ok=True)
            req_path, result_path = folder / 'request.json', folder / 'response.json'
            if req_path.exists() and read(req_path) != request:
                raise ValueError('Cached backend request differs: ' + name)
            write(req_path, request)
            if result_path.exists() and operation != 'preflight':
                return read(result_path)
            response = backend.execute(deepcopy(request))
            if operation in {'cold_start', 'evolve', 'rl_epoch'}:
                validate_state(response, spec, rl=operation == 'rl_epoch', require_l2=True)
            elif operation == 'evaluate':
                score(response, spec, payload['split'], samples=payload['samples'])
            elif operation == 'preflight':
                required = {
                    'ready': True,
                    'embedding_model': spec['l2']['embedding_model'],
                    'l2_timing': spec['l2']['timing'],
                    'l2_min_semantic': spec['l2']['min_semantic'],
                    'static_fallback_allowed': False,
                    'train_only_verified': True,
                    'rl_context_alignment_verified': True,
                    'rl_executor': spec['rl']['executor'],
                    'flash_attention_verified': True,
                    'episode_equal_loss_verified': True,
                    'zero_advantage_filtering_verified': True,
                    'sampling_clean_verified': True,
                    'l1_contract_guard_verified': True,
                }
                missing = [k for k, v in required.items() if response.get(k) != v]
                if missing:
                    raise ValueError(
                        'Backend v5 preflight failed on: ' + ', '.join(missing)
                    )
            if operation == 'rl_epoch':
                for key in ('skills', 'skill_sha256', 'bank_sha256', 'index_sha256', 'l2_timing'):
                    if response.get(key) != payload['frozen_l1_l2'].get(key):
                        raise ValueError('RL changed frozen L1/L2: ' + key)
            write(result_path, response)
            return response

        def evaluate(name, state, split, *, use_l2=True, samples=None):
            n_samples = samples
            if n_samples is None:
                n_samples = spec['val_samples'] if split == 'val' else spec['test_samples']
            eval_state = deepcopy(state) if use_l2 else l1_only_state(state)
            summary = call(
                'evaluate',
                name,
                state=eval_state,
                ids=spec['splits'][split],
                train_ids=spec['splits']['train'],
                split=split,
                samples=n_samples,
                use_l2=use_l2,
                learn=False,
                write_memory=False,
            )
            return score(summary, spec, split, samples=n_samples), summary

        candidate_tests = {}

        def report_candidate_test(candidate, directory):
            if spec['benchmark'] == 'alfworld':
                return
            location = directory + '/test'
            evaluate(location, candidate['state'], 'test', use_l2=candidate['use_l2'])
            candidate_tests[candidate['id']] = location

        def selected_test(candidate, name):
            location = candidate_tests.get(candidate['id'])
            output = root / name
            if location and not output.exists():
                # Keep the existing report path while reusing the same candidate's test receipts.
                output.parent.mkdir(parents=True, exist_ok=True)
                target = os.path.relpath(root / location, output.parent)
                output.symlink_to(target, target_is_directory=True)
            return evaluate(name, candidate['state'], 'test', use_l2=candidate['use_l2'])[1]

        call('preflight', 'preflight')
        train = spec['splits']['train']
        cold = call(
            'cold_start',
            'cold',
            train_ids=train,
            seed=spec['seed'],
            samples=spec['rollouts_per_train_task'],
            update_l1=True,
            use_l2=False,
            build_l2_from_train=True,
            initial_skills='',
            initial_adapter=None,
        )
        cold_l1_score, _ = evaluate('cold/val_l1', cold, 'val', use_l2=False)
        cold_l1_node = {
            'id': 'cold-l1',
            'tier': 'L1',
            'round': 0,
            'use_l2': False,
            'state': l1_only_state(cold),
            'val_score': cold_l1_score,
        }
        cold_score, _ = evaluate('cold/val', cold, 'val', use_l2=True)
        base = {
            'id': 'cold',
            'tier': 'L1+L2',
            'round': 0,
            'use_l2': True,
            'state': cold,
            'val_score': cold_score,
        }
        report_candidate_test(base, 'cold')

        frontier = [{'id': 'joint', 'source': base}]
        joint_candidates = []
        for depth in range(1, spec['joint_depth'] + 1):
            next_frontier = []

            def execute_branch(branch):
                parent = branch['source']
                node_id = branch['id'] + '-d' + str(depth)
                seed = int(
                    hashlib.sha256((str(spec['seed']) + node_id).encode()).hexdigest()[:8],
                    16,
                )
                state = call(
                    'evolve',
                    'nodes/' + node_id,
                    parent_state=parent['state'],
                    train_ids=train,
                    samples=spec['rollouts_per_train_task'],
                    seed=seed,
                    depth=depth,
                    update_l1=True,
                    update_l2=True,
                )
                value, _ = evaluate('nodes/' + node_id + '/val', state, 'val', use_l2=True)
                node = {
                    'id': node_id,
                    'tier': 'L1+L2',
                    'round': depth,
                    'use_l2': True,
                    'state': state,
                    'val_score': value,
                    'parent_id': parent['id'],
                    'seed': seed,
                }
                return node, successors(parent, node, depth)

            workers = min(len(frontier), getattr(backend, 'parallel_branch_workers', 1))
            if workers > 1:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    results = list(pool.map(execute_branch, frontier))
            else:
                results = [execute_branch(branch) for branch in frontier]
            for node, following in results:
                joint_candidates.append(node)
                next_frontier.extend(following)
                report_candidate_test(node, 'nodes/' + node['id'])
            frontier = next_frontier

        # Include C0 alongside J1..J3 so a stronger cold-start L1+L2 is never discarded.
        l1_l2_pool = [base] + joint_candidates
        selected_l1_l2 = choose_l1_l2(l1_l2_pool)
        write(root / 'selected_l1_l2.json', selected_l1_l2)

        l1_pool = [cold_l1_node]
        if selected_l1_l2['state']['skill_sha256'] != cold['skill_sha256']:
            sel_l1_score, _ = evaluate(
                'selected_l1_l2/val_l1_only', selected_l1_l2['state'], 'val', use_l2=False
            )
            l1_pool.append({
                'id': selected_l1_l2['id'] + '-l1',
                'tier': 'L1',
                'round': selected_l1_l2['round'],
                'use_l2': False,
                'state': l1_only_state(selected_l1_l2['state']),
                'val_score': sel_l1_score,
            })

        ablation_test = selected_test(selected_l1_l2, 'selected_l1_l2/test')
        if os.environ.get('LAYEREVO_STOP_AFTER_L1_L2') == '1':
            result = {
                'state': 'complete_l1_l2',
                'benchmark': spec['benchmark'],
                'test_used_for_selection': False,
                'selected_l1_l2': selected_l1_l2,
                'l1_l2_test': ablation_test,
                'cold': base,
                'joint_candidates': joint_candidates,
            }
            write(root / 'l1_l2_summary.json', result)
            return result
        if hasattr(backend, 'run_l2_ablation'):
            backend.run_l2_ablation(root, spec)

        current = selected_l1_l2['state']
        rl_nodes = []
        for epoch in range(1, spec['rl_epochs'] + 1):
            current = call(
                'rl_epoch',
                f'rl/epoch{epoch:02d}',
                parent_state=current,
                frozen_l1_l2=selected_l1_l2['state'],
                train_ids=train,
                epoch=epoch,
                seed=spec['seed'] + epoch,
                samples=spec['rollouts_per_train_task'],
                continue_optimizer=True,
                update_l1=False,
                update_l2=False,
            )
            for key in ('skills', 'skill_sha256', 'bank_sha256', 'index_sha256', 'l2_timing'):
                if current.get(key) != selected_l1_l2['state'].get(key):
                    raise ValueError('RL changed frozen L1/L2: ' + key)
            value, _ = evaluate(f'rl/epoch{epoch:02d}/val', current, 'val', use_l2=True)
            node = {
                'id': f'rl{epoch}',
                'tier': 'RL',
                'round': epoch,
                'use_l2': True,
                'state': current,
                'val_score': value,
            }
            rl_nodes.append(node)
            report_candidate_test(node, f'rl/epoch{epoch:02d}')

        best_rl = choose_final(rl_nodes)
        write(root / 'selected_rl.json', best_rl)

        all_candidates = rl_nodes + l1_l2_pool + l1_pool
        final_winner = choose_final(all_candidates)
        write(root / 'selected_final.json', final_winner)

        final_test = selected_test(final_winner, 'selected_final/test')
        summary = {
            'state': 'complete',
            'version': 'v5',
            'benchmark': spec['benchmark'],
            'val_samples': spec['val_samples'],
            'l2_min_semantic': spec['l2']['min_semantic'],
            'rl_executor': spec['rl']['executor'],
            'cold_l1': cold_l1_node,
            'cold_l1_l2': base,
            'joint_candidates': len(joint_candidates),
            'l1_candidates': len(l1_pool),
            'l1_l2_candidates': len(l1_l2_pool),
            'rl_candidates': rl_nodes,
            'selected_l1_l2': selected_l1_l2,
            'l1_l2_test': ablation_test,
            'selected_rl': best_rl,
            'selected_final': final_winner,
            'final_test': final_test,
            'test_used_for_selection': False,
        }
        if candidate_tests:
            summary['candidate_test_paths'] = candidate_tests
        write(root / 'summary.json', summary)
        return summary


def execution_specification(benchmark, root, requested_timing=None):
    path = Path(root) / 'specification.json'
    pinned = read(path) if path.is_file() else None
    if requested_timing is None and pinned is not None:
        requested_timing = pinned['l2']['timing']
    if requested_timing is not None:
        os.environ[L2_TIMING_ENV] = requested_timing
    spec = specification(benchmark)
    if pinned is not None and spec != pinned:
        raise ValueError('Changed v5 specification requires a fresh output root')
    return spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', choices=COUNTS, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--backend', help='module exposing synchronous execute(request)')
    parser.add_argument('--l2-timing', choices=('static', 'dynamic'))
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    spec = execution_specification(args.benchmark, args.output, args.l2_timing)
    if args.prepare_only:
        path = args.output / 'specification.json'
        write(path, spec)
        print('v5 protocol pinned (VERL + vLLM + FlashAttention 2); execution not started.')
        return
    if not args.backend:
        parser.error('--backend is required unless --prepare-only is set')
    run(args.output, spec, importlib.import_module(args.backend))


if __name__ == '__main__':
    main()
