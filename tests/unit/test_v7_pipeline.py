"""Unit tests for isolated LayerEvo v7 pipeline (wf_040 L2, zero test@1, Stage 5 L1+L3)."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
import pytest

from recipe.agent_benchmarks import case_retrieval, v7, v7_backend


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _make_sealed_state(spec: dict, tag: str, *, adapter: str | None = None, l2_timing: str | None = None) -> dict:
    skills = f'{{"id":"r001","title":"Rule {tag}","steps":["step 1"]}}'
    return {
        'skills': skills,
        'skill_entries': [{'id': 'r001', 'skill': {'title': f'Rule {tag}', 'steps': ['step 1']}}],
        'skill_memory_path': f'/tmp/fake_bank_{tag}.json',
        'skill_sha256': _sha(skills),
        'bank_sha256': _sha(f'bank-{tag}'),
        'index_sha256': _sha(f'index-{tag}'),
        'l1_training_task_ids': list(spec['splits']['train']),
        'bank_task_ids': list(spec['splits']['train']),
        'l2_timing': l2_timing or spec['l2']['timing'],
        'l2_selection_mode': spec['l2']['selection'],
        'l2_alpha': spec['l2']['alpha'],
        'l2_min_fused': spec['l2']['min_fused'],
        'l2_max_failed': spec['l2']['max_failed'],
        'embedding_model': spec['l2']['embedding_model'],
        'adapter': adapter,
    }


def _make_summary(spec: dict, split: str, samples: int, score_val: float) -> dict:
    total = len(spec['splits'][split]) * samples
    metric = spec['validation_metric']
    return {
        'state': 'complete',
        'errors': 0,
        'total': total,
        'passed': int(round(total * score_val)),
        'accuracy': score_val,
        metric: score_val,
    }


class MockV7Backend:
    """Deterministic in-memory backend recording every request for strict protocol assertions."""

    parallel_branch_workers = 1

    def __init__(self, spec: dict, val_scores: dict[str, float], test_scores: dict[str, float]):
        self.spec = spec
        self.val_scores = val_scores
        self.test_scores = test_scores
        self.requests: list[dict] = []

    def execute(self, request: dict) -> dict:
        self.requests.append(request)
        op = request['operation']
        workdir = Path(request['workdir'])
        rel_name = workdir.name

        if op == 'preflight':
            return {
                'ready': True,
                'version': 'v7',
                'embedding_model': self.spec['l2']['embedding_model'],
                'l2_timing': self.spec['l2']['timing'],
                'l2_selection_mode': self.spec['l2']['selection'],
                'l2_alpha': self.spec['l2']['alpha'],
                'l2_min_fused': self.spec['l2']['min_fused'],
                'l2_max_failed': self.spec['l2']['max_failed'],
                'no_test_at_1': True,
                'static_fallback_allowed': False,
                'train_only_verified': True,
                'rl_context_alignment_verified': True,
                'rl_executor': self.spec['rl']['executor'],
                'flash_attention_verified': True,
                'episode_equal_loss_verified': True,
                'zero_advantage_filtering_verified': True,
                'sampling_clean_verified': True,
                'l1_contract_guard_verified': True,
            }

        if op == 'cold_start':
            return _make_sealed_state(self.spec, 'cold')

        if op == 'evolve':
            return _make_sealed_state(self.spec, rel_name)

        if op == 'rl_epoch':
            ep = int(request['epoch'])
            rl_subdir = request.get('rl_subdir', 'rl')
            state = dict(request['frozen_l1_l2'])
            state.update(
                adapter=f'/tmp/mock_adapters/{rl_subdir}/epoch{ep:02d}',
                rl_no_effective_update=False,
                rl_executor=self.spec['rl']['executor'],
                rl_epoch=ep,
                rl_training_task_ids=list(request['train_ids']),
                verl_boundary_step=ep * 10,
                verl_export_receipt={'step': ep * 10, 'weights_sha256': _sha(f'{rl_subdir}-{ep}')},
            )
            return state

        if op == 'evaluate':
            split = request['split']
            samples = int(request['samples'])
            # Match by trailing relative path fragments
            wstr = str(workdir)
            table = self.val_scores if split == 'val' else self.test_scores
            score_val = None
            for key, val in table.items():
                if wstr.endswith('/' + key) or rel_name == key:
                    score_val = val
                    break
            if score_val is None:
                raise KeyError(f'No mock {split} score configured for {wstr}')
            return _make_summary(self.spec, split, samples, score_val)

        raise ValueError(f'Unexpected op: {op}')


def test_v7_specification_pins_wf_040_and_no_test_at_1():
    s_multi = v7.specification('alfworld')
    assert s_multi['version'] == 'v7'
    assert s_multi['no_test_at_1'] is True
    assert s_multi['val_samples'] == 8
    assert s_multi['test_samples'] == 8
    assert s_multi['l2']['timing'] == 'dynamic'
    assert s_multi['l2']['selection'] == 'weighted-fused-compact-v1'
    assert s_multi['l2']['policy_name'] == 'wf_040'
    assert s_multi['l2']['alpha'] == 0.6
    assert s_multi['l2']['min_fused'] == 0.40
    assert s_multi['l2']['max_failed'] == 1
    assert s_multi['rl']['train_batch_size'] == 13
    assert s_multi['rl']['learning_rate'] == 2.0e-5

    s_single = v7.specification('livemathematicianbench')
    assert s_single['l2']['timing'] == 'static'
    assert s_single['rl']['train_batch_size'] == 5
    assert s_single['rl']['learning_rate'] == 1.5e-5


def test_v7_score_forbids_test_at_1():
    spec = v7.specification('alfworld')
    fake_t1 = _make_summary(spec, 'test', 1, 0.5)
    with pytest.raises(ValueError, match='forbids'):
        v7.score(fake_t1, spec, 'test', samples=1)


def test_prepare_lookup_weighted_fusion_wf_040_and_dynamic_turn(tmp_path, monkeypatch):
    train_phase = tmp_path / 'epoch01' / 'train'
    train_phase.mkdir(parents=True)
    sample_rows = [
        {
            'task_id': 't1', 'sample': 1, 'passed': True,
            'initial_observation': 'heat apple in microwave',
            'steps': [{'action': 'heat apple', 'observation': 'apple heated'}],
        },
        {
            'task_id': 't2', 'sample': 1, 'passed': False,
            'initial_observation': 'heat mug in microwave',
            'steps': [{'action': 'open fridge', 'observation': 'wrong appliance'}],
        },
        {
            'task_id': 't3', 'sample': 1, 'passed': True,
            'initial_observation': 'cool tomato in fridge',
            'steps': [{'action': 'cool tomato', 'observation': 'tomato cooled'}],
        },
        {
            'task_id': 't4', 'sample': 1, 'passed': True,
            'initial_observation': 'unrelated quantum chemistry calculation',
            'steps': [{'action': 'solve', 'observation': 'done'}],
        },
    ]
    (train_phase / 'sample01.json').write_text(json.dumps(sample_rows))
    bank = [
        {
            'source_task_id': 't1', 'source_phase': str(train_phase),
            'applicability': 'heating fruit',
            'successful_procedure': {'steps': ['take apple', 'heat in microwave'], 'completion': 'done'},
            'other_reflection': {'observed_problems': []},
        },
        {
            'source_task_id': 't2', 'source_phase': str(train_phase),
            'applicability': 'heating mug',
            'successful_procedure': None,
            'other_reflection': {'observed_problems': ['opened fridge instead of microwave']},
        },
        {
            'source_task_id': 't3', 'source_phase': str(train_phase),
            'applicability': 'cooling produce',
            'successful_procedure': {'steps': ['take tomato', 'cool in fridge'], 'completion': 'done'},
            'other_reflection': {'observed_problems': []},
        },
        {
            'source_task_id': 't4', 'source_phase': str(train_phase),
            'applicability': 'chemistry',
            'successful_procedure': {'steps': ['compute'], 'completion': 'done'},
            'other_reflection': {'observed_problems': []},
        },
    ]
    bank_path = tmp_path / 'bank.json'
    bank_path.write_text(json.dumps(bank))
    seed_path = tmp_path / 'empty_seed.json'
    seed_path.write_text('[]')

    def fake_embed(texts, **kwargs):
        vecs = []
        for txt in texts:
            low = txt.lower()
            if 'cool' in low or 'tomato' in low:
                vecs.append([0.0, 1.0, 0.0, 0.0])
            elif 'heat' in low or 'microwave' in low:
                vecs.append([1.0, 0.0, 0.0, 0.0])
            elif 'zebra' in low:
                vecs.append([0.0, 0.0, 0.0, 1.0])
            else:
                vecs.append([0.0, 0.0, 1.0, 0.0])
        return vecs

    monkeypatch.setattr(case_retrieval, 'embed', fake_embed)

    queries = {'q_heat': 'heat apple in microwave', 'q_unrelated': 'completely orthogonal zebra topic'}
    aug = asyncio.run(
        case_retrieval.prepare_lookup(
            tmp_path / 'ret',
            list(queries),
            {'skill_memory_path': str(bank_path)},
            seed_path,
            ['t1', 't2', 't3', 't4'],
            lambda tid: queries[tid],
            tmp_path / 'emb_cache',
            dynamic=True,
            weighted_fusion=True,
            alpha=0.6,
            min_fused=0.40,
            max_failed=1,
        )
    )
    ctx_payload = json.loads(Path(aug['_case_memory_file']).read_text())
    assert ctx_payload['selection_mode'] == 'weighted-fused-compact-v1'
    assert ctx_payload['alpha'] == 0.6
    assert ctx_payload['min_fused'] == 0.40
    assert ctx_payload['max_failed'] == 1

    # q_heat matches t1 (success) and t2 (failure pitfall), fused >= 0.40
    heat_audit = ctx_payload['audit']['q_heat']
    assert len(heat_audit) == 2
    assert all(row['fused_score'] >= 0.40 for row in heat_audit)
    assert sum(not row['passed'] for row in heat_audit) <= 1
    # Unrelated query with low cos and 0 bm25 abstains completely under wf_040 (fused < 0.40)
    assert ctx_payload['audit']['q_unrelated'] == []
    assert ctx_payload['lookup']['q_unrelated'] == ''

    # Dynamic turn 1 and turn 2 retrieval work end-to-end with wf_040 index
    turn1 = case_retrieval.retrieve_turn(
        aug['_case_memory_index'],
        'q_heat',
        [{'role': 'user', 'content': queries['q_heat']}],
        tmp_path / 'dyn_audit',
        aug['_case_memory_index_sha256'],
    )
    assert len(turn1['case_ids']) == 2
    turn2 = case_retrieval.retrieve_turn(
        aug['_case_memory_index'],
        'q_heat',
        [
            {'role': 'user', 'content': queries['q_heat']},
            {'role': 'assistant', 'content': 'go to fridge'},
            {'role': 'tool', 'content': 'need to cool tomato in fridge'},
        ],
        tmp_path / 'dyn_audit',
        aug['_case_memory_index_sha256'],
    )
    assert len(turn2['case_ids']) <= 2
    assert 't3-1' in turn2['case_ids']


def test_v7_end_to_end_multiturn_with_stage5_l1_l3_and_zero_test_at_1(tmp_path):
    spec = v7.specification('alfworld')
    val_scores = {
        'cold/val_l1': 0.45,
        'cold/val': 0.50,
        'nodes/joint-d1/val': 0.52,
        'nodes/joint-d1-keep-d2/val': 0.54,
        'nodes/joint-d1-keep-d2-keep-d3/val': 0.53,  # triggers nothing at depth 3; d2 wins
        'val_pre_rl/raw': 0.42,
        'val_pre_rl/l1_only': 0.48,
        'val_pre_rl/l1_l2_static': 0.56,  # beats dynamic (0.54) -> wins Pre-RL & sets l2_only timing=static
        'val_pre_rl/l1_l2_static_top2': 0.55,
        'val_pre_rl/l1_l2_dynamic_top2': 0.53,
        'val_pre_rl/l2_only': 0.49,
        'rl/epoch01/val': 0.58,
        'rl/epoch02/val': 0.62,  # best_rl & selected_final
        'rl/epoch03/val': 0.60,
        # Stage 5 L1+L3 ablation Val@8
        'l1_only_rl/rl/epoch01/val': 0.50,
        'l1_only_rl/rl/epoch02/val': 0.53,  # best L1+L3 RL
        'l1_only_rl/rl/epoch03/val': 0.51,
    }
    test_scores = {
        'test_avg8/raw': 0.47,
        'test_avg8/l1_only': 0.49,
        'test_avg8/l2_only': 0.50,
        'test_avg8/l1_l2_dynamic': 0.54,
        'test_avg8/l1_l2_static': 0.56,
        'test_avg8/l1_l2_static_top2': 0.55,
        'test_avg8/l1_l2_dynamic_top2': 0.53,
        'test_avg8/final': 0.61,
        'test_avg8/best_rl_no_l1_l2': 0.52,
        'l1_only_rl/test_avg8/best_rl': 0.55,
    }
    backend = MockV7Backend(spec, val_scores, test_scores)
    out = tmp_path / 'alfworld'
    summary = v7.run(out, spec, backend, run_l1_l3_ablation_stage5=True)

    # 1. ZERO test@1 calls anywhere
    eval_reqs = [r for r in backend.requests if r['operation'] == 'evaluate']
    assert eval_reqs
    assert all(r['samples'] == 8 for r in eval_reqs)
    test_reqs = [r for r in eval_reqs if r['split'] == 'test']
    assert all(r['samples'] == 8 for r in test_reqs)

    # 2. Pre-RL selection picked l1_l2_static (5 arms for multi-turn) and l2_only inherited static
    assert set(summary['pre_rl_val_avg8']) == {
        'raw', 'l1_only', 'l2_only', 'l1_l2_static', 'l1_l2_dynamic', 'l1_l2_static_top2', 'l1_l2_dynamic_top2'
    }
    assert summary['selected_pre_rl_arm'] == 'l1_l2_static'
    assert summary['l2_only_timing'] == 'static'

    # 3. Main RL trained 3 epochs with l2_timing='static'
    main_rl_reqs = [r for r in backend.requests if r['operation'] == 'rl_epoch' and r['rl_subdir'] == 'rl']
    assert len(main_rl_reqs) == 3
    assert all(r['arm_cfg']['l2_timing'] == 'static' for r in main_rl_reqs)

    # 4. Stage 5 Test Avg@8 + Internalization
    assert summary['selected_final']['id'] == 'rl2'
    assert summary['test_avg8']['final'] == 0.61
    assert summary['test_avg8']['best_rl_with_context'] == 0.61
    assert summary['test_avg8']['best_rl_no_l1_l2'] == 0.52
    assert summary['test_avg8']['internalization_delta_vs_raw'] == pytest.approx(0.05)

    # 5. Stage 5 L1+L3 ablation ran isolated 3-epoch RL with L2 strictly OFF
    l1_rl_reqs = [r for r in backend.requests if r['operation'] == 'rl_epoch' and r['rl_subdir'] == 'l1_only_rl/rl']
    assert len(l1_rl_reqs) == 3
    assert all(r['arm_cfg']['use_l1'] is True and r['arm_cfg']['use_l2'] is False and r['arm_cfg']['l2_timing'] == 'off' for r in l1_rl_reqs)
    assert summary['l1_only_rl']['reused_from_main_rl'] is False
    assert summary['l1_only_rl']['best_rl']['id'] == 'rl2'
    assert summary['test_avg8']['l1_only_rl_best'] == 0.55
    assert summary['test_avg8']['l1_only_rl_final'] == 0.55

    # 6. Resumable / idempotent re-run makes zero non-preflight backend calls
    before = len(backend.requests)
    summary2 = v7.run(out, spec, backend, run_l1_l3_ablation_stage5=True)
    new_ops = [r['operation'] for r in backend.requests[before:]]
    assert new_ops == ['preflight']
    assert summary2['test_avg8']['final'] == summary['test_avg8']['final']


def test_v7_single_turn_reuses_main_rl_for_stage5_l1_l3_when_l1_only_wins(tmp_path):
    spec = v7.specification('livemathematicianbench')
    val_scores = {
        'cold/val_l1': 0.40,
        'cold/val': 0.41,
        'nodes/joint-d1/val': 0.45,
        'nodes/joint-d1-keep-d2/val': 0.44,  # < parent -> spawns retry + keep at d3
        'nodes/joint-d1-keep-d2-retry-d3/val': 0.43,
        'nodes/joint-d1-keep-d2-keep-d3/val': 0.42,
        'val_pre_rl/raw': 0.30,
        'val_pre_rl/l1_only': 0.50,  # beats l1_l2_static (0.45)!
        'val_pre_rl/l1_l2_static_top2': 0.44,
        'val_pre_rl/l2_only': 0.35,
        'rl/epoch01/val': 0.55,
        'rl/epoch02/val': 0.60,
        'rl/epoch03/val': 0.58,
    }
    test_scores = {
        'test_avg8/raw': 0.30,
        'test_avg8/l1_only': 0.48,
        'test_avg8/l2_only': 0.34,
        'test_avg8/l1_l2_static': 0.44,
        'test_avg8/l1_l2_static_top2': 0.43,
        'test_avg8/final': 0.59,
        'test_avg8/best_rl_no_l1_l2': 0.36,
    }
    backend = MockV7Backend(spec, val_scores, test_scores)
    out = tmp_path / 'livemathematicianbench'
    summary = v7.run(out, spec, backend, run_l1_l3_ablation_stage5=True)

    # Single-turn has exact 4 Pre-RL arms
    assert set(summary['pre_rl_val_avg8']) == {'raw', 'l1_only', 'l2_only', 'l1_l2_static', 'l1_l2_static_top2'}
    assert summary['selected_pre_rl_arm'] == 'l1_only'

    # Only 3 total RL epochs ran (Stage 5 L1+L3 reused Stage 3 with zero duplicate RL!)
    rl_reqs = [r for r in backend.requests if r['operation'] == 'rl_epoch']
    assert len(rl_reqs) == 3
    assert summary['l1_only_rl']['reused_from_main_rl'] is True
    assert summary['test_avg8']['l1_only_rl_best'] == 0.59
    assert summary['test_avg8']['l1_only_rl_final'] == 0.59

    # Aggregate summary works cleanly
    agg = v7_backend.aggregate_all_summaries(tmp_path)
    assert agg['completed_count'] == 1
    assert agg['macro_avg_final'] == pytest.approx(0.59)
    assert agg['macro_avg_l1_only_rl_final'] == pytest.approx(0.59)


def test_v7_backend_evaluate_guards_stale_lora_cache(tmp_path):
    spec = v7.specification('alfworld')
    workdir = tmp_path / 'stale_eval'
    workdir.mkdir(parents=True)
    (workdir / 'summary.json').write_text(json.dumps(_make_summary(spec, 'test', 8, 0.47)))
    (workdir / 'input.json').write_text(json.dumps({'policy': {'_v5_actor_model': 'qwen35-raw'}}))
    req = {
        'benchmark': 'alfworld',
        'workdir': str(workdir),
        'split': 'test',
        'ids': spec['splits']['test'],
        'samples': 8,
        'learn': False,
        'write_memory': False,
        'use_l1': False,
        'use_l2': False,
        'state': v7.raw_state(adapter='/tmp/fake_lora'),
    }
    with pytest.raises(RuntimeError, match='Stale LoRA-routing cache'):
        asyncio.run(v7_backend.evaluate(req, publish_status=False))



def test_v7_validate_state_allows_wf_top2_and_wf_040_only():
    spec = v7.specification('livemathematicianbench')
    st_040 = _make_sealed_state(spec, 'n040')
    st_040['l2_min_fused'] = 0.40
    v7.validate_state(st_040, spec, require_l1=True, require_l2=True)

    st_000 = _make_sealed_state(spec, 'n000')
    st_000['l2_min_fused'] = 0.0
    v7.validate_state(st_000, spec, require_l1=True, require_l2=True)

    st_bad = _make_sealed_state(spec, 'nbad')
    st_bad['l2_min_fused'] = 0.25
    with pytest.raises(ValueError, match='L2 min_fused must be in'):
        v7.validate_state(st_bad, spec, require_l1=True, require_l2=True)


def _make_minimal_bank(tmp_path: Path, task_ids: list[str]) -> Path:
    train_phase = tmp_path / 'epoch01' / 'train'
    train_phase.mkdir(parents=True, exist_ok=True)
    samples = []
    bank = []
    for idx, tid in enumerate(task_ids):
        samples.append({
            'task_id': tid,
            'sample': 1,
            'passed': True,
            'initial_observation': f'Prove inequality {idx}: x^2 >= 0',
            'steps': [{'action': f'Step {idx}: Since x is real, x^2 >= 0.', 'observation': 'correct'}],
        })
        bank.append({
            'source_task_id': tid,
            'source_phase': str(train_phase),
            'applicability': f'inequality proof {idx}',
            'successful_procedure': {'steps': [f'use nonnegativity of squares {idx}'], 'completion': 'done'},
            'other_reflection': {'observed_problems': []},
        })
    (train_phase / 'sample01.json').write_text(json.dumps(samples))
    bank_path = tmp_path / 'bank.json'
    bank_path.write_text(json.dumps(bank))
    return bank_path


def test_v7_augment_allows_wf_top2_on_frozen_wf_040_index(tmp_path, monkeypatch):
    spec = v7.specification('livemathematicianbench')
    monkeypatch.setattr(v7_backend, 'active_run_root', lambda: tmp_path / 'run_root')
    tids3 = spec['splits']['train'][:3]
    val0 = spec['splits']['val'][0]
    bank_path = _make_minimal_bank(tmp_path, tids3)

    def fake_embed(texts, **kwargs):
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    from recipe.agent_benchmarks import case_retrieval
    monkeypatch.setattr(case_retrieval, 'embed', fake_embed)

    st = _make_sealed_state(spec, 'sealed')
    st['skill_memory_path'] = str(bank_path)
    st['bank_task_ids'] = tids3
    st['bank_sha256'] = v7_backend.digest(bank_path)

    # First build a frozen wf_040 index (min_fused=0.40)
    val_040, frozen_040 = asyncio.run(
        v7_backend.augment(tmp_path / 'init040', 'livemathematicianbench', tids3, st, l2_timing='static', l2_min_fused=0.40)
    )
    assert frozen_040['min_fused'] == 0.40
    frozen_path = tmp_path / 'frozen_case_index.json'
    frozen_path.write_text(json.dumps(frozen_040))
    st['_v7_frozen_index'] = str(frozen_path)
    st['index_sha256'] = v7_backend.digest(frozen_path)

    # Run augment() with l2_min_fused=0.0 against the frozen 0.40 index -> MUST succeed!
    st_top2 = v7.arm_state_from_base(
        st,
        {'tier': 'L1+L2', 'use_l1': True, 'use_l2': True, 'l2_timing': 'static', 'l2_min_fused': 0.0},
    )
    val_000, frozen_000 = asyncio.run(
        v7_backend.augment(tmp_path / 'eval000', 'livemathematicianbench', [val0], st_top2, l2_timing='static')
    )
    assert val_000['l2_min_fused'] == 0.0
    assert frozen_000['min_fused'] == 0.0
    idx_on_disk = json.loads(Path(val_000['_case_memory_index']).read_text())
    assert idx_on_disk['min_fused'] == 0.0

    # Tampering immutable field in frozen_case_index.json must still raise ValueError
    tampered = dict(frozen_040)
    tampered['alpha'] = 0.99
    frozen_path.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match='Runtime retrieval changed the frozen train-only case index'):
        asyncio.run(
            v7_backend.augment(tmp_path / 'eval_tampered', 'livemathematicianbench', [val0], st_top2, l2_timing='static')
        )


def test_v7_prepare_verl_rl_job_propagates_and_guards_l2_min_fused(tmp_path, monkeypatch):
    spec = v7.specification('livemathematicianbench')
    monkeypatch.setattr(v7_backend, 'active_run_root', lambda: tmp_path / 'run_root')
    tids = spec['splits']['train'][:5]
    test_ids = spec['splits']['test'][:2]
    bank_path = _make_minimal_bank(tmp_path, tids[:3])

    def fake_embed(texts, **kwargs):
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    from recipe.agent_benchmarks import case_retrieval
    monkeypatch.setattr(case_retrieval, 'embed', fake_embed)
    from recipe.verl import v5_prepare
    monkeypatch.setattr(v5_prepare, 'prepare_v5', lambda cfg_path, job_dir: {'config': str(cfg_path), 'planned_updates': 3})

    st = _make_sealed_state(spec, 'sealed')
    st['skill_memory_path'] = str(bank_path)
    st['bank_task_ids'] = tids[:3]
    st['bank_sha256'] = v7_backend.digest(bank_path)
    st_top2 = v7.arm_state_from_base(
        st,
        {'tier': 'L1+L2', 'use_l1': True, 'use_l2': True, 'l2_timing': 'static', 'l2_min_fused': 0.0},
    )

    job_dir = tmp_path / 'verl_job'
    v7_backend.prepare_verl_rl_job(
        job_dir, 'livemathematicianbench', tids, test_ids, st_top2, epoch=1, l2_timing='static'
    )
    cfg = json.loads((job_dir / 'config.json').read_text())
    assert cfg['environment_config']['l2_min_fused'] == 0.0

    # Resume guard: switching min_fused to 0.40 on an existing checkpoint directory must raise ValueError
    (job_dir / 'checkpoints' / 'global_step_1').mkdir(parents=True)
    st_040 = v7.arm_state_from_base(
        st,
        {'tier': 'L1+L2', 'use_l1': True, 'use_l2': True, 'l2_timing': 'static', 'l2_min_fused': 0.40},
    )
    with pytest.raises(ValueError, match='different L2 min_fused'):
        v7_backend.prepare_verl_rl_job(
            job_dir, 'livemathematicianbench', tids, test_ids, st_040, epoch=2, l2_timing='static'
        )


def test_v5_phase_resolve_actor_model_forces_qwen35_4b_with_adapter():
    from recipe.agent_benchmarks import v5_phase
    assert v5_phase.resolve_actor_model({'adapter': '/tmp/fake_lora'}) == 'qwen3.5-4b'
    with pytest.raises(ValueError, match='qwen35-raw'):
        v5_phase.resolve_actor_model({'adapter': '/tmp/fake_lora', '_v5_actor_model': 'qwen35-raw'})


def test_v7_wf_top2_flip_trains_rl_with_min_fused_zero_and_l2_only_inherits(tmp_path):
    spec = v7.specification('livemathematicianbench')
    val_scores = {
        'cold/val_l1': 0.35,
        'cold/val': 0.40,
        'nodes/joint-d1/val': 0.42,
        'nodes/joint-d1-keep-d2/val': 0.43,
        'nodes/joint-d1-keep-d2-keep-d3/val': 0.41,
        'val_pre_rl/raw': 0.30,
        'val_pre_rl/l1_only': 0.38,
        'val_pre_rl/l1_l2_static_top2': 0.51,  # STRICTLY beats wf_040 (0.43)!
        'val_pre_rl/l2_only_top2': 0.46,       # l2_only inherits min_fused=0.0 into l2_only_top2
        'rl/epoch01/val': 0.54,
        'rl/epoch02/val': 0.57,
        'rl/epoch03/val': 0.55,
    }
    test_scores = {
        'test_avg8/raw': 0.30,
        'test_avg8/l1_only': 0.37,
        'test_avg8/l1_l2_static': 0.40,
        'test_avg8/l1_l2_static_top2': 0.48,
        'test_avg8/l2_only_top2': 0.43,
        'test_avg8/final': 0.55,
        'test_avg8/best_rl_no_l1_l2': 0.34,
    }
    backend = MockV7Backend(spec, val_scores, test_scores)
    out = tmp_path / 'livemathematicianbench'
    summary = v7.run(out, spec, backend, run_l1_l3_ablation_stage5=False)
    assert summary['selected_pre_rl_arm'] == 'l1_l2_static_top2'
    assert summary['selected_pre_rl_min_fused'] == 0.0
    assert summary['l2_only_min_fused'] == 0.0
    rl_reqs = [r for r in backend.requests if r['operation'] == 'rl_epoch']
    assert len(rl_reqs) == 3
    assert all(r['frozen_l1_l2']['l2_min_fused'] == 0.0 for r in rl_reqs)
    assert all(r['arm_cfg']['l2_min_fused'] == 0.0 for r in rl_reqs)


def test_v7_seed_override_preserves_splits_and_updates_eval_seed(monkeypatch):
    monkeypatch.delenv('LAYEREVO_V7_SEED', raising=False)
    s42 = v7.specification('livemathematicianbench')
    assert s42['seed'] == 42

    monkeypatch.setenv('LAYEREVO_V7_SEED', '43')
    s43 = v7.specification('livemathematicianbench')
    assert s43['seed'] == 43
    assert s43['splits'] == s42['splits']


def test_v7_dynamic_model_path_supports_qwen35_2b(monkeypatch):
    from recipe.agent_benchmarks import local_vllm_pool, v7_backend

    target = '/tmp/models/Qwen3.5-2B'
    monkeypatch.setenv('LAYEREVO_MODEL_PATH', target)
    assert v7_backend.active_base_model() == target
    assert local_vllm_pool.active_base_model() == target
