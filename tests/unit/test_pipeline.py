"""End-to-end unit tests for the 5-stage LayerEvo pipeline and all ablation modes."""

from __future__ import annotations

import hashlib
from pathlib import Path
import pytest

from layerevo import pipeline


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


class MockBackend:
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

        if op == 'preflight':
            return {
                'ready': True,
                'embedding_model': self.spec['l2']['embedding_model'],
                'l2_timing': self.spec['l2']['timing'],
                'l2_selection_mode': self.spec['l2']['selection'],
                'l2_alpha': self.spec['l2']['alpha'],
                'l2_min_fused': self.spec['l2']['min_fused'],
                'l2_max_failed': self.spec['l2']['max_failed'],
                'allow_single_sample_test': False,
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
            return _make_sealed_state(self.spec, workdir.name)
        if op == 'rl_epoch':
            ep = int(request['epoch'])
            out = dict(request['frozen_l1_l2'])
            out.update(
                adapter=f'/tmp/mock_adapter_{request.get("rl_subdir", "rl")}_ep{ep}',
                rl_no_effective_update=False,
                rl_executor=self.spec['rl']['executor'],
                rl_epoch=ep,
                rl_training_task_ids=list(request['train_ids']),
                verl_boundary_step=ep * 3,
                verl_export_receipt={'step': ep * 3},
            )
            return out
        if op == 'evaluate':
            split = request['split']
            samples = int(request['samples'])
            table = self.val_scores if split == 'val' else self.test_scores
            key = '/'.join(workdir.parts[-3:])
            matched = next((v for k, v in table.items() if key.endswith(k)), 0.5)
            return _make_summary(self.spec, split, samples, matched)
        raise ValueError(f'Unexpected op: {op}')


def test_full_five_stage_pipeline_and_zero_single_sample_test(tmp_path: Path):
    spec = pipeline.specification('alfworld')
    val_scores = {
        'cold/val_l1': 0.52,
        'cold/val': 0.55,
        'joint-d1/val': 0.60,
        'joint-d1-keep-d2/val': 0.63,
        'joint-d1-keep-d2-keep-d3/val': 0.61,
        'val_pre_rl/raw': 0.48,
        'val_pre_rl/l1_only': 0.56,
        'val_pre_rl/l1_l2_static': 0.58,
        'val_pre_rl/l1_l2_static_top2': 0.59,
        'val_pre_rl/l1_l2_dynamic_top2': 0.65,
        'val_pre_rl/l2_only_top2': 0.51,
        'rl/epoch01/val': 0.68,
        'rl/epoch02/val': 0.72,
        'rl/epoch03/val': 0.70,
        'l1_only_rl/rl/epoch01/val': 0.60,
        'l1_only_rl/rl/epoch02/val': 0.62,
        'l1_only_rl/rl/epoch03/val': 0.59,
    }
    test_scores = {
        'test_avg8/raw': 0.47,
        'test_avg8/l1_only': 0.55,
        'test_avg8/l2_only_top2': 0.50,
        'test_avg8/l1_l2_dynamic': 0.60,
        'test_avg8/l1_l2_static': 0.57,
        'test_avg8/l1_l2_static_top2': 0.58,
        'test_avg8/l1_l2_dynamic_top2': 0.63,
        'test_avg8/final': 0.71,
        'test_avg8/best_rl_no_l1_l2': 0.66,
        'l1_only_rl/test_avg8/best_rl': 0.61,
    }
    backend = MockBackend(spec, val_scores, test_scores)
    summary = pipeline.run(tmp_path / 'alfworld', spec, backend, run_l1_l3_ablation_stage5=True)

    assert summary['state'] == 'complete'
    assert summary['allow_single_sample_test'] is False
    assert summary['test_used_for_selection'] is False
    assert summary['selected_pre_rl_arm'] == 'l1_l2_dynamic_top2'
    assert summary['selected_final']['id'] == 'rl2'
    assert summary['test_avg8']['final'] == pytest.approx(0.71)
    assert summary['test_avg8']['best_rl_no_l1_l2'] == pytest.approx(0.66)
    assert summary['test_avg8']['l1_only_rl_final'] == pytest.approx(0.61)

    # Verify zero test@1 calls occurred anywhere
    test_evals = [r for r in backend.requests if r['operation'] == 'evaluate' and r['split'] == 'test']
    assert test_evals
    assert all(r['samples'] == 8 for r in test_evals)

    # Verify standalone L2+L3, Post-hoc L3, and Pure RL ablations all succeed cleanly
    l2_l3 = pipeline.run_l2_l3_ablation(tmp_path / 'alfworld', spec, backend, main_summary=summary)
    assert l2_l3['state'] == 'complete'
    posthoc = pipeline.run_posthoc_l3_ablation(tmp_path / 'alfworld', spec, backend, main_summary=summary)
    assert posthoc['state'] == 'complete'
    pure_rl = pipeline.run_pure_rl_ablation(tmp_path / 'alfworld', spec, backend, main_summary=summary)
    assert pure_rl['state'] == 'complete'


@pytest.mark.parametrize('split', ['val', 'test'])
def test_single_sample_evaluation_rejected(split):
    spec = pipeline.specification('docvqa')
    with pytest.raises(ValueError, match='forbids non-Avg@8'):
        pipeline.score(_make_summary(spec, split, 1, 0.9), spec, split, samples=1)


def test_clean_livemath_pipeline_uses_only_training_tasks(tmp_path, monkeypatch):
    monkeypatch.delenv('LAYEREVO_L2_TIMING', raising=False)
    spec = pipeline.specification('livemathematicianbench')
    backend = MockBackend(spec, {}, {})
    summary = pipeline.run(tmp_path / 'math', spec, backend)
    assert summary['state'] == 'complete'
    assert summary['test_used_for_selection'] is False
    train = spec['splits']['train']
    phases = set()
    for request in backend.requests:
        if request['operation'] in {'cold_start', 'evolve', 'rl_epoch'}:
            assert request['train_ids'] == train
        if request['operation'] == 'evaluate':
            split = request['split']
            phases.add(split)
            assert request['ids'] == spec['splits'][split]
            assert len(request['ids']) * request['samples'] == {'val': 72, 'test': 520}[split]
    assert phases == {'val', 'test'}
