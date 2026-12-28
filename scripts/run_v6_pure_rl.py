"""Generalized No-Skill Pure RL (L1=off, L2=off) 3-epoch VERL GRPO runner for LayerEvo v6.

Uses exact locked hyperparameters matching the Qwen3.5-4B / Qwen3.5-9B / Gemma-4 v6 protocol:
  - livemathematicianbench: tbs=5,  ppo_mini=5,  mbs=1, logp_mbs=1, lr=1.5e-5, beta=0.02, epochs=3
  - alfworld:               tbs=13, ppo_mini=13, mbs=1, logp_mbs=1, lr=2.0e-5, beta=0.02, epochs=3
  - searchqa:               tbs=20, ppo_mini=10, mbs=2, logp_mbs=4, lr=1.5e-5, beta=0.02, epochs=3
  - docvqa:                 tbs=1,  ppo_mini=1,  mbs=1, logp_mbs=1, lr=5.0e-6, beta=0.02, epochs=3
  - spreadsheetbench:       tbs=16, ppo_mini=8,  mbs=2, logp_mbs=2, lr=1.5e-5, beta=0.02, epochs=3
  - officeqa:               tbs=5,  ppo_mini=5,  mbs=1, logp_mbs=1, lr=1.5e-5, beta=0.02, epochs=3
"""

from __future__ import annotations

import argparse
import asyncio
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
os.chdir(REPO)

from recipe.agent_benchmarks import v3, v5, v5_backend, v5_phase
from recipe.agent_benchmarks.run_suite import read, write

LOCKED_HP = {
    'livemathematicianbench': {'tbs': 5, 'mini': 5, 'mbs': 1, 'logp_mbs': 1, 'lr': 1.5e-5, 'beta': 0.02, 'epochs': 3},
    'alfworld': {'tbs': 13, 'mini': 13, 'mbs': 1, 'logp_mbs': 1, 'lr': 2.0e-5, 'beta': 0.02, 'epochs': 3},
    'searchqa': {'tbs': 20, 'mini': 10, 'mbs': 2, 'logp_mbs': 4, 'lr': 1.5e-5, 'beta': 0.02, 'epochs': 3},
    'docvqa': {'tbs': 1, 'mini': 1, 'mbs': 1, 'logp_mbs': 1, 'lr': 5.0e-6, 'beta': 0.02, 'epochs': 3},
    'spreadsheetbench': {'tbs': 16, 'mini': 8, 'mbs': 2, 'logp_mbs': 2, 'lr': 1.5e-5, 'beta': 0.02, 'epochs': 3},
    'officeqa': {'tbs': 5, 'mini': 5, 'mbs': 1, 'logp_mbs': 1, 'lr': 1.5e-5, 'beta': 0.02, 'epochs': 3},
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metric_value(summary: dict, metric: str) -> float:
    return float(summary[metric])


async def run_phase_eval(workdir: Path, benchmark: str, ids: list[str], state: dict, samples: int, tag: str) -> dict:
    eval_state = deepcopy(state)
    if (workdir / 'summary.json').is_file():
        summary = read(workdir / 'summary.json')
        if summary.get('state') == 'complete' and summary.get('errors') == 0 and summary.get('total') == len(ids) * samples:
            if eval_state.get('adapter'):
                inp = read(workdir / 'input.json') if (workdir / 'input.json').is_file() else {}
                cached_model = (inp.get('policy') or {}).get('_v5_actor_model')
                if not cached_model or cached_model == 'qwen35-raw':
                    raise RuntimeError(
                        f'Stale LoRA-routing cache in {workdir}: adapter is set but input.json recorded '
                        f'_v5_actor_model={cached_model!r}. Remove/archive this eval directory before re-running.'
                    )
            return summary
    endpoints = await v5_backend.inference_endpoints(benchmark, adapter=eval_state.get('adapter'))
    if eval_state.get('adapter'):
        eval_state['_v5_actor_model'] = (
            'qwen3.5-4b' if endpoints else os.environ.get('LAYEREVO_V5_ADAPTER_MODEL', 'qwen3.5-4b')
        )
    else:
        eval_state.pop('_v5_actor_model', None)
    summary = await v5_phase.phase(workdir, benchmark, ids, eval_state, samples, 4200, tag, endpoints=endpoints)
    if summary.get('errors') != 0 or summary.get('total') != len(ids) * samples:
        raise RuntimeError(f'Evaluation {tag} failed: {summary}')
    return summary


def run_pure_rl(
    benchmark: str,
    *,
    out_base: Path,
    v6_base: Path | None = None,
    shared_raw_dir: Path | None = None,
    world_size: int = 8,
    eval_raw_if_missing: bool = False,
) -> dict:
    if benchmark not in LOCKED_HP:
        raise ValueError(f'Unsupported benchmark: {benchmark}')
    hp = LOCKED_HP[benchmark]
    out_root = (out_base / benchmark).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    os.environ['LAYEREVO_V5_RUN_ROOT'] = str(out_base.resolve())

    spec = v5.specification(benchmark)
    metric = spec['validation_metric']
    val_ids = spec['splits']['val']
    test_ids = spec['splits']['test']

    raw_state = deepcopy(v3.INITIAL)
    raw_state['skills'] = ''
    raw_state['skill_entries'] = []
    raw_state['omit_initial_skill'] = True
    raw_state['workflow'] = {}
    raw_state['adapter'] = None

    os.environ['LAYEREVO_V5_TRAIN_BATCH_SIZE'] = str(hp['tbs'])
    os.environ['LAYEREVO_V5_PPO_MINI_BATCH_SIZE'] = str(hp['mini'])
    os.environ['LAYEREVO_V5_PPO_MICRO_BATCH_SIZE'] = str(hp['mbs'])
    os.environ['LAYEREVO_V5_LOG_PROB_MICRO_BATCH_SIZE'] = str(hp['logp_mbs'])
    os.environ['LAYEREVO_V5_LEARNING_RATE'] = str(hp['lr'])

    rl_root = out_root / 'rl/verl_train'
    launcher = REPO / 'recipe/verl/run_v5_single_node.sh'
    rl_candidates = []

    for ep in range(1, hp['epochs'] + 1):
        ep_dir = out_root / f'rl/epoch{ep:02d}'
        ep_resp = ep_dir / 'response.json'
        if ep_resp.is_file():
            ep_state = read(ep_resp)
        else:
            receipt = v5_backend.prepare_verl_rl_job(
                rl_root,
                benchmark,
                spec['splits']['train'],
                test_ids,
                raw_state,
                ep,
                single_node=True,
                world_size=world_size,
                train_batch_size=hp['tbs'],
                learning_rate=hp['lr'],
                beta=hp['beta'],
                l2_timing='off',
                selection_mode='contrastive',
            )
            boundary = receipt['planned_updates'] // hp['epochs'] * ep
            if v5_backend.manages_local_inference():
                v5_backend.local_inference_backend(benchmark).stop_sync()
            adapter_dir = rl_root / f'boundary_export_{boundary}/lora_adapter'
            export_path = adapter_dir.parent / 'export.json'
            no_update_path = rl_root / 'no_update.json'
            if not export_path.is_file() and not (no_update_path.is_file() and read(no_update_path).get('step') == boundary):
                subprocess.run(['bash', str(launcher), str(rl_root)], cwd=REPO, check=True)
            if export_path.is_file():
                exp = read(export_path)
                if sha256_file(adapter_dir / 'adapter_model.safetensors') != exp['weights_sha256']:
                    raise ValueError(f'LoRA SHA-256 mismatch at step {boundary}')
                adapter = str(adapter_dir.resolve())
            else:
                exp = read(no_update_path)
                adapter = None
            ep_state = deepcopy(raw_state)
            ep_state.update(adapter=adapter, rl_epoch=ep, verl_boundary_step=boundary, verl_export_receipt=exp)
            write(ep_resp, ep_state)

        eval_state = deepcopy(raw_state)
        if ep_state.get('adapter'):
            eval_state['adapter'] = ep_state['adapter']
        else:
            eval_state.pop('adapter', None)
        vsum = asyncio.run(run_phase_eval(ep_dir / 'val', benchmark, val_ids, eval_state, 8, f'v6-purerl-ep{ep}-val8'))
        vscore = metric_value(vsum, metric)
        print(f'[Pure RL {benchmark}] rl{ep} Val@8 = {vscore:.6f}', flush=True)
        rl_candidates.append({
            'id': f'rl{ep}',
            'round': ep,
            'val_score': vscore,
            'adapter': ep_state.get('adapter'),
            'state': ep_state,
        })

    # Strict unrounded val@8 selection among rl1..rl3 (tie-break: earlier epoch)
    selected = max(rl_candidates, key=lambda c: (float(c['val_score']), -int(c['round'])))
    write(out_root / 'selected_final.json', {
        'id': selected['id'],
        'round': selected['round'],
        'val_score': selected['val_score'],
        'test_used_for_selection': False,
    })

    final_state = deepcopy(raw_state)
    if selected.get('adapter'):
        final_state['adapter'] = selected['adapter']
    else:
        final_state.pop('adapter', None)
    test_sum = asyncio.run(
        run_phase_eval(out_root / 'test_avg8/final', benchmark, test_ids, final_state, 8, 'v6-purerl-final-test8')
    )

    # Locate or optionally run Raw@8 for clean paired reporting
    raw_candidates = [out_root / 'test_avg8/raw/summary.json']
    if shared_raw_dir is not None:
        raw_candidates.append(shared_raw_dir / benchmark / 'summary.json')
    if v6_base is not None:
        raw_candidates.append(v6_base / benchmark / 'test_avg8/raw/summary.json')

    raw_test_sum = None
    for cand in raw_candidates:
        if cand.is_file():
            loaded = read(cand)
            if loaded.get('state') == 'complete' and loaded.get('errors') == 0 and loaded.get('total') == len(test_ids) * 8:
                raw_test_sum = loaded
                break
    if raw_test_sum is None and eval_raw_if_missing:
        eval_raw_state = deepcopy(raw_state)
        eval_raw_state.pop('adapter', None)
        raw_test_sum = asyncio.run(
            run_phase_eval(out_root / 'test_avg8/raw', benchmark, test_ids, eval_raw_state, 8, 'v6-purerl-raw-test8')
        )

    if v5_backend.manages_local_inference():
        v5_backend.local_inference_backend(benchmark).stop_sync()

    summary = {
        'state': 'complete',
        'version': 'v6_pure_rl',
        'model': os.environ.get('LAYEREVO_MODEL_PATH'),
        'benchmark': benchmark,
        'metric': metric,
        'test_used_for_selection': False,
        'sampling_clean': True,
        'samples': 8,
        'hyperparams': hp,
        'val_avg8': {c['id']: c['val_score'] for c in rl_candidates},
        'selected_final': {'id': selected['id'], 'val_score': selected['val_score'], 'adapter': selected.get('adapter')},
        'test_avg8': {
            'raw': metric_value(raw_test_sum, metric) if raw_test_sum else None,
            'final': metric_value(test_sum, metric),
        },
        'errors': {
            'raw': raw_test_sum.get('errors') if raw_test_sum else None,
            'final': test_sum.get('errors', -1),
        },
        'time': time.time(),
    }
    write(out_root / 'summary.json', summary)
    print(f'[Pure RL {benchmark}] COMPLETE: {json.dumps(summary["test_avg8"], ensure_ascii=False)}', flush=True)
    return summary


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--benchmark', required=True, choices=tuple(LOCKED_HP))
    ap.add_argument('--out-base', type=Path, required=True)
    ap.add_argument('--v6-base', type=Path, default=None)
    ap.add_argument('--shared-raw-dir', type=Path, default=None)
    ap.add_argument('--world-size', type=int, default=8)
    ap.add_argument('--eval-raw-if-missing', action='store_true')
    args = ap.parse_args()
    run_pure_rl(
        args.benchmark,
        out_base=args.out_base,
        v6_base=args.v6_base,
        shared_raw_dir=args.shared_raw_dir,
        world_size=args.world_size,
        eval_raw_if_missing=args.eval_raw_if_missing,
    )
