"""Small no-L3 SiliconFlow API validation of LayerEvo v6 L1 prompt fixes.

Reuses clean v5 ALFWorld cold/epoch01/train rollouts across all 6 task types (2 passing tasks/type = 12 tasks),
including the exact task where v5 hallucinated "revenue tracking workflow", and compares v6's distilled L1
library against v5's collapsed 1-rule r001 library.
"""

import argparse
import collections
import json
from pathlib import Path
import time
import asyncio

from recipe.agent_benchmarks import v6_l1
from recipe.agent_benchmarks.run_suite import read, write

REPO = Path(__file__).resolve().parents[1]
V5_TRAIN = REPO / 'runs/v5_runs_48k_20261218/alfworld/cold/epoch01/train'
V5_COLD_STATE = REPO / 'runs/v5_runs_48k_20261218/alfworld/cold/state.json'
DEFAULT_OUT = REPO / 'runs/v6_alfworld_siliconflow_check_20261220'

PINNED_12_TASKS = [
    'alfworld:train:look_at_obj_in_light:0468299690aef7df',      # v5 hallucinated "revenue tracking workflow"
    'alfworld:train:look_at_obj_in_light:0df57f73539799d8',
    'alfworld:train:pick_and_place_simple:04c714bea3cd8a5e',
    'alfworld:train:pick_and_place_simple:2b719269ed82231e',
    'alfworld:train:pick_clean_then_place_in_recep:6a5225056e7330b2',
    'alfworld:train:pick_clean_then_place_in_recep:6d6d06c15eae0d1d',
    'alfworld:train:pick_cool_then_place_in_recep:4071ae9c66d79c8c',
    'alfworld:train:pick_cool_then_place_in_recep:e8ef1b5af8157b17',
    'alfworld:train:pick_heat_then_place_in_recep:239bb44e13ff1d08',
    'alfworld:train:pick_heat_then_place_in_recep:367ba75fd4308981',
    'alfworld:train:pick_two_obj_and_place:8a1b4c717081303a',
    'alfworld:train:pick_two_obj_and_place:a1419977c3b1f745',
]

CAPABILITY_KEYWORDS = {
    'pick_place': ('pick', 'place', 'put', 'move', 'transfer'),
    'heat': ('heat', 'microwave', 'warm', 'hot'),
    'cool': ('cool', 'fridge', 'refrigerator', 'chill'),
    'clean': ('clean', 'wash', 'sink', 'basin'),
    'light': ('lamp', 'desklamp', 'light', 'illuminate', 'examine under'),
    'two_obj': ('two ', 'both ', 'second ', 'duplicate', 'pair of'),
}
LEAK_KEYWORDS = ('revenue', 'filename', 'sheet name', 'spreadsheet', 'treasury', 'uid0')


def summarize_library(skill_entries, skill_text):
    low = (skill_text or '').lower()
    coverage = {k: any(w in low for w in words) for k, words in CAPABILITY_KEYWORDS.items()}
    leaks = [w for w in LEAK_KEYWORDS if w in low]
    return {
        'num_skills': len(skill_entries),
        'total_chars': len(skill_text or ''),
        'ids': [e.get('id') for e in skill_entries],
        'titles': [e.get('skill', {}).get('title', '') for e in skill_entries],
        'capability_coverage': coverage,
        'covered_count': sum(coverage.values()),
        'leak_hits': leaks,
    }


def count_plan_actions(epoch_dir):
    counts = collections.Counter()
    per_task = []
    for task_dir in sorted(Path(epoch_dir).glob('task*')):
        p = task_dir / 'edit_attempt01/plan.json'
        if p.exists():
            actions = (read(p).get('payload') or {}).get('actions', [])
            for a in actions:
                counts[a.get('action')] += 1
            per_task.append({'task': task_dir.name, 'attempt01_actions': actions})
    return dict(counts), per_task


def check_reflection_leaks(analyses_dir):
    hits = []
    for p in sorted(Path(analyses_dir).rglob('success*.json')):
        if '_input' in p.name or '_failed' in p.name:
            continue
        txt = p.read_text().lower()
        found = [w for w in LEAK_KEYWORDS if w in txt]
        if found:
            hits.append({'file': str(p.relative_to(analyses_dir)), 'leaks': found})
    return hits


def ensure_train_symlink(out_dir):
    ep = out_dir / 'epoch01'
    ep.mkdir(parents=True, exist_ok=True)
    link = ep / 'train'
    if not link.exists():
        link.symlink_to(V5_TRAIN)
    return ep


async def run_check(args):
    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ep = ensure_train_symlink(out_dir)

    tasks = PINNED_12_TASKS[:args.num_tasks]
    write(out_dir / 'selected_tasks.json', {'tasks': tasks, 'source_train': str(V5_TRAIN)})

    model = v6_l1.reflector(
        'alfworld',
        siliconflow=True,
        max_skill_characters=8000,
        max_single_skill_characters=1200,
        context_tokens=49152,
        reflection_concurrency=args.concurrency,
    )
    print(f'[v6] Using SiliconFlow model={model.model} base_url={model.base_url} '
          f'max_lib={model.max_skill_characters} max_single={model.max_single_skill_characters} '
          f'max_actions={model.max_skill_actions} tasks={len(tasks)}', flush=True)

    t0 = time.time()
    def status(**kw):
        print(f'[v6 +{time.time()-t0:.1f}s] {kw}', flush=True)

    current = {
        'skills': '',
        'skill_entries': [],
        'omit_initial_skill': True,
        'workflow': {},
        'adapter': None,
    }
    final_state = await v6_l1.update_l1(out_dir, 1, tasks, current, model, status)
    write(out_dir / 'final_state.json', final_state)
    (out_dir / 'skill.md').write_text(final_state.get('skills', ''))

    v6_summary = summarize_library(final_state.get('skill_entries', []), final_state.get('skills', ''))
    v6_actions, v6_per_task = count_plan_actions(ep)
    v6_ref_leaks = check_reflection_leaks(ep / 'analyses')

    v5_state = read(V5_COLD_STATE)
    v5_summary = summarize_library(v5_state.get('skill_entries', []), v5_state.get('skills', ''))
    v5_actions, _ = count_plan_actions(V5_TRAIN.parent)
    v5_ref_leaks = check_reflection_leaks(V5_TRAIN.parent / 'analyses')

    report = {
        'elapsed_seconds': round(time.time() - t0, 2),
        'model': model.model,
        'version': v6_l1.VERSION,
        'tasks_used': len(tasks),
        'max_skill_characters': model.max_skill_characters,
        'v6': {
            'library': v6_summary,
            'plan_attempt01_actions': v6_actions,
            'reflection_leak_hits': v6_ref_leaks,
            'per_task_plans': v6_per_task,
        },
        'v5_cold_reference_39_tasks': {
            'library': v5_summary,
            'plan_attempt01_actions': v5_actions,
            'reflection_leak_hits': v5_ref_leaks,
        },
    }
    write(out_dir / 'comparison.json', report)
    print('\n=== COMPARISON SUMMARY ===', flush=True)
    print(json.dumps({
        'elapsed_s': report['elapsed_seconds'],
        'v6_actions': v6_actions,
        'v6_library': v6_summary,
        'v6_reflection_leaks': len(v6_ref_leaks),
        'v5_actions_39tasks': v5_actions,
        'v5_library': v5_summary,
        'v5_reflection_leaks': len(v5_ref_leaks),
    }, indent=2, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--num-tasks', type=int, default=12, choices=range(1, 13))
    parser.add_argument('--concurrency', type=int, default=3)
    args = parser.parse_args()
    asyncio.run(run_check(args))


if __name__ == '__main__':
    main()
