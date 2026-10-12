import json
from pathlib import Path
import time
import argparse


def subset_score(rows, ids):
    selected = [row for row in rows if str(row['id']) in ids]
    assert {str(row['id']) for row in selected} == ids
    cases = sum(len(row['test_case_results']) for row in selected)
    return {'tasks': len(selected), 'cases': cases,
            'hard_passes': sum(int(row['hard_restriction']) for row in selected),
            'soft_passes': sum(sum(row['test_case_results']) for row in selected)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('runs/spreadsheetbench_teacher_full_trajectory'))
    parser.add_argument('--tag-prefix', default='q-glm-full')
    args = parser.parse_args()
    root = args.root
    base = Path('.external/SpreadsheetBench/outputs')
    while not (root / 'selection_vrf200.json').is_file():
        time.sleep(30)
    selection = json.loads((root / 'selection_vrf200.json').read_text())
    candidate = selection['config']['id']
    while not (root / f'epoch{candidate}/full_result.json').is_file():
        time.sleep(30)
    rows = json.loads((base / f'eval_react_exec_{args.tag_prefix}-{candidate}-full-t1.json').read_text())
    baseline = json.loads((base / 'eval_react_exec_q-exp11-first-l1-full-t1.json').read_text())
    ids = set(map(str, json.loads((root / 'full512_unselected_ids.json').read_text())))
    result = {'selected_candidate': candidate, 'selected_on': 'Vrf200',
              'full712_selection_overlap_tasks': 200, 'unselected_evaluation_tasks': 512,
              'baseline': subset_score(baseline, ids), 'candidate': subset_score(rows, ids),
              'training_or_selection_used_these_512_tasks': False,
              'temperature': 1.0, 'thinking': False}
    (root / 'full512_comparison.json').write_text(json.dumps(result, indent=2) + '\n')
    selection['full712_used_for_selection'] = True
    selection['full712_metrics_used_directly_for_selection'] = False
    selection['selection_overlap_tasks'] = 200
    selection['unselected_test_tasks'] = 512
    (root / 'selection_vrf200.json').write_text(json.dumps(selection, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
