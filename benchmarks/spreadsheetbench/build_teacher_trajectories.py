import ast
import hashlib
import json
from pathlib import Path
import re

from transformers import AutoTokenizer
from benchmarks.spreadsheetbench.supervision import filter_complete_trajectories

from benchmarks.spreadsheetbench.build_sft import BENCH, _messages, _training_token_counts, extract_code


def is_read_only(code):
    tree = ast.parse(code)
    allowed = {'print', 'list', 'tuple', 'dict', 'set', 'len', 'range', 'str', 'repr', 'type',
               'int', 'float', 'isinstance', 'enumerate', 'sorted', 'zip', 'min', 'max',
               'load_workbook', 'read_excel', 'iter_rows', 'iter_cols', 'head', 'tail',
               'to_string', 'items', 'keys', 'values', 'listdir', 'get_column_letter'}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(target, (ast.Attribute, ast.Subscript)) for target in targets):
                return False
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else node.func.attr if isinstance(node.func, ast.Attribute) else ''
            if name not in allowed:
                return False
    return True


def main():
    root = Path('runs/spreadsheetbench_teacher_full_trajectory')
    data = root / 'data/teacher/normalized'
    data.mkdir(parents=True, exist_ok=True)
    selected = [json.loads(line) for line in Path('runs/spreadsheetbench_glm_teacher_only_retrain_v1/data/teacher/normalized/verified.jsonl').open()]
    trajectories = {}
    for batch in ('pilot', 'remaining'):
        for line in (BENCH / f'inference/outputs/conv_multi_react_exec_glm53-teacher-{batch}.jsonl').open():
            row = json.loads(line)
            trajectories[str(row['id'])] = row
    tokenizer = AutoTokenizer.from_pretrained('.models/Qwen3.5-4B', trust_remote_code=True)
    rows, audit, preserved = [], [], []
    for final in selected:
        task = str(final['task_id'])
        assert final['teacher_model'] == 'glm-5.3'
        assert final['training_case_verification']['passed']
        conversation = final.get('repaired_conversation') or trajectories[task]['conversation']
        repaired = final['source'] == 'reflected_environment_pass'
        preserved.append({'task_id': task, 'teacher_model': 'glm-5.3', 'conversation': conversation,
                          'verified_final_program': final['completion'], 'repaired': repaired})
        candidates = []
        for index in range(1, len(conversation) - 2, 2):
            code = extract_code(conversation[index])
            feedback = conversation[index + 1]
            try:
                compile(code, '<teacher-action>', 'exec')
            except SyntaxError:
                continue
            if re.search(r'Traceback|Error occur when running code|\b\w*Error\b', feedback):
                continue
            if repaired and not is_read_only(code):
                continue
            candidates.append((index, conversation[:index], code, 'inspection' if is_read_only(code) else 'successful_trajectory_action'))
        final_prefix = conversation if repaired and not final.get('repaired_conversation') else conversation[:-2]
        candidates.append((len(final_prefix),
                           final_prefix, extract_code(final['completion']), 'verified_final'))
        information = json.loads(Path(f'runs/spreadsheetbench_teacher_information_audit/{task}.json').read_text())
        for index, prefix, code, kind in candidates:
            # A missing sheet name can be a valid fallback, but direct indexing
            # must have its name available before the action is supervised.
            available = prefix[0] + '\n' + '\n'.join(prefix[2::2])
            missing_sheets = []
            tree = ast.parse(code)
            for assumption in information['sheet_assumption_review']:
                name = assumption['sheet']
                direct = any(isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant)
                             and node.slice.value == name for node in ast.walk(tree))
                guarded = any(isinstance(node, ast.IfExp) and any(isinstance(part, ast.Constant) and part.value == name
                              for part in ast.walk(node.test)) for node in ast.walk(tree))
                if direct and not guarded and name not in available:
                    missing_sheets.append(name)
            if missing_sheets:
                audit.append({'task_id': task, 'turn': index, 'kind': kind, 'supervised': False,
                              'reason': 'sheet names unavailable in task/prior observations', 'missing_sheets': missing_sheets})
                continue
            row = {**final, 'prompt_messages': _messages(prefix), 'completion': f'```python\n{code.strip()}\n```',
                   'action_feedback': conversation[index + 1] if kind != 'verified_final' else '',
                   'example_id': f'glm-full:{task}:turn-{index}', 'trajectory_action_kind': kind,
                   'source': 'reflected_environment_pass' if repaired and kind == 'verified_final' else
                             'environment_pass' if kind == 'verified_final' else 'environment_pass_intermediate'}
            total, target = _training_token_counts(tokenizer, row)
            row['tokens'] = {'total': total, 'assistant_target': target}
            row['lineage'] = {**row['lineage'], 'full_context_sha256': hashlib.sha256(json.dumps(prefix, ensure_ascii=False).encode()).hexdigest()}
            rows.append(row)
            audit.append({'task_id': task, 'turn': index, 'kind': kind, 'supervised': True,
                          'tokens': total, 'context_messages': len(prefix), 'missing_sheets': []})
    split = json.loads((root / 'train_splits.json').read_text())
    allowed, excluded = set(map(str, split['evolve'])), set(map(str, split['test']))
    assert all(str(row['task_id']) in allowed and str(row['task_id']) not in excluded for row in rows)
    rows, rejected = filter_complete_trajectories(rows, 8192, max_rounds=5)
    (root / 'trajectory_filter.json').write_text(json.dumps(rejected, ensure_ascii=False, indent=2) + '\n')
    assert rows and len({r['example_id'] for r in rows}) == len(rows)
    (root / 'complete_teacher_trajectories.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in preserved))
    (data / 'verified.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    manifest = {'teacher_model': 'glm-5.3', 'qwen_examples': 0, 'teacher_tasks': len(preserved),
                'training_examples': len(rows), 'training_tasks': len({r['task_id'] for r in rows}),
                'inspection_or_intermediate_targets': sum(r['trajectory_action_kind'] != 'verified_final' for r in rows),
                'final_targets': sum(r['trajectory_action_kind'] == 'verified_final' for r in rows),
                'max_tokens': max(r['tokens']['total'] for r in rows), 'full_context_preserved': True,
                'failed_actions_supervised': False, 'hidden_thinking_available': False,
                'heldout_used': False, 'information_audit': 'Sheet references must be available in task or preceding observations; fixed row/column assumptions require further semantic review.',
                'audit': audit}
    (root / 'data_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k:v for k,v in manifest.items() if k != 'audit'}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
