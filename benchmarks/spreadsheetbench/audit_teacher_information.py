import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import openpyxl
from openpyxl.utils import get_column_letter

from benchmarks.spreadsheetbench.build_sft import BENCH, _field, extract_code


def audit_row(row, trajectory):
    prompt = row['prompt_messages'][0]['content']
    task = prompt.split('### instruction\n', 1)[1].split('### Frozen execution strategy', 1)[0]
    code = extract_code(row['completion'])
    tree = ast.parse(code)
    path = _field(prompt, 'spreadsheet_path')
    workbook = openpyxl.load_workbook(BENCH / 'data/spreadsheetbench_verified_400' / Path(path).relative_to('/mnt/data'), read_only=False, data_only=False)
    sheet_names = set(workbook.sheetnames)
    text_cells = {}
    for sheet in workbook:
        for cells in sheet.iter_rows(max_row=min(sheet.max_row, 100), max_col=min(sheet.max_column, 80)):
            for cell in cells:
                if isinstance(cell.value, str) and 3 <= len(cell.value.strip()) <= 80:
                    text_cells.setdefault(cell.value.strip(), []).append(f'{sheet.title}!{cell.coordinate}')
    observations = '\n'.join(x for x in trajectory['conversation'][2::2] if isinstance(x, str))
    literals = {}
    bounds = []
    imports = set()
    paths = set()
    dynamic = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imports.update(a.name for a in node.names) if isinstance(node, ast.Import) else imports.add(node.module or '')
        if isinstance(node, ast.Attribute) and node.attr in {'sheetnames', 'max_row', 'max_column', 'iter_rows', 'iter_cols', 'merged_cells', 'columns', 'dtypes'}:
            dynamic.add(node.attr)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            value = node.value.strip()
            if '/mnt/' in value or '/tmp/' in value or value.endswith(('.xlsx', '.csv', '.pkl', '.py')):
                paths.add(value)
            if value in sheet_names or value in text_cells:
                literals.setdefault(value, {'value': value, 'kind': 'sheet_name' if value in sheet_names else 'workbook_text',
                    'locations': text_cells.get(value, [])[:10], 'lines': [],
                    'present_in_student_task': value.casefold() in task.casefold(),
                    'present_in_teacher_observation': value in observations})['lines'].append(node.lineno)
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else node.func.attr if isinstance(node.func, ast.Attribute) else ''
            for keyword in node.keywords:
                if keyword.arg in {'row', 'column', 'min_row', 'max_row', 'min_col', 'max_col', 'header', 'skiprows'} and isinstance(keyword.value, ast.Constant) and isinstance(keyword.value.value, int):
                    value = keyword.value.value
                    column = get_column_letter(value) if 'col' in keyword.arg and 1 <= value <= 16384 else None
                    bounds.append({'line': node.lineno, 'call': name, 'argument': keyword.arg, 'value': value,
                                   'column_letter': column, 'number_appears_in_task': bool(re.search(rf'(?<!\d){value}(?!\d)', task)),
                                   'column_mentioned_in_task': bool(column and re.search(rf'\bcolumns?\s+{column}\b|\b{column}\d+', task, re.I))})
            if name == 'range':
                for argument in node.args:
                    if isinstance(argument, ast.Constant) and isinstance(argument.value, int):
                        bounds.append({'line': node.lineno, 'call': 'range', 'value': argument.value,
                                       'number_appears_in_task': bool(re.search(rf'(?<!\d){argument.value}(?!\d)', task))})
    worksheet_literals = [x for x in literals.values() if x['kind'] == 'sheet_name']
    undisclosed = [x for x in literals.values() if not x['present_in_student_task']]
    workbook.close()
    return {'task_id': row['task_id'], 'teacher_model': row['teacher_model'],
            'student_prompt': prompt, 'program': code,
            'completion_sha256': hashlib.sha256(code.encode()).hexdigest(),
            'teacher_turns': (len(trajectory['conversation']) - 1) // 2,
            'standalone_all_case_verified': row['training_case_verification']['passed'],
            'worksheet_literals': worksheet_literals, 'workbook_text_literals': [x for x in literals.values() if x['kind'] == 'workbook_text'],
            'literals_missing_from_student_task': undisclosed,
            'fixed_row_column_arguments': bounds, 'dynamic_access_signals': sorted(dynamic),
            'imports': sorted(imports), 'file_path_literals': sorted(paths),
            'information_review_required': bool(undisclosed),
            'limits': 'Static evidence, not proof of semantic correctness. Workbook text search covers first 100 rows and 80 columns. Matching text can be a diagnostic string rather than an operational dependency. Numeric presence is lexical evidence only.'}


def main():
    source = Path('runs/spreadsheetbench_glm_teacher_only_retrain_v1/data/teacher/normalized/verified.jsonl')
    output = Path('runs/spreadsheetbench_teacher_information_audit')
    output.mkdir(exist_ok=True)
    trajectories = {}
    for batch in ['pilot', 'remaining']:
        for line in (BENCH / f'inference/outputs/conv_multi_react_exec_glm53-teacher-{batch}.jsonl').open():
            row = json.loads(line)
            trajectories[str(row['id'])] = row
    reports = [audit_row(row, trajectories[str(row['task_id'])]) for row in (json.loads(line) for line in source.open())]
    for report in reports:
        (output / f'{report["task_id"]}.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    counts = Counter(x['value'] for r in reports for x in r['literals_missing_from_student_task'])
    summary = {'source': str(source), 'examples_audited': len(reports),
               'tasks_with_unprovided_sheet_literals': [r['task_id'] for r in reports if any(not x['present_in_student_task'] for x in r['worksheet_literals'])],
               'tasks_with_unprovided_workbook_text_literals': [r['task_id'] for r in reports if any(not x['present_in_student_task'] for x in r['workbook_text_literals'])],
               'tasks_with_fixed_bounds': sum(bool(r['fixed_row_column_arguments']) for r in reports),
               'all_standalone_verified': all(r['standalone_all_case_verified'] for r in reports),
               'unprovided_literals': dict(counts),
               'classification': 'Needs semantic review; automated findings alone do not mark a program invalid'}
    (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
