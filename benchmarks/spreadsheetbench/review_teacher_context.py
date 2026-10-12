from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

from anthropic import Anthropic


def main():
    root = Path('runs/spreadsheetbench_teacher_full_trajectory')
    output = root / 'semantic_reviews'
    output.mkdir(exist_ok=True)
    config = json.loads(Path('/home/tsinghua/.layerevo/glm_distill.json').read_text())
    client = Anthropic(api_key=config['ANTHROPIC_AUTH_TOKEN'], base_url=config['ANTHROPIC_BASE_URL'],
                       max_retries=6, timeout=600)
    records = [json.loads(line) for line in (root / 'data/teacher/normalized/verified.jsonl').open()
               if json.loads(line)['trajectory_action_kind'] == 'verified_final']

    def review(row):
        task = str(row['task_id'])
        digest = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
        path = output / f'{task}.json'
        if path.exists():
            saved = json.loads(path.read_text())
            if saved.get('source_sha256') == digest:
                return saved
        prompt = ('Audit information alignment of a SpreadsheetBench teacher training example. '
                  'The student can see the complete preceding conversation below and execute Python tools. '
                  'The final program has passed fresh standalone execution on all available training cases, '
                  'but that alone does not prove generality or information alignment. '
                  'Check worksheet names, columns, header/start rows, merged cells, types, fixed data values, '
                  'temporary files/variables, imports and side effects. Distinguish task-provided facts, '
                  'facts established by preceding tool feedback, runtime dynamic discovery, generic knowledge '
                  'and unsupported assumptions. Never interpret a printed diagnostic constant as an answer '
                  'dependency unless it affects workbook writes. Do not invent additional input facts. '
                  'Return only JSON: {"information_gap":true/false,"state_dependency":true/false, '
                  '"issues":[{"fact":"...","category":"...","code_evidence":"...",'
                  '"context_evidence":"...","severity":"high/medium/low"}],"summary":"..."}.\n\n'
                  + json.dumps({'preceding_conversation': row['prompt_messages'], 'final_program': row['completion']},
                               ensure_ascii=False))
        response = client.messages.create(model=config['model'], max_tokens=8192,
                                           thinking={'type': 'disabled'},
                                           messages=[{'role': 'user', 'content': prompt}])
        text = '\n'.join(block.text for block in response.content if block.type == 'text')
        start, end = text.find('{'), text.rfind('}')
        assessment = json.loads(text[start:end + 1])
        if not isinstance(assessment.get('issues'), list) or not isinstance(assessment.get('information_gap'), bool):
            raise ValueError(f'Invalid audit schema for {task}')
        result = {'task_id': task, 'source_sha256': digest, 'reviewer_model': config['model'],
                  'assessment': assessment, 'usage': response.usage.model_dump(),
                  'status': 'model_review_requires_evidence_check', 'not_used_as_training_target': True}
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
        print(json.dumps({'task_id': task, 'information_gap': assessment['information_gap'],
                          'issues': len(assessment['issues'])}), flush=True)
        return result

    with ThreadPoolExecutor(max_workers=3) as pool:
        reports = list(pool.map(review, records))
    summary = {'reviewed_tasks': len(reports), 'flagged_tasks': [r['task_id'] for r in reports if r['assessment']['information_gap']],
               'state_dependency_flags': [r['task_id'] for r in reports if r['assessment']['state_dependency']],
               'teacher_only': True, 'interpretation': 'Review flags require code/context evidence checking; not automatic ground truth or automatic exclusion.'}
    (root / 'semantic_review_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
