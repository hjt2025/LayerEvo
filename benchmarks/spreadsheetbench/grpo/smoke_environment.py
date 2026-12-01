"""Verify real Docker execution, terminal behavior and official workbook rewards."""

import argparse
import json
from pathlib import Path

from benchmarks.spreadsheetbench.grpo.environment import SpreadsheetEnvironment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with args.source.open() as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    row = next(r for r in rows if r['source'] == 'reflected_environment_pass')
    actions = [m['content'] for m in row['prompt_messages'] if m['role'] == 'assistant'] + [row['completion']]
    prompt = row['prompt_messages'][0]['content']
    reports = {}
    for label in ['correct', 'missing_output', 'exception_after_save']:
        env = SpreadsheetEnvironment(prompt)
        try:
            if label == 'missing_output':
                responses = ['print(1)'] * 5
            elif label == 'exception_after_save':
                from benchmarks.spreadsheetbench.build_sft import extract_code
                responses = actions[:-1] + ['```python\n' + extract_code(actions[-1]) + '\nraise RuntimeError("after save")\n```']
            else:
                responses = actions
            for response in responses:
                step = env.step(response)
            score = env.score()
            expected = 0.0 if label == 'missing_output' else 1.0
            assert step['done'] and score['reward'] == expected, (label, score)
            try:
                env.step('print(1)')
                raise AssertionError('Action after terminal state was accepted')
            except RuntimeError:
                pass
            reports[label] = {'reward': score['reward'], 'rounds': env.rounds,
                              'last_action_execution_ok': step['execution_ok']}
        finally:
            env.close()
    result = {'status': 'passed', 'real_docker_and_workbook_verifier': True,
              'task_id': row['task_id'], 'checks': reports}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
