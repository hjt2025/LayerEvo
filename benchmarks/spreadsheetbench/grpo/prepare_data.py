"""Build answer-free GRPO prompts from the evolution split only."""

import argparse
import hashlib
import json
from pathlib import Path

from benchmarks.spreadsheetbench.build_sft import BENCH, REPO, _write_json
from inference_multiple import resolve_case_file
from prompt_format import PROMPT_NO_DF_RCT_FORMAT


def prepare(splits, strategy=''):
    allowed, heldout = set(map(str, splits['evolve'])), set(map(str, splits['test']))
    if not allowed or allowed & heldout:
        raise ValueError('Invalid evolution/heldout split')
    catalog = {str(r['id']): r for r in json.loads((BENCH / 'data/spreadsheetbench_verified_400/dataset.json').read_text())}
    rows = []
    for task in sorted(allowed):
        item = catalog[task]
        name = resolve_case_file(str(BENCH / 'data/spreadsheetbench_verified_400'), item['spreadsheet_path'],
                                 ['{idx}_{id}_init.xlsx', 'initial.xlsx', '{idx}_{id}_input.xlsx'], 1, task)
        prompt = PROMPT_NO_DF_RCT_FORMAT.format(instruction=item['instruction'],
                    spreadsheet_path=f'/mnt/data/{item["spreadsheet_path"]}/{name}',
                    instruction_type=item['instruction_type'], answer_position=item['answer_position'],
                    max_turn_num=5, output_path=f'/mnt/data/outputs/grpo/1_{task}_output.xlsx')
        if strategy:
            prompt += '\n\n### Frozen execution strategy for this experiment\n' + strategy
        rows.append({'task_id': task, 'prompt': [{'role': 'user', 'content': prompt}]})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--splits', type=Path, default=REPO / 'runs/spreadsheetbench_deepseek_v3_verified/splits.json')
    parser.add_argument('--strategy-file', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    strategy = args.strategy_file.read_text() if args.strategy_file else ''
    rows = prepare(json.loads(args.splits.read_text()), strategy)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
    _write_json(args.output.with_suffix('.manifest.json'), {'tasks': len(rows), 'heldout_used': False,
                'source_splits': str(args.splits), 'strategy_sha256': hashlib.sha256(strategy.encode()).hexdigest(),
                'max_rounds': 5, 'dynamic_round_reminders': False, 'answers_in_prompts': False,
                'dataset_sha256': hashlib.sha256(args.output.read_bytes()).hexdigest()})
    print(f'Prepared {len(rows)} evolution-only prompts: {args.output}')


if __name__ == '__main__':
    main()
