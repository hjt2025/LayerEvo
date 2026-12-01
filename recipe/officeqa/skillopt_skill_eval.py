import argparse
import asyncio
import fcntl
import hashlib
from pathlib import Path

from recipe.agent_benchmarks.run_suite import read, write
from recipe.officeqa import v17 as office


async def run(root, source, skill_file, source_url, benchmark='officeqa'):
    if benchmark not in {'officeqa', 'spreadsheetbench'}:
        raise ValueError('Unsupported public-skill benchmark')
    adapter = office
    if benchmark == 'spreadsheetbench':
        from recipe.spreadsheet_evolution import v17
        adapter = v17
    root.mkdir(parents=True, exist_ok=True)
    if (root/'summary.json').exists():
        return read(root/'summary.json')
    skill = skill_file.read_text()
    if not skill.strip():
        raise ValueError('The supplied skill is empty')
    splits = read(source/'splits.json')
    adapter.validate_splits(splits)
    baseline = read(source/'baseline/summary.json')
    if baseline.get('state') != 'complete' or baseline.get('errors') or baseline['total'] != len(splits['test']):
        raise ValueError('Require a completed same-protocol baseline')
    display = 'OfficeQA' if benchmark == 'officeqa' else 'SpreadsheetBench'
    manifest = {'method': f'Evaluate the unmodified public SkillOpt {display} skill; no evolution',
        'source_url': source_url, 'skill_sha256': hashlib.sha256(skill.encode()).hexdigest(),
        'source_root': str(source.resolve()), 'baseline': baseline, 'test_ids': splits['test'],
        'model': 'Qwen3.5-4B Instruct', 'temperature': 1., 'thinking': False,
        'actor_context': 32768, 'max_tool_turns': 24, 'max_completion_tokens': 16384,
        'tools': ['glob', 'read', 'grep'], 'search_mode': 'offline', 'skill_modified': False,
        'protocol_sha256': hashlib.sha256(adapter.PROTOCOL.encode()).hexdigest()}
    if benchmark == 'spreadsheetbench':
        for key in ['max_tool_turns', 'tools', 'search_mode']:
            manifest.pop(key)
        manifest.update(benchmark='SpreadsheetBench Verified 400', max_code_generation_rounds=30,
            max_completion_tokens=4096, test_cases_per_task=1, evaluation='native hard restriction',
            split_counts={key: len(ids) for key, ids in splits.items()})
    if (root/'manifest.json').exists() and read(root/'manifest.json') != manifest:
        raise ValueError('Cannot resume with a different skill or protocol')
    write(root/'manifest.json', manifest)
    (root/'skill.md').write_text(skill)
    state = {'skills': skill, 'skill_entries': [], 'omit_initial_skill': True,
             'workflow': {}, 'adapter': None}
    write(root/'status.json', {'state': 'running', 'stage': 'test', 'total': len(splits['test'])})
    result = await adapter.phase(root/'test', splits['test'], state, 1, root.name)
    summary = {'state': 'complete', 'baseline': baseline, 'test': result,
        'delta_correct': result['passed']-baseline['passed'], 'manifest': str(root/'manifest.json')}
    write(root/'summary.json', summary)
    write(root/'status.json', {'state': 'complete'})
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--skill', type=Path, required=True)
    parser.add_argument('--source-url', required=True)
    parser.add_argument('--benchmark', choices=['officeqa', 'spreadsheetbench'], default='officeqa')
    args = parser.parse_args()
    root = args.output.resolve(); root.mkdir(parents=True, exist_ok=True)
    lock = (root/'queue.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    asyncio.run(run(root, args.source.resolve(), args.skill.resolve(), args.source_url, args.benchmark))


if __name__ == '__main__':
    main()
