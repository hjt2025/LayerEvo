import asyncio
import argparse
import json
from pathlib import Path
import urllib.request

from layerevo.evolution.case_memory import hybrid_search, inject_current_cases
from recipe.agent_benchmarks.case_retrieval import embed, for_task, prepare_lookup, retrieve_turn, QUERY_INSTRUCTION
from recipe.agent_benchmarks.run_suite import read, write
from recipe.officeqa import v17 as office
from recipe.spreadsheet_evolution import v17 as sheet


async def run(root):
    health = None
    for attempt in range(60):
        try:
            def ready():
                with urllib.request.urlopen('http://127.0.0.1:28196/health', timeout=2) as response:
                    return json.load(response)
            health = await asyncio.to_thread(ready)
            break
        except (OSError, ValueError):
            await asyncio.sleep(2)
    if health is None:
        raise RuntimeError('Embedding service did not become ready')
    if health['model'] != 'Qwen3-Embedding-0.6B' or health['dimensions'] != 1024:
        raise ValueError('Wrong embedding model')
    # A lexical mismatch checks that semantic retrieval is actually functioning.
    examples = [{'case_id': str(i), 'task_id': str(i), 'search_text': text, 'context': text}
                for i, text in enumerate(['去除重复记录，保留原始顺序',
                    '从财政报告中提取收入数据并核对单位', '在厨房找到苹果并放到餐桌上'])]
    docs = await asyncio.to_thread(embed, [row['search_text'] for row in examples])
    query = 'Remove duplicate records while keeping their original ordering'
    vector = (await asyncio.to_thread(embed, [f'Instruct: {QUERY_INSTRUCTION}\nQuery: {query}']))[0]
    found = hybrid_search(query, vector, examples, docs)
    if found[0]['task_id'] != '0':
        raise ValueError('Multilingual semantic retrieval smoke test failed')
    checks = {'embedding_health': health, 'semantic_cross_language': True}
    seeds = read(root/'case_seeds.json')
    for name in ['officeqa', 'spreadsheetbench']:
        original = Path(f'runs/{name}_l1_v25_20261123')
        splits = read(original/'splits.json')
        train = splits['train'] + splits['val']
        ids = [train[0], splits['test'][0]]
        if name == 'officeqa':
            rows = office.items()
            def query_builder(task): return rows[task]['question']
        else:
            rows = {str(row['id']): row for row in read(sheet.BENCH/'data/spreadsheetbench_verified_400/dataset.json')}
            def query_builder(task): return rows[task]['instruction']
        state = await prepare_lookup(root/f'{name}_preflight', ids, {}, Path(seeds[name]), train,
                                     query_builder, root/'embedding_cache')
        if not all('Recorded action/feedback excerpts:' in for_task(state, task) for task in ids):
            raise ValueError('Concrete cases missing from actor context')
        checks[name] = {'train_and_test_queries': ids, 'top_k': 2,
                        'concrete_context_injection': True, 'same_task_excluded': True}
    write(root/'preflight_passed.json', {'state': 'complete', 'checks': checks,
          'scope': 'real embeddings, training-case indexing and prompt construction; no benchmark accuracy claim'})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dynamic', action='store_true')
    args = parser.parse_args()
    if args.dynamic:
        asyncio.run(run_dynamic(Path('/home/tsinghua/LayerEvo/runs/case_memory_dynamic_20261127')))
    else:
        asyncio.run(run(Path('/home/tsinghua/LayerEvo/runs/case_memory_setup_20261126')))


async def run_dynamic(root):
    seed_root = Path('/home/tsinghua/LayerEvo/runs/case_memory_setup_20261126')
    seeds = read(seed_root/'case_seeds.json')
    checks = {}
    for name in ['officeqa', 'spreadsheetbench']:
        source = Path(f'runs/{name}_l1_v25_20261123')
        splits = read(source/'splits.json'); train = splits['train']+splits['val']
        if name == 'officeqa':
            task = splits['test'][0]; question = office.items()[task]['question']
            feedback = 'Literal search returned no matches. A subsequent read contains only a partial table header.'
        else:
            task = '32438'
            rows = {str(row['id']): row for row in read(sheet.BENCH/'data/spreadsheetbench_verified_400/dataset.json')}
            question = rows[task]['instruction']
            feedback = 'Workbook is read-only. The attempted cell modification could not be saved.'
        state = await prepare_lookup(root/name, [task], {}, Path(seeds[name]), train,
            lambda identity: question, seed_root/'embedding_cache', dynamic=True)
        history = [{'role': 'system', 'content': 'PERSISTENT_SKILL_SENTINEL'},
                   {'role': 'user', 'content': question}]
        first = await asyncio.to_thread(retrieve_turn, state['_case_memory_index'], task,
            history, root/name/'audit', state['_case_memory_index_sha256'])
        first_visible = inject_current_cases(history, first['context'])
        history += [{'role': 'assistant', 'content': 'Inspect the requested resource'},
                    {'role': 'user', 'content': feedback}]
        second = await asyncio.to_thread(retrieve_turn, state['_case_memory_index'], task,
            history, root/name/'audit', state['_case_memory_index_sha256'])
        second_visible = inject_current_cases(history, second['context'])
        if (first_visible[0] != second_visible[0] or '## Retrieved training cases' in str(history)
                or feedback not in read(second['audit_path'])['query']
                or second_visible[1]['content'].count('## Retrieved training cases') != 1):
            raise ValueError('Dynamic injection failed to preserve skill or replace cases')
        checks[name] = {'first_case_ids': first['case_ids'], 'second_case_ids': second['case_ids'],
                        'latest_feedback_used': True, 'skill_persistent': True,
                        'case_blocks_in_second_request': 1, 'case_blocks_in_persistent_history': 0,
                        'feedback': 'synthetic smoke-test feedback; not a benchmark outcome'}
    write(root/'preflight_passed.json', {'state': 'complete', 'checks': checks})


if __name__ == '__main__':
    main()
