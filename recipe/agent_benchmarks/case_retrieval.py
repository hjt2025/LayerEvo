import asyncio
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import urllib.request
import uuid

from layerevo.evolution.case_memory import (
    contrastive_search,
    hybrid_search,
    render_cases,
    render_compact_cases,
    turn_query,
    weighted_hybrid_search,
)
from recipe.agent_benchmarks.run_suite import read, write

ENDPOINT = 'http://127.0.0.1:28196/v1/embeddings'
QUERY_INSTRUCTION = 'Given an agent task, retrieve relevant successful cases and observed failure lessons to help solve it.'


def clipped(text, limit):
    text = str(text)
    if len(text) <= limit: return text
    marker = '\n[intermediate text omitted; not a complete observation]\n'
    budget = limit-len(marker)
    return text[:budget*2//3]+marker+text[-(budget-budget*2//3):]


def build_cases(memory, train_ids):
    allowed = set(train_ids)
    phases, cases = {}, {}
    for record in memory:
        task = record['source_task_id']
        if task not in allowed:
            raise ValueError('Case memory may contain training identities only')
        phase = Path(record['source_phase']).resolve()
        if phase.name != 'train':
            raise ValueError('Case evidence must come from a training phase')
        if phase not in phases:
            phases[phase] = {}
            for sample in range(1, 9):
                f = phase/f'sample{sample:02d}.json'
                if f.exists():
                    for row in read(f):
                        key = (row['task_id'], row['passed'])
                        length = len(json.dumps(row['steps']))
                        observed = sum(bool(str(step.get('observation', '')).strip()) for step in row['steps'])
                        priority = (length, row['sample']) if row['passed'] else (-observed, length, row['sample'])
                        old = phases[phase].get(key)
                        if old is None or priority < old[0]:
                            phases[phase][key] = (priority, row)
        rows = [phases[phase][(task, passed)][1] for passed in [True, False]
                if (task, passed) in phases[phase]]
        if not rows:
            raise ValueError('Missing raw training case evidence')
        for passed in [True, False]:
            choices = [row for row in rows if row['passed'] is passed]
            if not choices:
                continue
            row = min(choices, key=lambda r: (len(json.dumps(r['steps'])), r['sample']))
            question = row['initial_observation'].split('### Frozen execution strategy')[0].split('## Retrieved training cases')[0]
            if '### instruction' in question:
                question = question[question.index('### instruction'):]
            abstract = {'applicability': record.get('applicability'),
                        'successful_procedure': record.get('successful_procedure') if passed else None,
                        'observed_problems': record.get('other_reflection', {}).get('observed_problems', []) if not passed else []}
            selected = list(range(len(row['steps'])))
            if len(selected) > 4:
                selected = selected[:2] + selected[-2:]
            excerpts = []
            for i in selected:
                step = row['steps'][i]
                excerpts.append(f'Step {i+1}/{len(row["steps"])}\nAction: '+clipped(step['action'], 650)
                    +'\nObserved feedback: '+clipped(step['observation'], 400))
            outcome = 'environment-verified success' if passed else 'failed attempt; not a verified repair'
            context = (f'Case {task}, sample {row["sample"]}: {outcome}\nTask: '+clipped(question, 1500)
                +'\nExperience notes (model-generated; may be imperfect): '+clipped(json.dumps(abstract, ensure_ascii=False), 1000)
                +'\nRecorded action/feedback excerpts:\n'+'\n'.join(excerpts))
            case = {'case_id': f'{task}-{int(passed)}', 'task_id': task, 'passed': passed,
                'context': context, 'search_text': clipped(question, 3000)+'\n'+clipped(json.dumps(abstract, ensure_ascii=False), 2000),
                'source_phase': str(phase), 'sample': row['sample'],
                'excerpted': len(selected) != len(row['steps'])}
            # Later records replace the same task/outcome, not unrelated cases.
            cases[(task, passed)] = case
    return sorted(cases.values(), key=lambda case: case['case_id'])


def build_compact_cases(memory, train_ids):
    """Build compact, distilled case cards for v2.8 contrastive retrieval.

    Success cards keep a short task summary, the verified successful procedure, and one
    compact representative step. Failure cards keep only a short task summary and observed
    problems (no raw failed action dumps) to avoid context bloat and imitation of errors.
    """
    allowed = set(train_ids)
    phases, cases = {}, {}
    for record in memory:
        task = record['source_task_id']
        if task not in allowed:
            raise ValueError('Case memory may contain training identities only')
        phase = Path(record['source_phase']).resolve()
        if phase.name != 'train':
            raise ValueError('Case evidence must come from a training phase')
        if phase not in phases:
            phases[phase] = {}
            for sample in range(1, 9):
                f = phase/f'sample{sample:02d}.json'
                if f.exists():
                    for row in read(f):
                        key = (row['task_id'], row['passed'])
                        length = len(json.dumps(row['steps']))
                        observed = sum(bool(str(step.get('observation', '')).strip()) for step in row['steps'])
                        priority = (length, row['sample']) if row['passed'] else (-observed, length, row['sample'])
                        old = phases[phase].get(key)
                        if old is None or priority < old[0]:
                            phases[phase][key] = (priority, row)
        rows = [phases[phase][(task, passed)][1] for passed in [True, False]
                if (task, passed) in phases[phase]]
        if not rows:
            raise ValueError('Missing raw training case evidence')
        for passed in [True, False]:
            choices = [row for row in rows if row['passed'] is passed]
            if not choices:
                continue
            row = min(choices, key=lambda r: (len(json.dumps(r['steps'])), r['sample']))
            question = row['initial_observation'].split('### Frozen execution strategy')[0].split('## Retrieved training cases')[0]
            if '### instruction' in question:
                question = question[question.index('### instruction'):]
            problems = record.get('other_reflection', {}).get('observed_problems', [])
            proc = record.get('successful_procedure')
            abstract = {'applicability': record.get('applicability'),
                        'successful_procedure': proc if passed else None,
                        'observed_problems': problems if not passed else []}
            if passed:
                steps_list = (proc or {}).get('steps') or []
                completion = (proc or {}).get('completion') or ''
                proc_lines = '\n'.join(f'- {s}' for s in steps_list[:6])
                key_step = row['steps'][-1] if row['steps'] else {'action': '', 'observation': ''}
                step_excerpt = ('Key step (last of ' + str(len(row['steps'])) + '): '
                                + clipped(key_step['action'], 320)
                                + ' | Feedback: ' + clipped(key_step['observation'], 180))
                context = (f'[Verified Success Card | {task}]\n'
                           f'Task: {clipped(question, 420)}\n'
                           + (f'Workflow:\n{clipped(proc_lines, 550)}\n' if proc_lines else '')
                           + (f'Completion: {clipped(completion, 180)}\n' if completion else '')
                           + step_excerpt)
            else:
                if not problems:
                    # Skip failed cases that have no concrete observed problems to warn about.
                    continue
                prob_lines = '\n'.join(f'- {p}' for p in problems[:4])
                context = (f'[Failure Pitfall Card | {task} | do not imitate]\n'
                           f'Task: {clipped(question, 320)}\n'
                           f'Observed pitfalls to avoid:\n{clipped(prob_lines, 480)}')
            case = {'case_id': f'{task}-{int(passed)}', 'task_id': task, 'passed': passed,
                'context': context,
                'search_text': clipped(question, 3000)+'\n'+clipped(json.dumps(abstract, ensure_ascii=False), 2000),
                'source_phase': str(phase), 'sample': row['sample'],
                'excerpted': True}
            cases[(task, passed)] = case
    return sorted(cases.values(), key=lambda case: case['case_id'])


def embed(texts, *, timeout=300):
    if not texts: return []
    endpoint = os.environ.get('LAYEREVO_EMBEDDING_ENDPOINT', ENDPOINT)
    request = urllib.request.Request(endpoint, data=json.dumps({
        'model': 'qwen3-embedding-0.6b', 'input': texts}).encode(),
        headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        rows = json.load(response)['data']
    if len(rows) != len(texts) or {row['index'] for row in rows} != set(range(len(texts))):
        raise ValueError('Incomplete embedding response')
    return [row['embedding'] for row in sorted(rows, key=lambda row: row['index'])]


async def prepare_lookup(root, ids, state, seed_memory, train_ids, query_builder, cache,
                         dynamic=False, compact_contrastive=False, min_semantic=0.48,
                         weighted_fusion=False, alpha=0.6, min_fused=0.40, max_failed=1):
    if weighted_fusion and compact_contrastive:
        raise ValueError('Specify either weighted_fusion or compact_contrastive, not both')
    records = read(seed_memory)
    bank = state.get('case_memory_bank_path') if 'case_memory_bank_path' in state else state.get('skill_memory_path')
    if bank:
        records += read(Path(bank))
    compact = bool(compact_contrastive or weighted_fusion)
    builder = build_compact_cases if compact else build_cases
    cases = await asyncio.to_thread(builder, records, train_ids)
    if len({case['task_id'] for case in cases}) < 3:
        raise ValueError('Case retrieval requires at least three distinct training tasks')
    queries = [query_builder(task) for task in ids]
    root.mkdir(parents=True, exist_ok=True)
    output = root/'case_memory_context.json'
    fingerprint_path = root/'case_memory_fingerprint.json'
    if weighted_fusion:
        mode_meta = {
            'mode': 'weighted-fused-compact-v1',
            'alpha': float(alpha),
            'min_fused': float(min_fused),
            'max_failed': int(max_failed),
        }
    elif compact_contrastive:
        mode_meta = {'mode': 'contrastive-compact-v28', 'min_semantic': min_semantic}
    else:
        mode_meta = {}
    fingerprint = {'sha256': hashlib.sha256(json.dumps({'cases': cases,
        'queries': list(zip(ids, queries)), 'model': 'Qwen3-Embedding-0.6B',
        **mode_meta},
        ensure_ascii=False, sort_keys=True).encode()).hexdigest()}
    def finish():
        augmented = {**state, '_case_memory_file': str(output.resolve()),
                     '_case_memory_sha256': hashlib.sha256(output.read_bytes()).hexdigest()}
        if dynamic:
            index_path = root/'case_memory_index.json'
            if index_path.exists():
                if read(index_path)['fingerprint'] != fingerprint['sha256']:
                    raise ValueError('Cannot change the dynamic case index on resume')
            else:
                embeddings = [read(cache/(hashlib.sha256(case['search_text'].encode()).hexdigest()+'.json'))
                              for case in cases]
                index_meta = (
                    {'selection_mode': 'weighted-fused-compact-v1', 'alpha': float(alpha),
                     'min_fused': float(min_fused), 'max_failed': int(max_failed)}
                    if weighted_fusion else
                    {'selection_mode': 'contrastive-compact-v28', 'min_semantic': min_semantic,
                     'max_failed': 1}
                    if compact_contrastive else {}
                )
                write(index_path, {'version': 'dynamic-case-memory-v1', 'cases': cases,
                    'embeddings': embeddings, 'queries': dict(zip(ids, queries)),
                    'fingerprint': fingerprint['sha256'], 'initial_lookup': str(output.resolve()),
                    **index_meta})
            if weighted_fusion and read(index_path).get('selection_mode') != 'weighted-fused-compact-v1':
                raise ValueError('Dynamic weighted retrieval requires a weighted-fused-compact-v1 index')
            if compact_contrastive and read(index_path).get('selection_mode') != 'contrastive-compact-v28':
                raise ValueError('Dynamic contrastive retrieval requires a contrastive index')
            augmented.update(_case_memory_dynamic=True, _case_memory_index=str(index_path.resolve()),
                _case_memory_index_sha256=hashlib.sha256(index_path.read_bytes()).hexdigest())
        return augmented
    if fingerprint_path.exists() and read(fingerprint_path) != fingerprint:
        raise ValueError('Cannot change case corpus or queries during phase resume')
    if output.exists():
        stored = read(output)
        if not fingerprint_path.exists():
            by_id = {case['case_id']: case for case in cases}
            compatible = (set(stored['lookup']) == set(ids) and stored['case_count'] == len(cases)
                          and stored['seed_memory'] == str(seed_memory))
            for task in ids:
                retrieved_ids = [row['case_id'] for row in stored['audit'].get(task, [])]
                if (len(retrieved_ids) != 2 or any(key not in by_id for key in retrieved_ids)
                        or any(by_id[key]['task_id'] == task for key in retrieved_ids)):
                    compatible = False
                    break
                if render_cases([by_id[key] for key in retrieved_ids]) != stored['lookup'][task]:
                    compatible = False
            if not compatible:
                raise ValueError('Existing retrieved contexts do not match the case corpus')
            write(fingerprint_path, fingerprint)
        # Freeze already selected contexts; GPU floating-point scoring need not be bit-identical.
        return finish()
    cache.mkdir(parents=True, exist_ok=True)
    vectors = []
    # Small persistent content cache avoids re-embedding an unchanged case every sample.
    for start in range(0, len(cases), 16):
        batch = cases[start:start+16]
        paths = [cache/(hashlib.sha256(case['search_text'].encode()).hexdigest()+'.json') for case in batch]
        missing = [i for i, path in enumerate(paths) if not path.exists()]
        if missing:
            generated = await asyncio.to_thread(embed, [batch[i]['search_text'] for i in missing])
            for i, vector in zip(missing, generated):
                temporary = paths[i].with_suffix('.'+uuid.uuid4().hex+'.tmp')
                write(temporary, vector)
                temporary.replace(paths[i])
        vectors.extend(read(path) for path in paths)
    query_vectors = []
    for start in range(0, len(queries), 16):
        query_vectors.extend(await asyncio.to_thread(embed,
            [f'Instruct: {QUERY_INSTRUCTION}\nQuery: {query}' for query in queries[start:start+16]]))
    lookup, audit = {}, {}
    for task, query, vector in zip(ids, queries, query_vectors):
        if weighted_fusion:
            found = weighted_hybrid_search(
                query, vector, cases, vectors, exclude_task=task, top_k=2,
                alpha=float(alpha), min_fused=float(min_fused), max_failed=int(max_failed),
            )
            lookup[task] = render_compact_cases(found)
            audit_keys = ['case_id', 'task_id', 'passed', 'source_phase', 'sample',
                          'fused_score', 'rrf_score', 'semantic_score', 'bm25_score', 'bm25_norm', 'excerpted']
        elif compact_contrastive:
            found = contrastive_search(query, vector, cases, vectors, exclude_task=task,
                                       min_semantic=min_semantic, max_failed=1)
            lookup[task] = render_compact_cases(found)
            audit_keys = ['case_id', 'task_id', 'passed', 'source_phase', 'sample',
                          'rrf_score', 'semantic_score', 'bm25_score', 'excerpted']
        else:
            found = hybrid_search(query, vector, cases, vectors, exclude_task=task)
            if len(found) != 2:
                raise ValueError('Each task must retrieve two distinct other-task cases')
            lookup[task] = render_cases(found)
            audit_keys = ['case_id', 'task_id', 'passed', 'source_phase', 'sample',
                          'rrf_score', 'semantic_score', 'bm25_score', 'excerpted']
        audit[task] = [{k: row[k] for k in audit_keys} for row in found]
    if weighted_fusion:
        fusion_desc = (
            f'Weighted dual-channel fusion {float(alpha):.2f}*cos + {1.0 - float(alpha):.2f}*bm25_norm, '
            f'top-2 ranked, min_fused={float(min_fused):.2f}, max_failed={int(max_failed)}'
        )
        payload_meta = {
            'selection_mode': 'weighted-fused-compact-v1',
            'alpha': float(alpha),
            'min_fused': float(min_fused),
            'max_failed': int(max_failed),
        }
    elif compact_contrastive:
        fusion_desc = 'BM25 + cosine RRF k=60, contrastive 1-success + 1-pitfall, min_semantic=' + str(min_semantic)
        payload_meta = {'selection_mode': 'contrastive-compact-v28', 'min_semantic': min_semantic, 'max_failed': 1}
    else:
        fusion_desc = 'BM25 + cosine, reciprocal rank fusion k=60'
        payload_meta = {}
    payload = {'lookup': lookup, 'audit': audit, 'top_k': 2,
               'fusion': fusion_desc,
               'seed_memory': str(seed_memory), 'case_count': len(cases),
               'training_identities_only': True, 'same_task_excluded': True,
               **payload_meta}
    if output.exists() and read(output) != payload:
        raise ValueError('Cannot change retrieved case contexts during phase resume')
    write(output, payload)
    write(fingerprint_path, fingerprint)
    return finish()


@lru_cache(maxsize=32)
def contexts(path):
    return read(Path(path))['lookup']


def for_task(state, task):
    path = state.get('_case_memory_file')
    if not path: return ''
    return contexts(path)[str(task)]


async def initial_context(state, task, sample):
    if not state.get('_case_memory_dynamic'):
        return for_task(state, task)
    index_path = state['_case_memory_index']
    index, _ = dynamic_index(str(index_path))
    messages = [{'role': 'user', 'content': index['queries'][str(task)]}]
    result = await asyncio.to_thread(
        retrieve_turn, index_path, task, messages,
        Path(state['_case_memory_file']).parent / 'dynamic_retrieval' / f'sample{sample:02d}',
        state['_case_memory_index_sha256'],
    )
    return result['context']


@lru_cache(maxsize=8)
def dynamic_index(path):
    source = Path(path)
    return read(source), hashlib.sha256(source.read_bytes()).hexdigest()


def append_case_context(observation, context):
    """Add retrieved cases to the current observation, preserving tool message roles."""
    if isinstance(observation, str):
        return observation + context
    if not observation:
        return [{'role': 'user', 'content': context}]
    return [*observation[:-1], {**observation[-1], 'content': observation[-1]['content'] + context}]


def append_episode_cases(messages, retrieval, additions, previous_cases):
    """Render append-only L2 while leaving the environment's raw history intact."""
    cases = tuple(retrieval['case_ids'])
    if cases and cases != previous_cases:
        additions[len(messages) - 1] = retrieval['context']
    visible = list(messages)
    for index, context in additions.items():
        row = visible[index]
        visible[index] = {**row, 'content': row['content'] + context}
    return visible, cases


def retrieve_turn(index_path, task, messages, audit_root, expected_sha=None):
    index, digest = dynamic_index(str(index_path))
    if expected_sha is not None and digest != expected_sha:
        raise ValueError('Dynamic index hash differs from the pinned policy')
    task = str(task)
    query = turn_query(index['queries'][task], messages)
    turn = sum(row['role'] == 'assistant' for row in messages)+1
    query_sha = hashlib.sha256((digest+'\n'+query).encode()).hexdigest()
    task_key = hashlib.sha256(task.encode()).hexdigest()[:16]
    trace = Path(audit_root)/task_key/f'turn{turn:02d}-{query_sha[:16]}.json'
    by_id = {row['case_id']: row for row in index['cases']}
    selection_mode = index.get('selection_mode')
    weighted = selection_mode == 'weighted-fused-compact-v1'
    contrastive = selection_mode in {'contrastive-compact-v28', 'hybrid-gated-compact'}
    compact = contrastive or weighted
    prefer_contrastive_pair = selection_mode == 'contrastive-compact-v28'
    if trace.exists():
        receipt = read(trace)
        if receipt['query_sha256'] != query_sha or receipt['index_sha256'] != digest:
            raise ValueError('Dynamic retrieval receipt changed')
        found = [by_id[key] for key in receipt['case_ids']]
    else:
        if turn == 1:
            selected = read(Path(index['initial_lookup']))['audit'][task]
            found = [{**by_id[row['case_id']], **row} for row in selected]
        else:
            vector = embed([f'Instruct: {QUERY_INSTRUCTION}\nQuery: {query}'])[0]
            if weighted:
                found = weighted_hybrid_search(
                    query, vector, index['cases'], index['embeddings'],
                    exclude_task=task, top_k=2,
                    alpha=index.get('alpha', 0.6),
                    min_fused=index.get('min_fused', 0.0),
                    max_failed=index.get('max_failed', 1),
                )
            elif contrastive:
                found = contrastive_search(query, vector, index['cases'], index['embeddings'],
                    exclude_task=task, min_semantic=index['min_semantic'], max_failed=index['max_failed'],
                    prefer_contrastive_pair=prefer_contrastive_pair,
                    bm25_or_min_ratio=index.get('bm25_or_min_ratio'))
            else:
                found = hybrid_search(query, vector, index['cases'], index['embeddings'], exclude_task=task)
        if any(row['task_id'] == task for row in found):
            raise ValueError('Dynamic retrieval cannot include same-task cases')
        bm25_or_thr = index.get('bm25_or_min_ratio')
        if weighted:
            min_f = index.get('min_fused', 0.0)
            if (len(found) > 2 or sum(not row.get('passed') for row in found) > index.get('max_failed', 1)
                    or any(row['fused_score'] < min_f for row in found)):
                raise ValueError('Dynamic weighted retrieval violates relevance or pitfall limits')
        elif contrastive:
            if (len(found) > 2 or sum(not row.get('passed') for row in found) > index['max_failed']
                    or any(row['semantic_score'] < index['min_semantic']
                           and not (bm25_or_thr is not None and row.get('bm25_ratio', 0.0) >= bm25_or_thr)
                           for row in found)):
                raise ValueError('Dynamic contrastive retrieval violates relevance or pitfall limits')
        elif len(found) != 2:
            raise ValueError('Dynamic retrieval must return two other-task cases')
        rank_keys = ['case_id', 'semantic_score', 'bm25_score', 'rrf_score']
        extra_keys = ('bm25_ratio', 'bm25_norm', 'fused_score')
        receipt = {'task_id': task, 'turn': turn, 'query': query, 'query_sha256': query_sha,
            'index_sha256': digest, 'case_ids': [row['case_id'] for row in found],
            'ranking': [{**{key: row[key] for key in rank_keys},
                         **{ek: row[ek] for ek in extra_keys if ek in row}}
                        for row in found], 'persistent_history_modified': False,
            **({'selection_mode': index['selection_mode'], 'alpha': index.get('alpha', 0.6),
                'min_fused': index.get('min_fused', 0.0), 'max_failed': index.get('max_failed', 1)}
               if weighted else
               {'selection_mode': index['selection_mode'], 'min_semantic': index['min_semantic'],
                'max_failed': index['max_failed'],
                **({'bm25_or_min_ratio': bm25_or_thr} if bm25_or_thr is not None else {})}
               if contrastive else {})}
        write(trace, receipt)
    context = render_compact_cases(found) if compact else render_cases(found)
    return {'context': context, 'audit_path': str(trace.resolve()), 'case_ids': receipt['case_ids']}
