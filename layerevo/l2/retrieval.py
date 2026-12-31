"""Train-only episodic case bank builder, embedding cache, and static/dynamic retrieval."""

from __future__ import annotations

import asyncio
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import urllib.request
import uuid

from layerevo.io import read_json, write_json
from layerevo.l2.case_memory import (
    render_compact_cases,
    turn_query,
    weighted_hybrid_search,
)

DEFAULT_EMBEDDING_ENDPOINT = 'http://127.0.0.1:28197/v1/embeddings'
QUERY_INSTRUCTION = (
    'Given an agent task, retrieve relevant successful cases and observed failure lessons to help solve it.'
)
SELECTION_MODE = 'weighted_fusion'


def clipped(text: str, limit: int) -> str:
    text = str(text)
    if len(text) <= limit:
        return text
    marker = '\n[intermediate text omitted; not a complete observation]\n'
    budget = limit - len(marker)
    return text[: budget * 2 // 3] + marker + text[-(budget - budget * 2 // 3) :]


def build_compact_cases(memory: list[dict], train_ids: list[str]) -> list[dict]:
    """Distill evidence-separated compact success & pitfall cards from training trajectories."""
    allowed = set(train_ids)
    phases: dict[Path, dict] = {}
    cases: dict[tuple[str, bool], dict] = {}
    for record in memory:
        task = record['source_task_id']
        if task not in allowed:
            raise ValueError('Case memory may contain training identities only')
        phase_dir = Path(record['source_phase']).resolve()
        if phase_dir.name != 'train':
            raise ValueError('Case evidence must come from a training phase')
        if phase_dir not in phases:
            phases[phase_dir] = {}
            for sample in range(1, 9):
                f = phase_dir / f'sample{sample:02d}.json'
                if f.exists():
                    for row in read_json(f):
                        key = (row['task_id'], row['passed'])
                        length = len(json.dumps(row['steps']))
                        observed = sum(bool(str(step.get('observation', '')).strip()) for step in row['steps'])
                        priority = (length, row['sample']) if row['passed'] else (-observed, length, row['sample'])
                        old = phases[phase_dir].get(key)
                        if old is None or priority < old[0]:
                            phases[phase_dir][key] = (priority, row)
        rows = [
            phases[phase_dir][(task, passed)][1]
            for passed in (True, False)
            if (task, passed) in phases[phase_dir]
        ]
        if not rows:
            raise ValueError('Missing raw training case evidence')
        for passed in (True, False):
            choices = [row for row in rows if row['passed'] is passed]
            if not choices:
                continue
            row = min(choices, key=lambda r: (len(json.dumps(r['steps'])), r['sample']))
            question = (
                row['initial_observation']
                .split('### Frozen execution strategy')[0]
                .split('## Retrieved training cases')[0]
            )
            if '### instruction' in question:
                question = question[question.index('### instruction'):]
            problems = record.get('other_reflection', {}).get('observed_problems', [])
            proc = record.get('successful_procedure')
            abstract = {
                'applicability': record.get('applicability'),
                'successful_procedure': proc if passed else None,
                'observed_problems': problems if not passed else [],
            }
            if passed:
                steps_list = (proc or {}).get('steps') or []
                completion = (proc or {}).get('completion') or ''
                proc_lines = '\n'.join(f'- {s}' for s in steps_list[:6])
                key_step = row['steps'][-1] if row['steps'] else {'action': '', 'observation': ''}
                step_excerpt = (
                    f"Key step (last of {len(row['steps'])}): "
                    + clipped(key_step['action'], 320)
                    + ' | Feedback: '
                    + clipped(key_step['observation'], 180)
                )
                context = (
                    f'[Verified Success Card | {task}]\n'
                    f'Task: {clipped(question, 420)}\n'
                    + (f'Workflow:\n{clipped(proc_lines, 550)}\n' if proc_lines else '')
                    + (f'Completion: {clipped(completion, 180)}\n' if completion else '')
                    + step_excerpt
                )
            else:
                if not problems:
                    continue
                prob_lines = '\n'.join(f'- {p}' for p in problems[:4])
                context = (
                    f'[Failure Pitfall Card | {task} | do not imitate]\n'
                    f'Task: {clipped(question, 320)}\n'
                    f'Observed pitfalls to avoid:\n{clipped(prob_lines, 480)}'
                )
            cases[(task, passed)] = {
                'case_id': f'{task}-{int(passed)}',
                'task_id': task,
                'passed': passed,
                'context': context,
                'search_text': clipped(question, 3000) + '\n' + clipped(json.dumps(abstract, ensure_ascii=False), 2000),
                'source_phase': str(phase_dir),
                'sample': row['sample'],
                'excerpted': True,
            }
    return sorted(cases.values(), key=lambda case: case['case_id'])


def embed(texts: list[str], *, timeout: int = 300) -> list[list[float]]:
    if not texts:
        return []
    endpoint = os.environ.get('LAYEREVO_EMBEDDING_ENDPOINT', DEFAULT_EMBEDDING_ENDPOINT)
    request = urllib.request.Request(
        endpoint,
        data=json.dumps({'model': 'qwen3-embedding-0.6b', 'input': texts}).encode(),
        headers={'Content-Type': 'application/json'},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=timeout) as response:
        rows = json.load(response)['data']
    if len(rows) != len(texts) or {row['index'] for row in rows} != set(range(len(texts))):
        raise ValueError('Incomplete embedding response')
    return [row['embedding'] for row in sorted(rows, key=lambda row: row['index'])]


async def prepare_lookup(
    root: Path,
    ids: list[str],
    state: dict,
    seed_memory: Path,
    train_ids: list[str],
    query_builder,
    cache: Path,
    *,
    dynamic: bool = False,
    alpha: float = 0.6,
    min_fused: float = 0.40,
    max_failed: int = 1,
    top_k: int = 2,
) -> dict:
    records = read_json(seed_memory)
    bank = state.get('case_memory_bank_path') if 'case_memory_bank_path' in state else state.get('skill_memory_path')
    if bank:
        records += read_json(Path(bank))
    cases = await asyncio.to_thread(build_compact_cases, records, train_ids)
    if len({case['task_id'] for case in cases}) < 3:
        raise ValueError('Case retrieval requires at least three distinct training tasks')
    queries = [query_builder(task) for task in ids]
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    output = root / 'case_memory_context.json'
    fingerprint_path = root / 'case_memory_fingerprint.json'
    mode_meta = {
        'mode': SELECTION_MODE,
        'alpha': float(alpha),
        'min_fused': float(min_fused),
        'max_failed': int(max_failed),
        'top_k': int(top_k),
    }
    fingerprint = {
        'sha256': hashlib.sha256(
            json.dumps(
                {'cases': cases, 'queries': list(zip(ids, queries)), 'model': 'Qwen3-Embedding-0.6B', **mode_meta},
                ensure_ascii=False,
                sort_keys=True,
            ).encode()
        ).hexdigest()
    }

    def finish() -> dict:
        augmented = {
            **state,
            '_case_memory_file': str(output.resolve()),
            '_case_memory_sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
        }
        if dynamic:
            index_path = root / 'case_memory_index.json'
            if index_path.exists():
                if read_json(index_path)['fingerprint'] != fingerprint['sha256']:
                    raise ValueError('Cannot change the dynamic case index on resume')
            else:
                embeddings = [
                    read_json(cache / (hashlib.sha256(case['search_text'].encode()).hexdigest() + '.json'))
                    for case in cases
                ]
                write_json(
                    index_path,
                    {
                        'cases': cases,
                        'embeddings': embeddings,
                        'queries': dict(zip(ids, queries)),
                        'fingerprint': fingerprint['sha256'],
                        'initial_lookup': str(output.resolve()),
                        'selection_mode': SELECTION_MODE,
                        'alpha': float(alpha),
                        'min_fused': float(min_fused),
                        'max_failed': int(max_failed),
                        'top_k': int(top_k),
                    },
                )
            if read_json(index_path).get('selection_mode') != SELECTION_MODE:
                raise ValueError(f'Dynamic weighted retrieval requires a {SELECTION_MODE} index')
            augmented.update(
                _case_memory_dynamic=True,
                _case_memory_index=str(index_path.resolve()),
                _case_memory_index_sha256=hashlib.sha256(index_path.read_bytes()).hexdigest(),
            )
        return augmented

    if fingerprint_path.exists() and read_json(fingerprint_path) != fingerprint:
        raise ValueError('Cannot change case corpus or queries during phase resume')
    if output.exists():
        return finish()

    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    vectors = []
    for start in range(0, len(cases), 16):
        batch = cases[start : start + 16]
        paths = [cache / (hashlib.sha256(case['search_text'].encode()).hexdigest() + '.json') for case in batch]
        missing = [i for i, path in enumerate(paths) if not path.exists()]
        if missing:
            generated = await asyncio.to_thread(embed, [batch[i]['search_text'] for i in missing])
            for i, vector in zip(missing, generated):
                temporary = paths[i].with_suffix('.' + uuid.uuid4().hex + '.tmp')
                write_json(temporary, vector)
                temporary.replace(paths[i])
        vectors.extend(read_json(path) for path in paths)

    query_vectors = []
    for start in range(0, len(queries), 16):
        query_vectors.extend(
            await asyncio.to_thread(
                embed,
                [f'Instruct: {QUERY_INSTRUCTION}\nQuery: {query}' for query in queries[start : start + 16]],
            )
        )

    lookup, audit = {}, {}
    audit_keys = [
        'case_id', 'task_id', 'passed', 'source_phase', 'sample',
        'fused_score', 'semantic_score', 'bm25_score', 'bm25_norm', 'excerpted',
    ]
    for task, query, vector in zip(ids, queries, query_vectors):
        found = weighted_hybrid_search(
            query,
            vector,
            cases,
            vectors,
            exclude_task=task,
            top_k=int(top_k),
            alpha=float(alpha),
            min_fused=float(min_fused),
            max_failed=int(max_failed),
        )
        lookup[task] = render_compact_cases(found)
        audit[task] = [{k: row[k] for k in audit_keys} for row in found]

    fusion_desc = (
        f'Weighted dual-channel fusion {float(alpha):.2f}*cos + {1.0 - float(alpha):.2f}*bm25_norm, '
        f'top-{int(top_k)} ranked, min_fused={float(min_fused):.2f}, max_failed={int(max_failed)}'
    )
    payload = {
        'lookup': lookup,
        'audit': audit,
        'top_k': int(top_k),
        'fusion': fusion_desc,
        'seed_memory': str(seed_memory),
        'case_count': len(cases),
        'training_identities_only': True,
        'same_task_excluded': True,
        'selection_mode': SELECTION_MODE,
        'alpha': float(alpha),
        'min_fused': float(min_fused),
        'max_failed': int(max_failed),
    }
    if output.exists() and read_json(output) != payload:
        raise ValueError('Cannot change retrieved case contexts during phase resume')
    write_json(output, payload)
    write_json(fingerprint_path, fingerprint)
    return finish()


@lru_cache(maxsize=32)
def contexts(path: str) -> dict[str, str]:
    return read_json(Path(path))['lookup']


def for_task(state: dict | None, task: str) -> str:
    if not state:
        return ''
    path = state.get('_case_memory_file')
    if not path:
        return ''
    return contexts(path)[str(task)]


async def initial_context(state: dict, task: str, sample: int) -> str:
    if not state.get('_case_memory_dynamic'):
        return for_task(state, task)
    index_path = state['_case_memory_index']
    index, _ = dynamic_index(str(index_path))
    messages = [{'role': 'user', 'content': index['queries'][str(task)]}]
    result = await asyncio.to_thread(
        retrieve_turn,
        index_path,
        task,
        messages,
        Path(state['_case_memory_file']).parent / 'dynamic_retrieval' / f'sample{sample:02d}',
        state['_case_memory_index_sha256'],
    )
    return result['context']


@lru_cache(maxsize=8)
def dynamic_index(path: str) -> tuple[dict, str]:
    source = Path(path)
    return read_json(source), hashlib.sha256(source.read_bytes()).hexdigest()


def append_case_context(observation, context: str):
    """Add retrieved cases to the current observation, preserving tool message roles."""
    if not context:
        return observation
    if isinstance(observation, str):
        return observation + context
    if not observation:
        return [{'role': 'user', 'content': context}]
    return [*observation[:-1], {**observation[-1], 'content': observation[-1]['content'] + context}]


def append_episode_cases(messages: list[dict], retrieval: dict, additions: dict, previous_cases: tuple):
    """Render append-only L2 while leaving the environment's raw history intact."""
    cases = tuple(retrieval['case_ids'])
    if cases and cases != previous_cases:
        additions[len(messages) - 1] = retrieval['context']
    visible = list(messages)
    for index, context in additions.items():
        row = visible[index]
        visible[index] = {**row, 'content': row['content'] + context}
    return visible, cases


def retrieve_turn(index_path, task: str, messages: list[dict], audit_root: Path, expected_sha: str | None = None) -> dict:
    index, digest = dynamic_index(str(index_path))
    if expected_sha is not None and digest != expected_sha:
        raise ValueError('Dynamic index hash differs from the pinned policy')
    task = str(task)
    query = turn_query(index['queries'][task], messages)
    turn = sum(row['role'] == 'assistant' for row in messages) + 1
    query_sha = hashlib.sha256((digest + '\n' + query).encode()).hexdigest()
    task_key = hashlib.sha256(task.encode()).hexdigest()[:16]
    trace = Path(audit_root) / task_key / f'turn{turn:02d}-{query_sha[:16]}.json'
    by_id = {row['case_id']: row for row in index['cases']}
    top_k = int(index.get('top_k', 2))
    alpha = float(index.get('alpha', 0.6))
    min_fused = float(index.get('min_fused', 0.0))
    max_failed = int(index.get('max_failed', 1))

    if trace.exists():
        receipt = read_json(trace)
        if receipt['query_sha256'] != query_sha or receipt['index_sha256'] != digest:
            raise ValueError('Dynamic retrieval receipt changed')
        found = [by_id[key] for key in receipt['case_ids']]
    else:
        if turn == 1:
            selected = read_json(Path(index['initial_lookup']))['audit'][task]
            found = [{**by_id[row['case_id']], **row} for row in selected]
        else:
            vector = embed([f'Instruct: {QUERY_INSTRUCTION}\nQuery: {query}'])[0]
            found = weighted_hybrid_search(
                query,
                vector,
                index['cases'],
                index['embeddings'],
                exclude_task=task,
                top_k=top_k,
                alpha=alpha,
                min_fused=min_fused,
                max_failed=max_failed,
            )
        if any(row['task_id'] == task for row in found):
            raise ValueError('Dynamic retrieval cannot include same-task cases')
        if (
            len(found) > top_k
            or sum(not row.get('passed') for row in found) > max_failed
            or any(row['fused_score'] < min_fused for row in found)
        ):
            raise ValueError('Dynamic weighted retrieval violates relevance or pitfall limits')
        rank_keys = ('case_id', 'semantic_score', 'bm25_score', 'bm25_norm', 'fused_score')
        receipt = {
            'task_id': task,
            'turn': turn,
            'query': query,
            'query_sha256': query_sha,
            'index_sha256': digest,
            'case_ids': [row['case_id'] for row in found],
            'ranking': [{key: row[key] for key in rank_keys if key in row} for row in found],
            'persistent_history_modified': False,
            'selection_mode': SELECTION_MODE,
            'alpha': alpha,
            'min_fused': min_fused,
            'max_failed': max_failed,
        }
        write_json(trace, receipt)
    context = render_compact_cases(found)
    return {'context': context, 'audit_path': str(trace.resolve()), 'case_ids': receipt['case_ids']}
