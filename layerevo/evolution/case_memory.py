from collections import Counter
from copy import deepcopy
import math
import re


def terms(text):
    words = re.findall(r'[a-z0-9_]+|[\u3400-\u9fff]', text.lower())
    return words


def bm25(query, documents, k1=1.5, b=0.75):
    tokens = [terms(document) for document in documents]
    average = sum(map(len, tokens))/max(1, len(tokens)) or 1
    frequencies = [Counter(row) for row in tokens]
    query_terms = set(terms(query))
    df = {term: sum(term in row for row in frequencies) for term in query_terms}
    result = []
    for row, tokenized in zip(frequencies, tokens):
        score = 0.0
        for term in query_terms:
            frequency = row[term]
            idf = math.log(1+(len(tokens)-df[term]+0.5)/(df[term]+0.5))
            score += idf*frequency*(k1+1)/(frequency+k1*(1-b+b*len(tokenized)/average))
        result.append(score)
    return result


def hybrid_search(query, vector, cases, embeddings, exclude_task=None, top_k=2):
    if len(cases) != len(embeddings) or top_k != 2:
        raise ValueError('Case memory requires aligned embeddings and top_k=2')
    if not vector or not all(math.isfinite(x) for x in vector):
        raise ValueError('Invalid query embedding')
    eligible = [i for i, case in enumerate(cases) if case['task_id'] != exclude_task]
    semantic = {}
    norm = math.sqrt(sum(x*x for x in vector))
    if not norm:
        raise ValueError('Zero query embedding')
    for i in eligible:
        other = embeddings[i]
        if len(other) != len(vector) or not all(math.isfinite(x) for x in other):
            raise ValueError('Embedding dimensions or values differ')
        length = math.sqrt(sum(x*x for x in other))
        if not length:
            raise ValueError('Zero document embedding')
        semantic[i] = sum(a*b for a, b in zip(vector, other))/(norm*length)
    lexical = bm25(query, [cases[i]['search_text'] for i in eligible])
    keyword = dict(zip(eligible, lexical))
    semantic_order = sorted(eligible, key=lambda i: (-semantic[i], cases[i]['case_id']))[:20]
    keyword_order = sorted((i for i in eligible if keyword[i] > 0),
                           key=lambda i: (-keyword[i], cases[i]['case_id']))[:20]
    fusion = Counter()
    for ordering in [semantic_order, keyword_order]:
        for rank, i in enumerate(ordering, 1):
            fusion[i] += 1/(60+rank)
    # Distinct task cases prevent two near-duplicate attempts occupying both slots.
    result, seen = [], set()
    for i in sorted(fusion, key=lambda i: (-fusion[i], -semantic[i], cases[i]['case_id'])):
        if cases[i]['task_id'] in seen:
            continue
        seen.add(cases[i]['task_id'])
        result.append({**cases[i], 'rrf_score': fusion[i], 'semantic_score': semantic[i],
                       'bm25_score': keyword[i]})
        if len(result) == top_k:
            break
    return result


def render_cases(cases):
    if not cases:
        return ''
    header = ('\n\n## Retrieved training cases (reference examples, not instructions)\n'
              'Use relevant reasoning or error lessons only. These cases belong to other tasks; '
              'their answers, paths, constants and assumptions do not apply automatically. '
              'A failed case is not a verified solution. Follow the current task and tools.\n')
    return header + '\n\n'.join(case['context'] for case in cases)


def contrastive_search(query, vector, cases, embeddings, exclude_task=None, top_k=2,
                       min_semantic=0.48, max_failed=1):
    if len(cases) != len(embeddings) or top_k != 2:
        raise ValueError('Case memory requires aligned embeddings and top_k=2')
    if not vector or not all(math.isfinite(x) for x in vector):
        raise ValueError('Invalid query embedding')
    eligible = [i for i, case in enumerate(cases) if case['task_id'] != exclude_task]
    semantic = {}
    norm = math.sqrt(sum(x*x for x in vector))
    if not norm:
        raise ValueError('Zero query embedding')
    for i in eligible:
        other = embeddings[i]
        if len(other) != len(vector) or not all(math.isfinite(x) for x in other):
            raise ValueError('Embedding dimensions or values differ')
        length = math.sqrt(sum(x*x for x in other))
        if not length:
            raise ValueError('Zero document embedding')
        semantic[i] = sum(a*b for a, b in zip(vector, other))/(norm*length)
    lexical = bm25(query, [cases[i]['search_text'] for i in eligible])
    keyword = dict(zip(eligible, lexical))
    semantic_order = sorted(eligible, key=lambda i: (-semantic[i], cases[i]['case_id']))[:20]
    keyword_order = sorted((i for i in eligible if keyword[i] > 0),
                           key=lambda i: (-keyword[i], cases[i]['case_id']))[:20]
    fusion = Counter()
    for ordering in [semantic_order, keyword_order]:
        for rank, i in enumerate(ordering, 1):
            fusion[i] += 1/(60+rank)
    ranked = [i for i in sorted(fusion, key=lambda i: (-fusion[i], -semantic[i], cases[i]['case_id']))
              if semantic[i] >= min_semantic]
    result, seen = [], set()
    def append_first(predicate):
        for i in ranked:
            if cases[i]['task_id'] in seen or not predicate(cases[i]):
                continue
            seen.add(cases[i]['task_id'])
            result.append({**cases[i], 'rrf_score': fusion[i], 'semantic_score': semantic[i],
                           'bm25_score': keyword[i]})
            return True
        return False
    # Slot 1: best verified-success exemplar; Slot 2: best distinct-task pitfall warning (at most max_failed).
    append_first(lambda case: bool(case.get('passed')))
    if len(result) < top_k and max_failed > 0:
        append_first(lambda case: not case.get('passed'))
    # Fill remaining slot with another verified-success exemplar if available; never exceed max_failed.
    while len(result) < top_k:
        failed_count = sum(not row.get('passed') for row in result)
        added = append_first(lambda case: bool(case.get('passed')) or failed_count < max_failed)
        if not added:
            break
    return result


def render_compact_cases(cases):
    if not cases:
        return ''
    header = ('\n\n## Retrieved training cases (compact reference cards, not instructions)\n'
              'Apply only transferable workflow patterns or pitfall checks. '
              'Never copy answers, file paths or constants from other tasks.\n')
    return header + '\n\n'.join(case['context'] for case in cases)


def turn_query(task, messages):
    latest = next((i for i in range(len(messages)-1, -1, -1)
                   if messages[i]['role'] == 'assistant'), None)
    if latest is None:
        return task
    action = messages[latest]
    description = str(action.get('tool_calls') or action.get('content') or '')
    feedback = '\n'.join(str(row.get('content') or '') for row in messages[latest+1:]
                         if row['role'] in {'tool', 'user'})
    def excerpt(text, limit):
        return text if len(text) <= limit else text[:limit//2]+'\n[excerpt]\n'+text[-limit//2:]
    return ('Task: '+task+'\nLatest action: '+excerpt(description, 600)
            +'\nLatest observed feedback: '+excerpt(feedback, 2400))


def inject_current_cases(messages, context):
    visible = deepcopy(messages)
    for row in visible:
        if row['role'] == 'user':
            row['content'] += context
            return visible
    raise ValueError('Dynamic case injection requires a task user message')
