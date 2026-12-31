"""Weighted dual-channel (dense cosine + normalized BM25) episodic case memory."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
import math
import re


def terms(text: str) -> list[str]:
    return re.findall(r'[a-z0-9_]+|[\u3400-\u9fff]', str(text).lower())


def bm25(query: str, documents: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    tokens = [terms(document) for document in documents]
    average = sum(map(len, tokens)) / max(1, len(tokens)) or 1.0
    frequencies = [Counter(row) for row in tokens]
    query_terms = set(terms(query))
    df = {term: sum(term in row for row in frequencies) for term in query_terms}
    result = []
    for row, tokenized in zip(frequencies, tokens):
        score = 0.0
        for term in query_terms:
            frequency = row[term]
            idf = math.log(1 + (len(tokens) - df[term] + 0.5) / (df[term] + 0.5))
            score += idf * frequency * (k1 + 1) / (frequency + k1 * (1 - b + b * len(tokenized) / average))
        result.append(score)
    return result


def bm25_with_norm(
    query: str,
    documents: list[str],
    k1: float = 1.5,
    b: float = 0.75,
) -> tuple[list[float], list[float]]:
    """Compute raw BM25 scores alongside query-normalized BM25 scores in [0, 1]."""
    tokens = [terms(document) for document in documents]
    average = sum(map(len, tokens)) / max(1, len(tokens)) or 1.0
    frequencies = [Counter(row) for row in tokens]
    query_terms = set(terms(query))
    df = {term: sum(term in row for row in frequencies) for term in query_terms}
    idf_map = {
        term: math.log(1 + (len(tokens) - df[term] + 0.5) / (df[term] + 0.5))
        for term in query_terms
    }
    max_possible = sum(idf_map[term] * (k1 + 1) for term in query_terms)
    scores, norms = [], []
    for row, tokenized in zip(frequencies, tokens):
        score = 0.0
        for term in query_terms:
            frequency = row[term]
            if frequency:
                score += (
                    idf_map[term]
                    * frequency
                    * (k1 + 1)
                    / (frequency + k1 * (1 - b + b * len(tokenized) / average))
                )
        scores.append(score)
        norms.append((score / max_possible) if max_possible > 0 else 0.0)
    return scores, norms


def weighted_hybrid_search(
    query: str,
    vector: list[float],
    cases: list[dict],
    embeddings: list[list[float]],
    exclude_task: str | None = None,
    top_k: int = 2,
    alpha: float = 0.6,
    min_fused: float = 0.0,
    max_failed: int = 1,
) -> list[dict]:
    """Rank training cases by alpha * cosine + (1 - alpha) * bm25_norm with relevance gating."""
    if len(cases) != len(embeddings) or top_k < 1:
        raise ValueError('Case memory requires aligned embeddings and positive top_k')
    if not vector or not all(math.isfinite(x) for x in vector):
        raise ValueError('Invalid query embedding')
    eligible = [i for i, case in enumerate(cases) if case['task_id'] != exclude_task]
    semantic = {}
    norm = math.sqrt(sum(x * x for x in vector))
    if not norm:
        raise ValueError('Zero query embedding')
    for i in eligible:
        other = embeddings[i]
        if len(other) != len(vector) or not all(math.isfinite(x) for x in other):
            raise ValueError('Embedding dimensions or values differ')
        length = math.sqrt(sum(x * x for x in other))
        if not length:
            raise ValueError('Zero document embedding')
        semantic[i] = sum(a * b for a, b in zip(vector, other)) / (norm * length)
    bm25_scores, bm25_norms = bm25_with_norm(query, [cases[i]['search_text'] for i in eligible])
    keyword = dict(zip(eligible, bm25_scores))
    norm_map = dict(zip(eligible, bm25_norms))
    fused = {i: alpha * semantic[i] + (1.0 - alpha) * norm_map[i] for i in eligible}
    ranked = [
        i for i in sorted(eligible, key=lambda i: (-fused[i], -semantic[i], cases[i]['case_id']))
        if fused[i] >= min_fused
    ]
    result, seen = [], set()
    for i in ranked:
        if cases[i]['task_id'] in seen:
            continue
        failed_count = sum(not row.get('passed') for row in result)
        if not cases[i].get('passed') and failed_count >= max_failed:
            continue
        seen.add(cases[i]['task_id'])
        result.append({
            **cases[i],
            'fused_score': fused[i],
            'semantic_score': semantic[i],
            'bm25_score': keyword[i],
            'bm25_norm': norm_map[i],
        })
        if len(result) == top_k:
            break
    return result


def render_compact_cases(selected: list[dict]) -> str:
    """Render concise distilled success/pitfall case cards (empty string when gated out)."""
    if not selected:
        return ''
    header = (
        '\n\n## Retrieved training cases (distilled reference; adapt to the current task)\n'
        'Use verified workflows as adaptable guidance and avoid documented pitfalls; '
        'never copy task-specific entities, paths, or literal answers.\n'
    )
    return header + '\n\n'.join(row['context'] for row in selected)


def _message_text(message: dict) -> str:
    content = message.get('content', '')
    if isinstance(content, list):
        content = '\n'.join(
            part.get('text', '') for part in content if isinstance(part, dict) and part.get('type') == 'text'
        )
    parts = [str(content or '').strip()]
    if message.get('tool_calls'):
        parts.append(' '.join(
            f"{call.get('function', {}).get('name', '')}({call.get('function', {}).get('arguments', '')})"
            for call in message['tool_calls']
        ))
    return '\n'.join(part for part in parts if part)


def turn_query(base_query: str, messages: list[dict]) -> str:
    """Build dynamic retrieval query from the task statement and most recent turn."""
    recent_action = next((_message_text(m) for m in reversed(messages) if m.get('role') == 'assistant'), '')
    recent_feedback = [
        _message_text(m) for m in reversed(messages) if m.get('role') in {'user', 'tool'}
    ]
    latest = recent_feedback[0] if len(recent_feedback) > 1 else ''
    parts = [str(base_query).strip()]
    if recent_action:
        parts.append('Latest action:\n' + recent_action[-600:])
    if latest:
        parts.append('Latest observation:\n' + latest[-2400:])
    return '\n\n'.join(parts)


def inject_current_cases(messages: list[dict], context: str) -> list[dict]:
    """Attach retrieved cases to the latest user/tool turn without mutating history."""
    updated = deepcopy(messages)
    if not context:
        return updated
    for message in reversed(updated):
        if message.get('role') in {'user', 'tool'}:
            content = message.get('content', '')
            if isinstance(content, list):
                message['content'] = [*content, {'type': 'text', 'text': context}]
            else:
                message['content'] = str(content or '') + context
            return updated
    return updated
