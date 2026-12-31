"""OfficeQA multi-turn financial document QA adapter (50 / 24 / 172 split)."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from benchmarks.officeqa.prepare_corpus import DEFAULT_DOCS
from benchmarks.officeqa.vendor.skillopt import offline, tool_runtime
from benchmarks.officeqa.vendor.skillopt.evaluator import evaluate
from layerevo.io import REPO_ROOT, read_json
from layerevo.l2.case_memory import inject_current_cases
from layerevo.protocol import MAX_CONTEXT_TOKENS, truncate_observation_text
from layerevo.provider import template_messages, tokenizer

ROOT = Path(os.environ.get('LAYEREVO_DATA_ROOT', str(REPO_ROOT))) / 'data' / 'officeqa'
MAX_TOOL_TURNS = int(os.environ.get('OFFICEQA_MAX_TOOL_TURNS', '40'))
if not 1 <= MAX_TOOL_TURNS <= 256:
    raise ValueError('OFFICEQA_MAX_TOOL_TURNS must be between 1 and 256')
MAX_COMPLETION_TOKENS = 16384
CONTEXT_TOKENS = MAX_CONTEXT_TOKENS

PROTOCOL = (
    offline._build_system('', search_mode='offline', use_local_tools=True, max_tool_turns=MAX_TOOL_TURNS)
    + '\nLocal function schemas:\n'
    + json.dumps(offline._TOOL_SCHEMAS)
    + f'\nMaximum {MAX_TOOL_TURNS} model rounds INCLUDING the final answer. No web tools. '
      'Derive reusable document research skills; never memorize task IDs or answers.'
)


def validate_splits(splits: dict) -> None:
    if [len(splits[s]) for s in ('train', 'val', 'test')] != [50, 24, 172]:
        raise ValueError('Require official OfficeQA 50/24/172 split')
    if len(set(sum((splits[s] for s in ('train', 'val', 'test')), []))) != 246:
        raise ValueError('Overlapping OfficeQA task identities')


def l1_contract() -> dict:
    return {
        'interface': 'native function calls',
        'tool_schemas': offline._TOOL_SCHEMAS,
        'semantics': {
            'glob': {
                'scope': 'Only the candidate files provided in the task are accessible',
                'max_matches': tool_runtime._MAX_GLOB_MATCHES,
            },
            'read': {
                'start': '1-based line offset',
                'limit': 'requested line count',
                'max_returned_characters': tool_runtime._MAX_READ_CHARS,
                'truncation': 'A requested line window may be cut at the character cap without a marker; it is not a full-file read',
            },
            'grep': {
                'matching': 'case-insensitive literal substring, not regular expressions',
                'parameters': 'pattern and path only; no regex flag',
                'max_matches': tool_runtime._MAX_GREP_MATCHES,
                'empty': 'No literal match in this file; does not establish that the requested data is absent',
            },
        },
        'budget': {
            'model_rounds_including_final': MAX_TOOL_TURNS,
            'max_completion_tokens': MAX_COMPLETION_TOKENS,
            'context_tokens': CONTEXT_TOKENS,
        },
        'completion': 'Return text inside <answer>...</answer> without a tool call; there is no answer function',
        'unavailable': 'No web search, shell, Python execution or calculator function',
    }


def items() -> dict:
    rows = {}
    data_root = Path(os.environ.get('LAYEREVO_DATA_ROOT', str(REPO_ROOT))) / 'data' / 'officeqa'
    for split in ('train', 'test'):
        for row in read_json(data_root / f'{split}.json'):
            rows[row['uid']] = row
    output = {}
    for split in ('train', 'val', 'test'):
        for entry in read_json(ROOT / f'{split}_items.json'):
            row = rows[entry['uid']]
            output[entry['id']] = {
                **row,
                **entry,
                'source_files': tool_runtime._as_list(entry['source_files']),
                'source_docs': tool_runtime._as_list(entry['source_docs']),
            }
    return output


def fit_context(messages: list[dict], context_tokens: int = CONTEXT_TOKENS) -> list[dict]:
    selected = list(messages)
    while True:
        count = len(
            tokenizer().apply_chat_template(
                template_messages(selected),
                tools=offline._TOOL_SCHEMAS,
                tokenize=True,
                return_dict=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
        if count + MAX_COMPLETION_TOKENS + 512 <= context_tokens:
            return selected
        next_assistant = next((i for i in range(3, len(selected)) if selected[i]['role'] == 'assistant'), None)
        if next_assistant is None:
            if count + 512 + 256 <= context_tokens:
                return selected
            raise ValueError(f'OfficeQA anchors/latest interaction exceed the {context_tokens}-token context budget')
        del selected[2:next_assistant]


async def episode(
    client,
    item: dict,
    state: dict,
    sample: int,
    *,
    context_tokens: int = CONTEXT_TOKENS,
    append_dynamic_cases: bool = False,
) -> dict:
    docs = [str(DEFAULT_DOCS.resolve())]
    candidates = tool_runtime.resolve_candidate_files(item['source_files'], docs)
    if len({Path(p).name for p in candidates}) != len(set(item['source_files'])):
        raise ValueError('Missing source documents')
    oracle = tool_runtime.build_oracle_parsed_pages_context(
        item['source_files'],
        item['source_docs'],
        docs,
        evidence_note='Treat it as primary document evidence and combine it with local document tool evidence when useful.',
    )
    system = offline._build_system(
        state.get('skills', ''),
        search_mode='offline',
        use_local_tools=True,
        max_tool_turns=MAX_TOOL_TURNS,
    )
    user = offline._build_user(
        item,
        candidates,
        search_mode='offline',
        max_tool_turns=MAX_TOOL_TURNS,
        oracle_context=oracle,
    )
    if state.get('_case_memory_file') and not state.get('_case_memory_dynamic'):
        from layerevo.l2.retrieval import for_task

        user += for_task(state, item['id'])
    messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]
    steps = []
    answer = ''
    failure = ''
    usage = []
    additions, previous_cases = {}, ()
    for turn in range(1, MAX_TOOL_TURNS + 1):
        retrieval = None
        if state.get('_case_memory_dynamic'):
            from layerevo.l2.retrieval import append_episode_cases, retrieve_turn

            audit_root = Path(state['_case_memory_file']).parent / 'dynamic_retrieval' / f'sample{sample:02d}'
            retrieval = await asyncio.to_thread(
                retrieve_turn,
                state['_case_memory_index'],
                item['id'],
                messages,
                audit_root,
                state['_case_memory_index_sha256'],
            )
            if append_dynamic_cases:
                visible, previous_cases = append_episode_cases(messages, retrieval, additions, previous_cases)
            else:
                visible = fit_context(inject_current_cases(messages, retrieval['context']), context_tokens)
        else:
            visible = messages if append_dynamic_cases else fit_context(messages, context_tokens)
        input_tokens = len(
            tokenizer().apply_chat_template(
                template_messages(visible),
                tools=offline._TOOL_SCHEMAS,
                tokenize=True,
                return_dict=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
        output_budget = min(MAX_COMPLETION_TOKENS, context_tokens - input_tokens - 512)
        if append_dynamic_cases and output_budget <= 0:
            if not steps:
                raise ValueError('OfficeQA initial prompt leaves no room for a response')
            failure = 'Whole trajectory reached the context budget'
            break
        response = await client.chat.completions.create(
            model='qwen3.5-4b' if state.get('adapter') else 'qwen35-raw',
            messages=visible,
            tools=offline._TOOL_SCHEMAS,
            tool_choice='auto',
            max_completion_tokens=output_budget,
            temperature=1.0,
            top_p=1.0,
            presence_penalty=0.0,
            extra_body={'chat_template_kwargs': {'enable_thinking': False}},
        )
        msg = response.choices[0].message
        wire = {'role': 'assistant', 'content': msg.content or ''}
        if msg.tool_calls:
            wire['tool_calls'] = [c.model_dump() for c in msg.tool_calls]
        messages.append(wire)
        usage.append({
            'turn': turn,
            'finish_reason': response.choices[0].finish_reason,
            'max_completion_tokens': output_budget,
            'history_messages_dropped': len(messages) - 1 - len(visible),
            'usage': response.usage.model_dump() if response.usage else {},
        })
        if retrieval:
            usage[-1]['case_retrieval_audit'] = retrieval['audit_path']
        step = {'action': json.dumps(wire, ensure_ascii=False), 'observation': ''}
        steps.append(step)
        if msg.tool_calls:
            observations = []
            for call in msg.tool_calls:
                try:
                    args = json.loads(call.function.arguments or '{}')
                    command, obs = await asyncio.to_thread(
                        tool_runtime.run_tool,
                        call.function.name,
                        args,
                        allowed_roots=docs,
                        allowed_files=[Path(p).name for p in candidates],
                    )
                except (ValueError, TypeError, OSError) as error:
                    failure = f'Tool execution error: {error}'
                    break
                obs = truncate_observation_text(str(obs))
                observations.append({'command': command, 'result': obs})
                messages.append({
                    'role': 'tool',
                    'name': call.function.name,
                    'tool_call_id': call.id,
                    'content': obs,
                })
            step['observation'] = json.dumps(observations, ensure_ascii=False)
            if failure:
                break
            continue
        if '<answer>' in (msg.content or '').lower():
            answer = offline._extract_answer(msg.content)
            break
        failure = 'Model neither produced a tool request nor a final answer'
        break
    if not answer and not failure:
        failure = f'Exceeded model-round budget ({MAX_TOOL_TURNS})'
    verdict = evaluate(answer, item['answer']) if answer else {'em': 0.0, 'f1': 0.0}
    return {
        'task_id': item['id'],
        'sample': sample,
        'passed': bool(verdict['em']),
        'soft_f1': verdict['f1'],
        'prediction': answer,
        'failure_reason': failure,
        'initial_observation': user,
        'steps': steps,
        'messages': messages,
        'usage': usage,
        'oracle_parsed_pages_included': bool(oracle),
    }
