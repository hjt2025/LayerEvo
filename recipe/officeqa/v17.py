import argparse
import asyncio
import fcntl
import json
import os
from pathlib import Path
import time

from openai import AsyncOpenAI

from benchmarks.officeqa.prepare_corpus import DEFAULT_DOCS, check_corpus
from recipe.agent_benchmarks.provider import tokenizer
from recipe.agent_benchmarks.training import template_messages
from recipe.agent_benchmarks.run_suite import read, write
from recipe.agent_benchmarks.concurrency import Slots
from recipe.officeqa.vendor.skillopt import offline, tool_runtime
from recipe.officeqa.vendor.skillopt.evaluator import evaluate
from recipe.spreadsheet_evolution import v17

ROOT = Path(os.environ.get('OFFICEQA_RUN_ROOT', '/home/tsinghua/LayerEvo/runs/officeqa_v17_skillopt_20261118'))
MAX_TOOL_TURNS = int(os.environ.get('OFFICEQA_MAX_TOOL_TURNS', '24'))
if not 1 <= MAX_TOOL_TURNS <= 256:
    raise ValueError('OFFICEQA_MAX_TOOL_TURNS must be between 1 and 256')
MAX_COMPLETION_TOKENS = 16384
CONTEXT_TOKENS = 32768
PROTOCOL = (offline._build_system('', search_mode='offline', use_local_tools=True, max_tool_turns=MAX_TOOL_TURNS)
            + '\nLocal function schemas:\n' + json.dumps(offline._TOOL_SCHEMAS)
            + f'\nMaximum {MAX_TOOL_TURNS} model rounds INCLUDING the final answer. No web tools. '
              'Derive reusable document research skills; never memorize task IDs or answers.')


def validate_splits(splits):
    if [len(splits[s]) for s in ('train', 'val', 'test')] != [50, 24, 172]:
        raise ValueError('Require official OfficeQA 50/24/172 split')
    if len(set(sum((splits[s] for s in ('train', 'val', 'test')), []))) != 246:
        raise ValueError('Overlapping OfficeQA task identities')


def l1_contract():
    return {'interface': 'native function calls', 'tool_schemas': offline._TOOL_SCHEMAS,
        'semantics': {
            'glob': {'scope': 'Only the candidate files provided in the task are accessible',
                     'max_matches': tool_runtime._MAX_GLOB_MATCHES},
            'read': {'start': '1-based line offset', 'limit': 'requested line count',
                     'max_returned_characters': tool_runtime._MAX_READ_CHARS,
                     'truncation': 'A requested line window may be cut at the character cap without a marker; it is not a full-file read'},
            'grep': {'matching': 'case-insensitive literal substring, not regular expressions',
                     'parameters': 'pattern and path only; no regex flag',
                     'max_matches': tool_runtime._MAX_GREP_MATCHES,
                     'empty': 'No literal match in this file; does not establish that the requested data is absent'}},
        'budget': {'model_rounds_including_final': MAX_TOOL_TURNS,
                   'max_completion_tokens': MAX_COMPLETION_TOKENS, 'context_tokens': CONTEXT_TOKENS},
        'completion': 'Return text inside <answer>...</answer> without a tool call; there is no answer function',
        'unavailable': 'No web search, shell, Python execution or calculator function'}


def items():
    rows = {}
    for split in ('train', 'test'):
        for row in read(Path('data/officeqa') / f'{split}.json'):
            rows[row['uid']] = row
    output = {}
    for split in ('train', 'val', 'test'):
        for entry in read(ROOT / f'{split}_items.json'):
            row = rows[entry['uid']]
            output[entry['id']] = {**row, **entry, 'source_files': tool_runtime._as_list(entry['source_files']),
                                   'source_docs': tool_runtime._as_list(entry['source_docs'])}
    return output


def fit_context(messages, context_tokens=CONTEXT_TOKENS):
    selected = list(messages)
    while True:
        count = len(tokenizer().apply_chat_template(template_messages(selected), tools=offline._TOOL_SCHEMAS,
            tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False))
        if count + MAX_COMPLETION_TOKENS + 512 <= context_tokens:
            return selected
        next_assistant = next((i for i in range(3, len(selected)) if selected[i]['role'] == 'assistant'), None)
        if next_assistant is None:
            if count + 512 + 256 <= context_tokens:
                return selected
            raise ValueError(f'OfficeQA anchors/latest interaction exceed the {context_tokens}-token context budget')
        del selected[2:next_assistant]


async def episode(client, item, state, sample, *, context_tokens=CONTEXT_TOKENS,
                  append_dynamic_cases=False):
    docs = [str(DEFAULT_DOCS.resolve())]
    candidates = tool_runtime.resolve_candidate_files(item['source_files'], docs)
    if len({Path(p).name for p in candidates}) != len(set(item['source_files'])):
        raise ValueError('Missing source documents')
    oracle = tool_runtime.build_oracle_parsed_pages_context(item['source_files'], item['source_docs'], docs,
        evidence_note='Treat it as primary document evidence and combine it with local document tool evidence when useful.')
    system = offline._build_system(state['skills'], search_mode='offline', use_local_tools=True, max_tool_turns=MAX_TOOL_TURNS)
    user = offline._build_user(item, candidates, search_mode='offline', max_tool_turns=MAX_TOOL_TURNS, oracle_context=oracle)
    if state.get('_case_memory_file') and not state.get('_case_memory_dynamic'):
        from recipe.agent_benchmarks.case_retrieval import for_task
        user += for_task(state, item['id'])
    messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]
    steps = []; answer = ''; failure = ''; usage = []
    additions, previous_cases = {}, ()
    for turn in range(1, MAX_TOOL_TURNS + 1):
        retrieval = None
        if state.get('_case_memory_dynamic'):
            from recipe.agent_benchmarks.case_retrieval import append_episode_cases, retrieve_turn
            from layerevo.evolution.case_memory import inject_current_cases
            audit_root = Path(state['_case_memory_file']).parent/'dynamic_retrieval'/f'sample{sample:02d}'
            retrieval = await asyncio.to_thread(retrieve_turn, state['_case_memory_index'], item['id'],
                messages, audit_root, state['_case_memory_index_sha256'])
            if append_dynamic_cases:
                visible, previous_cases = append_episode_cases(messages, retrieval, additions, previous_cases)
            else:
                visible = fit_context(inject_current_cases(messages, retrieval['context']), context_tokens)
        else:
            visible = messages if append_dynamic_cases else fit_context(messages, context_tokens)
        input_tokens = len(tokenizer().apply_chat_template(template_messages(visible),
            tools=offline._TOOL_SCHEMAS, tokenize=True, return_dict=False,
            add_generation_prompt=True, enable_thinking=False))
        output_budget = min(MAX_COMPLETION_TOKENS, context_tokens - input_tokens - 512)
        if append_dynamic_cases and output_budget <= 0:
            if not steps:
                raise ValueError('OfficeQA initial prompt leaves no room for a response')
            failure = 'Whole trajectory reached the context budget'
            break
        response = await client.chat.completions.create(
            model='qwen3.5-4b' if state.get('adapter') else 'qwen35-raw', messages=visible,
            tools=offline._TOOL_SCHEMAS, tool_choice='auto', max_completion_tokens=output_budget,
            temperature=1., top_p=1., presence_penalty=2.,
            extra_body={'top_k': 40, 'chat_template_kwargs': {'enable_thinking': False}})
        msg = response.choices[0].message
        wire = {'role': 'assistant', 'content': msg.content or ''}
        if msg.tool_calls:
            wire['tool_calls'] = [c.model_dump() for c in msg.tool_calls]
        messages.append(wire)
        usage.append({'turn': turn, 'finish_reason': response.choices[0].finish_reason,
                      'max_completion_tokens': output_budget,
                      'history_messages_dropped': len(messages)-1-len(visible),
                      'usage': response.usage.model_dump() if response.usage else {}})
        if retrieval:
            usage[-1]['case_retrieval_audit'] = retrieval['audit_path']
        step = {'action': json.dumps(wire, ensure_ascii=False), 'observation': ''}
        steps.append(step)
        if msg.tool_calls:
            observations = []
            for call in msg.tool_calls:
                try:
                    args = json.loads(call.function.arguments or '{}')
                    command, obs = await asyncio.to_thread(tool_runtime.run_tool, call.function.name, args,
                        allowed_roots=docs, allowed_files=[Path(p).name for p in candidates])
                except (ValueError, TypeError, OSError) as error:
                    failure = f'Tool execution error: {error}'
                    break
                observations.append({'command': command, 'result': obs})
                messages.append({'role': 'tool', 'tool_call_id': call.id, 'content': obs})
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
    verdict = evaluate(answer, item['answer']) if answer else {'em': 0., 'f1': 0.}
    return {'task_id': item['id'], 'sample': sample, 'passed': bool(verdict['em']),
            'soft_f1': verdict['f1'], 'prediction': answer, 'failure_reason': failure,
            'initial_observation': user, 'steps': steps, 'messages': messages, 'usage': usage,
            'oracle_parsed_pages_included': bool(oracle)}


async def phase(root, ids, state, samples, label, *, api_base=None):
    descriptor = {'ids': ids, 'policy': state, 'samples': samples, 'search_mode': 'offline',
                  'use_local_tools': True, 'max_tool_turns': MAX_TOOL_TURNS, 'max_completion_tokens': MAX_COMPLETION_TOKENS}
    if api_base is not None:
        descriptor['api_base'] = api_base
    if (root / 'input.json').exists() and read(root / 'input.json') != descriptor:
        raise ValueError('OfficeQA cached phase policy mismatch')
    write(root / 'input.json', descriptor)
    if (root / 'summary.json').exists():
        return read(root / 'summary.json')
    all_items = items(); semaphore = Slots('officeqa', int(os.environ.get('OFFICEQA_CONCURRENCY', '8')), maximum=32)
    completed = 0; passed = 0
    base_url = api_base or os.environ.get('LAYEREVO_INFERENCE_BASE_URL', 'http://127.0.0.1:18092/v1')
    async with AsyncOpenAI(base_url=base_url, api_key='EMPTY', timeout=1200, max_retries=6) as client:
        for sample in range(1, samples+1):
            async def one(task):
                nonlocal completed, passed
                path = root / 'tasks' / task / f'sample{sample:02d}.json'
                if path.exists():
                    row = read(path)
                else:
                    async with semaphore:
                        row = await episode(client, all_items[task], state, sample)
                        write(path, row)
                completed += 1; passed += row['passed']
                write(root / 'status.json', {'state': 'running', 'completed': completed,
                    'total': len(ids)*samples, 'passed': passed, 'time': time.time()})
                return row
            from recipe.agent_benchmarks.concurrency import gather_cancel_on_error
            rows = await gather_cancel_on_error(*(one(task) for task in ids))
            write(root / f'sample{sample:02d}.json', rows)
    summary = {'state': 'complete', 'total': len(ids)*samples, 'passed': passed,
               'accuracy': passed/(len(ids)*samples), 'errors': 0, 'metric': 'SkillOpt normalized exact match'}
    write(root / 'summary.json', summary)
    return summary


async def run(root, after):
    await v17.run(root, after, phase_runner=phase, split_validator=validate_splits,
                  base_protocol=PROTOCOL, tag=root.name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT)
    parser.add_argument('--after', type=Path, required=True)
    args = parser.parse_args(); root = args.output.resolve(); root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    asyncio.run(run(root, args.after.resolve()))


if __name__ == '__main__':
    main()
