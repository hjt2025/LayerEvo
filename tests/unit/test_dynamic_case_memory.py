import asyncio
from copy import deepcopy
import hashlib
from types import SimpleNamespace

from layerevo.evolution.case_memory import inject_current_cases, turn_query
from recipe.agent_benchmarks import case_retrieval as retrieval
from recipe.agent_benchmarks.run_suite import read, write


def test_case_replacement_keeps_skill_and_never_mutates_history():
    history = [{'role': 'system', 'content': 'PERMANENT_SKILL'},
               {'role': 'user', 'content': 'Original task'}]
    first = inject_current_cases(history, '\nCASE_A')
    history += [{'role': 'assistant', 'content': 'execute operation'},
                {'role': 'tool', 'content': 'actual error'}]
    before = deepcopy(history)
    second = inject_current_cases(history, '\nCASE_B')
    assert first[1]['content'].endswith('CASE_A')
    assert second[1]['content'].endswith('CASE_B')
    assert 'CASE_A' not in str(second) and 'CASE_B' not in str(history)
    assert first[0]['content'] == second[0]['content'] == 'PERMANENT_SKILL'
    assert history == before
    query = turn_query('Original task', history)
    assert 'actual error' in query and 'execute operation' in query
    assert 'CASE_' not in query and 'PERMANENT_SKILL' not in query


def test_turn_retrieval_responds_to_feedback_and_reuses_exact_resume_receipt(tmp_path, monkeypatch):
    cases = [{'case_id': key, 'task_id': key, 'search_text': text, 'context': text}
             for key, text in [('a', 'unrelated first example'),
                               ('b', 'read only workbook'), ('c', 'read only workbook repair')]]
    initial = tmp_path/'initial.json'
    selected = [{'case_id': key, 'semantic_score': 0.5, 'bm25_score': 1., 'rrf_score': .03}
                for key in ['a', 'b']]
    write(initial, {'audit': {'query': selected}})
    index_path = tmp_path/'index.json'
    write(index_path, {'queries': {'query': 'instruction'}, 'cases': cases,
        'embeddings': [[1, 0], [0, 1], [0, 1]], 'initial_lookup': str(initial)})
    digest = hashlib.sha256(index_path.read_bytes()).hexdigest()
    history = [{'role': 'system', 'content': 'skill'}, {'role': 'user', 'content': 'instruction'}]
    first = retrieval.retrieve_turn(index_path, 'query', history, tmp_path/'traces', digest)
    assert first['case_ids'] == ['a', 'b']
    history += [{'role': 'assistant', 'content': 'read workbook'},
                {'role': 'user', 'content': 'read only workbook repair needed'}]
    queries = []
    def embed(texts):
        queries.extend(texts)
        return [[0, 1]]
    monkeypatch.setattr(retrieval, 'embed', embed)
    second = retrieval.retrieve_turn(index_path, 'query', history, tmp_path/'traces', digest)
    assert set(second['case_ids']) == {'b', 'c'}
    assert 'read only workbook repair needed' in queries[0]
    before = deepcopy(history)
    def forbidden(texts): raise AssertionError('Resume must not recompute previous retrieval')
    monkeypatch.setattr(retrieval, 'embed', forbidden)
    assert retrieval.retrieve_turn(index_path, 'query', history, tmp_path/'traces', digest) == second
    assert history == before
    assert read(second['audit_path'])['persistent_history_modified'] is False


def test_office_actor_keeps_skill_and_replaces_cases_between_real_tool_rounds(tmp_path, monkeypatch):
    from recipe.officeqa import v17 as office
    import json
    captured = []
    call = SimpleNamespace(id='call1', function=SimpleNamespace(name='read', arguments='{}'),
                           model_dump=lambda: {'id': 'call1', 'type': 'function',
                               'function': {'name': 'read', 'arguments': '{}'}})
    async def create(**kwargs):
        captured.append(deepcopy(kwargs['messages']))
        msg = SimpleNamespace(content='' if len(captured) == 1 else '<answer>1</answer>',
                              tool_calls=[call] if len(captured) == 1 else [])
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason='stop')], usage=None)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(office.tool_runtime, 'resolve_candidate_files', lambda *args: ['/tmp/file.txt'])
    monkeypatch.setattr(office.tool_runtime, 'build_oracle_parsed_pages_context', lambda *args, **kw: '')
    monkeypatch.setattr(office.tool_runtime, 'run_tool', lambda *args, **kw: ('read', 'observed feedback'))
    monkeypatch.setattr(office.offline, '_build_system', lambda skill, **kw: 'SYSTEM '+skill)
    monkeypatch.setattr(office.offline, '_build_user', lambda *args, **kw: 'Original task')
    monkeypatch.setattr(office, 'fit_context', lambda messages: messages)
    monkeypatch.setattr(office, 'tokenizer', lambda: SimpleNamespace(apply_chat_template=lambda *a, **kw: [1]*10))
    monkeypatch.setattr(office, 'evaluate', lambda answer, target: {'em': 1, 'f1': 1})
    def dynamic(index, task, messages, trace, expected):
        return {'context': '\nCASE_A' if len(messages) == 2 else '\nCASE_B', 'audit_path': 'receipt.json'}
    monkeypatch.setattr(retrieval, 'retrieve_turn', dynamic)
    state = {'skills': 'PERMANENT_SKILL', '_case_memory_dynamic': True,
             '_case_memory_file': str(tmp_path/'contexts.json'), '_case_memory_index': 'index.json',
             '_case_memory_index_sha256': 'hash'}
    result = asyncio.run(office.episode(client, {'id': 'task', 'source_files': ['file.txt'],
        'source_docs': [], 'answer': '1'}, state, 1))
    assert result['passed'] and len(captured) == 2
    assert all(messages[0]['content'] == 'SYSTEM PERMANENT_SKILL' for messages in captured)
    assert 'CASE_A' in captured[0][1]['content']
    assert 'CASE_B' in captured[1][1]['content'] and 'CASE_A' not in str(captured[1])
    assert 'CASE_' not in json.dumps(result['messages'])


def test_native_spreadsheet_calls_replace_cases_and_preserve_skill(monkeypatch):
    import importlib.util
    from pathlib import Path
    native_path = Path(__file__).resolve().parents[2]/'.external/SpreadsheetBench/inference/llm_api.py'
    spec = importlib.util.spec_from_file_location('spreadsheet_dynamic_llm_api', native_path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    captured = []
    def create(**kwargs):
        captured.append(deepcopy(kwargs['messages']))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='program'))])
    monkeypatch.setattr(module, 'OpenAI', lambda **kwargs: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    monkeypatch.setattr(retrieval, 'retrieve_turn', lambda index, task, messages, trace, expected:
        {'context': '\nCASE_A' if len(messages) == 1 else '\nCASE_B'})
    opt = SimpleNamespace(case_memory_dynamic=True, case_memory_index='index.json',
        case_memory_task_id='task', case_memory_audit_root='audit', case_memory_index_sha256='hash',
        api_key='EMPTY', base_url='unused', disable_thinking=True, max_tokens=4096,
        model='qwen35-raw', temperature=1)
    history = ['Original task\nPERMANENT_SKILL']
    history += [module.get_llm_response(history, opt), 'actual execution feedback']
    before = deepcopy(history)
    module.get_llm_response(history, opt)
    assert history == before
    assert 'CASE_A' in captured[0][0]['content']
    assert 'CASE_B' in captured[1][0]['content'] and 'CASE_A' not in str(captured[1])
    assert all('PERMANENT_SKILL' in messages[0]['content'] for messages in captured)
