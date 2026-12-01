import asyncio
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from recipe.agent_benchmarks import reflection_evidence as evidence


def rows(long=False):
    return [{'sample':i,'passed':i==1,'initial_observation':'Public spreadsheet task',
             'steps':[{'action':'import openpyxl\n'+'x=1\n'*(8000 if long else 100),
                       'observation':'Workbook saved; no execution exception'},
                      {'action':'verify output','observation':'result present'}]}
            for i in range(1,9)]


def test_small_evidence_is_kept_whole(tmp_path, monkeypatch):
    async def forbidden(*a,**k):raise AssertionError('Short evidence must not call a summarizer')
    monkeypatch.setattr(evidence,'ask',forbidden)
    source=rows();before=deepcopy(source)
    prompt=asyncio.run(evidence.build(SimpleNamespace(),source,tmp_path,lambda x:len(x)//4))
    assert 'x=1\n'*100 in json.loads(prompt[len(evidence.compact.PROMPT)+1:])['attempts'][0]['steps'][0]['action']
    assert source==before
    assert json.loads((tmp_path/'receipt.json').read_text())['mode']=='full'


def test_character_threshold_always_has_token_guard():
    assert evidence.can_keep_full('short',lambda _:100)
    assert not evidence.can_keep_full('short',lambda _:24000)
    assert not evidence.can_keep_full('x'*48001,lambda _:100)


def test_fragments_preserve_every_character_and_step():
    row=rows(True)[0]
    fragments=evidence.raw_fragments(row,lambda r:len(evidence.dump(r))<16000)
    for step,s in enumerate(row['steps'],1):
        for field in ['action','observation']:
            actual=''.join(f['text'] for f in fragments if f['step']==step and f['field']==field)
            assert actual==s[field]
    chunks=evidence.pack(fragments,lambda r:len(evidence.dump(r))<24000)
    assert [f for chunk in chunks for f in chunk]==fragments


def test_legacy_evidence_cache_remains_readable(tmp_path,monkeypatch):
    called=[]
    async def fake_ask(model,prompt,path,validate):
        obj=json.loads(prompt[len(evidence.SUMMARY_PROMPT)+1:]);called.append(obj)
        value={'steps':[{'step':i,'action':'Observed operation', 'observation':'Observed result'} for i in obj['expected_step_ids']]}
        validate(value)
        return value
    monkeypatch.setattr(evidence,'ask',fake_ask)
    source=rows(True);before=deepcopy(source)
    prompt=asyncio.run(evidence.build_legacy(SimpleNamespace(),source,tmp_path,lambda x:len(x)//4))
    payload=json.loads(prompt[len(evidence.compact.PROMPT)+1:])
    assert len(payload['attempts'])==8
    assert [r['passed'] for r in payload['attempts']]==[r['passed'] for r in source]
    assert all([s['step'] for s in r['steps']]==[1,2] for r in payload['attempts'])
    assert source==before and called
    receipt=json.loads((tmp_path/'receipt.json').read_text())
    assert receipt['mode']=='summary' and receipt['final_tokens']<=23500
    assert all(len(evidence.summary_prompt('Public spreadsheet task',source[0],o['evidence_fragments'],5000))//4<=23500 for o in called)


def test_plain_summaries_do_not_require_model_step_ids_or_errors(tmp_path, monkeypatch):
    prompts = []
    async def fake_ask(model, prompt, path, validate):
        assert isinstance(model, evidence.TextSummary)
        prompts.append(prompt)
        value = {'text': 'Attempted workbook inspection; observed feedback did not verify the intended change.'}
        validate(value)
        return value
    monkeypatch.setattr(evidence, 'ask', fake_ask)
    source = rows(True)
    for row in source:
        row['steps'][0]['observation'] = 'SyntaxError: unexpected token'
    before = deepcopy(source)
    prompt = asyncio.run(evidence.build(SimpleNamespace(), source, tmp_path, lambda x: len(x)//4))
    payload = json.loads(prompt[len(evidence.compact.PROMPT)+1:])
    for original, compressed in zip(source, payload['attempts']):
        assert [s['step'] for s in compressed['steps']] == [1, 2]
        assert compressed['passed'] == original['passed']
        assert 'SyntaxError' in compressed['steps'][0]['observation']
        assert compressed['steps'][1]['action'] == 'verify output'
    assert prompts and all('Return only a concise paragraph. No JSON' in p for p in prompts)
    assert all(len(p)//4 <= evidence.INPUT_TOKENS for p in prompts)
    assert source == before


def test_exhausted_summary_keeps_task_evidence_and_marks_excerpts(tmp_path, monkeypatch):
    async def failed(*args):
        raise evidence.ModelAttemptsExhausted({'path': 'summary', 'last_error': 'empty response'})
    monkeypatch.setattr(evidence, 'ask', failed)
    source = rows(True)
    prompt = asyncio.run(evidence.build(SimpleNamespace(), source, tmp_path, lambda x: len(x)//4))
    payload = json.loads(prompt[len(evidence.compact.PROMPT)+1:])
    assert len(payload['attempts']) == 8
    assert all(len(r['steps']) == 2 for r in payload['attempts'])
    assert 'omitted; full evidence retained' in prompt
    receipt = json.loads((tmp_path/'target5000/sample01/summary.json').read_text())
    assert receipt['fallbacks']


def test_24_step_summary_keeps_metadata_with_verbose_unstructured_replies(tmp_path, monkeypatch):
    async def verbose(model, prompt, path, validate):
        value = {'text': 'Quoted "identifiers"\n' * 800}
        validate(value)
        return value
    monkeypatch.setattr(evidence, 'ask', verbose)
    row = {'sample': 1, 'passed': True, 'steps': [
        {'action': 'read(path="document", start=1, limit=100)',
         'observation': 'repeated table data\n' * 600} for _ in range(24)]}
    result = asyncio.run(evidence.summarize_row(SimpleNamespace(), 'public task', row,
                                               tmp_path, lambda x: len(x)//4))
    assert [s['step'] for s in result['steps']] == list(range(1, 25))
    assert len(evidence.dump({'steps': result['steps']})) <= 5000


def test_plain_transport_has_no_json_response_format():
    from recipe.alfworld.reflector import StructuredReflector
    calls = []
    response = SimpleNamespace(choices=[SimpleNamespace(
        finish_reason='stop', message=SimpleNamespace(content='Read workbook; observed a SyntaxError.'))])
    def create(**kwargs):
        calls.append(kwargs)
        return response
    model = StructuredReflector(model='test', api_key='EMPTY', max_tokens=4096)
    model._client = lambda: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    payload, raw, _ = evidence.TextSummary(model)._ask_json_once('evidence')
    assert payload['text'] == raw
    assert 'response_format' not in calls[0]
    assert calls[0]['extra_body']['chat_template_kwargs']['enable_thinking'] is False


def test_summary_cannot_invent_or_omit_step_ids():
    with pytest.raises(ValueError,match='every original'):
        evidence.validate_summary({'steps':[{'step':1,'action':'a','observation':'b'}]},[1,2],5000)


def test_later_success_does_not_erase_earlier_error():
    fragments=[{'step':1,'field':'observation','text':'SyntaxError: unterminated string literal'},
               {'step':2,'field':'observation','text':'Saved output successfully'}]
    errors=evidence.error_anchors(fragments)
    assert errors=={1:['SyntaxError']}
    value={'steps':[{'step':1,'action':'attempted prose execution','observation':'examined data'},
                    {'step':2,'action':'saved output','observation':'success'}]}
    with pytest.raises(ValueError,match='preserve observed error'):
        evidence.validate_summary(value,[1,2],5000,errors)
    value['steps'][0]['observation']='SyntaxError: prose was not executable Python'
    evidence.validate_summary(value,[1,2],5000,errors)
