import asyncio
from types import SimpleNamespace

import pytest

from recipe.officeqa import v17


@pytest.mark.parametrize('final', [True, False])
def test_round_budget_includes_final_answer(monkeypatch, final):
    monkeypatch.setattr(v17, 'fit_context', lambda x: x)
    monkeypatch.setattr(v17.tool_runtime, 'resolve_candidate_files', lambda *a: ['/docs/doc.txt'])
    monkeypatch.setattr(v17.tool_runtime, 'build_oracle_parsed_pages_context', lambda *a, **k: '')
    monkeypatch.setattr(v17.tool_runtime, 'run_tool', lambda *a, **k: ('read', 'evidence'))
    calls = []
    class Call:
        id = 'tool-id'
        function = SimpleNamespace(name='read', arguments='{"path":"/docs/doc.txt"}')
        def model_dump(self):
            return {'id': self.id, 'type': 'function', 'function': {'name': 'read', 'arguments': self.function.arguments}}
    async def create(**kwargs):
        calls.append(kwargs)
        msg = SimpleNamespace(content='<answer>42</answer>' if final and len(calls) == 24 else '',
                              tool_calls=[] if final and len(calls) == 24 else [Call()])
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason='stop')], usage=None)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    item = {'id': 'a', 'source_files': ['doc.txt'], 'source_docs': [], 'question': 'Question', 'answer': '42'}
    result = asyncio.run(v17.episode(client, item, {'skills': ''}, 1))
    assert len(calls) == len(result['steps']) == 24
    assert all(c['max_completion_tokens'] == 16384 for c in calls)
    assert result['passed'] == final
    if not final:
        assert 'budget' in result['failure_reason']


def test_pinned_officeqa_population():
    splits = v17.read(v17.ROOT/'splits.json')
    v17.validate_splits(splits)
    loaded = v17.items()
    assert set(loaded) == set(sum(splits.values(), []))
    assert len(splits['train'] + splits['val']) == 74


def test_context_budget_counts_token_ids_and_drops_complete_turns(monkeypatch):
    class Tokenizer:
        def apply_chat_template(self,messages,**kwargs):
            assert kwargs['return_dict'] is False
            return [0]*(20000 if len(messages)>2 else 1000)
    monkeypatch.setattr(v17,'tokenizer',lambda:Tokenizer())
    messages=[{'role':'system','content':'protocol'},{'role':'user','content':'question'},
              {'role':'assistant','content':'old'},{'role':'tool','content':'old feedback'},
              {'role':'assistant','content':'recent'},{'role':'tool','content':'recent feedback'}]
    selected = v17.fit_context(messages)
    assert selected == messages[:2] + messages[4:]
