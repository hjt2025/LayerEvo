import asyncio
from types import SimpleNamespace

from recipe.livemathematicianbench import v17


def fixture_item():
    return {'id':'202601:1','question':'Which value is two plus two?',
            'choices':[{'label':'A','text':'4'},{'label':'B','text':'5'},{'label':'C','text':'6'}],
            'correct_choice':{'label':'A','text':'4'},'theorem':'PRIVATE_THEOREM_SENTINEL',
            'sketch':'PRIVATE_SKETCH_SENTINEL','paper_link':'PRIVATE_PAPER_SENTINEL'}


def test_answer_input_has_no_reference_evidence():
    text=str(v17.public_messages(fixture_item(),{'skills':''}))
    assert 'PRIVATE_' not in text
    assert 'correct_choice' not in text
    assert 'Which value' in text


def test_shuffle_preserves_ground_truth_and_is_deterministic():
    item=fixture_item();shuffler=v17.offline.ChoiceShuffler()
    permutations=set()
    for seed in range(10):
        value=shuffler._shuffle_item_choices(item,seed)
        assert value==shuffler._shuffle_item_choices(item,seed)
        correct=value['correct_choice']
        assert next(c['text'] for c in value['choices'] if c['label']==correct['label'])=='4'
        permutations.add(tuple(c['text'] for c in value['choices']))
    assert len(permutations)>1


def test_one_response_no_tools_and_exact_generation_limit(monkeypatch):
    monkeypatch.setattr(v17,'tokenizer',lambda:SimpleNamespace(apply_chat_template=lambda *a,**k:[1,2,3]))
    calls=[]
    async def create(**kwargs):
        calls.append(kwargs)
        assert kwargs['max_completion_tokens']==16384
        assert 'tools' not in kwargs
        assert 'PRIVATE_' not in str(kwargs['messages'])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='<answer>A</answer>'),finish_reason='stop')],usage=None)
    client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    result=asyncio.run(v17.episode(client,fixture_item(),{'skills':''},1,42))
    assert len(calls)==len(result['steps'])==1


def test_materialized_ids_and_runtime_catalog():
    splits=v17.read(v17.ROOT/'splits.json');v17.validate_splits(splits)
    rows=v17.read(v17.DATA)
    assert {r['id'] for r in rows}==set(sum(splits.values(),[]))
    assert all(not {'theorem','sketch','paper_link'} & set(r) for r in rows)
