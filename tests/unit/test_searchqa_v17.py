import asyncio
from types import SimpleNamespace

from recipe.searchqa import evaluator, v17 as searchqa


def test_searchqa_evaluator_em_f1_sub_em_and_extract():
    verdict = evaluator.evaluate('Step 1...\n<answer>The Abraham Lincoln!</answer>', ['Abraham Lincoln'])
    assert verdict['em'] == 1.0
    assert verdict['f1'] == 1.0
    assert verdict['sub_em'] == 1.0
    assert verdict['predicted_answer'] == 'The Abraham Lincoln!'

    partial = evaluator.evaluate('<answer>Lincoln</answer>', ['Abraham Lincoln'])
    assert partial['em'] == 0.0
    assert 0.6 < partial['f1'] < 0.7
    assert partial['sub_em'] == 1.0

    fallback = evaluator.evaluate('Reasoning line\nParis', ['paris'])
    assert fallback['em'] == 1.0


def test_searchqa_truncate_context_respects_doc_boundary():
    doc1 = 'A' * 3000
    doc2 = 'B' * 2500
    doc3 = 'C' * 2500
    ctx = f'{doc1}[DOC]{doc2}[DOC]{doc3}'
    trimmed = searchqa.truncate_context(ctx, max_chars=6000)
    assert doc1 in trimmed
    assert doc2 in trimmed
    assert doc3 not in trimmed


def test_searchqa_public_messages_and_episode(monkeypatch):
    item = {
        'id': 'abc123',
        'question': 'Who was the 16th US president?',
        'context': '[DOC] Abraham Lincoln was the 16th president of the United States.',
        'answers': ['Abraham Lincoln'],
    }
    msgs = searchqa.public_messages(item, {'skills': 'Extract concise entity names.'})
    assert len(msgs) == 2
    assert '## Skill' in msgs[0]['content']
    assert '## Context' in msgs[1]['content']
    assert '## Question' in msgs[1]['content']

    monkeypatch.setattr(searchqa, '_estimate_prompt_tokens', lambda m: 150)

    class _FakeCompletions:
        async def create(self, **kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(
                    message=SimpleNamespace(content='Found in context.\n<answer>Abraham Lincoln</answer>'),
                    finish_reason='stop',
                )],
                usage=SimpleNamespace(model_dump=lambda: {'prompt_tokens': 150, 'completion_tokens': 12}),
            )

    client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    row = asyncio.run(searchqa.episode(client, item, {'skills': ''}, sample=1))
    assert row['passed'] is True
    assert row['em'] == 1.0
    assert row['f1'] == 1.0
    assert row['task_id'] == 'abc123'


def test_searchqa_split_validation_and_contract():
    searchqa.validate_splits({
        'train': [f'tr{i}' for i in range(400)],
        'val': [f'va{i}' for i in range(200)],
        'test': [f'te{i}' for i in range(1400)],
    })
    contract = searchqa.l1_contract()
    assert contract['budget']['max_turns'] == 1
    assert contract['budget']['max_context_chars'] == 6000


def test_searchqa_materialized_split_is_complete():
    if not (searchqa.DATA_DIR / 'splits.json').exists():
        return
    splits = searchqa.read(searchqa.DATA_DIR / 'splits.json')
    searchqa.validate_splits(splits)
    catalog = searchqa.items()
    assert len(catalog) == 2000
    for split in ('train', 'val', 'test'):
        for tid in splits[split]:
            row = catalog[tid]
            assert row['question']
            assert row['context']
            assert row['answers']
