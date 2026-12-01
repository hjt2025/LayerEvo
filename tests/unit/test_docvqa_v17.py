import asyncio
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from layerevo.evolution.skill_contract import render_contract
from recipe.agent_benchmarks import isolated_l1, skillopt_v21
from recipe.docvqa import evaluator, v17 as docvqa
from recipe.livemathematicianbench import v17 as livemath


def test_docvqa_evaluator_anls_and_extract():
    assert evaluator.extract_answer('Reading header...\n<answer>1984</answer>') == '1984'
    exact = evaluator.evaluate('The date is <answer>May 12, 1990</answer>', ['may 12, 1990', '1990'])
    assert exact['anls'] == 1.0
    assert exact['predicted_answer'] == 'May 12, 1990'
    near = evaluator.evaluate('<answer>1984.</answer>', ['1984'])
    assert 0.5 < near['anls'] < 1.0
    wrong = evaluator.evaluate('<answer>completely wrong</answer>', ['1984'])
    assert wrong['anls'] == 0.0


def test_docvqa_public_messages_and_single_turn_episode(tmp_path, monkeypatch):
    img_path = tmp_path / 'q1_d1.png'
    Image.new('RGB', (120, 60), 'white').save(img_path)
    item = {
        'id': '1001',
        'question': 'What is the total amount?',
        'answers': ['$42.50', '42.50'],
        'image_path': str(img_path),
    }
    msgs, user_text, est_img = docvqa.public_messages(item, {'skills': 'Check units.'})
    assert 'Check units.' in msgs[0]['content']
    assert '$42.50' not in str(msgs)
    assert msgs[1]['content'][1]['type'] == 'image_url'
    assert msgs[1]['content'][1]['image_url']['url'].startswith('data:image/png;base64,')
    assert est_img > 0

    monkeypatch.setattr(docvqa, '_estimate_text_tokens', lambda s, u: 120)
    calls = []
    async def create(**kwargs):
        calls.append(kwargs)
        assert 'tools' not in kwargs
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='Total is <answer>$42.50</answer>'), finish_reason='stop')],
            usage=None,
        )
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    row = asyncio.run(docvqa.episode(client, item, {'skills': ''}, sample=1))
    assert len(calls) == 1
    assert row['passed'] is True
    assert row['anls'] == 1.0
    assert len(row['steps']) == 1


def test_isolated_l1_keeps_single_turn_passed_reasoning_for_docvqa_and_livemath():
    rows = [
        {'sample': 1, 'passed': True, 'initial_observation': 'Question Q',
         'steps': [{'action': 'Step 1: read table.\n<answer>42</answer>', 'observation': ''}]},
        {'sample': 2, 'passed': False, 'initial_observation': 'Question Q',
         'steps': [{'action': 'Guess <answer>99</answer>', 'observation': ''}]},
    ]
    success, other, provenance = isolated_l1.operation_views(rows)
    assert len(success) == 1
    assert '<answer>42</answer>' in success[0]['steps'][0]['action']
    assert len(other) == 1
    assert provenance[0]['included_operations'] == 1


def test_both_benchmarks_have_valid_contracts_and_registration():
    for name, mod in [('docvqa', docvqa), ('livemathematicianbench', livemath)]:
        assert name in skillopt_v21.ADAPTERS
        contract = mod.l1_contract()
        rendered = render_contract(contract)
        assert contract['interface'] in rendered
        assert contract['completion'] in rendered


def test_docvqa_oversized_image_is_capped_and_materialized_split_is_complete(tmp_path):
    big = tmp_path / 'huge.png'
    Image.new('RGB', (4000, 4000), 'white').save(big)
    uri, est_tokens = docvqa._image_to_data_uri(str(big))
    assert uri.startswith('data:image/png;base64,')
    assert est_tokens <= 4300

    splits = docvqa.read(docvqa.DATA_DIR / 'splits.json')
    docvqa.validate_splits(splits)
    catalog = docvqa.items()
    assert set(catalog) == set(sum(splits.values(), []))
    assert all(Path(row['image_path']).exists() for row in catalog.values())
