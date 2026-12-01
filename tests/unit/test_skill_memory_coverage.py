from types import SimpleNamespace
import pytest

from layerevo.evolution import skill_memory
from recipe.alfworld import arms, memory_l1
from recipe.agent_benchmarks.bounded_retry import ModelAttemptsExhausted


def records():
    return [{'task_id': f'm{i:04d}', 'epoch': 1, 'reflection_format': 'compact-v1',
             'applicability': 'transport objects', 'successful_procedure': None, 'failure_lessons': []}
            for i in range(1, 4)]


def partial():
    return {'sections': [{'name': 'transport', 'scope': 'object transfers', 'record_ids': ['m0001'], 'gaps': ''}]}


def test_missing_assignments_preserve_sections_and_do_not_lose_uncertain_records():
    original = partial()
    fixed = skill_memory.apply_coverage(original, {'assignments': {'m0002': 0, 'm0003': None}}, {'m0002', 'm0003'})
    skill_memory.validate_outline(fixed, records(), allow_unassigned=True)
    assert original == partial()
    assert fixed['sections'][0]['record_ids'] == ['m0001', 'm0002']
    assert fixed['unassigned_record_ids'] == ['m0003']
    with pytest.raises(ValueError):
        skill_memory.validate_outline(original, records())
    with pytest.raises(ValueError):
        skill_memory.apply_coverage(original, {'assignments': {'m0002': 0}}, {'m0002', 'm0003'})
    with pytest.raises(ValueError):
        skill_memory.apply_coverage(original, {'assignments': {'m0002': 2}}, {'m0002'})


@pytest.mark.asyncio
@pytest.mark.parametrize('exhausted', [False, True])
async def test_organizer_repairs_coverage_or_keeps_pending_instead_of_skipping_epoch(tmp_path, monkeypatch, exhausted):
    monkeypatch.setattr(arms, 'tokenizer', lambda: SimpleNamespace(encode=lambda s: range(len(s) // 4)))
    calls = []
    async def ask(model, prompt, path, validate):
        calls.append(path.name)
        if '_coverage' in path.name:
            assert 'm0002' in prompt and 'm0003' in prompt
            schema = model.response_format['json_schema']['schema']['properties']['assignments']
            assert set(schema['required']) == {'m0002', 'm0003'}
            if exhausted:
                raise ModelAttemptsExhausted({'path': str(path), 'attempts': 5})
            value = {'assignments': {'m0002': 0, 'm0003': 0}}
        else:
            value = partial()
        validate(value)
        return value
    monkeypatch.setattr(memory_l1, 'ask', ask)
    model = SimpleNamespace(structured_skill_edits=True, repair_outline_coverage=True)
    outline = await memory_l1.organize_memory(model, records(), tmp_path)
    skill_memory.validate_outline(outline, records(), allow_unassigned=True)
    assert len(calls) == 2
    assert outline.get('unassigned_record_ids', []) == (['m0002', 'm0003'] if exhausted else [])
    assert (tmp_path / 'memory_outline_covered.json').exists()


def test_partial_outline_still_rejects_invented_ids():
    outline = partial();outline['sections'][0]['record_ids'].append('m9999')
    with pytest.raises(ValueError):
        skill_memory.validate_outline(outline, records(), require_coverage=False)
