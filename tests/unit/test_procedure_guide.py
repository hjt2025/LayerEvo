import pytest

from layerevo.evolution.procedure_guide import apply_catalog


def flow(key=None, goal='deliver an object', evidence=None):
    result = { 'goal': goal, 'conditions': 'object and destination identified',
        'steps': ['locate', 'acquire', 'deliver'], 'completion': 'all required objects delivered',
        'recovery': 'verify possession and resume acquisition', 'evidence': evidence or ['m0001'],
        }
    if key is not None: result['id'] = key
    return result


def test_catalog_keeps_unmentioned_flows_and_stable_ids():
    first = apply_catalog([], {'add': [flow(), flow(goal='process then deliver')], 'modify': [], 'delete': []}, {'m0001'}, {'m0001'})
    updated = apply_catalog(first, {'add': [], 'modify': [flow('p001', evidence=['m0002'])], 'delete': []}, {'m0001', 'm0002'}, {'m0002'})
    assert [row['id'] for row in updated] == ['p001', 'p002']
    assert updated[1] == first[1]
    assert updated[0]['evidence'] == ['m0001', 'm0002']
    assert first[0]['evidence'] == ['m0001']


def test_deletion_requires_explicit_new_evidence_and_preserves_other_flows():
    first = [flow('p001'), flow('p002', 'another procedure')]
    deletion = {'id': 'p001', 'evidence': ['m0001'], 'reason': 'replaced by new evidence'}
    with pytest.raises(ValueError, match='new evidence'):
        apply_catalog(first, {'add': [], 'modify': [], 'delete': [deletion]}, {'m0001', 'm0002'}, {'m0002'})
    result = apply_catalog(first, {'add': [], 'modify': [], 'delete': [{**deletion, 'evidence': ['m0002']}]}, {'m0001', 'm0002'}, {'m0002'})
    assert result == [first[1]]
    with pytest.raises(ValueError, match='training memory'):
        apply_catalog(first, {'add': [], 'modify': [flow('p001', evidence=['test-result'])], 'delete': []}, {'m0001'}, {'m0001'})


def test_native_schema_has_no_new_id_field_and_only_existing_targets():
    from layerevo.evolution.procedure_guide import catalog_format
    schema = catalog_format([flow('p001')], {'m0001'})['json_schema']['schema']['properties']
    assert 'id' not in schema['add']['items']['properties']
    assert schema['modify']['items']['properties']['id']['enum'] == ['p001']
    assert schema['delete']['items']['properties']['id']['enum'] == ['p001']
    empty = catalog_format([], {'m0001'})['json_schema']['schema']['properties']
    assert empty['modify']['maxItems'] == empty['delete']['maxItems'] == 0


@pytest.mark.parametrize('bad_id', ['NEW01', 'm0001', 'T_bed_pillow_inspect', 'pinn001'])
def test_new_ids_are_assigned_by_host_not_model(bad_id):
    patch = {'add': [flow(), flow(goal='another goal')], 'modify': [], 'delete': []}
    result = apply_catalog([], patch, {'m0001'}, {'m0001'})
    assert [row['id'] for row in result] == ['p001', 'p002']
    assert result == apply_catalog([], patch, {'m0001'}, {'m0001'})
    with pytest.raises(ValueError, match='additions have no ID'):
        apply_catalog([], {**patch, 'add': [flow(bad_id)]}, {'m0001'}, {'m0001'})


@pytest.mark.parametrize('text', ['### Task Operation Guide', '# Task Guide\n' + 'operate ' * 10,
                                  'Use M0001 to follow this procedure and verify completion.',
                                  'Follow procedure p001 to retrieve and deliver the object.'])
def test_runtime_body_rejects_metadata_and_heading_only_output(text):
    from layerevo.evolution.procedure_guide import validate_body
    with pytest.raises(ValueError):
        validate_body({'text': text}, 3900)


def test_runtime_catalog_hides_provenance_without_changing_persistent_records():
    from layerevo.evolution.procedure_guide import runtime_catalog, without_identifiers
    original = [flow('p001')]
    visible = without_identifiers(runtime_catalog(original))
    assert 'id' not in visible[0] and 'evidence' not in visible[0]
    assert original[0]['id'] == 'p001' and original[0]['evidence'] == ['m0001']
