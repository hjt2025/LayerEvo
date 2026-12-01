import json

from recipe.math_evolution.lora import target_modules


def test_new_experiments_default_to_all_linear(tmp_path):
    assert target_modules(tmp_path / 'new_job') == 'all-linear'


def test_existing_suites_keep_qv_for_future_epochs(tmp_path):
    (tmp_path / 'manifest.json').write_text(json.dumps({'evolution_ids': [], 'generation': {}}))
    assert target_modules(tmp_path / 'arms/on_policy_free/epoch4/l3') == ['q_proj', 'v_proj']


def test_explicit_new_suite_and_job_protocols(tmp_path):
    (tmp_path / 'manifest.json').write_text(json.dumps({
        'evolution_ids': [], 'generation': {}, 'lora_target_modules': 'all-linear'}))
    job = tmp_path / 'epoch2/l3'
    assert target_modules(job) == 'all-linear'
    job.mkdir(parents=True)
    (job / 'manifest.json').write_text(json.dumps({'target_modules': ['q_proj', 'v_proj']}))
    assert target_modules(job) == ['q_proj', 'v_proj']
    assert target_modules(job, 'all-linear') == 'all-linear'
