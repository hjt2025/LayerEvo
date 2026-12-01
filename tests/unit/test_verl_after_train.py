import json

import pytest

from recipe.verl.after_train import check_finished
from recipe.verl.after_evaluate import ready
from benchmarks.spreadsheetbench.verl_evaluation import score


def test_does_not_evaluate_an_early_checkpoint(tmp_path):
    (tmp_path / 'metrics.jsonl').write_text(json.dumps({'step': 30}) + '\n')
    with pytest.raises(RuntimeError, match='before expected update'):
        check_finished(tmp_path, 100, {'ActiveState': 'inactive', 'Result': 'success'})


def test_does_not_evaluate_failed_training(tmp_path):
    with pytest.raises(RuntimeError, match='did not exit successfully'):
        check_finished(tmp_path, 100, {'ActiveState': 'failed', 'Result': 'exit-code'})


def test_finished_training_requires_checkpoint_and_full_updates(tmp_path):
    (tmp_path / 'metrics.jsonl').write_text(json.dumps({'step': 100}) + '\n')
    with pytest.raises(RuntimeError, match='checkpoint is missing'):
        check_finished(tmp_path, 100, {'ActiveState': 'inactive'})
    checkpoint = tmp_path / 'checkpoints/global_step_100/actor'
    checkpoint.mkdir(parents=True)
    (checkpoint / 'model_world_size_2_rank_1.pt').write_bytes(b'checkpoint')
    check_finished(tmp_path, 100, {'ActiveState': 'inactive', 'Result': 'success'})


def test_queued_training_waits_for_evaluation_and_cleanup(tmp_path):
    status = tmp_path / 'after_train_status.json'
    status.write_text(json.dumps({'stage': 'running_evaluation'}))
    assert not ready(tmp_path, {'ActiveState': 'active'})
    status.write_text(json.dumps({'stage': 'complete'}))
    assert not ready(tmp_path, {'ActiveState': 'active'})
    evaluation = tmp_path / 'evaluation'
    evaluation.mkdir()
    summary = {'vrf': {'total': 200}, 'soft': {'total': 2131}, 'hard': {'total': 712}}
    (evaluation / 'summary.json').write_text(json.dumps(summary))
    assert ready(tmp_path, {'ActiveState': 'inactive', 'Result': 'success'})
    summary['hard']['total'] = 711
    (evaluation / 'summary.json').write_text(json.dumps(summary))
    with pytest.raises(RuntimeError, match='coverage is incomplete'):
        ready(tmp_path, {'ActiveState': 'inactive', 'Result': 'success'})


def test_queued_training_rejects_failed_evaluation(tmp_path):
    (tmp_path / 'after_train_status.json').write_text(json.dumps({'stage': 'failed'}))
    with pytest.raises(RuntimeError, match='Previous evaluation failed'):
        ready(tmp_path, {'ActiveState': 'inactive'})


def test_scores_native_integer_results_and_rejects_missing_tasks(tmp_path):
    directory = tmp_path / 'evaluation'
    directory.mkdir()
    (directory / 'protocol.json').write_text(json.dumps({'checkpoint_step': 100}))
    (directory / 'vrf_splits.json').write_text(json.dumps({'evolve': [str(i) for i in range(200)]}))
    rows = [{'id': str(i), 'test_case_results': [int(i < 17)], 'hard_restriction': int(i < 17)}
            for i in range(200)]
    source = tmp_path / 'native_results.json'
    source.write_text(json.dumps(rows))
    score(tmp_path, 'vrf', source)
    result = json.loads((directory / 'vrf_result.json').read_text())
    assert result['hard_passes'] == result['soft_passes'] == 17
    assert result['hard_rate'] == 17 / 200
    (directory / 'protocol.json').write_text(json.dumps({'checkpoint_step': 100, 'inference_gpus': 2}))
    score(tmp_path, 'vrf', source)
    assert 'inference_gpus' not in json.loads((directory / 'vrf_result.json').read_text())['protocol']
    source.write_text(json.dumps(rows[:-1]))
    with pytest.raises(RuntimeError, match='Incomplete/duplicate'):
        score(tmp_path, 'vrf', source)


def test_optional_checkpoint_handoff_runs_once_after_durable_checkpoint(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from recipe.verl import after_train
    root = tmp_path
    (root / 'metrics.jsonl').write_text(json.dumps({'step': 285}) + '\n')
    actor = root / 'checkpoints/global_step_285/actor';actor.mkdir(parents=True)
    (actor / 'model_world_size_2_rank_0.pt').write_bytes(b'checkpoint')
    (root / 'post_checkpoint_action.json').write_text(json.dumps({'at_step': 285, 'command': ['smoke-test']}))
    calls = []
    def run(argv, **kw): calls.append(argv);return SimpleNamespace(returncode=0)
    monkeypatch.setattr(after_train.subprocess, 'run', run)
    properties = {'ActiveState': 'inactive', 'Result': 'success', 'ExecMainStatus': '0'}
    after_train.check_finished(root,285,properties)
    after_train.check_finished(root,285,properties)
    assert calls == [['smoke-test']]
    assert json.loads((root / 'post_checkpoint_action_done.json').read_text())['step'] == 285
