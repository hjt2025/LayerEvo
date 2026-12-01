import hashlib
import json
from pathlib import Path

from recipe.alfworld import storage


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_cleanup_only_removes_verified_redundancy_and_bounds_logs(tmp_path, monkeypatch):
    root = tmp_path / 'runs'
    episode = root / 'alfworld_test/train/tasks/a/sample01'
    write(episode / 'attempt.json', {'actions': [{'action': 'look', 'raw_model_output': '<action>look</action>'}]})
    write(episode / 'result.json', {'error': None, 'passed': False})
    write(episode / 'calls/step01.json', {'messages': 'duplicated context'})
    other = root / 'spreadsheet_teacher/task/calls/step01.json'
    write(other, {'messages': 'potential SFT data'})
    write(root / 'alfworld_test/train/tasks/active/calls/step01.json', {'messages': 'in flight'})
    job = root / 'completed_rl/train'
    weights = job / 'final_export/lora_adapter/adapter_model.safetensors'
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b'final adapter')
    write(weights.parent / 'adapter_config.json', {'r': 16})
    write(job / 'final_export/export.json', {'adapter': str(weights.parent),
        'checkpoint': str(job / 'checkpoints/global_step_3/actor'),
        'weights_sha256': hashlib.sha256(weights.read_bytes()).hexdigest()})
    write(job / 'config.json', {'total_training_steps': 3})
    (job / 'metrics.jsonl').write_text('{"step":3}\n')
    write(job / 'checkpoints/global_step_3/actor/shard.pt', {'redundant': True})
    write(root / 'unfinished/checkpoints/global_step_1/model.pt', {'must_keep': True})
    log = root / 'alfworld_test/supervisor.log'
    log.write_bytes(b'x' * 1000 + b'IMPORTANT ERROR')
    monkeypatch.setattr(storage, 'LOG_LIMIT', 128)
    monkeypatch.setattr(storage, 'LOG_TAIL', 32)
    receipt = storage.clean(root, all_runs=True)
    assert receipt['logical_bytes_removed'] > 0
    assert not (episode / 'calls').exists()
    assert (episode / 'attempt.json').exists() and (episode / 'result.json').exists()
    assert other.exists()
    assert (root / 'alfworld_test/train/tasks/active/calls/step01.json').exists()
    assert weights.read_bytes() == b'final adapter'
    assert not (job / 'checkpoints').exists()
    assert (root / 'unfinished/checkpoints/global_step_1/model.pt').exists()
    assert b'IMPORTANT ERROR' in log.read_bytes()
    assert json.loads((job / 'metrics.jsonl').read_text())['step'] == 3


def test_export_hash_mismatch_protects_checkpoints_and_symlinks(tmp_path):
    root = tmp_path / 'runs'
    root.mkdir()
    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'keep.log').write_bytes(b'x' * 100)
    (root / 'linked').symlink_to(outside, target_is_directory=True)
    storage.clean(root, all_runs=True)
    assert (outside / 'keep.log').read_bytes() == b'x' * 100
    assert not storage.exported_checkpoint_is_redundant(root / 'missing')


def test_pending_epoch_evaluation_protects_native_checkpoints(tmp_path):
    write(tmp_path / 'preserve_checkpoints.json', {'reason': 'pending epoch evaluation'})
    assert not storage.exported_checkpoint_is_redundant(tmp_path)
