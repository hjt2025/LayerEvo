import json

import pytest
import yaml

from recipe.verl.checkpoint_sync import select_checkpoint


def checkpoint(root, step):
    folder = root / f'checkpoints/global_step_{step}'
    (folder / 'actor').mkdir(parents=True)
    (folder / 'data.pt').write_bytes(b'dataloader')
    for rank in [0, 1]:
        for kind in ['model', 'optim', 'extra_state']:
            (folder / 'actor' / f'{kind}_world_size_2_rank_{rank}.pt').write_bytes(b'saved')
    return folder


def test_stale_marker_cannot_roll_back_evaluated_epoch(tmp_path):
    root = tmp_path / 'train'
    checkpoint(root, 120)
    selected = checkpoint(root, 240)
    marker = root / 'checkpoints/latest_checkpointed_iteration.txt'
    marker.write_text('120')
    (root / 'train.yaml').write_text('trainer: {total_training_steps: 360}\n')
    result = tmp_path / 'epoch02/result.json';result.parent.mkdir()
    result.write_text(json.dumps({'step': 240, 'test': {'state': 'complete', 'errors': 0}}))
    receipt = select_checkpoint(root, pin_config=True)
    assert receipt['selected_step'] == 240 and receipt['previous_marker'] == '120'
    config = yaml.safe_load((root / 'train.yaml').read_text())
    assert config['trainer']['resume_from_path'] == str(selected)
    assert config['trainer']['resume_mode'] == 'resume_path'
    assert config['trainer']['total_training_steps'] == 360
    assert marker.read_text().strip() == '240'


def test_partial_higher_checkpoint_is_not_resumed(tmp_path):
    checkpoint(tmp_path, 120)
    partial = checkpoint(tmp_path, 240)
    (partial / 'actor/optim_world_size_2_rank_1.pt').unlink()
    receipt = select_checkpoint(tmp_path)
    assert receipt['selected_step'] == 120
    assert 'global_step_240' in receipt['incomplete_checkpoints']


def test_evaluated_checkpoint_floor_prevents_silent_retraining(tmp_path):
    root = tmp_path / 'train';checkpoint(root, 120)
    result = tmp_path / 'epoch02/result.json';result.parent.mkdir()
    result.write_text(json.dumps({'step': 240, 'test': {'state': 'complete', 'errors': 0}}))
    with pytest.raises(RuntimeError, match='evaluated step 240'):
        select_checkpoint(root)


def test_new_job_can_start_without_a_checkpoint(tmp_path):
    assert select_checkpoint(tmp_path)['selected_step'] == 0


def test_v4_validation_boundary_also_prevents_silent_training_rollback(tmp_path):
    root=tmp_path/'train';checkpoint(root,39)
    result=tmp_path/'epoch02/result.json';result.parent.mkdir()
    result.write_text(json.dumps({'step':78,'val':{'state':'complete','errors':0}}))
    with pytest.raises(RuntimeError,match='evaluated step 78'):
        select_checkpoint(root)
