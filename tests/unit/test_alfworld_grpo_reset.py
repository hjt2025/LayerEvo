import json

import pytest

from recipe.alfworld import grpo_adapter as adapter


@pytest.fixture
def pinned_episode(monkeypatch):
    row = {
        'task_id': 'train-game', 'game_file': '/train/game.z8',
        'native_observation': 'Room and task.',
        'retrieved_cases': '\nFixed contrastive reference cases.',
        'observation': 'Room and task.\nFixed contrastive reference cases.',
    }
    sessions = []

    class Session:
        def __init__(self, game_file):
            assert game_file == row['game_file']
            self.closed = False
            sessions.append(self)

        def reset(self):
            return 'Room and task.'

        def close(self):
            self.closed = True

    monkeypatch.setattr(adapter, 'OfficialSession', Session)
    monkeypatch.setattr(adapter, 'public_observation', lambda session, obs: obs)
    monkeypatch.setattr(adapter, 'catalog', lambda *args: {row['task_id']: row})
    config = {'catalog_path': '/catalog.json', 'task_id': row['task_id'], 'fixed_skills': 'Frozen L1'}

    def messages():
        return [{'role': 'system', 'content': adapter.runtime_prompt(config)},
                {'role': 'user', 'content': row['observation']}]

    return row, config, messages, sessions


def test_fixed_cases_survive_native_reset(pinned_episode):
    row, config, messages, sessions = pinned_episode
    env = adapter.create_environment(messages(), config)
    assert env.conversation[-1]['content'] == row['observation']
    assert 'Fixed contrastive reference cases.' in env.conversation[-1]['content']
    env.close()
    assert sessions[-1].closed


def test_native_reset_mismatch_is_still_rejected(pinned_episode):
    row, config, messages, sessions = pinned_episode
    row['native_observation'] = 'A different room.'
    row['observation'] = row['native_observation'] + row['retrieved_cases']
    with pytest.raises(ValueError, match='Native reset differs'):
        adapter.create_environment(messages(), config)
    assert sessions[-1].closed


def test_catalog_case_mismatch_rejected_before_training(tmp_path, pinned_episode):
    row, config, messages, _ = pinned_episode
    path = tmp_path / 'train.jsonl'
    path.write_text(json.dumps({'task_id': row['task_id'], 'prompt': messages()}) + '\n')
    row['retrieved_cases'] = '\nAltered cases.'
    with pytest.raises(ValueError, match='plus fixed retrieved cases'):
        adapter.load_training_rows({'environment_config': config, 'train': str(path)})


def test_legacy_skill_only_catalog_still_works(pinned_episode):
    row, config, messages, _ = pinned_episode
    row['observation'] = row.pop('native_observation')
    row.pop('retrieved_cases')
    env = adapter.create_environment(messages(), config)
    env.close()


def test_actor_prompt_cannot_change_pinned_cases(pinned_episode):
    _, config, messages, sessions = pinned_episode
    prompt = messages()
    prompt[-1]['content'] += '\nInjected case'
    with pytest.raises(ValueError, match='outside the training partition'):
        adapter.create_environment(prompt, config)
    assert not sessions
