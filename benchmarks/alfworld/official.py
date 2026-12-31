"""Pinned official ALFWorld 0.4.2 environment builder."""

from __future__ import annotations

import hashlib
import importlib.metadata
from pathlib import Path

UPSTREAM = Path(__file__).with_name('upstream')


def official_config():
    import yaml

    if importlib.metadata.version('alfworld') != '0.4.2':
        raise ValueError('Official protocol is pinned to ALFWorld 0.4.2')
    config = yaml.safe_load((UPSTREAM / 'base_config_0.4.2.yaml').read_text())
    expected = '2fb5f24f344eaaf14d517605a27c248b9bb1bce445ca22f5fc4eb8a6d3156863'
    if hashlib.sha256((UPSTREAM / 'base_config_0.4.2.yaml').read_bytes()).hexdigest() != expected:
        raise ValueError('Official base config differs from upstream 0.4.2')
    assert config['general']['training_method'] == 'dagger'
    assert config['dagger']['action_space'] == 'generation'
    assert config['dagger']['training']['max_nb_steps_per_episode'] == 50
    return config


def make_official_environment(game_file: str):
    import alfworld.agents.environment.alfred_tw_env as module

    source = Path(module.__file__).read_bytes()
    if source != (UPSTREAM / 'alfred_tw_env_0.4.2.py').read_bytes():
        raise ValueError('Installed official environment source differs from pinned upstream')
    path = Path(game_file).resolve()
    if path.name == 'traj_data.json':
        path = path.with_name('game.tw-pddl')
    if not path.is_file():
        raise FileNotFoundError(path)

    class PinnedGame(module.AlfredTWEnv):
        def collect_game_files(self):
            self.game_files = [str(path)]
            self.num_games = 1

    config = official_config()
    env = PinnedGame(config, train_eval='eval_out_of_distribution').init_env(batch_size=1)
    env.seed(config['general']['random_seed'])
    return env


def upstream_hashes() -> dict[str, str]:
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(UPSTREAM.iterdir())
        if p.is_file()
    }
