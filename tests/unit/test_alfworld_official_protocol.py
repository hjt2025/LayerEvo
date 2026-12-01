from recipe.alfworld import official_session
from recipe.alfworld.official import official_config, UPSTREAM
from recipe.alfworld.official_runtime import make_runtime, official_action
from benchmarks.alfworld.tools import bind_session, format_observation


def test_official_defaults_are_generation_fifty_steps_without_custom_guards():
    config = official_config()
    assert config['dagger']['action_space'] == 'generation'
    assert config['dagger']['training']['max_nb_steps_per_episode'] == 50
    runtime = make_runtime()
    assert all(not item['_target_'].endswith(('LoopDetectionProcessor', 'CostGuardProcessor', 'TokenBudgetProcessor'))
               for item in runtime.processors)
    assert 'hold' not in official_action.description and 'lamp' not in official_action.description
    assert 'move (object) to (receptacle)' in (UPSTREAM / 'action_help_0.4.2.txt').read_text()


def test_transport_keeps_native_observations_and_does_not_intercept_done(monkeypatch):
    actions = []
    raw = '-= Welcome to TextWorld, ALFRED! =-\n\nUnmodified room and task.'
    class Process:
        def __init__(self, game_file, worker_module):
            assert worker_module == 'recipe.alfworld.official_worker'
        def reset(self): return raw, {'won': False, 'admissible_commands': ['look']}
        def step(self, action):
            actions.append(action)
            return 'Nothing happens.', 0., len(actions) == 50, {'won': False, 'admissible_commands': ['inventory']}
        def close(self): pass
    monkeypatch.setattr(official_session, 'TextWorldProcess', Process)
    session = official_session.OfficialSession('fake/game.tw-pddl')
    try:
        assert session.reset() == raw
        assert session.admissible_commands == ['look']
        assert format_observation(raw, session).startswith(raw)
        with bind_session(session):
            assert official_action.fn('done') == 'Nothing happens.'
        assert actions == ['done'] and not session.done and not session.won
        assert session.admissible_commands == ['inventory']
        for _ in range(49): session.step('done')
        assert session.done and not session.won and session.n_steps == 50
    finally: session.close()
