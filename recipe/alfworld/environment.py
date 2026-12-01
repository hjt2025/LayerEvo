"""Load one pinned game directly, with ALFWorld's deterministic object naming.

Uses the same PDDL engine and Demangler as the official AlfredTWEnv, while
avoiding its dataset discovery and training-only expert wrappers.
"""

from pathlib import Path


def make_local_environment(game_file: str):
    import textworld
    from alfworld.agents.utils.misc import Demangler
    from textworld.envs.pddl.pddl import PddlEnv

    path = Path(game_file)
    if path.name == "traj_data.json":
        path = path.with_name("game.tw-pddl")
    if not path.is_file():
        raise FileNotFoundError(f"ALFWorld game not found: {path}")
    env = PddlEnv(infos=textworld.EnvInfos(won=True, admissible_commands=True))
    try:
        env.load(str(path))
        demangler = Demangler(game_infos=env._entity_infos, shuffle=False)
        for info in env._entity_infos.values():
            info.name = demangler.demangle_alfred_name(info.id)
    except BaseException:
        env.close()
        raise
    return env


def make_environment(game_file: str):
    from recipe.alfworld.process import TextWorldProcess

    return TextWorldProcess(game_file)
