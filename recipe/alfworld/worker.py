"""JSON-lines transport for a single ALFWorld PDDL episode; no expert policy."""

import contextlib
import json
import sys

from recipe.alfworld.environment import make_local_environment


def public_state(state):
    return {"won": bool(state.get("won", False)),
            "admissible_commands": list(state.get("admissible_commands", []))}


def main():
    env = None
    try:
        for line in sys.stdin:
            try:
                request = json.loads(line)
                with contextlib.redirect_stdout(sys.stderr):
                    if request["command"] == "reset":
                        if env is not None:
                            raise ValueError("Each worker supports a single reset")
                        env = make_local_environment(request["game_file"])
                        state = env.reset()
                        result = [state.feedback, public_state(state)]
                    elif request["command"] == "step":
                        if env is None:
                            raise RuntimeError("Reset the environment first")
                        state, reward, done = env.step(request["action"])
                        result = [state.feedback, float(reward), bool(done), public_state(state)]
                    else:
                        raise ValueError("Unknown worker command")
                response = {"result": result}
            except Exception as exc:
                response = {"error": f"{type(exc).__name__}: {exc}"}
            print(json.dumps(response), flush=True)
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
