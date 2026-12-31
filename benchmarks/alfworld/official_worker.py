"""Isolated worker process for one official ALFWorld 0.4.2 episode."""

from __future__ import annotations

import contextlib
import json
import sys

from benchmarks.alfworld.official import make_official_environment


def main() -> None:
    env = None
    try:
        for line in sys.stdin:
            try:
                request = json.loads(line)
                with contextlib.redirect_stdout(sys.stderr):
                    if request['command'] == 'reset':
                        if env is not None:
                            raise ValueError('A worker supports only one game reset')
                        env = make_official_environment(request['game_file'])
                        obs, info = env.reset()
                        result = [
                            obs[0],
                            {
                                'won': bool(info['won'][0]),
                                'admissible_commands': list(info['admissible_commands'][0]),
                            },
                        ]
                    elif request['command'] == 'step':
                        obs, rewards, dones, info = env.step([request['action']])
                        result = [
                            obs[0],
                            float(rewards[0]),
                            bool(dones[0]),
                            {
                                'won': bool(info['won'][0]),
                                'admissible_commands': list(info['admissible_commands'][0]),
                            },
                        ]
                    else:
                        raise ValueError('Unknown command')
                response = {'result': result}
            except Exception as error:
                response = {'error': f'{type(error).__name__}: {error}'}
            print(json.dumps(response), flush=True)
    finally:
        if env is not None:
            env.close()


if __name__ == '__main__':
    main()
