"""One native TextWorld worker process per episode with cleanup and timeouts."""

from __future__ import annotations

import json
import select
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from layerevo.io import REPO_ROOT


class TextWorldProcess:
    def __init__(
        self,
        game_file: str,
        timeout: float = 90,
        worker_module: str = 'benchmarks.alfworld.official_worker',
    ):
        path = Path(game_file).resolve()
        if path.name == 'traj_data.json':
            path = path.with_name('game.tw-pddl')
        if not path.is_file():
            raise FileNotFoundError(f'ALFWorld game not found: {path}')
        self.timeout = timeout
        self.game_file = str(path)
        self._errors = tempfile.TemporaryFile(mode='w+t')
        self._lock = threading.Lock()
        self._process = subprocess.Popen(
            [sys.executable, '-u', '-m', worker_module],
            cwd=REPO_ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._errors,
            text=True,
            bufsize=1,
        )

    def _request(self, command: str, **kwargs):
        with self._lock:
            if self._process.poll() is not None:
                raise RuntimeError(f'TextWorld worker exited: {self._diagnostics()}')
            self._process.stdin.write(json.dumps({'command': command, **kwargs}) + '\n')
            self._process.stdin.flush()
            poller = select.poll()
            poller.register(self._process.stdout, select.POLLIN | select.POLLHUP | select.POLLERR)
            if not poller.poll(int(self.timeout * 1000)):
                self._process.kill()
                self._process.wait()
                raise TimeoutError(f'TextWorld {command} exceeded {self.timeout}s')
            line = self._process.stdout.readline()
            if not line:
                self._process.wait(timeout=5)
                raise RuntimeError(f'TextWorld worker failed ({self._process.returncode}): {self._diagnostics()}')
            response = json.loads(line)
            if 'error' in response:
                raise RuntimeError(response['error'])
            return response['result']

    def _diagnostics(self) -> str:
        self._errors.seek(0)
        return self._errors.read()[-3000:]

    def reset(self):
        return self._request('reset', game_file=self.game_file)

    def step(self, action: str):
        return self._request('step', action=action)

    def close(self) -> None:
        if self._process.poll() is None:
            self._process.stdin.close()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
        self._process.stdout.close()
        self._errors.close()
