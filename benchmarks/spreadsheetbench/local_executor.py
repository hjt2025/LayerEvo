"""Persistent Python actions inside a filesystem and network sandbox."""

import json
import os
from pathlib import Path
import selectors
import shutil
import signal
import subprocess
import sys
import time
import uuid


ACTION_RUNNER = '''import ast, contextlib, io, json, sys, traceback
namespace = {"__name__": "__main__"}
input_stream, output_stream = sys.stdin, sys.stdout
output_stream.write("READY_PREFIX" + json.dumps({"state": "ready"}) + "\\n")
output_stream.flush()
for line in input_stream:
    capture = io.StringIO()
    ok = True
    with contextlib.redirect_stdout(capture), contextlib.redirect_stderr(capture):
        try:
            code = json.loads(line)["code"]
            tree = ast.parse(code)
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                last = tree.body.pop()
                exec(compile(tree, "<action>", "exec"), namespace)
                value = eval(compile(ast.Expression(last.value), "<action>", "eval"), namespace)
                if value is not None: print(repr(value))
            else:
                exec(compile(tree, "<action>", "exec"), namespace)
        except BaseException:
            ok = False
            traceback.print_exc()
    output_stream.write("RESULT_PREFIX" + json.dumps({"ok": ok, "feedback": capture.getvalue()}) + "\\n")
    output_stream.flush()
'''


class LocalSession:
    def __init__(self, folder, timeout=120, python=None, bwrap=None):
        self.folder = Path(folder).resolve()
        self.folder.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.closed = False
        python = Path(python or os.environ.get('SPREADSHEET_EXEC_PYTHON', '/tmp/layerevo-sheet-venv/bin/python'))
        if not python.exists():
            python = Path(sys.executable)
        bundled_bwrap = Path(__file__).resolve().parents[2] / 'scripts' / 'bwrap'
        bwrap = (
            bwrap
            or os.environ.get('SPREADSHEET_BWRAP')
            or shutil.which('bwrap')
            or (str(bundled_bwrap) if bundled_bwrap.is_file() else None)
        )
        if not bwrap or not python.exists():
            raise RuntimeError('Spreadsheet local executor requires bubblewrap and its Python environment')
        environment = python.parent.parent.resolve()
        cpus = sorted(os.sched_getaffinity(0))
        offset = sum(self.folder.name.encode()) % len(cpus)
        selected = [cpus[offset], cpus[(offset + 1) % len(cpus)]]
        # Namespace creation happens before these limits are applied. Empty
        # /proc avoids the extra proc mount forbidden by the enclosing worker.
        setup = ('import os, resource\n'
                 f'os.sched_setaffinity(0, {selected!r})\n'
                 'resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**3, 4 * 1024**3))\n'
                 'resource.setrlimit(resource.RLIMIT_CORE, (0, 0))\n'
                 'resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))\n')
        nonce = uuid.uuid4().hex
        self.ready_prefix = ('__READY_' + nonce + '__').encode()
        self.result_prefix = ('__RESULT_' + nonce + '__').encode()
        runner = ACTION_RUNNER.replace('READY_PREFIX', self.ready_prefix.decode()).replace('RESULT_PREFIX', self.result_prefix.decode())
        command = [str(bwrap), '--ro-bind', '/usr', '/usr', '--ro-bind', '/bin', '/bin',
                   '--ro-bind', '/lib', '/lib', '--ro-bind', '/lib64', '/lib64',
                   '--dir', '/dev', '--ro-bind', '/dev/null', '/dev/null',
                   '--ro-bind', '/dev/urandom', '/dev/urandom', '--tmpfs', '/tmp',
                   '--dir', '/proc', '--dir', '/mnt', '--bind', str(self.folder), '/mnt/data',
                   '--ro-bind', str(environment), str(environment), '--unshare-all',
                   '--die-with-parent', '--new-session', '--cap-drop', 'ALL', '--clearenv',
                   '--setenv', 'LANG', 'C.UTF-8', '--setenv', 'XDG_CACHE_HOME', '/tmp/cache',
                   '--setenv', 'XDG_CONFIG_HOME', '/tmp/config',
                   '--setenv', 'MPLCONFIGDIR', '/tmp/matplotlib', '--setenv', 'MPLBACKEND', 'Agg',
                   '--setenv', 'PATH', f'{environment}/bin:/usr/local/bin:/usr/bin:/bin',
                   '--setenv', 'LD_LIBRARY_PATH', '/usr/local/lib:/usr/lib:/lib',
                   '--setenv', 'OPENBLAS_NUM_THREADS', '1', '--setenv', 'OMP_NUM_THREADS', '1',
                   '--setenv', 'PYTHONNOUSERSITE', '1', '--setenv', 'PYTHONUTF8', '1',
                   '--chdir', '/mnt/data', str(python), '-u', '-c', setup + runner]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, start_new_session=True)
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.process.stdout, selectors.EVENT_READ)
        self.buffer = b''
        self.noise = []
        try:
            ready = self._frame(self.ready_prefix, 15)
            if ready.get('state') != 'ready':
                raise RuntimeError('Invalid executor startup acknowledgement')
        except Exception as error:
            self.close()
            detail = self.process.stderr.read().decode(errors='replace')[-2000:]
            raise RuntimeError(f'Spreadsheet executor startup failed: {detail}') from error

    def _frame(self, prefix, timeout):
        deadline = time.monotonic() + timeout
        while True:
            while b'\n' in self.buffer:
                line, self.buffer = self.buffer.split(b'\n', 1)
                position = line.find(prefix)
                if position >= 0:
                    if position:
                        self.noise.append(line[:position].decode(errors='replace'))
                    return json.loads(line[position+len(prefix):])
                self.noise.append(line.decode(errors='replace'))
            remaining = deadline-time.monotonic()
            if remaining <= 0 or not self.selector.select(remaining):
                raise TimeoutError('Executor frame deadline exceeded')
            data = os.read(self.process.stdout.fileno(), 65536)
            if not data:
                raise EOFError('Executor output channel closed')
            self.buffer += data

    def execute(self, code):
        if self.closed:
            raise RuntimeError('Spreadsheet execution session is closed')
        try:
            self.process.stdin.write((json.dumps({'code': code}) + '\n').encode())
            self.process.stdin.flush()
            result = self._frame(self.result_prefix, self.timeout)
            if self.noise:
                result['feedback'] = '\n'.join(self.noise) + '\n' + result['feedback']
                self.noise.clear()
            return result
        except TimeoutError:
            self.close()
            raise TimeoutError(f'Action execution exceeded {self.timeout} seconds')
        except (BrokenPipeError, EOFError) as error:
            try:
                returncode = self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                returncode = None
            self.close()
            if returncode is None or returncode >= 0:
                return {'ok': False, 'environment_terminated': True,
                        'feedback': 'The generated program terminated or closed its execution channel.'}
            detail = self.process.stderr.read().decode(errors='replace')[-2000:]
            raise RuntimeError(f'Spreadsheet executor terminated by signal {returncode}: {detail}') from error
        except ValueError as error:
            self.close()
            raise RuntimeError('Malformed executor control frame') from error

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.selector.close()
        try:
            self.process.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(self.process.pid, signal.SIGTERM)
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait(timeout=5)
