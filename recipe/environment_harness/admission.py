"""Host-side request admission shared by the two cloud-GPU experiment arms."""

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import time
import uuid

ROOT = Path(__file__).resolve().parents[2] / 'runs'
SETTINGS = ROOT / 'l2_cloud_admission_settings.json'
STATE = ROOT / '.l2_cloud_admission_state.json'


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


@contextmanager
def request_slot(prompt_tokens, output_tokens, settings_path=SETTINGS, state_path=STATE):
    settings_path, state_path = Path(settings_path), Path(state_path)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    cost = min(32768, int(prompt_tokens) + int(output_tokens) + 256)
    lease = uuid.uuid4().hex
    lock_path = state_path.with_suffix('.lock')
    def update(enter):
        with lock_path.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            settings = json.loads(settings_path.read_text()) if settings_path.exists() else {
                'max_requests': 24, 'token_budget': 220000}
            if settings['token_budget'] < cost or settings['max_requests'] < 1:
                raise ValueError('Admission budget cannot fit one request')
            state = json.loads(state_path.read_text()) if state_path.exists() else {}
            state = {key: value for key, value in state.items() if alive(value['pid'])}
            if enter:
                admitted = len(state) < settings['max_requests'] and sum(v['tokens'] for v in state.values()) + cost <= settings['token_budget']
                if admitted:
                    state[lease] = {'pid': os.getpid(), 'tokens': cost, 'started': time.time()}
            else:
                state.pop(lease, None)
                admitted = True
            temporary = state_path.with_suffix('.tmp')
            temporary.write_text(json.dumps(state))
            temporary.replace(state_path)
            return admitted
    while not update(True):
        time.sleep(.2)
    try:
        yield
    finally:
        update(False)
