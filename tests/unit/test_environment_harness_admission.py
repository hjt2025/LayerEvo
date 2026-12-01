import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from recipe.environment_harness.admission import request_slot


def test_token_budget_defers_second_request_and_releases_on_error(tmp_path):
    settings, state = tmp_path / 'settings.json', tmp_path / 'state.json'
    settings.write_text(json.dumps({'max_requests': 24, 'token_budget': 45000}))
    first = threading.Event()
    release = threading.Event()
    second = threading.Event()
    def one():
        with request_slot(22000, 8000, settings, state):
            first.set()
            assert release.wait(3)
    def two():
        with request_slot(22000, 8000, settings, state):
            second.set()
    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(one)
        assert first.wait(3)
        b = pool.submit(two)
        assert not second.wait(.3)
        release.set()
        a.result(timeout=3)
        b.result(timeout=3)
    assert second.is_set() and json.loads(state.read_text()) == {}
    with pytest.raises(RuntimeError):
        with request_slot(100, 100, settings, state):
            raise RuntimeError('request failed')
    assert json.loads(state.read_text()) == {}


def test_dead_worker_lease_is_recovered(tmp_path):
    settings, state = tmp_path / 'settings.json', tmp_path / 'state.json'
    settings.write_text(json.dumps({'max_requests': 1, 'token_budget': 32768}))
    state.write_text(json.dumps({'dead': {'pid': 999999999, 'tokens': 32768}}))
    with request_slot(100, 4096, settings, state):
        assert 'dead' not in json.loads(state.read_text())
    assert json.loads(state.read_text()) == {}
