from pathlib import Path

from recipe.math_evolution import dual_backend
from recipe.math_evolution.run_experiment import read, write


def test_explicit_same_boot_local_gpu_outage_uses_healthy_remote_without_stopping_it(tmp_path, monkeypatch):
    monkeypatch.setattr(dual_backend, 'REPO', tmp_path)
    write(tmp_path / 'runs/inference_device_outage.json', {'local_gpu_unavailable': True,
        'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()})
    monkeypatch.setattr(dual_backend, 'health', lambda port: port == 18091)
    backend = dual_backend.DualBackend(tmp_path / 'run', tool_calling=True)
    monkeypatch.setattr(backend, 'ensure_helpers', lambda: None)
    def stop():
        raise AssertionError('Healthy remote must remain running')
    monkeypatch.setattr(backend, 'stop_sync', stop)
    backend.ensure_sync()
    state = read(tmp_path / 'run/backend_state.json')
    assert state['gpus'] == 1 and state['available_hosts'] == ['remote'] and state['adapter'] == ''
