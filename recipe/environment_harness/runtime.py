"""Subprocess execution of EnvHarness components and optional model design calls."""

import json
import os
from copy import deepcopy
from pathlib import Path
import subprocess
import sys
import time

from layerevo.evolution.environment_harness import validate_candidate, evolve, save

REPO = Path(__file__).resolve().parents[2]
UPSTREAM = REPO / '.external/envharness'
REFERENCE_REVISION = 'fab7d57441f06b75c73a900e04561d4d7600f361'


def trial(candidate, specification, timeout=120):
    validate_candidate(candidate)
    if 'candidate' in specification:
        raise ValueError('Episode specification must not override the candidate')
    if not (UPSTREAM / 'envharness/harnesses/rules.py').exists():
        raise RuntimeError('Missing reference dependency .external/envharness; clone google-research/envharness first')
    if subprocess.check_output(['git', '-C', str(UPSTREAM), 'rev-parse', 'HEAD'], text=True).strip() != REFERENCE_REVISION:
        raise RuntimeError('EnvHarness reference revision differs; checkout ' + REFERENCE_REVISION)
    env = {key: os.environ[key] for key in ('HOME', 'PATH', 'LANG', 'LD_LIBRARY_PATH', 'ALFWORLD_DATA') if key in os.environ}
    env['PYTHONPATH'] = os.pathsep.join([str(REPO), str(UPSTREAM)])
    env.update({'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                'TOKENIZERS_PARALLELISM': 'false'})
    started = time.monotonic()
    process = subprocess.Popen([sys.executable, '-m', 'recipe.environment_harness.worker'],
        cwd=REPO, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, start_new_session=True)
    try:
        stdout, stderr = process.communicate(json.dumps({'candidate': candidate, **specification}), timeout=timeout)
    except subprocess.TimeoutExpired as error:
        import signal
        os.killpg(process.pid, signal.SIGKILL)
        process.communicate()
        raise TimeoutError('Harness episode and child environments exceeded the wall-time budget') from error
    if process.returncode:
        raise RuntimeError(f'Harness worker failed: {stderr[-2000:]}')
    records = [line[len('LAYEREVO_HARNESS_RESULT='):] for line in stdout.splitlines()
               if line.startswith('LAYEREVO_HARNESS_RESULT=')]
    if len(records) == 1:
        result = json.loads(records[0])
    elif not records:
        # Legacy workers may emit asynchronous library logs after their JSON payload.
        result, _ = json.JSONDecoder().raw_decode(stdout.lstrip())
    else:
        raise RuntimeError('Harness worker emitted multiple result records')
    if result.get('error'):
        raise RuntimeError(result['error'])
    result['wall_seconds'] = time.monotonic() - started
    return result


def model_designer(model, managed=False):
    """Use the existing JSON transport; no model call occurs until the returned function runs."""
    def propose(instruction, request):
        from recipe.agent_benchmarks.provider import tokenizer
        if managed:
            from layerevo.evolution.managed_harness import HARNESS_PROMPT, design_view
            instruction = HARNESS_PROMPT
        def compact(trace, limit):
            initial = trace.get('initial_observation') or {}
            if isinstance(initial, dict): initial = initial.get('text', '')
            return {**{key: trace.get(key) for key in ('task_id', 'split', 'success')},
                'initial_observation': initial,
                'step_columns': ['action', 'observation', 'unparsed_output'],
                'steps': [[step['action']['kwargs'].get('text', ''),
                    step['observation']['text'][:limit],
                    (step.get('raw_model_output') or '')[:limit] if not step['action']['kwargs'].get('text') else '']
                    for step in trace['steps']]}
        limit = 512
        while True:
            visible = deepcopy(request)
            if managed:
                visible['context']['constraints'] = 'Use the managed small-rule schema; no framework code.'
                if 'current_candidate' in visible['context']:
                    visible['context']['current_candidate'] = design_view(visible['context']['current_candidate'])
                for item in visible['history']:
                    item['candidate'] = design_view(item['candidate'])
            visible['baseline_traces'] = [compact(trace, limit) for trace in request['baseline_traces']]
            # Preserve the exact latest candidate source and feedback; full history stays on disk.
            visible['history'] = visible['history'][-1:]
            for row in visible['history']:
                feedback = row['feedback']
                if 'traces' in feedback:
                    feedback['traces'] = [compact(trace, limit) for trace in feedback['traces']]
            prompt = instruction + '\n' + json.dumps(visible, ensure_ascii=False)
            if len(tokenizer().encode(prompt)) <= 23500:
                break
            limit //= 2
            if limit < 16:
                raise ValueError('Designer evidence cannot fit while preserving every sampled trajectory')
        value, _, _ = model._ask_json(prompt)
        if managed:
            from layerevo.evolution.managed_harness import compile_spec
            try:
                return compile_spec(value, allow_action_rewrites=True)
            except ValueError as error:
                error.managed_spec = value
                raise
        return value
    return propose


def optimize_task(model, specification, output, samples=8, min_gain=.2):
    """Run paired train-task proposals; callers explicitly supply an actor endpoint."""
    if specification.get('benchmark') != 'alfworld' or not specification.get('policy'):
        raise ValueError('Supply an ALFWorld training task and explicit actor policy endpoint')
    if not 2 <= samples <= 8 or not 0 < min_gain <= 1:
        raise ValueError('Use 2..8 paired samples and a positive gain threshold')
    raw = {'rules_code': '', 'in_env_actions': [], 'rationale': 'Unmodified training environment'}
    specs = [{**specification, 'seed': specification.get('seed', 6000) + sample} for sample in range(samples)]
    output = Path(output)
    controls = []
    for index, spec in enumerate(specs):
        path = output / 'baseline' / f'sample{index:02d}.json'
        if path.exists():
            record = json.loads(path.read_text())
            if record['specification'] != spec:
                raise ValueError('Cached baseline has different actor or task settings')
            controls.append(record['trace'])
        else:
            result = trial(raw, spec, timeout=1200)
            save(path, {'specification': spec, 'trace': result})
            controls.append(result)
    baseline_sr = sum(row['success'] for row in controls) / samples
    def evaluate(candidate, folder):
        traces = []
        for index, spec in enumerate(specs):
            trace = trial(candidate, spec, timeout=1200)
            save(folder / f'trial{index:02d}.json', trace)
            traces.append(trace)
        candidate_sr = sum(row['success'] for row in traces) / samples
        return {'accepted': candidate_sr - baseline_sr >= min_gain,
                'baseline_success_rate': baseline_sr, 'candidate_success_rate': candidate_sr,
                'gain': candidate_sr - baseline_sr,
                'scope': 'training-environment teaching proxy; not held-out skill improvement',
                'traces': traces}
    context = {'scope': 'paired training-only candidate trials', 'min_gain': min_gain,
        'constraints': 'ALFWorld: standard do(text=command) setup; setup counts toward 50 native steps. '
        'No action changes, reward/termination changes, hidden commands or invented observations. '
        'Only standard Nothing happens feedback perturbations below 10% frequency. '
        'Hooks receive a dict with observation, steps, admissible_commands. '
        'The actor and goal verifier remain fixed.'}
    return evolve(model_designer(model), evaluate, controls, context, output / 'design')


def generate_interface(model, prompt):
    """The model supplies small rule expressions; the host owns all framework code."""
    from layerevo.evolution.managed_harness import compile_spec
    value, raw, response = model._ask_json_once(prompt)
    try:
        compile_spec(value, allow_action_rewrites=False)
    except ValueError as error:
        error.managed_spec = value
        raise
    return value, raw, response


def cloud_reflector(**kwargs):
    from recipe.alfworld.reflector import StructuredReflector
    class AdmittedReflector(StructuredReflector):
        def _ask_json_once(self, prompt):
            from recipe.environment_harness.admission import request_slot
            from recipe.agent_benchmarks.provider import tokenizer
            with request_slot(len(tokenizer().encode(prompt)) + 256, self.max_tokens):
                return super()._ask_json_once(prompt)
    return AdmittedReflector(**kwargs)
