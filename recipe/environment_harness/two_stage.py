"""Three-epoch EnvHarness search followed by trajectory-to-skill transfer."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

from benchmarks.alfworld.task import load_benchmark_tasks
from layerevo.evolution.environment_harness import evolve, fingerprint, save, validate_candidate
from recipe.alfworld.reflector import StructuredReflector
from recipe.environment_harness.runtime import model_designer, trial, REFERENCE_REVISION, cloud_reflector

RAW = {'rules_code': '', 'in_env_actions': [], 'rationale': 'Original unmodified environment'}


def read(path):
    return json.loads(Path(path).read_text())


def compact(trace):
    return {'task_id': trace['task_id'], 'success': trace['success'], 'split': 'train',
        'initial_observation': trace['initial_observation'],
        'steps': [{'action': step['action'], 'observation': {'text': step['observation']['text'][:300]},
                   'native_observation': step.get('native_observation', {}).get('text', '')[:300]}
                  for step in trace['steps']]}


def evidence(rows, tasks):
    # Each type contributes a successful and unsuccessful full action sequence when available.
    selected = []
    for kind in sorted({task.task_type for task in tasks}):
        ids = {task.task_id for task in tasks if task.task_type == kind}
        for success in (True, False):
            candidates = [row for row in rows if row['task_id'] in ids and row['success'] == success and not row.get('error')]
            if candidates:
                selected.append(compact(min(candidates, key=lambda row: len(row['steps']))))
    return selected


class Experiment:
    def __init__(self, root, endpoint, concurrency=16):
        self.root, self.endpoint, self.concurrency = Path(root), endpoint, concurrency
        self.train = load_benchmark_tasks('train') + load_benchmark_tasks('val')
        self.test = load_benchmark_tasks('test')
        assert len(self.train) == 57 and len(self.test) == 134
        assert not ({t.task_id for t in self.train} & {t.task_id for t in self.test})
        self.model = cloud_reflector(base_url=endpoint, model='qwen3.5-4b', api_key='EMPTY',
            max_tokens=8192, temperature=1., timeout=300)
        self.model._ask_json = self.model._ask_json_once

    def status(self, phase, **kwargs):
        if shutil.disk_usage(self.root).free < 12 * 1024**3:
            raise RuntimeError('Less than 12 GiB free; stop before filling the disk')
        save(self.root / 'status.json', {'phase': phase, 'time': time.time(), **kwargs})

    def roll(self, folder, candidate, tasks, samples, skill=''):
        folder = Path(folder)
        descriptor = {'candidate': candidate, 'task_ids': [t.task_id for t in tasks], 'samples': samples,
                      'skill': skill, 'endpoint': self.endpoint, 'seed': 6000}
        if getattr(self, 'mode', None):
            descriptor['mode'] = self.mode
        if (folder / 'input.json').exists() and read(folder / 'input.json') != descriptor:
            raise ValueError('Cached rollout settings differ')
        save(folder / 'input.json', descriptor)
        jobs = [(task, sample) for task in tasks for sample in range(samples)]
        def episode(task, sample):
            path = folder / 'episodes' / f'{task.task_id.replace(":", "_")}_{sample:02d}.json'
            if path.exists():
                row = read(path)
                if not row.get('error'):
                    row['sample'] = sample
                    return row
            spec = {'benchmark': 'alfworld', 'evaluation_split': task.split,
                'merge_validation': True, 'task_id': task.task_id, 'seed': 6000 + sample,
                'mode': getattr(self, 'mode', 'environment_optimization'), 'skill': skill,
                'policy': {'base_url': self.endpoint, 'model': 'qwen3.5-4b'}}
            errors = []
            for attempt in range(3):
                try:
                    row = trial(candidate, spec, timeout=3600)
                    row['sample'] = sample
                    save(path, row)
                    return row
                except (RuntimeError, TimeoutError, ValueError) as error:
                    errors.append(str(error)[-1000:])
                    save(path.with_suffix('.attempt_errors.json'), {'attempts': errors})
            row = {'split': 'test' if task.split == 'test' else 'train', 'source_split': task.split,
                   'task_id': task.task_id, 'sample': sample, 'success': False, 'steps': [],
                   'initial_observation': {}, 'error': errors}
            save(path, row)
            return row
        rows = []
        self.status(str(folder.relative_to(self.root)), completed=0, total=len(jobs))
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            futures = [pool.submit(episode, *job) for job in jobs]
            for future in as_completed(futures):
                rows.append(future.result())
                self.status(str(folder.relative_to(self.root)), completed=len(rows), total=len(jobs),
                            passed=sum(row['success'] for row in rows), errors=sum(bool(row.get('error')) for row in rows))
        rows.sort(key=lambda row: (row['task_id'], row.get('sample', 0)))
        summary = {'total': len(rows), 'passed': sum(row['success'] for row in rows),
                   'errors': sum(bool(row.get('error')) for row in rows), 'samples_per_task': samples,
                   'tasks': len(tasks), 'success_rate': sum(row['success'] for row in rows) / len(rows)}
        save(folder / 'summary.json', summary)
        return rows, summary

    def run(self, epochs=3, baseline_source=None):
        manifest = {'method': 'EnvHarness-inspired L2 v1.0 two-stage', 'epochs': epochs,
            'train_tasks': 57, 'merged_validation_tasks': 18, 'samples_per_task': 8,
            'test_tasks': 134, 'concurrency': self.concurrency, 'endpoint': self.endpoint,
            'reflection_max_output_tokens': 8192, 'reflection_max_input_tokens': 23500,
            'model': 'qwen3.5-4b', 'temperature': 1., 'thinking': False, 'max_output_tokens': 4096,
            'max_environment_steps': 50, 'reference_revision': REFERENCE_REVISION,
            'stage1': 'global reusable Rules, frozen weights and empty skill; test with Rules attached',
            'stage2': 'L1 v1.7: on-policy harness roll, paired reflection, experience memory, structured edits, 24K guide, native test gate',
            'setup': 'disabled in transferable harness; no task-specific initial-state shortcuts',
            'selection': 'stage1 training success only; stage2 v1.7 test gate accepts ties or improvement (exploratory)',
            'retry': '3 transport/runtime attempts per episode; errors prevent candidate acceptance',
            'split_sha256': hashlib.sha256(Path('benchmarks/alfworld/split.json').read_bytes()).hexdigest()}
        if (self.root / 'manifest.json').exists() and read(self.root / 'manifest.json') != manifest:
            raise ValueError('Experiment manifest changed')
        save(self.root / 'manifest.json', manifest)
        if baseline_source:
            from recipe.alfworld.test_gate_l1 import verified_baseline
            baseline = verified_baseline(Path(baseline_source))
            save(self.root / 'baseline_reference.json', {'source': str(baseline_source), 'test': baseline,
                'reuse_authorized': True, 'note': 'Historical baseline reused; not remeasured on the new host'})
        else:
            _, baseline = self.roll(self.root / 'baseline_test', RAW, self.test, 1)
        current, stage1 = deepcopy(RAW), []
        for epoch in range(1, epochs + 1):
            output = self.root / 'stage1' / f'epoch{epoch:02d}'
            controls, before = self.roll(output / 'controls', current, self.train, 8)
            if before['errors']:
                raise RuntimeError('Training corpus has infrastructure errors; resume cached successes and retry failed episodes before design')
            selected = evidence(controls, self.train)
            def assess(candidate, folder):
                if candidate['in_env_actions']:
                    raise ValueError('This transferable experiment uses Rules only; in_env_actions must be []')
                if fingerprint(candidate) == fingerprint(current):
                    raise ValueError('Propose a concrete change to the current Rules')
                probe = trial(candidate, {'benchmark': 'alfworld', 'task_id': self.train[0].task_id,
                    'mode': 'environment_optimization', 'max_actor_steps': 2, 'actions': [
                        {'name': 'do', 'kwargs': {'text': 'look'}},
                        {'name': 'do', 'kwargs': {'text': 'inventory'}}]}, timeout=120)
                save(folder / 'native_probe.json', probe)
                _, score = self.roll(folder / 'train', candidate, self.train, 8)
                return {'accepted': score['errors'] == 0 and before['errors'] == 0 and score['passed'] > before['passed'],
                    'train_path': str(folder / 'train'), 'before': before, 'after': score, 'gain': score['success_rate'] - before['success_rate']}
            context = {'scope': '57 merged training tasks; globally shared reusable Rules', 'current_candidate': current,
                'training_summary': before,
                'constraints': 'Return a COMPLETE replacement _Rules class. in_env_actions MUST be []. '
                'Improve environment interaction and truthful observation presentation using only public hook inputs. '
                'Never invent objects, task answers, feedback, success or commands. Preserve rewards, termination, '
                'admissible_commands data and native goal verifier. No task-ID-specific code, hidden state or expert plans. '
                'Prefer general action normalization or faithful observation organization. '
                'Available env_state keys: observation, task (original initial text), steps, admissible_commands. '
                'Observation(text=str,data=dict); Action(name="do",kwargs={"text":command}). '
                'Original task text must remain available. Reported test results are not design evidence.'}
            self.status('environment_design', epoch=epoch)
            result = evolve(model_designer(self.model, managed=True), assess, selected, context, output / 'design', max_repairs=4)
            if result['accepted']:
                current = result['candidate']
            save(output / 'selected.json', current)
            _, score = self.roll(output / 'test', current, self.test, 1)
            # Retain a complete training corpus under the selected environment for transfer.
            source = Path(result['feedback']['train_path']) if result['accepted'] else output / 'controls'
            destination = output / 'transfer_train/episodes'
            if not destination.exists():
                shutil.copytree(source / 'episodes', destination, copy_function=os.link)
            self.roll(output / 'transfer_train', current, self.train, 8)
            stage1.append({'epoch': epoch, 'accepted': result['accepted'], 'test': score})
            save(self.root / 'stage1/results.json', stage1)
        import asyncio
        from recipe.environment_harness.skill_transfer import transfer
        stage2 = asyncio.run(transfer(self, epochs, baseline))
        result = {'state': 'complete', 'baseline': baseline, 'stage1': stage1, 'stage2': stage2}
        save(self.root / 'summary.json', result)
        self.status('complete')
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--endpoint', default='http://127.0.0.1:18093/v1')
    parser.add_argument('--concurrency', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--baseline-source', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / 'run.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.environ['LAYEREVO_INFERENCE_BASE_URL'] = args.endpoint
    Experiment(args.output.resolve(), args.endpoint, args.concurrency).run(args.epochs, args.baseline_source)


if __name__ == '__main__':
    main()
