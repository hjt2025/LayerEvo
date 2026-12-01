"""L2 v2.0: ALIGN-inspired interface search with frozen solver and skill."""

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from layerevo.evolution.interface_alignment import IDENTITY, to_candidate
from layerevo.evolution.environment_harness import save, fingerprint
from layerevo.evolution.managed_harness import INTERFACE_PROMPT as PROMPT
from recipe.agent_benchmarks.bounded_retry import ModelAttemptsExhausted
from recipe.agent_benchmarks.run_suite import ask
from recipe.agent_benchmarks.provider import tokenizer
from recipe.environment_harness.runtime import trial, generate_interface
from recipe.environment_harness.two_stage import Experiment, RAW, compact, read


class Alignment(Experiment):
    mode = 'interface_alignment'

    def analyze(self, rows, output):
        self.model.max_evolution_attempts = 5
        tokenizer()  # Initialize lazy transformer imports before starting worker threads.
        def one(task):
            attempts = [compact(row) for row in rows if row['task_id'] == task.task_id]
            if len(attempts) != 8 or any(row.get('error') for row in rows if row['task_id'] == task.task_id):
                raise ValueError('Analyzer requires eight clean training trajectories per task')
            initial = attempts[0]['initial_observation']['text']
            for row in attempts:
                row.pop('initial_observation')
            instruction = ('Analyze agent/environment interface misalignments using these eight training attempts. '
                'Return only {"misalignments":["observed mismatch, evidence sample/step, interface remedy"]}. '
                'At most six strings, each <=1200 characters. Distinguish unknown facts from public evidence. '
                'Focus on unclear preconditions, action interpretation and uninformative failure feedback. '
                'Do not invent failed attempts when all succeeded, or successful procedures when all failed. '
                'No new solving skill, expert plan, hidden state or test evidence.\n')
            def prompt():
                packed = [{'sample': index, 'success': row['success'],
                    'step_columns': ['action', 'feedback', 'native_feedback_if_different'],
                    'steps': [[s['action']['kwargs'].get('text', ''), s['observation']['text'],
                        s['native_observation'] if s['native_observation'] != s['observation']['text'] else '']
                        for s in row['steps']]} for index, row in enumerate(attempts, 1)]
                return instruction + json.dumps({'task_id': task.task_id, 'initial': initial, 'attempts': packed}, ensure_ascii=False)
            while len(tokenizer().encode(prompt())) > 23500:
                changed = False
                for row in attempts:
                    for step in row['steps']:
                        for key in ('observation', 'native_observation'):
                            value = step[key]['text'] if key == 'observation' else step[key]
                            if len(value) > 32:
                                shortened = value[:max(32, len(value)//2)]
                                if key == 'observation': step[key]['text'] = shortened
                                else: step[key] = shortened
                                changed = True
                if not changed:
                    raise ValueError('Analyzer input cannot fit while retaining full action sequences')
            def validate(value):
                issues = value.get('misalignments') if isinstance(value, dict) else None
                if (not isinstance(issues, list) or len(issues) > 6 or
                        any(not isinstance(s, str) or not s.strip() or len(s) > 1200 for s in issues)):
                    raise ValueError('Return at most six nonempty misalignment strings <=1200 chars each')
            path = output / (task.task_id.replace(':', '_') + '.json')
            try:
                value = asyncio.run(ask(self.model, prompt(), path, validate))
                return {'task_id': task.task_id, **value}
            except ModelAttemptsExhausted as error:
                save(path.with_suffix('.skipped.json'), error.details)
                return {'task_id': task.task_id, 'misalignments': [], 'skipped': True}
        with ThreadPoolExecutor(max_workers=4) as pool:
            return list(pool.map(one, self.train))

    def run_alignment(self, epochs=3, baseline_source=None, baseline_reference=None):
        manifest = {'version': 'L2 v2.0', 'method': 'ALIGN-inspired InferRules + WrapStep',
            'reference': 'https://arxiv.org/abs/2505.21055',
            'reference_code_sha': subprocess.check_output(['git', '-C', '.external/ALIGN', 'rev-parse', 'HEAD'], text=True).strip(),
            'epochs': epochs, 'train_tasks': 57, 'merged_validation': 18, 'samples_per_task': 8,
            'test_tasks': 134, 'temperature': 1., 'thinking': False, 'model': 'qwen3.5-4b',
            'endpoint': self.endpoint, 'concurrency': self.concurrency, 'max_environment_steps': 50,
            'reflection_max_output_tokens': 8192, 'reflection_max_input_tokens': 23500,
            'max_output_tokens': 4096, 'weights': 'frozen', 'skill': 'empty and frozen',
            'initial_state': 'unchanged', 'actions_and_transitions': 'unchanged; exactly one native step per actor call',
            'observation': 'native text retained; append generated rule/diagnostic text only',
            'selection': 'paired training success, strict improvement; test reporting only',
            'generator': 'same Qwen3.5-4B, no external teacher',
            'adaptation': 'public-input pure functions; no simulator access or additional actions inside WrapStep',
            'baseline_source': str(baseline_source) if baseline_source else None,
            'split_sha256': hashlib.sha256(Path('benchmarks/alfworld/split.json').read_bytes()).hexdigest()}
        if (self.root / 'manifest.json').exists() and read(self.root / 'manifest.json') != manifest:
            raise ValueError('v2.0 experiment manifest changed')
        save(self.root / 'manifest.json', manifest)
        if baseline_source and not baseline_reference:
            if not (baseline_source / 'summary.json').exists():
                # Training evidence does not depend on the test baseline; collect it concurrently.
                self.roll(self.root / 'epoch01/train', to_candidate(IDENTITY), self.train, 8)
            while not (baseline_source / 'summary.json').exists():
                self.status('waiting_for_shared_baseline', source=str(baseline_source))
                time.sleep(10)
            source_input = read(baseline_source / 'input.json')
            if (source_input['candidate'] != RAW or source_input['skill'] or source_input['endpoint'] != self.endpoint
                    or source_input['samples'] != 1 or source_input['seed'] != 6000
                    or source_input['task_ids'] != [t.task_id for t in self.test]):
                raise ValueError('Shared baseline protocol mismatch')
            destination = self.root / 'baseline_test/episodes'
            if not destination.exists():
                shutil.copytree(baseline_source / 'episodes', destination, copy_function=os.link)
        if baseline_reference:
            from recipe.alfworld.test_gate_l1 import verified_baseline
            baseline = verified_baseline(baseline_reference)
            save(self.root / 'baseline_reference.json', {'source': str(baseline_reference), 'test': baseline,
                'reuse_authorized': True, 'note': 'Historical baseline reused; no new baseline evaluation'})
        else:
            _, baseline = self.roll(self.root / 'baseline_test', RAW, self.test, 1)
        if baseline['errors']:
            raise ValueError('Baseline contains infrastructure errors')
        current, records = deepcopy(IDENTITY), []
        for epoch in range(1, epochs + 1):
            output = self.root / f'epoch{epoch:02d}'
            if (output / 'result.json').exists():
                current = read(output / 'selected_interface.json')
                records.append(read(output / 'result.json'))
                continue
            rows, before = self.roll(output / 'train', to_candidate(current), self.train, 8)
            if before['errors']:
                raise ValueError('Cannot optimize using infrastructure failures')
            self.status('misalignment_analysis', epoch=epoch)
            findings = self.analyze(rows, output / 'analysis')
            history, accepted = [], False
            for index in range(5):
                folder = output / 'optimization' / f'candidate{index:02d}'
                if (folder / 'feedback.json').exists():
                    feedback = read(folder / 'feedback.json')
                    value = read(folder / 'interface.json')
                else:
                    value = None
                    try:
                        limit = 120
                        while True:
                            visible = [{**f, 'misalignments': [s[:limit] for s in f['misalignments']]} for f in findings]
                            prompt = PROMPT + '\n' + json.dumps({'current_interface': current,
                                'all_training_task_analyses': visible, 'paired_training_summary': before,
                                'previous_feedback': history[-1:]}, ensure_ascii=False)
                            if len(tokenizer().encode(prompt)) <= 23500:
                                break
                            limit //= 2
                            if limit < 15:
                                raise ValueError('Optimizer input exceeds context budget')
                        self.status('interface_generation', epoch=epoch, candidate=index)
                        value, raw, _ = generate_interface(self.model, prompt)
                        save(folder / 'generation.json', {'prompt': prompt, 'raw': raw})
                        candidate = to_candidate(value)
                        if fingerprint(candidate) == fingerprint(to_candidate(current)):
                            raise ValueError('Interface code is unchanged')
                        probe = trial(candidate, {'benchmark': 'alfworld', 'task_id': self.train[0].task_id,
                            'mode': self.mode, 'max_actor_steps': 2, 'actions': [
                                {'name': 'do', 'kwargs': {'text': 'look'}},
                                {'name': 'do', 'kwargs': {'text': 'inventory'}}]}, timeout=120)
                        save(folder / 'probe.json', probe)
                        _, after = self.roll(folder / 'train', candidate, self.train, 8)
                        feedback = {'accepted': after['errors'] == 0 and after['passed'] > before['passed'],
                            'before': before, 'after': after}
                    except Exception as error:
                        if value is None and hasattr(error, 'managed_spec'):
                            value = error.managed_spec
                        if value is None and getattr(error, 'generated_source', None):
                            value = {'raw_source': error.generated_source}
                        feedback = {'accepted': False, 'error': f'{type(error).__name__}: {error}'[-2000:]}
                    save(folder / 'interface.json', value)
                    save(folder / 'feedback.json', feedback)
                history.append({'candidate': value, 'feedback': feedback})
                if feedback['accepted']:
                    current, accepted = value, True
                    break
            save(output / 'selected_interface.json', current)
            _, score = self.roll(output / 'test', to_candidate(current), self.test, 1)
            record = {'epoch': epoch, 'accepted': accepted, 'training_before': before, 'test': score,
                      'skill_updated': False, 'weight_updated': False}
            records.append(record)
            save(output / 'result.json', record)
            save(self.root / 'results.json', records)
        save(self.root / 'summary.json', {'state': 'complete', 'version': 'L2 v2.0',
            'baseline': baseline, 'epochs': records, 'selected_interface': current})
        self.status('complete')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline-source', type=Path)
    parser.add_argument('--baseline-reference', type=Path)
    parser.add_argument('--endpoint', default='http://127.0.0.1:18093/v1')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--concurrency', type=int, default=16)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / 'run.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.environ['LAYEREVO_INFERENCE_BASE_URL'] = args.endpoint
    Alignment(args.output.resolve(), args.endpoint, args.concurrency).run_alignment(args.epochs, args.baseline_source, args.baseline_reference)


if __name__ == '__main__':
    main()
