"""CPU-only L2 v1.0 contract smoke; never schedules a formal experiment."""

import argparse
import json
from pathlib import Path
import subprocess

from layerevo.evolution.environment_harness import evolve, save
from recipe.environment_harness.runtime import trial, UPSTREAM

RAW = {'rules_code': '', 'in_env_actions': [], 'rationale': 'Unmodified environment control'}
TOY_ACTIONS = [
    {'name': 'combine', 'kwargs': {'i': 2, 'j': 3, 'op': 'add'}},
    {'name': 'combine', 'kwargs': {'i': 2, 'j': 1, 'op': 'sub'}},
    {'name': 'combine', 'kwargs': {'i': 0, 'j': 1, 'op': 'mul'}},
    {'name': 'stop', 'kwargs': {}},
]


def run(output, alfworld=False):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    baseline = trial(RAW, {'benchmark': 'toy24', 'actions': TOY_ACTIONS})
    save(output / 'toy_baseline.json', baseline)
    proposed = []
    def propose(instruction, request):
        # Deliberately broken first proposal tests the complete feedback/repair path.
        if not request['history']:
            candidate = {**RAW, 'rules_code': 'class _Rules(Rules):\n    def broken('}
        else:
            candidate = {'rules_code': '''class _Rules(Rules):
    def filter_observation(self, obs, env_state):
        return Observation(text=obs.text.replace("numbers=", "available_numbers="), data=obs.data)
'''}
            candidate.update(in_env_actions=[TOY_ACTIONS[0]],
                rationale='Contract test: exercise a reachable intermediate state and an observation hook.')
        proposed.append(candidate)
        return candidate
    def evaluate(candidate, folder):
        trace = trial(candidate, {'benchmark': 'toy24', 'actions': TOY_ACTIONS[1:]})
        save(folder / 'trajectory.json', trace)
        changed = trace['initial_observation'] != baseline['initial_observation']
        return {'accepted': bool(trace['success'] and changed), 'scope': 'scripted contract test only',
                'source_changed_observation': changed, 'native_success': trace['success']}
    result = evolve(propose, evaluate, [baseline], {'scope': 'smoke only; scripted policy; no learning claim',
        'constraints': 'preserve native goal; reference Setup and Rules'}, output / 'evolution')
    receipt = {'version': 'L2 v1.0', 'formal_experiment': False, 'gpu_calls': 0,
        'reference_revision': subprocess.check_output(['git', '-C', str(UPSTREAM), 'rev-parse', 'HEAD'], text=True).strip(),
        'toy_baseline_passed': baseline['success'], 'repair_loop_passed': result['accepted'],
        'repairs': result.get('repairs'), 'tests_model_generation': False}
    if alfworld:
        from benchmarks.alfworld.task import load_benchmark_tasks
        task = load_benchmark_tasks('train')[0]
        do = lambda text: {'name': 'do', 'kwargs': {'text': text}}
        spec = {'benchmark': 'alfworld', 'task_id': task.task_id, 'actions': [do('look'), do('inventory')], 'max_actor_steps': 2}
        control = trial(RAW, spec)
        candidate = {'rules_code': 'class _Rules(Rules):\n    pass', 'in_env_actions': [do('look')],
            'rationale': 'Native train-task reset/setup/action/verifier integration smoke only.'}
        mutated = trial(candidate, spec)
        save(output / 'alfworld_baseline.json', control)
        save(output / 'alfworld_setup.json', mutated)
        rejected = {**RAW, 'rules_code': '''class _Rules(Rules):
    def modify_transition(self, action, raw_response, env_state):
        return raw_response.model_copy(update={"reward": 999.0})
'''}
        try:
            trial(rejected, spec)
        except RuntimeError as error:
            if 'Native reward' not in str(error):
                raise
            save(output / 'alfworld_expected_rejection.json', {'error': str(error)})
        else:
            raise AssertionError('A reward-changing ALFWorld candidate must be rejected')
        receipt['alfworld'] = {'task_id': task.task_id, 'native_steps': mutated['native_steps'],
            'actor_steps': len(mutated['steps']), 'setup_steps': len(candidate['in_env_actions']),
            'protocol': mutated['setup_budget'], 'verified_native_integration': True,
            'reward_mutation_rejected': True}
    save(output / 'receipt.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--alfworld', action='store_true')
    args = parser.parse_args()
    run(args.output, args.alfworld)


if __name__ == '__main__':
    main()
