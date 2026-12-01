"""Isolated reference Setup/Rules execution; the native verifier owns success."""

from copy import deepcopy
import contextlib
import json
import sys

from envharness import Action, ActionableEnv, EnvResetResponse, EnvResponse, EvaluationResult, Observation, Setup
from envharness.core.code_loader import load_rules_instance

from layerevo.evolution.environment_harness import validate_candidate


class NativeAlfworld(ActionableEnv):
    def __init__(self, task):
        from recipe.alfworld.official_session import OfficialSession
        self.task = task
        self.session = OfficialSession(task.game_file)
        self.last_native = None
        self.last_action = None
        self.native_observation = ''
        self.previous_observation = ''

    def reset(self, seed=None, options=None):
        self.native_observation = self.session.reset()
        return EnvResetResponse(observation=self.observe(), info={})

    def observe(self):
        return Observation(text=self.native_observation,
            data={'admissible_commands': list(self.session.admissible_commands)})

    def step(self, action):
        if action.name != 'do' or set(action.kwargs) != {'text'} or not isinstance(action.kwargs['text'], str):
            raise ValueError('ALFWorld requires do(text=one native command)')
        if self.session.n_steps >= 50:
            raise ValueError('Native 50-step budget exhausted, including setup')
        self.last_action = action.model_dump()
        self.previous_observation = self.native_observation
        obs, reward, done = self.session.step(action.kwargs['text'])
        self.native_observation = obs
        response = EnvResponse(observation=self.observe(), reward=reward, terminated=done,
            truncated=self.session.n_steps >= 50 and not done, info={'won': self.session.won})
        self.last_native = response.model_dump()
        return response

    def evaluate(self):
        return EvaluationResult(success=self.session.won, score=float(self.session.won))

    def get_env_state(self):
        return {'observation': self.native_observation, 'previous_observation': self.previous_observation, 'steps': self.session.n_steps,
                'task': self.session.initial_obs,
                'admissible_commands': list(self.session.admissible_commands)}

    def notify_replay_complete(self):
        # This first adapter charges setup to the same pinned native 50-call limit.
        # It deliberately does not rewind only a Python counter while native time has advanced.
        pass

    def save_state(self):
        return {'task_id': self.task.task_id}

    @classmethod
    def from_state(cls, state):
        from benchmarks.alfworld.task import load_benchmark_tasks
        return cls(next(task for task in load_benchmark_tasks('train') if task.task_id == state['task_id']))

    def close(self):
        self.session.close()


def execute(spec):
    candidate = spec['candidate']
    validate_candidate(candidate)
    if spec['benchmark'] == 'toy24':
        from envharness.bridges.toy24 import Toy24Env
        base = Toy24Env()
        task_id = 'toy24:train:smoke'
    elif spec['benchmark'] == 'alfworld':
        from benchmarks.alfworld.task import load_benchmark_tasks
        split = spec.get('evaluation_split', 'train')
        if split not in {'train', 'val', 'test'}:
            raise ValueError('Unknown experiment partition')
        tasks = {task.task_id: task for task in load_benchmark_tasks(split)}
        if spec.get('task_id') not in tasks:
            raise ValueError('Task must belong to the explicitly selected partition')
        base = NativeAlfworld(tasks[spec['task_id']])
        task_id = base.task.task_id
    else:
        raise ValueError('Unknown benchmark')
    env = base
    steps, mutations = [], 0
    direct_mode = spec.get('mode') == 'environment_optimization'
    alignment_mode = spec.get('mode') == 'interface_alignment'
    if alignment_mode and candidate['in_env_actions']:
        base.close()
        raise ValueError('Interface alignment cannot change the initial state')
    try:
        # Verify the source before booting an external environment.
        env = load_rules_instance(candidate['rules_code'], inner=env)
        if candidate['in_env_actions']:
            env = Setup(inner=env, actions=[Action(**row) for row in candidate['in_env_actions']])
        reset = env.reset(seed=spec.get('seed', 0))
        if base.evaluate().success:
            raise ValueError('Setup already solved the goal; no training episode remains')
        observation = reset.observation
        if spec['benchmark'] == 'alfworld' and not direct_mode and not alignment_mode and observation.model_dump() != base.observe().model_dump():
            raise ValueError('ALFWorld initial observation and admissible commands must remain native')
        if spec['benchmark'] == 'alfworld' and observation.data != base.observe().data:
            raise ValueError('The native admissible command list must remain visible')
        if alignment_mode and not observation.text.startswith(base.observe().text):
            raise ValueError('Interface must preserve the complete native initial observation')
        native_initial = base.observe().model_dump()
        initial = observation.model_dump()
        actions = spec.get('actions', [])
        actor = None
        if spec.get('policy'):
            from openai import OpenAI
            from recipe.alfworld.text_baseline import system_prompt
            actor = OpenAI(base_url=spec['policy']['base_url'], api_key='EMPTY', timeout=120)
            messages = [{'role': 'system', 'content': system_prompt(False) + '\n' + spec.get('skill', '')}]
            from recipe.agent_benchmarks.provider import ToolProvider
            budgeter = ToolProvider(max_tokens=4096)
        for index in range(min(spec.get('max_actor_steps', 50), 50)):
            raw_output, finish_reason = None, None
            if isinstance(base, NativeAlfworld) and base.session.n_steps >= 50:
                break
            if actor:
                from recipe.alfworld.text_baseline import public_observation, extract_action
                from layerevo.core.events import Message
                messages.append({'role': 'user', 'content': public_observation(base.session, observation.text)})
                _, visible, input_tokens, output_budget, _ = budgeter.prepare_context(
                    [Message(row['role'], row['content']) for row in messages], [])
                from recipe.environment_harness.admission import request_slot
                with request_slot(input_tokens, output_budget):
                    result = actor.chat.completions.create(model=spec['policy']['model'], messages=visible,
                        temperature=1., max_tokens=output_budget, top_p=1., presence_penalty=2., seed=spec.get('seed', 6000),
                        extra_body={'top_k': 40, 'chat_template_kwargs': {'enable_thinking': False}})
                text = result.choices[0].message.content or ''
                raw_output, finish_reason = text, result.choices[0].finish_reason
                messages.append({'role': 'assistant', 'content': text})
                action = Action(name='do', kwargs={'text': '' if finish_reason == 'length' else extract_action(text, xml_only=True)})
            else:
                if index >= len(actions):
                    break
                action = Action(**actions[index])
            previous_state = deepcopy(base.observe().model_dump())
            native_before = base.session.n_steps if isinstance(base, NativeAlfworld) else None
            result = env.step(action)
            if isinstance(base, NativeAlfworld):
                blocked = base.session.n_steps == native_before
                raw = base.last_native
                if not direct_mode and base.last_action != action.model_dump():
                    raise ValueError('ALFWorld action transformation or blocking is not allowed')
                if blocked:
                    if not direct_mode or result.reward != 0 or result.terminated or result.truncated:
                        raise ValueError('A blocked action must not invent reward or termination')
                elif any(result.model_dump()[key] != raw[key] for key in ('reward', 'terminated', 'truncated', 'info')):
                    raise ValueError('Native reward, termination and verifier metadata must be preserved')
                native_obs = base.observe().model_dump()
                if result.observation.data != native_obs['data']:
                    raise ValueError('ALFWorld admissible commands must remain unchanged')
                if result.observation.text != native_obs['text']:
                    if alignment_mode and not result.observation.text.startswith(native_obs['text']):
                        raise ValueError('Interface must preserve complete native feedback')
                    if not direct_mode and not alignment_mode and result.observation.text not in ('Nothing happens', 'Nothing happens.'):
                        raise ValueError('Only standard no-effect feedback is allowed')
                    mutations += 1
            steps.append({'action': action.model_dump(), 'observation': result.observation.model_dump(),
                          'before': previous_state, 'raw_model_output': raw_output, 'finish_reason': finish_reason,
                          'native_action': base.last_action if isinstance(base, NativeAlfworld) and not blocked else None,
                          'native_observation': base.observe().model_dump()})
            observation = result.observation
            if result.terminated or result.truncated:
                break
        if isinstance(base, NativeAlfworld) and not direct_mode and not alignment_mode and mutations >= max(1, len(steps) * .1):
            raise ValueError('ALFWorld feedback mutations must affect fewer than 10% of actor steps')
        return {'split': 'train' if spec.get('merge_validation') and spec.get('evaluation_split') == 'val' else spec.get('evaluation_split', 'train'), 'source_split': spec.get('evaluation_split', 'train'), 'task_id': task_id, 'initial_observation': initial,
                'steps': steps, 'native_initial_observation': native_initial, 'success': base.evaluate().success,
                'native_result': base.evaluate().model_dump(), 'feedback_mutations': mutations,
                'setup_actions': candidate['in_env_actions'], 'scripted_policy': actor is None,
                'native_steps': base.session.n_steps if isinstance(base, NativeAlfworld) else None,
                'setup_budget': 'included in native 50 steps' if isinstance(base, NativeAlfworld) else 'reference Setup semantics'}
    finally:
        env.close()


def main():
    request = json.load(sys.stdin)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            result = execute(request)
    except Exception as error:
        result = {'error': f'{type(error).__name__}: {error}'}
    print('LAYEREVO_HARNESS_RESULT=' + json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
