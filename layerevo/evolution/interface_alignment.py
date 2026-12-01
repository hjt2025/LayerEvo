"""ALIGN-style static rules and step feedback compiled into public L2 hooks."""

import ast
import textwrap

from layerevo.evolution.environment_harness import validate_candidate

PROMPT = '''Optimize an environment INTERFACE for a frozen agent. Return only infer_rules,
wrap_step, rationale. infer_rules is Python source defining InferRules(initial_observation,
task), returning a string of general environment interaction rules. wrap_step defines
WrapStep(action, observation, context), returning a string of additional diagnostic feedback.
The host appends these strings to UNCHANGED native observations. Return "" when no addition
is warranted. context contains task (original initial text), observation (current native
text), previous_observation (str), steps (int), admissible_commands (list[str]). No imports, environment access,
extra actions, hidden state, reward changes, fabricated facts, object locations or expert
plans. Diagnose failures using public feedback; distinguish possible causes from known facts.
Do not provide a task-solving skill or memorize task/object IDs. Preserve the frozen agent's
reasoning and native transition dynamics. No model calls at runtime. Max 16000 characters
combined. Give complete function replacements, including unchanged useful behavior.
Use the supplied analyzer findings and execution feedback to refine the previous interface.
Example JSON (function bodies must be Python code, not descriptions):
{"infer_rules":"def InferRules(initial_observation, task):\\n    return str()","wrap_step":"def WrapStep(action, observation, context):\\n    return str()"}'''


def to_candidate(value):
    if isinstance(value, dict) and set(value) & {'static_rules', 'feedback_rules', 'action_rewrites'}:
        from layerevo.evolution.managed_harness import compile_spec
        return compile_spec(value, allow_action_rewrites=False)
    if (not isinstance(value, dict) or not {'infer_rules', 'wrap_step'} <= set(value)
            or set(value) - {'infer_rules', 'wrap_step', 'rationale'}):
        raise ValueError('Return infer_rules and wrap_step; rationale is optional')
    value = {'rationale': 'Interface generated from training evidence', **value}
    if any(not isinstance(value[key], str) for key in value):
        raise ValueError('All interface fields must be strings')
    if len(value['infer_rules']) + len(value['wrap_step']) > 14000:
        raise ValueError('Interface source exceeds 14000 characters')
    for key, name, args in [('infer_rules', 'InferRules', ['initial_observation', 'task']),
                            ('wrap_step', 'WrapStep', ['action', 'observation', 'context'])]:
        try:
            tree = ast.parse(value[key])
        except SyntaxError as error:
            raise ValueError(f'{key} must be Python function source, not prose: {error.msg}') from error
        if (len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef)
                or tree.body[0].name != name or tree.body[0].decorator_list
                or [a.arg for a in tree.body[0].args.args] != args
                or tree.body[0].args.posonlyargs or tree.body[0].args.kwonlyargs
                or tree.body[0].args.vararg or tree.body[0].args.kwarg
                or tree.body[0].args.defaults):
            raise ValueError(f'Define only {name}({", ".join(args)})')
    source = ('class _Rules(Rules):\n'
        '    def filter_observation(self, obs, env_state):\n' + textwrap.indent(value['infer_rules'], '        ') + '\n'
        '        if env_state["steps"] != 0:\n            return obs\n'
        '        extra = InferRules(env_state["task"], env_state["task"].split("Your task is to:")[-1])\n'
        '        if not isinstance(extra, str) or len(extra) > 8000:\n'
        '            raise ValueError("InferRules must return a string <=8000 characters")\n'
        '        return Observation(text=obs.text + ("\\n\\n[Interface rules]\\n" + extra if extra else ""), data=obs.data)\n'
        '    def modify_transition(self, action, raw_response, env_state):\n' + textwrap.indent(value['wrap_step'], '        ') + '\n'
        '        extra = WrapStep(action.kwargs["text"], raw_response.observation.text, env_state)\n'
        '        if not isinstance(extra, str) or len(extra) > 8000:\n'
        '            raise ValueError("WrapStep must return a string <=8000 characters")\n'
        '        raw_response.observation = Observation(text=raw_response.observation.text + '
        '("\\n\\n[Interface feedback]\\n" + extra if extra else ""), data=raw_response.observation.data)\n'
        '        return raw_response\n')
    candidate = {'rules_code': source, 'in_env_actions': [], 'rationale': value['rationale']}
    validate_candidate(candidate)
    return candidate


IDENTITY = {'infer_rules': 'def InferRules(initial_observation, task):\n    return ""',
            'wrap_step': 'def WrapStep(action, observation, context):\n    return ""',
            'rationale': 'Unmodified environment interface'}


SOURCE_PROMPT = '''Write executable Python source only, with exactly two functions:
InferRules(initial_observation, task) -> str
WrapStep(action, observation, context) -> str
No JSON, imports, classes or extra functions. Each return is concise extra interface text;
return an empty string when no diagnostic is supported. The host appends it to unchanged
native observations. The agent, native actions, reward and termination remain fixed.
context contains task:str, observation:str, previous_observation:str, steps:int,
admissible_commands:list[str]. steps is a COUNT, never a list or history. No previous-action
history is supplied. Never iterate steps or call len(steps). Use only supplied public facts.
No invented commands, object locations, expert plans, forced termination or runtime model calls.
Generate complete replacements using the training analyses and previous execution feedback.
Keep both functions short. Example:
def InferRules(initial_observation, task):
    return ""
def WrapStep(action, observation, context):
    return ""
'''


def from_source(source):
    source = source.strip()
    if source.startswith('```') and source.endswith('```'):
        source = '\n'.join(source.splitlines()[1:-1])
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        raise ValueError('Return executable Python functions: ' + error.msg) from error
    if len(tree.body) != 2 or any(not isinstance(node, ast.FunctionDef) for node in tree.body):
        raise ValueError('Return exactly the two Python functions InferRules and WrapStep')
    functions = {node.name: ast.get_source_segment(source, node) for node in tree.body}
    if set(functions) != {'InferRules', 'WrapStep'}:
        raise ValueError('Define InferRules and WrapStep exactly once')
    value = {'infer_rules': functions['InferRules'], 'wrap_step': functions['WrapStep'],
             'rationale': 'Interface generated from training misalignment analyses'}
    to_candidate(value)
    return value
