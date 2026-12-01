"""Compile small typed L2 expressions into fixed environment hook implementations."""

import ast
import json

from layerevo.evolution.environment_harness import validate_candidate

BASE_PROMPT = '''Return one JSON object, not Python classes or functions:
{"static_rules":[],
 "feedback_rules":[{"when":"'Nothing happens' in observation","message":"That action had no effect. Check its preconditions against the current observation and admissible commands."}],
 "action_rewrites":[],"rationale":"brief evidence-based reason"}
The host writes ALL framework code and preserves native rewards, success, termination and
observation data. You supply only small conditions and messages. Each condition must be
boolean Python expression <=300 characters. Variables: task:str, action:str,
observation:str, previous_observation:str, step_count:int, admissible_commands:list[str].
Use comparisons, in/not in, and/or/not, len(text_or_commands), and string methods
lower/upper/strip/startswith/endswith/replace/split/count/find/isdigit/isalpha.
step_count is an INTEGER: do not iterate it or call len(step_count). No other variables,
imports, assignments, loops, function calls, state access, commands or code blocks.
At most six static rules, six feedback rules and four action rewrites. Each message <=800
characters. Use short grounded text, not an expert plan, fabricated observation, task IDs
or object locations. Native observations are retained; messages are APPENDED. Static rules
are shown initially; feedback rules apply after actions. Omit rules not supported by evidence.
Preserve useful current rules and repair the last failed small expression using its feedback.
'''
INTERFACE_PROMPT = BASE_PROMPT + '\nPure interface arm: action_rewrites MUST be []. Do not change native actions or initial state.'
HARNESS_PROMPT = BASE_PROMPT + '''\nEnvironment harness arm may also use action_rewrites:
{"when":"action.strip() in admissible_commands","replacement":"action.strip()"}.
replacement must be a string expression. The host applies it ONLY when the result is a
native admissible command; otherwise it keeps the original action. Do not choose a task plan.
'''
PREFIX = '# layerevo-managed-spec: '
TYPES = {'task': 'str', 'action': 'str', 'observation': 'str', 'previous_observation': 'str',
         'step_count': 'int', 'admissible_commands': 'sequence'}


def expression(source, expected):
    if not isinstance(source, str) or not source.strip() or len(source) > 300:
        raise ValueError('Use one expression <=300 characters')
    try:
        node = ast.parse(source.strip(), mode='eval').body
    except SyntaxError as error:
        raise ValueError('Invalid small expression: ' + error.msg) from error
    def infer(n):
        if isinstance(n, ast.Constant) and type(n.value) in (str, bool, int):
            return {str: 'str', bool: 'bool', int: 'int'}[type(n.value)]
        if isinstance(n, ast.Name):
            if n.id not in TYPES: raise ValueError('Unknown variable: ' + n.id)
            return TYPES[n.id]
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not) and infer(n.operand) == 'bool':
            return 'bool'
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub) and infer(n.operand) == 'int':
            return 'int'
        if isinstance(n, ast.BoolOp) and isinstance(n.op, (ast.And, ast.Or)):
            if all(infer(v) == 'bool' for v in n.values): return 'bool'
            raise ValueError('and/or operands must be boolean conditions')
        if isinstance(n, ast.Compare):
            left = infer(n.left)
            for op, value in zip(n.ops, n.comparators):
                right = infer(value)
                if isinstance(op, (ast.In, ast.NotIn)):
                    if left != 'str' or right not in ('str', 'sequence'):
                        raise ValueError('Membership needs string and string/command list')
                elif isinstance(op, (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
                    if left != right or left not in ('str', 'int', 'bool'):
                        raise ValueError('Compare values of the same scalar type')
                else: raise ValueError('Unsupported comparison')
                left = right
            return 'bool'
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub)):
            a, b = infer(n.left), infer(n.right)
            if a == b == 'int' or a == b == 'str' and isinstance(n.op, ast.Add): return a
            raise ValueError('Invalid expression arithmetic')
        if isinstance(n, ast.Call) and not n.keywords:
            args = [infer(arg) for arg in n.args]
            if isinstance(n.func, ast.Name):
                if n.func.id == 'len' and len(args) == 1 and args[0] in ('str', 'sequence'): return 'int'
                raise ValueError('Only len(text_or_commands) is allowed; step_count is already an integer')
            if isinstance(n.func, ast.Attribute) and infer(n.func.value) == 'str':
                method = n.func.attr
                if method in ('lower', 'upper') and not args: return 'str'
                if method == 'strip' and args in ([], ['str']): return 'str'
                if method in ('startswith', 'endswith') and args == ['str']: return 'bool'
                if method in ('isdigit', 'isalpha') and not args: return 'bool'
                if method == 'replace' and args in (['str', 'str'], ['str', 'str', 'int']): return 'str'
                if method == 'split' and args in ([], ['str'], ['str', 'int']): return 'sequence'
                if method in ('count', 'find') and args == ['str']: return 'int'
            raise ValueError('Unsupported method or argument types')
        raise ValueError('Only small typed conditions/string expressions are supported')
    if infer(node) != expected:
        raise ValueError('Expected a ' + expected + ' expression')
    return ast.unparse(node)


def normalize(value, allow_action_rewrites):
    allowed = {'static_rules', 'feedback_rules', 'action_rewrites', 'rationale'}
    if not isinstance(value, dict) or set(value) - allowed or not set(value) & (allowed - {'rationale'}):
        raise ValueError('Return static_rules, feedback_rules, action_rewrites and optional rationale')
    result = {}
    for key, maximum in [('static_rules', 6), ('feedback_rules', 6), ('action_rewrites', 4)]:
        rows = value.get(key, [])
        if not isinstance(rows, list) or len(rows) > maximum:
            raise ValueError(f'{key} must contain at most {maximum} entries')
        result[key] = []
        for row in rows:
            field = 'replacement' if key == 'action_rewrites' else 'message'
            if not isinstance(row, dict) or set(row) != {'when', field}:
                raise ValueError(f'{key} entries need when and {field} only')
            item = {'when': expression(row['when'], 'bool')}
            if field == 'replacement': item[field] = expression(row[field], 'str')
            elif isinstance(row[field], str) and 0 < len(row[field]) <= 800: item[field] = row[field]
            else: raise ValueError('Use a nonempty message <=800 characters')
            result[key].append(item)
    if result['action_rewrites'] and not allow_action_rewrites:
        raise ValueError('Pure interface optimization cannot rewrite actions')
    if not any(result.values()): raise ValueError('Propose at least one concrete rule')
    if len(json.dumps(result, ensure_ascii=False)) > 6000:
        raise ValueError('Keep the complete small-rule specification <=6000 characters')
    rationale = value.get('rationale', 'Small L2 rules generated from training evidence')
    if not isinstance(rationale, str) or not 0 < len(rationale) <= 2000:
        raise ValueError('Use a short rationale')
    return result, rationale


def compile_spec(value, allow_action_rewrites=False):
    spec, rationale = normalize(value, allow_action_rewrites)
    def locals_code(observation, action):
        return (f'        observation = {observation}\n        action = {action}\n'
            '        task = str(env_state.get("task", "")).split("Your task is to:")[-1]\n'
            '        previous_observation = str(env_state.get("previous_observation", ""))\n'
            '        step_count = int(env_state.get("steps", 0))\n'
            '        admissible_commands = list(env_state.get("admissible_commands", []))\n')
    source = PREFIX + json.dumps(spec, ensure_ascii=False, separators=(',', ':')) + '\nclass _Rules(Rules):\n'
    if spec['action_rewrites']:
        source += '    def filter_action(self, action, env_state):\n        native_action = action\n'
        source += locals_code('str(env_state.get("observation", ""))', 'native_action.kwargs.get("text", "")')
        for rule in spec['action_rewrites']:
            source += (f'        if {rule["when"]}:\n            replacement = {rule["replacement"]}\n'
                '            if replacement in admissible_commands:\n'
                '                return Action(name="do", kwargs={"text": replacement})\n')
        source += '        return native_action\n'
    if spec['static_rules']:
        source += '    def filter_observation(self, obs, env_state):\n        if env_state["steps"] != 0:\n            return obs\n'
        source += locals_code('obs.text', '""') + '        notes = []\n'
        for rule in spec['static_rules']:
            source += f'        if {rule["when"]}:\n            notes.append({rule["message"]!r})\n'
        source += '        return Observation(text=obs.text + ("\\n\\n[Interface rules]\\n" + "\\n".join(notes) if notes else ""), data=obs.data)\n'
    if spec['feedback_rules']:
        source += '    def modify_transition(self, action, raw_response, env_state):\n'
        source += locals_code('raw_response.observation.text', 'action.kwargs.get("text", "")') + '        notes = []\n'
        for rule in spec['feedback_rules']:
            source += f'        if {rule["when"]}:\n            notes.append({rule["message"]!r})\n'
        source += ('        if notes:\n            raw_response.observation = Observation(text=raw_response.observation.text + '
            '"\\n\\n[Interface feedback]\\n" + "\\n".join(notes), data=raw_response.observation.data)\n'
            '        return raw_response\n')
    candidate = {'rules_code': source, 'in_env_actions': [], 'rationale': rationale}
    validate_candidate(candidate)
    return candidate


def design_view(value):
    if not isinstance(value, dict): return value
    source = value.get('rules_code', '')
    if source.startswith(PREFIX):
        return {'managed_spec': json.loads(source.splitlines()[0][len(PREFIX):])}
    return value
