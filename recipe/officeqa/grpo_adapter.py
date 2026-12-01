"""Online OfficeQA tool episodes with train-only, private official rewards."""

import asyncio
import json
from pathlib import Path
import re

from benchmarks.officeqa.evaluator import evaluate_answer, extract_answer
from benchmarks.officeqa.prepare_corpus import DEFAULT_DOCS
from benchmarks.officeqa.runtime import make_officeqa_runtime
from benchmarks.officeqa.task import load_officeqa_questions
from benchmarks.officeqa.tools import _DOCS_ROOT
from layerevo.core.runtime import _build_tool_registry_from_config
from layerevo.core.events import ToolCallEvent, ToolResultEvent
from layerevo.core.runloop import LoopDetectedError
from layerevo.processors.control.loop_detection import LoopDetectionProcessor
from layerevo.providers._utils import to_openai_tools


def load_training_rows(config):
    rows = [json.loads(line) for line in Path(config['train']).read_text().splitlines() if line.strip()]
    tasks = {task.uid: task for task in load_officeqa_questions('train')}
    ids = [row['task_id'] for row in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(tasks):
        raise ValueError('OfficeQA RL must use exactly the pinned train split')
    for row in rows:
        if set(row) != {'task_id', 'prompt'}:
            raise ValueError('RL rows must not contain answers or source hints')
        if row['prompt'] != [
            {'role': 'system', 'content': config['environment_config']['system_prompt']},
            {'role': 'user', 'content': tasks[row['task_id']].question},
        ]:
            raise ValueError('RL prompt differs from the raw train question and fixed system prompt')
    return rows


class OfficeEnvironment:
    def __init__(self, messages, config):
        tasks = [task for task in load_officeqa_questions('train') if task.question == messages[-1]['content']]
        if len(tasks) != 1 or messages != [
            {'role': 'system', 'content': config['system_prompt']},
            {'role': 'user', 'content': tasks[0].question},
        ]:
            raise ValueError('RL episode is not an unmodified train-only prompt')
        self.task = tasks[0]
        self.task_id = self.task.uid
        self.registry = _build_tool_registry_from_config(make_officeqa_runtime(web_tools=True).tool_registry)
        self.tools = to_openai_tools(self.registry.get_schemas())
        self.conversation = list(messages)
        self.done = self.truncated = False
        self.final_output = ''
        self.loop = LoopDetectionProcessor(window_size=6, threshold=4)

    def observe_generation(self, ids, budget, eos, stop_reason):
        endings = set(eos if isinstance(eos, (list, tuple)) else [eos])
        self.truncated = stop_reason == 'aborted' or (len(ids) >= budget and ids[-1] not in endings)

    def step(self, response):
        if self.done:
            raise RuntimeError('OfficeQA episode already ended')
        self.conversation.append({'role': 'assistant', 'content': response})
        matches = re.findall(r'<tool_call>\s*(.*?)\s*</tool_call>', response, re.S)
        if not matches:
            if '<tool_call>' in response:
                feedback = [{'role': 'user', 'content': 'Error: incomplete tool-call JSON.'}]
            else:
                self.final_output = response
                self.done = True
                return {'done': True, 'observation': ''}
        else:
            feedback = []
            for index, raw in enumerate(matches):
                try:
                    call = parse_call(raw, self.tools)
                    name, arguments = call['name'], call['arguments']
                    if isinstance(arguments, str):
                        arguments = json.loads(arguments)
                    if not isinstance(name, str) or not isinstance(arguments, dict):
                        raise ValueError('Expected a function name and JSON argument object')
                    async def execute():
                        token = _DOCS_ROOT.set(DEFAULT_DOCS.resolve())
                        try:
                            call_id = f'call_{len(self.conversation)}_{index}'
                            event = ToolCallEvent(run_id=self.task_id, step_id=len(self.conversation),
                                tool_name=name, tool_input=arguments, tool_call_id=call_id)
                            async for _ in self.loop.on_before_tool(event):
                                pass
                            result = await self.registry.execute(name, arguments)
                            output = f'Error: {result.error}' if result.error else result.output
                            feedback_event = ToolResultEvent(run_id=self.task_id, step_id=len(self.conversation),
                                tool_name=name, tool_call_id=call_id, result=output)
                            async for updated in self.loop.on_after_tool(feedback_event):
                                output = updated.result
                            return output
                        finally:
                            _DOCS_ROOT.reset(token)
                    content = asyncio.run(execute())
                except LoopDetectedError:
                    self.done = True
                    return {'done': True, 'observation': ''}
                except (KeyError, TypeError, ValueError) as error:
                    content = f'Error: invalid tool call: {error}'
                feedback.append({'role': 'tool', 'tool_call_id': f'call_{len(self.conversation)}_{index}',
                                 'content': content})
        self.conversation.extend(feedback)
        return {'done': False, 'observation': feedback}

    def score(self):
        judged = evaluate_answer(self.final_output, self.task.answer, self.task.tolerance)
        passed = self.done and not self.truncated and bool(self.final_output) and judged.passed
        return {'reward': float(passed), 'passed': bool(passed), 'prediction': extract_answer(self.final_output),
                'completed': self.done, 'truncated': self.truncated, 'reason': 'official_officeqa_scorer'}

    def close(self):
        pass


def create_environment(messages, config):
    return OfficeEnvironment(messages, config)


def parse_call(raw, tools):
    if raw.lstrip().startswith('{'):
        return json.loads(raw)
    function = re.fullmatch(r'\s*<function=([^>]+)>\s*(.*?)\s*</function>\s*', raw, re.S)
    if not function:
        raise ValueError('Expected native Qwen function-call XML')
    name, body = function.groups()
    schemas = {tool['function']['name']: tool['function']['parameters'] for tool in tools}
    properties = schemas.get(name, {}).get('properties', {})
    parameters = re.findall(r'<parameter=([^>]+)>(.*?)</parameter>', body, re.S)
    if re.sub(r'<parameter=[^>]+>.*?</parameter>', '', body, flags=re.S).strip():
        raise ValueError('Malformed parameter XML')
    arguments = {}
    for key, value in parameters:
        if key in arguments:
            raise ValueError('Duplicate function parameter')
        value = value.strip()
        arguments[key] = value if properties.get(key, {}).get('type') == 'string' else json.loads(value)
    return {'name': name, 'arguments': arguments}


def training_metadata(config):
    return {'heldout_used': False, 'labels_in_prompts': False, 'evolved_layers': ['L3'],
            'reward': '1 for a complete final answer passing the pinned official scorer, otherwise 0',
            'rollout_policy': 'fresh online tool trajectories at each optimizer update',
            'tool_observations': 'native tool-role messages, excluded from policy loss',
            'rollout_context': config['max_context'], 'rollout_rounds': config['max_rounds']}
