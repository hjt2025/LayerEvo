from dataclasses import replace
import json
from pathlib import Path

from layerevo.core.events import Message, ModelResponseEvent
from layerevo.core.processor import MultiHookProcessor
from layerevo.providers.litellm_provider import LiteLLMProvider
from recipe.math_evolution.tasks import output_token_budget


STEPS = {
    'verify_answer': 'Check the previous solution against every condition, recompute the decisive arithmetic, '
                     'and correct it if needed. Submit the final integer as FINAL ANSWER: <integer>.',
    'independent_solution': 'Solve this problem independently using a different mathematical approach. '
                            'Submit the final integer as FINAL ANSWER: <integer>.',
    'critique_and_revise': 'Identify concrete logical or arithmetic errors in the previous solution, '
                           'then solve the problem correctly. Submit FINAL ANSWER: <integer>.',
}


class LiteralMathPromptBuilder:
    def __init__(self, path):
        self.path=str(path)

    async def build(self, workspace=None):
        return Path(self.path).read_text().rstrip('\n')


def workflow_steps(rules):
    steps=[]
    for rule in rules:
        if rule.get('layer')!='L2':
            continue
        policy=rule.get('text',{})
        if isinstance(policy,str):
            policy=json.loads(policy)
        entries=policy.get('steps',[policy])
        if not isinstance(entries,list):
            raise ValueError('L2 steps must be a list')
        for entry in entries:
            if not isinstance(entry,dict) or set(entry)-{'add_step','instruction'}:
                raise ValueError('L2 policy has unsupported fields')
            name=entry.get('add_step')
            if name not in STEPS:
                raise ValueError(f'Unsupported mathematical workflow step: {name}')
            if not isinstance(entry.get('instruction',''),str) or len(entry.get('instruction',''))>1500:
                raise ValueError('Workflow instruction must be bounded text')
            steps.append(entry)
    if len(steps)>2:
        raise ValueError('The math host supports at most two additional model calls')
    return steps


class MathWorkflowProcessor(MultiHookProcessor):
    def __init__(self, steps):
        self.steps=steps

    async def on_before_model(self, event):
        if event.step_id==0:
            yield event
            return
        step=self.steps[event.step_id-1]
        messages=list(event.messages)
        if step['add_step']=='independent_solution':
            # Keep the original task and system instructions, excluding drafts.
            first_user=next(m for m in messages if m.role=='user')
            messages=[m for m in messages if m.role=='system']+[first_user]
        messages.append(Message(role='user',content=STEPS[step['add_step']]+'\n'+step.get('instruction','')))
        yield replace(event,messages=tuple(messages))

    async def on_after_model(self, event):
        if event.step_id<len(self.steps):
            yield replace(event,finish_reason='workflow_continue')
        else:
            yield event


class BudgetedMathProvider(LiteLLMProvider):
    def __init__(self, *, tokenizer, output_budget, stages, **kwargs):
        super().__init__(**kwargs)
        self.tokenizer=tokenizer
        self.output_budget=output_budget
        self.stages=stages
        self.calls=0
        self.used_output=0

    async def complete(self, messages, tools, stream_callback=None):
        remaining=self.output_budget-self.used_output
        if remaining<=0:
            return ModelResponseEvent(run_id='',step_id=self.calls,content='',finish_reason='length')
        rendered=[{'role':m.role,'content':m.content or ''} for m in messages]
        prompt_tokens=len(self.tokenizer.apply_chat_template(rendered,tokenize=True,
            return_dict=False,add_generation_prompt=True,
            enable_thinking=self.kwargs['extra_body']['chat_template_kwargs']['enable_thinking']))
        stages_left=max(1,self.stages-self.calls)
        self.kwargs['max_tokens']=output_token_budget(max(1,remaining//stages_left),32768,prompt_tokens)
        base_seed=self.kwargs['seed']
        self.kwargs['seed']=(base_seed+self.calls)%2**31
        try:
            response=await super().complete(messages,tools,stream_callback)
        finally:
            self.kwargs['seed']=base_seed
        self.calls+=1
        self.used_output+=response.usage.output_tokens
        return response
