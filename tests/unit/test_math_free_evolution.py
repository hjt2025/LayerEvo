from pathlib import Path
from types import SimpleNamespace

import pytest

from layerevo.core.builder import RuntimeBuilder
from layerevo.core.events import BeforeModelEvent, Message, ModelResponseEvent, Usage
from layerevo.core.model_config import ModelConfig
from layerevo.processors.evaluation.evaluation import EvaluationProcessor
from layerevo.processors.context.system_prompt import SystemPromptProcessor
from layerevo.providers.agentic import AgenticMixin
from layerevo.rl.task import RLTask
from recipe.math_evolution.tasks import IntegerMathEvaluator
from recipe.math_evolution.train_lora import encode_example
from recipe.math_evolution.workflow import BudgetedMathProvider, MathWorkflowProcessor, LiteralMathPromptBuilder, workflow_steps


def test_l2_requires_executable_steps():
    assert workflow_steps([{'layer':'L2','text':'{"add_step":"verify_answer"}'}])==[{'add_step':'verify_answer'}]
    with pytest.raises(ValueError,match='Unsupported'):
        workflow_steps([{'layer':'L2','text':{'add_step':'nonexistent'}}])
    with pytest.raises(ValueError,match='at most two'):
        workflow_steps([{'layer':'L2','text':{'steps':[{'add_step':'verify_answer'}]*3}}])


async def test_l2_workflow_really_invokes_native_runtime_twice(tmp_path):
    class Provider(AgenticMixin):
        def __init__(self):self.calls=[]
        async def complete(self,messages,tools,stream_callback=None):
            self.calls.append(messages)
            return ModelResponseEvent(run_id='',step_id=0,content='FINAL ANSWER: 5',finish_reason='stop',
                usage=Usage(input_tokens=10,output_tokens=10))
        def count_tokens(self,messages):return 10
        def annotate_trajectory(self,trajectory):pass
    provider=Provider()
    prompt=tmp_path/'prompt.j2';prompt.write_text('Literal system prompt with {{mathematical braces}}')
    config=(RuntimeBuilder().add(SystemPromptProcessor(LiteralMathPromptBuilder(prompt)))
        .add(MathWorkflowProcessor([{'add_step':'verify_answer'}]))
        .add(EvaluationProcessor(IntegerMathEvaluator('5'))).build())
    runtime=ModelConfig(main=provider).agentic(config)
    try:result=await runtime.run(RLTask(description='Compute 2 + 3.',label='5',max_steps=2))
    finally:await runtime.cleanup()
    assert result.exit_reason=='done'
    assert result.eval_result.passed
    assert len(provider.calls)==2
    assert provider.calls[0][0].role=='system'
    assert provider.calls[0][0].content==prompt.read_text()
    assert 'Check the previous solution' in provider.calls[1][-1].content


async def test_independent_solution_does_not_see_the_previous_draft():
    proc=MathWorkflowProcessor([{'add_step':'independent_solution'}])
    event=BeforeModelEvent(run_id='',step_id=1,messages=(Message(role='system',content='Solve'),
        Message(role='user',content='Original problem'),Message(role='assistant',content='Wrong draft')))
    events=[e async for e in proc.on_before_model(event)]
    assert all(m.role!='assistant' for m in events[0].messages)
    assert 'Original problem' in [m.content for m in events[0].messages]


async def test_workflow_output_budget_is_shared_across_calls(monkeypatch):
    from layerevo.providers.litellm_provider import LiteLLMProvider
    budgets=[]
    async def complete(self,messages,tools,stream_callback=None):
        budgets.append(self.kwargs['max_tokens'])
        return ModelResponseEvent(run_id='',step_id=0,content='answer',finish_reason='stop',usage=Usage(input_tokens=20,output_tokens=80))
    monkeypatch.setattr(LiteLLMProvider,'complete',complete)
    tokenizer=SimpleNamespace(apply_chat_template=lambda *a,**k:list(range(20)))
    provider=BudgetedMathProvider(tokenizer=tokenizer,output_budget=300,stages=3,
        model='openai/test',seed=42,extra_body={'chat_template_kwargs':{'enable_thinking':False}})
    for _ in range(3):await provider.complete([Message(role='user',content='problem')],[])
    assert budgets==[100,110,140]
    assert provider.used_output==240
    assert provider.calls==3


def test_sft_masks_prompt_and_does_not_truncate_answers():
    class Tokenizer:
        def apply_chat_template(self,messages,**kwargs):
            return [1,2,3] if kwargs['add_generation_prompt'] else [1,2,3,4,5]
    record={'messages':[{'role':'user','content':'question'},{'role':'assistant','content':'verified answer'}]}
    tokens,labels=encode_example(Tokenizer(),record,5)
    assert tokens==[1,2,3,4,5]
    assert labels==[-100,-100,-100,4,5]
    assert encode_example(Tokenizer(),record,4) is None


def test_sft_preserves_generation_prefix_when_template_reinterprets_thinking():
    class Tokenizer:
        eos_token='<end>'

        def apply_chat_template(self,messages,**kwargs):
            return [1,2,3] if kwargs['add_generation_prompt'] else [1,2,99,4]

        def encode(self,text,**kwargs):
            return [5] if text=='<end>\n' else [7,8,9]

    record={'messages':[{'role':'user','content':'question'},
                        {'role':'assistant','content':'work </think> verified answer'}]}
    tokens,labels=encode_example(Tokenizer(),record,7)
    assert tokens==[1,2,3,7,8,9,5]
    assert labels==[-100,-100,-100,7,8,9,5]
    assert encode_example(Tokenizer(),record,6) is None


def test_chunked_assistant_loss_matches_full_causal_loss_and_gradients():
    import torch
    from recipe.math_evolution.train_lora import assistant_loss
    embedding=torch.nn.Embedding(11,8)
    head=torch.nn.Linear(8,11,bias=False)
    class Backbone:
        def __call__(self,input_ids,**kwargs):
            return SimpleNamespace(last_hidden_state=embedding(input_ids))
    model=SimpleNamespace(get_base_model=lambda:SimpleNamespace(model=Backbone(),lm_head=head))
    inputs=torch.tensor([[1,2,3,4,5,6]])
    labels=torch.tensor([[-100,-100,-100,4,5,6]])
    logits=head(embedding(inputs))
    reference=torch.nn.functional.cross_entropy(logits[:,:-1].reshape(-1,11),labels[:,1:].reshape(-1))
    reference.backward()
    gradients=[p.grad.clone() for p in (embedding.weight,head.weight)]
    embedding.zero_grad();head.zero_grad()
    chunked=assistant_loss(model,inputs,labels)
    chunked.backward()
    assert torch.allclose(chunked,reference,atol=1e-6)
    for parameter,gradient in zip((embedding.weight,head.weight),gradients):
        assert torch.allclose(parameter.grad,gradient,atol=1e-6)


def test_batched_assistant_loss_matches_mean_example_losses():
    import torch
    from recipe.math_evolution.train_lora import assistant_loss, collate_examples
    embedding=torch.nn.Embedding(11,8)
    head=torch.nn.Linear(8,11,bias=False)
    masks=[]
    class Backbone:
        def __call__(self,input_ids,attention_mask,**kwargs):
            masks.append(attention_mask)
            return SimpleNamespace(last_hidden_state=embedding(input_ids))
    model=SimpleNamespace(get_base_model=lambda:SimpleNamespace(model=Backbone(),lm_head=head))
    examples=[('a',([1,2,3,4],[-100,-100,3,4])),('b',([1,5,6],[-100,-100,6]))]
    inputs,labels,mask=collate_examples(examples,0,'cpu')
    assert mask.tolist()==[[1,1,1,1],[1,1,1,0]]
    reference=sum(assistant_loss(model,*collate_examples([row],0,'cpu')) for row in examples)/2
    reference.backward()
    gradients=[p.grad.clone() for p in (embedding.weight,head.weight)]
    embedding.zero_grad();head.zero_grad()
    actual=assistant_loss(model,inputs,labels,mask)
    actual.backward()
    assert torch.allclose(actual,reference,atol=1e-6)
    for parameter,gradient in zip((embedding.weight,head.weight),gradients):
        assert torch.allclose(parameter.grad,gradient,atol=1e-6)


def test_sft_multiple_epochs_and_resume_consume_all_presentations(tmp_path,monkeypatch):
    import json
    import sys
    import torch
    from recipe.math_evolution import train_lora
    class Tokenizer:
        pad_token_id=0
        def apply_chat_template(self,messages,**kwargs):
            return [1,2] if kwargs['add_generation_prompt'] else [1,2,3,4]
        def save_pretrained(self,path):path.mkdir(parents=True,exist_ok=True)
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lora_weight=torch.nn.Parameter(torch.tensor(.5))
            self.config=SimpleNamespace(use_cache=False)
        def gradient_checkpointing_enable(self,**kwargs):pass
        def enable_input_require_grads(self):pass
        def save_pretrained(self,path):path.mkdir(parents=True,exist_ok=True)
    monkeypatch.setitem(sys.modules,'peft',SimpleNamespace(
        LoraConfig=lambda **kwargs:kwargs,TaskType=SimpleNamespace(CAUSAL_LM='causal'),
        get_peft_model=lambda model,config:model))
    monkeypatch.setitem(sys.modules,'transformers',SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a,**k:Tokenizer()),
        Qwen3_5ForConditionalGeneration=SimpleNamespace(from_pretrained=lambda *a,**k:Model())))
    monkeypatch.setattr(train_lora,'assistant_loss',lambda model,*a:(model.lora_weight-3.5)**2)
    data=tmp_path/'data.jsonl'
    data.write_text('\n'.join(json.dumps({'task_id':f'dapo:{i}','messages':[
        {'role':'user','content':'question'},{'role':'assistant','content':'verified answer'}]}) for i in range(3)))
    args=SimpleNamespace(model=tmp_path,data=data,output=tmp_path/'training',seed=6000,
        device='cpu',max_length=4,max_samples=3,rank=16,learning_rate=5e-5,
        max_steps=1,gradient_accumulation=2,batch_size=2,epochs=2,
        probe_batch=False,allow_batch_resize=True,preserve_data_order=False,merge=False)
    train_lora.main(args)
    checkpoint=torch.load(args.output/'training_checkpoint.pt',weights_only=True)
    assert checkpoint['completed']==4
    args.max_steps=2
    train_lora.main(args)
    result=json.loads((args.output/'result.json').read_text())
    checkpoint=torch.load(args.output/'training_checkpoint.pt',weights_only=True)
    assert result['unique_examples']==3
    assert result['sample_presentations']==checkpoint['completed']==6
    assert result['epochs']==2
    assert result['train_steps']==checkpoint['steps']==2
    assert result['train_tokens']==12
    assert result['changed_parameter_count']==1
