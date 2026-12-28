import argparse
import asyncio
import fcntl
import json
import os
from pathlib import Path
import time

from openai import AsyncOpenAI

from recipe.agent_benchmarks.provider import tokenizer
from recipe.agent_benchmarks.run_suite import read, write
from recipe.livemathematicianbench.vendor import offline
from recipe.livemathematicianbench.vendor.evaluator import evaluate
from recipe.spreadsheet_evolution import v17

ROOT = Path(os.environ.get('LIVEMATH_RUN_ROOT', '/home/tsinghua/LayerEvo/runs/livemath_v17_skillopt_20261120'))
DATA = Path(os.environ.get('LAYEREVO_DATA_ROOT', str(Path(__file__).resolve().parents[2]))) / 'data/livemathematicianbench/items.json'
PROTOCOL = (offline._build_system('') + '\nOne model response only, maximum 16384 output tokens. '
    'No tools, reference theorem, proof sketch or paper access. Option labels are shuffled; '
    'derive reusable reasoning procedures, never memorize question answers or labels.')


def validate_splits(splits):
    if [len(splits[s]) for s in ('train','val','test')] != [35,17,125]:
        raise ValueError('Require pinned LiveMathematicianBench 35/17/125 split')
    if len(set(sum((splits[s] for s in ('train','val','test')),[]))) != 177:
        raise ValueError('Benchmark identities overlap')


def l1_contract():
    return {
        'interface': 'single-turn multiple-choice mathematics reasoning (shuffled option labels; no tool calls)',
        'operations': 'Derive the mathematical solution step-by-step from the stated question and choices; check definitions, hypotheses, edge cases, signs and boundary conditions before selecting an option',
        'scope': 'Use only the public question and shuffled choices; no reference theorem, proof sketch, paper lookup or ground-truth access',
        'feedback': 'Single-turn response; no intermediate tool feedback or follow-up turns',
        'budget': {'max_turns': 1, 'max_completion_tokens': 16384, 'context_tokens': 32768},
        'completion': 'Return the selected shuffled choice label inside <answer>...</answer>',
        'unavailable': 'No tools, no Python/CAS/calculator, no external theorem, proof sketch or web lookup',
    }


def items():
    return {str(r['id']): r for r in read(DATA)}


def public_messages(item, state, extra_user_suffix=''):
    # Only these two fields can reach the answer prompt builder.
    public = {'question':item['question'], 'choices':item['choices']}
    user = offline._build_user(public,use_theorem=False,use_sketch=False)
    if extra_user_suffix:
        user += extra_user_suffix
    return [{'role':'system','content':offline._build_system(state['skills'])},
            {'role':'user','content':user}]


async def episode(client, item, state, sample, seed, *, context_tokens=32768):
    shuffled = offline.ChoiceShuffler()._shuffle_item_choices(item,seed)
    extra_suffix = ''
    if state.get('_case_memory_file'):
        from recipe.agent_benchmarks.case_retrieval import initial_context
        extra_suffix = await initial_context(state, item['id'], sample)
    messages = public_messages(shuffled,state,extra_user_suffix=extra_suffix)
    tokens = len(tokenizer().apply_chat_template(messages,tokenize=True,
        return_dict=False,add_generation_prompt=True,enable_thinking=False))
    output_budget = min(16384, context_tokens - tokens - 512)
    if output_budget < 512:
        raise ValueError(f'Math prompt exceeds {context_tokens}-token budget (prompt_tokens={tokens})')
    response = await client.chat.completions.create(
        model='qwen3.5-4b' if state.get('adapter') else 'qwen35-raw',messages=messages,
        max_completion_tokens=output_budget,temperature=1.,top_p=1.,presence_penalty=2.,
        extra_body={'top_k':40,'chat_template_kwargs':{'enable_thinking':False}})
    choice = response.choices[0];text = choice.message.content or ''
    verdict = evaluate(text,shuffled['correct_choice'],shuffled['choices'])
    return {'task_id':item['id'],'sample':sample,'passed':bool(verdict['em']),
        'initial_observation':messages[1]['content'],'steps':[{'action':text,'observation':''}],
        'choice_shuffle_seed':seed,'presented_choices':shuffled['choices'],
        'prediction':verdict['predicted_label'],'correct_label':shuffled['correct_choice']['label'],
        'finish_reason':choice.finish_reason,'prompt_tokens':tokens,
        'usage':response.usage.model_dump() if response.usage else {}}


async def phase(root, ids, state, samples, label, *, api_base=None):
    epoch = next((int(p[5:]) for p in root.parts if p.startswith('epoch') and p[5:].isdigit()),0)
    seed = 42+1000*epoch if samples==8 else 42
    descriptor = {'ids':ids,'policy':state,'samples':samples,'max_turns':1,
        'max_completion_tokens':16384,'shuffle_choices':True,'shuffle_seed':seed,
        'shuffle_scope':'same permutation for all eight attempts of one task in an epoch',
        'use_theorem':False,'use_sketch':False}
    if api_base is not None:
        descriptor['api_base'] = api_base
    if (root/'input.json').exists() and read(root/'input.json') != descriptor:
        raise ValueError('Cached math phase protocol changed')
    write(root/'input.json',descriptor)
    if (root/'summary.json').exists():
        return read(root/'summary.json')
    items={r['id']:r for r in read(DATA)}
    semaphore=asyncio.Semaphore(int(os.environ.get('LIVEMATH_CONCURRENCY','16')))
    completed=passed=0
    async with AsyncOpenAI(base_url=api_base or 'http://127.0.0.1:18092/v1',api_key='EMPTY',timeout=1200,max_retries=2) as client:
        for sample in range(1,samples+1):
            async def one(task):
                nonlocal completed,passed
                path=root/'tasks'/task.replace(':','_')/f'sample{sample:02d}.json'
                if path.exists():
                    row=read(path)
                else:
                    async with semaphore:
                        row=await episode(client,items[task],state,sample,seed)
                        write(path,row)
                completed+=1;passed+=row['passed']
                write(root/'status.json',{'state':'running','completed':completed,'total':len(ids)*samples,
                                         'passed':passed,'time':time.time()})
                return row
            from recipe.agent_benchmarks.concurrency import gather_cancel_on_error
            rows=await gather_cancel_on_error(*(one(task) for task in ids))
            write(root/f'sample{sample:02d}.json',rows)
    summary={'state':'complete','total':len(ids)*samples,'passed':passed,
             'accuracy':passed/(len(ids)*samples),'errors':0,'metric':'pinned SkillOpt shuffled-choice correctness'}
    write(root/'summary.json',summary)
    return summary


async def run(root,after):
    await v17.run(root,after,phase_runner=phase,split_validator=validate_splits,
                 base_protocol=PROTOCOL,tag=root.name)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=ROOT)
    parser.add_argument('--after',type=Path,required=True)
    args=parser.parse_args();root=args.output.resolve();root.mkdir(parents=True,exist_ok=True)
    lock=(root/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    asyncio.run(run(root,args.after.resolve()))


if __name__=='__main__':
    main()
