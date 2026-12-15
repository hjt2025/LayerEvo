"""Two-node segmented v4 GRPO with exact dynamic actor contexts.

Smoke mode uses one train prompt per round; full mode uses three complete epochs.
Every group contains eight episodes, and both nodes synchronize all LoRA gradients.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
import uuid

from recipe.agent_benchmarks.run_suite import read, write


def group_advantages(rewards):
    if len(rewards) != 8 or any(not math.isfinite(x) for x in rewards):
        raise ValueError('A complete finite eight-episode GRPO group is required')
    mean = sum(rewards) / len(rewards)
    std = (sum((x-mean)**2 for x in rewards) / len(rewards))**.5
    return [(x-mean)/(std+1e-6) for x in rewards]


def objective(current, old, reference, advantage, beta=.02):
    import torch
    if current.shape != old.shape or old.shape != reference.shape or not current.numel():
        raise ValueError('Each sampled action token needs aligned current/old/reference logprob')
    ratio = torch.exp(current - old)
    surrogate = torch.minimum(ratio * advantage, torch.clamp(ratio, .8, 1.2) * advantage)
    delta = reference-current
    kl = torch.exp(delta.clamp(-20, 20))-delta-1
    return -surrogate + beta*kl


def context_ids(tokenizer, messages, retrieval, context_limit, output_limit):
    from layerevo.evolution.case_memory import inject_current_cases
    selected = list(messages)
    while True:
        visible = inject_current_cases(selected, retrieval['context'])
        ids = tokenizer.apply_chat_template(visible, tokenize=True, add_generation_prompt=True,
                                           enable_thinking=False, return_dict=False)
        if isinstance(ids, dict):
            ids = ids['input_ids']
        elif hasattr(ids, 'input_ids'):
            ids = ids.input_ids
        ids = list(ids)
        if len(ids)+output_limit+64 <= context_limit:
            return ids, visible
        if len(selected) <= 4:
            raise ValueError('Task/skill/current cases exceed smoke context; never truncate anchors')
        selected = selected[:2]+selected[4:]


def selected_logprobs(logits, targets, chunk_size=64):
    import torch
    from torch.utils.checkpoint import checkpoint
    def select(chunk, ids):
        return chunk.float().log_softmax(-1).gather(-1, ids[:, None]).squeeze(-1)
    values=[]
    for start in range(0, len(targets), chunk_size):
        chunk=logits[start:start+chunk_size]
        ids=targets[start:start+chunk_size]
        if torch.is_grad_enabled() and chunk.requires_grad:
            values.append(checkpoint(select,chunk,ids,use_reentrant=False))
        else:
            values.append(select(chunk,ids))
    return torch.cat(values)


def action_logprobs(model, prompt, response, device):
    import torch
    ids = torch.tensor([prompt+response], dtype=torch.long, device=device)
    # Keep only positions predicting sampled action IDs; prompt/environment are never targets.
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                   use_cache=False, logits_to_keep=len(response)+1).logits[0, :-1]
    targets = torch.tensor(response, dtype=torch.long, device=device)
    if logits.shape[0] != len(response):
        raise ValueError('Sampled token alignment differs from the training forward pass')
    return selected_logprobs(logits,targets)


def rollout_identity(config, policy_sha256, task, seed):
    return {'config_sha256':hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest(),
            'policy_sha256':policy_sha256,'task_id':task,'seed':seed}


def training_rollout(folder, identity, generate):
    path=folder/'trajectory.json'
    receipt=folder/'rollout_provenance.json'
    if path.exists():
        provenance=read(receipt)
        if (provenance['identity']!=identity
                or provenance['trajectory_sha256']!=hashlib.sha256(path.read_bytes()).hexdigest()):
            raise ValueError('Cached rollout differs from its policy, configuration or recorded bytes')
        result=read(path)
        if result['task_id']!=identity['task_id'] or result['seed']!=identity['seed']:
            raise ValueError('Cached rollout task or sampling seed differs')
        return result
    result=generate()
    if not path.exists():raise ValueError('A rollout must be saved before recording provenance')
    write(receipt,{'identity':identity,'trajectory_sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    return result


def episode(model, tokenizer, state, task, seed, folder, config, *, train):
    import torch
    from recipe.alfworld.official_session import OfficialSession
    from recipe.alfworld.text_baseline import system_prompt, public_observation, extract_action
    from recipe.agent_benchmarks.case_retrieval import retrieve_turn
    from recipe.alfworld.v21_adapter import items
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    session = OfficialSession(items()[task]['game_file'])
    segments = []
    identifier = uuid.uuid4().hex
    model.eval()
    from transformers import LogitsProcessor
    class PresencePenalty(LogitsProcessor):
        def __init__(self, length): self.length=length
        def __call__(self,input_ids,scores):
            for i in range(input_ids.shape[0]):
                generated=input_ids[i,self.length:]
                if generated.numel():scores[i,generated.unique()]-=2.
            return scores
    system = system_prompt(include_initial_skill=False) + '\nEvolved reusable rules:\n' + state['skills']
    try:
        observation = session.reset()
        messages = [{'role':'system','content':system},
                    {'role':'user','content':public_observation(session, observation)}]
        for turn in range(1, 51):
            retrieval = retrieve_turn(state['_case_memory_index'], task, messages,
                                      folder/'retrieval', state['_case_memory_index_sha256'])
            prompt, visible = context_ids(tokenizer, messages, retrieval,
                                          config['max_context'], config['max_action_tokens'])
            tensor = torch.tensor([prompt], dtype=torch.long, device=model.device)
            with torch.no_grad():
                output = model.generate(input_ids=tensor, attention_mask=torch.ones_like(tensor),
                    do_sample=True, temperature=1., top_p=1., top_k=40,
                    logits_processor=[PresencePenalty(len(prompt))],
                    max_new_tokens=config['max_action_tokens'], use_cache=True,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id)
                response = output[0, len(prompt):].tolist()
                if not response:
                    raise ValueError('No sampled action tokens')
                old = action_logprobs(model, prompt, response, model.device).cpu().tolist() if train else []
                with model.disable_adapter():
                    reference = action_logprobs(model, prompt, response, model.device).cpu().tolist() if train else []
            text = tokenizer.decode(response, skip_special_tokens=True)
            truncated = len(response) >= config['max_action_tokens'] and response[-1] != tokenizer.eos_token_id
            action = '' if truncated else extract_action(text, xml_only=True)
            observation, reward, done = session.step(action)
            segments.append({'turn':turn, 'prompt_ids':prompt, 'response_ids':response,
                             'old_logprobs':old, 'reference_logprobs':reference,
                             'visible_messages':visible, 'retrieval_audit':retrieval['audit_path'],
                             'case_ids':retrieval['case_ids'], 'action':action,
                             'observation':observation, 'output_truncated':truncated})
            messages.extend([{'role':'assistant','content':text},
                             {'role':'user','content':public_observation(session, observation)}])
            if done:
                break
        result = {'rollout_id':identifier,'task_id':task,'seed':seed,'reward':float(session.won),
                  'env_steps':session.n_steps,'segments':segments,'messages':messages,
                  'l2_timing':'dynamic','loss_scope':'all generated action tokens; no prompt or environment targets'}
        write(folder/'trajectory.json', result)
        return result
    finally:
        session.close()


def train(config, rank, world):
    import torch
    import torch.distributed as dist
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    if world != 2 or rank not in (0, 1):
        raise ValueError('This smoke requires one GPU on each of the two nodes')
    root=Path(config['output'])
    torch.cuda.set_device(0)
    torch.manual_seed(42)
    random.seed(42)
    tokenizer=AutoTokenizer.from_pretrained(config['base_model'], local_files_only=True)
    base=AutoModelForImageTextToText.from_pretrained(config['base_model'], dtype=torch.bfloat16,
                attn_implementation='sdpa', local_files_only=True).to('cuda')
    model=get_peft_model(base, LoraConfig(r=16,lora_alpha=32,target_modules='all-linear',
                exclude_modules='.*visual.*',lora_dropout=0.,bias='none',task_type='CAUSAL_LM'))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.enable_input_require_grads()
    from recipe.verl.cpu_activation import enable
    enable(model,strategy=None)
    parameters=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(parameters, lr=1e-6, weight_decay=0.)
    full=config.get('full',False)
    steps_per_epoch=len(config['train_ids']) if full else 1
    total_steps=3*steps_per_epoch
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:.5*(1+math.cos(math.pi*min(step,total_steps)/total_steps)))
    state=config['state']
    train_ids=config['train_ids']
    if not set(train_ids) <= set(config['canonical_train_ids']):
        raise ValueError('Held-out IDs in RL training')
    def gather(value):
        values=[None]*world
        dist.all_gather_object(values,value)
        return values
    def evaluate(label, chosen_state):
        cached=[read(root/label/'summary.json') if rank==0 and (root/label/'summary.json').exists() else None]
        dist.broadcast_object_list(cached,src=0)
        if cached[0] is not None:return cached[0]
        if rank==0:write(root/'status.json',{'state':'running','stage':label,'time':time.time()})
        ids=config['test_ids'] if label.endswith('test') else config['val_ids']
        rows=[]
        for index,task in enumerate(ids):
            if index%world == rank:
                row=episode(model,tokenizer,chosen_state,task,9000+index,
                            root/label/f'rank{rank}'/str(index),config,train=False)
                rows.append({'task_id':task,'passed':bool(row['reward'])})
        rows=[row for batch in gather(rows) for row in batch]
        result={'state':'complete','total':len(ids),'passed':sum(row['passed'] for row in rows),
                'accuracy':sum(row['passed'] for row in rows)/len(ids),'errors':0,'rows':rows}
        if rank==0:write(root/label/'summary.json',result)
        return result
    initial_hash=hashlib.sha256()
    for name,value in sorted(get_peft_model_state_dict(model).items()):
        initial_hash.update(name.encode())
        initial_hash.update(value.detach().float().cpu().numpy().tobytes())
    if len(set(gather(initial_hash.hexdigest())))!=1:raise ValueError('Initial LoRA replicas differ')
    # Both test subsets are pinned before training and never used for selection.
    ablation=evaluate('exploratory_test',state)
    results=[]
    latest=[max([int(p.parent.name[4:]) for p in (root/'steps').glob('step*/checkpoint.pt')],default=0) if rank==0 else 0]
    dist.broadcast_object_list(latest,src=0)
    for global_step in range(1,total_steps+1):
        round_number=(global_step-1)//steps_per_epoch+1
        boundary=global_step%steps_per_epoch==0
        directory=root/'steps'/f'step{global_step:04d}'
        checkpoint=directory/'checkpoint.pt'
        skipped=[global_step<latest[0] and not checkpoint.exists() if rank==0 else False]
        dist.broadcast_object_list(skipped,src=0)
        if skipped[0]:continue
        # Checkpoint includes optimizer, scheduler and full LoRA state; never select-best to continue.
        saved=[torch.load(checkpoint,map_location='cpu',weights_only=False)
               if rank==0 and checkpoint.exists() else None]
        dist.broadcast_object_list(saved,src=0)
        if saved[0] is not None:
            saved=saved[0]
            set_peft_model_state_dict(model,saved['adapter'])
            optimizer.load_state_dict(saved['optimizer'])
            scheduler.load_state_dict(saved['scheduler'])
            torch.set_rng_state(saved['torch_rng'])
            torch.cuda.set_rng_state(saved['cuda_rng'][rank])
            random.setstate(saved['python_rng'])
            if boundary:
                validation=evaluate(f'rl{round_number:02d}/val',state)
                result={**saved['pending_result'],'val':validation}
                if rank==0:write(directory/'result.json',result)
                results.append(result)
            continue
        task=train_ids[(global_step-1)%len(train_ids)]
        policy_hash=hashlib.sha256()
        for name,value in sorted(get_peft_model_state_dict(model).items()):
            policy_hash.update(name.encode())
            policy_hash.update(value.detach().float().cpu().numpy().tobytes())
        local=[]
        for sample in range(rank*4,(rank+1)*4):
            if rank==0:write(root/'status.json',{'state':'running','stage':'rl_rollout','round':round_number,'global_step':global_step,'total_steps':total_steps,'rank0_sample':sample+1,'group_size':8,'time':time.time()})
            folder=directory/f'rank{rank}'/f'sample{sample+1:02d}'
            seed=42000+global_step*100+sample
            local.append(training_rollout(folder,rollout_identity(config,policy_hash.hexdigest(),task,seed),
                lambda:episode(model,tokenizer,state,task,seed,folder,config,train=True)))
        rewards=[value for group in gather([r['reward'] for r in local]) for value in group]
        advantages=group_advantages(rewards)
        count=sum(len(s['response_ids']) for row in local for s in row['segments'])
        token_count=torch.tensor(float(count))
        dist.all_reduce(token_count)
        if token_count.item()<=0:raise ValueError('Empty training group')
        optimizer.zero_grad(set_to_none=True)
        model.train()
        torch.cuda.reset_peak_memory_stats()
        if rank==0:write(root/'status.json',{'state':'running','stage':'rl_backward','round':round_number,'global_step':global_step,'total_steps':total_steps,'generated_tokens':int(token_count.item()),'time':time.time()})
        loss_value=0.
        # At the unchanged initial policy, a flat group has both zero advantage and
        # zero KL gradient. Keep its optimizer/scheduler step without replaying 400
        # long action graphs; a flat group after a policy update still trains KL.
        zero_reference_group=not any(advantages) and policy_hash.hexdigest()==initial_hash.hexdigest()
        for index,row in enumerate([] if zero_reference_group else local):
            advantage=advantages[rank*4+index]
            for segment in row['segments']:
                current=action_logprobs(model,segment['prompt_ids'],segment['response_ids'],model.device)
                old=torch.tensor(segment['old_logprobs'],device=model.device)
                reference=torch.tensor(segment['reference_logprobs'],device=model.device)
                loss=objective(current,old,reference,advantage).sum()/token_count.item()
                if not torch.isfinite(loss):raise ValueError('Nonfinite GRPO loss')
                loss.backward()
                loss_value+=float(loss.detach())
                del current,old,reference,loss
        for parameter in parameters:
            gradient=parameter.grad.detach().float().cpu() if parameter.grad is not None else torch.zeros(parameter.shape)
            dist.all_reduce(gradient)
            parameter.grad=gradient.to(parameter.device,dtype=parameter.dtype)
        grad_norm=float(torch.nn.utils.clip_grad_norm_(parameters,1.))
        if not math.isfinite(grad_norm):raise ValueError('Nonfinite gradient norm')
        optimizer.step()
        scheduler.step()
        cuda_rng=gather(torch.cuda.get_rng_state())
        adapter_state={k:v.detach().cpu() for k,v in get_peft_model_state_dict(model).items()}
        norms=[float(v.float().abs().sum()) for k,v in adapter_state.items() if 'lora_B' in k]
        optimizer_steps=sorted({int(value['step']) for value in optimizer.state.values() if 'step' in value})
        if optimizer_steps!=[global_step]:raise ValueError('Optimizer step continuity failed')
        pending={'optimizer_steps':optimizer_steps,'round':round_number,'global_step':global_step,'checkpoint':str(checkpoint),
                'train_task_id':task,'training_episodes':8,
                'full_trajectory_tokens':int(token_count.item()),'rewards':rewards,
                'group_std':(sum((x-sum(rewards)/8)**2 for x in rewards)/8)**.5,
                'grad_norm':grad_norm,'rank_loss':loss_value,'lora_b_absolute_sum':sum(norms),
                'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),
                'peak_cuda_reserved_bytes':torch.cuda.max_memory_reserved(),
                'activation_offload':'torch saved tensors on CPU','logprob_chunk_size':64,
                'zero_reference_group':zero_reference_group,
                'adapter':str(directory/'adapter'),
                'scope':'complete train-set epoch' if full else 'one-prompt GRPO update per round; smoke, not complete train-set epochs',
                'context_alignment':'each action uses its exact sampled prompt IDs; all action turns train'}
        if rank==0:
            directory.mkdir(parents=True,exist_ok=True)
            model.save_pretrained(directory/'adapter',safe_serialization=True)
            temporary=checkpoint.with_suffix('.tmp')
            torch.save({'round':round_number,'global_step':global_step,'adapter':adapter_state,'optimizer':optimizer.state_dict(),
                        'scheduler':scheduler.state_dict(),'torch_rng':torch.get_rng_state(),
                        'cuda_rng':cuda_rng,'python_rng':random.getstate(),'pending_result':pending},temporary)
            temporary.replace(checkpoint)
        dist.barrier()
        if boundary:
            validation=evaluate(f'rl{round_number:02d}/val',state)
            result={**pending,'val':validation}
            if rank==0:write(directory/'result.json',result)
            results.append(result)
        elif rank==0:
            write(directory/'result.json',pending)
        dist.barrier()
        if rank==0:
            old=global_step-2
            if old>0 and old%steps_per_epoch:
                import shutil
                old_dir=root/'steps'/f'step{old:04d}'
                (old_dir/'checkpoint.pt').unlink(missing_ok=True)
                shutil.rmtree(old_dir/'adapter',ignore_errors=True)
    winner=min(results,key=lambda r:(-r['val']['accuracy'],r['round']))
    selected=[torch.load(winner['checkpoint'],map_location='cpu',weights_only=False) if rank==0 else None]
    dist.broadcast_object_list(selected,src=0)
    exported=[None]
    if rank==0:
        from safetensors.torch import load_file
        exported[0]=load_file(Path(winner['adapter'])/'adapter_model.safetensors')
        if set(exported[0])!=set(selected[0]['adapter']) or any(not torch.equal(exported[0][k],selected[0]['adapter'][k]) for k in exported[0]):
            raise ValueError('Exported adapter differs from its saved training checkpoint')
        write(root/'export_reload_verified.json',{'state':'complete','adapter':winner['adapter'],
              'sha256':hashlib.sha256((Path(winner['adapter'])/'adapter_model.safetensors').read_bytes()).hexdigest(),
              'tensors':len(exported[0]),'all_tensors_match_checkpoint':True})
    dist.broadcast_object_list(exported,src=0)
    set_peft_model_state_dict(model,exported[0])
    if rank==0:write(root/'selected_rl.json',winner)
    dist.barrier()
    final=evaluate('final_test',state)
    if rank==0:
        write(root/'summary.json',{'state':'complete','scope':'full ALFWorld v4' if full else 'v4 end-to-end smoke; not a benchmark score',
              'official_result':full,'exploratory_test':ablation,'rl_rounds':results,
              'selected_rl':winner,'final_test':final,'test_used_for_selection':False,
              'actual_weight_update':any(r['grad_norm']>0 and r['lora_b_absolute_sum']>0 for r in results),
              'smoke_deviations':['4 train / 2 val / 2 test subset', 'one train prompt per RL round',
                'HF sampler top-k 40 with presence penalty 2', 'max action output 256; context 8192',
                'segmented token-average GRPO executor instead of production VERL'] if not full else []})
        write(root/'status.json',{'state':'complete','stage':'final_test_complete','time':time.time()})


def main():
    import torch.distributed as dist
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    args=parser.parse_args()
    rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE'])
    from datetime import timedelta
    dist.init_process_group('gloo',timeout=timedelta(hours=2))
    try:
        train(read(args.config),rank,world)
    finally:
        dist.destroy_process_group()


if __name__=='__main__':main()
