import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil
import time


def encode_example(tokenizer, record, max_length):
    messages=record['messages']
    if len(messages)<2 or messages[-1]['role']!='assistant':
        raise ValueError('SFT examples must end in a verified assistant answer')
    prefix=tokenizer.apply_chat_template(messages[:-1],tokenize=True,add_generation_prompt=True,
        enable_thinking=False,return_dict=False)
    tokens=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=False,
        enable_thinking=False,return_dict=False)
    if tokens[:len(prefix)]!=prefix:
        # Qwen can reinterpret a literal </think> inside a recorded answer as
        # reasoning when serializing a completed assistant turn. Preserve the
        # actual inference prefix and public completion instead of changing the
        # prompt or supervising the template's inferred reasoning field.
        if not hasattr(tokenizer,'encode') or not getattr(tokenizer,'eos_token',None):
            raise ValueError('Chat template prefix mismatch: cannot mask prompt tokens correctly')
        completion=tokenizer.encode(messages[-1]['content'],add_special_tokens=False)
        ending=tokenizer.encode(tokenizer.eos_token+'\n',add_special_tokens=False)
        tokens=list(prefix)+list(completion)+list(ending)
    if len(tokens)>max_length:
        return None
    labels=[-100]*len(prefix)+tokens[len(prefix):]
    if all(label==-100 for label in labels):
        return None
    return tokens,labels


def assistant_loss(model, inputs, labels, attention_mask=None):
    import torch
    from torch.utils.checkpoint import checkpoint
    causal=model.get_base_model()
    hidden=causal.model(input_ids=inputs,attention_mask=attention_mask if attention_mask is not None else torch.ones_like(inputs),use_cache=False).last_hidden_state
    positions=torch.nonzero(labels[:,1:]!=-100,as_tuple=False)
    targets=labels[positions[:,0],positions[:,1]+1]
    supervised=hidden[positions[:,0],positions[:,1]]
    counts=(labels[:,1:]!=-100).sum(dim=1)
    weights=1/counts[positions[:,0]].float()/inputs.shape[0]
    total=supervised.new_zeros((),dtype=torch.float32)
    def chunk_loss(states,target,weight):
        logits=causal.lm_head(states)
        return (torch.nn.functional.cross_entropy(logits.float(),target,reduction='none')*weight).sum()
    for start in range(0,len(positions),128):
        total=total+checkpoint(chunk_loss,supervised[start:start+128],targets[start:start+128],weights[start:start+128],use_reentrant=False)
    return total


def collate_examples(examples, pad_id, device):
    import torch
    length=max(len(tokens) for _,(tokens,labels) in examples)
    inputs=torch.full((len(examples),length),pad_id,dtype=torch.long,device=device)
    labels_tensor=torch.full_like(inputs,-100)
    mask=torch.zeros_like(inputs)
    for index,(_,(tokens,labels)) in enumerate(examples):
        inputs[index,:len(tokens)]=torch.tensor(tokens,device=device)
        labels_tensor[index,:len(labels)]=torch.tensor(labels,device=device)
        mask[index,:len(tokens)]=1
    return inputs,labels_tensor,mask


def main(args):
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    from recipe.math_evolution.lora import target_modules
    targets=target_modules(args.output, getattr(args,'target_modules',None))
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if args.device=='cpu':
        torch.set_num_threads(8)
    args.output.mkdir(parents=True,exist_ok=True)
    started=time.time()
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    data_sha=hashlib.sha256(args.data.read_bytes()).hexdigest()
    cache_path=args.data.with_name(f'encoded_{args.seed}_{args.max_length}_{args.max_samples}.json')
    cache_key={'data_sha256':data_sha,'tokenizer_model':str(args.model.resolve()),
        'seed':args.seed,'max_length':args.max_length,'max_samples':args.max_samples}
    if args.preserve_data_order:cache_key['preserve_data_order']=True
    cached=json.loads(cache_path.read_text()) if cache_path.exists() else None
    if cached and cached['key']==cache_key:
        examples=cached['examples'];excluded=cached['excluded']
    else:
        examples=[];excluded=[]
        for line in args.data.read_text().splitlines():
            if not line.strip():continue
            record=json.loads(line)
            encoded=encode_example(tokenizer,record,args.max_length)
            if encoded is None:excluded.append(record['task_id'])
            else:examples.append((record['task_id'],encoded))
        if not args.preserve_data_order:random.Random(args.seed).shuffle(examples)
        examples=examples[:args.max_samples]
        tmp=cache_path.with_suffix('.tmp')
        tmp.write_text(json.dumps({'key':cache_key,'examples':examples,'excluded':excluded}))
        tmp.replace(cache_path)
    if not examples:
        raise ValueError('No complete verified SFT examples fit the context limit; no truncation is permitted')
    manifest={'model':str(args.model.resolve()),'data_sha256':data_sha,
        'rank':args.rank,'learning_rate':args.learning_rate,'max_steps':args.max_steps,
        'gradient_accumulation':args.gradient_accumulation,'max_length':args.max_length,'seed':args.seed,
        'training_ids':[key for key,_ in examples],'overlength_exclusions':excluded,
        'loss_mask':'Assistant-generated tokens only; system and user labels=-100',
        'device':args.device,'target_modules':targets}
    if args.batch_size!=1:manifest['batch_size']=args.batch_size
    if args.epochs!=1:manifest['epochs']=args.epochs
    if args.preserve_data_order:manifest['preserve_data_order']=True
    path=args.output/'manifest.json'
    if path.exists() and json.loads(path.read_text())!=manifest:
        previous=json.loads(path.read_text())
        changed_keys={key for key in previous.keys()|manifest.keys() if previous.get(key)!=manifest.get(key)}
        if not args.allow_batch_resize or not changed_keys<={'batch_size','gradient_accumulation','max_steps'}:
            raise ValueError('L3 job configuration changed on resume')
        amendment=args.output/'resume_amendments.json'
        amendments=json.loads(amendment.read_text()) if amendment.exists() else []
        amendments.append({'time':time.time(),'changed_fields':sorted(changed_keys),
            'previous':{key:previous.get(key) for key in changed_keys},
            'current':{key:manifest.get(key) for key in changed_keys},
            'reason':'Explicit batch resize at a saved optimizer boundary; data, seed, model, rank and learning rate unchanged'})
        amendment.write_text(json.dumps(amendments,indent=2))
    path.write_text(json.dumps(manifest,indent=2))
    model=Qwen3_5ForConditionalGeneration.from_pretrained(args.model,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation='sdpa')
    model=get_peft_model(model,LoraConfig(task_type=TaskType.CAUSAL_LM,
        r=args.rank,lora_alpha=args.rank*2,lora_dropout=0.0,target_modules=targets,
        exclude_modules='.*visual.*' if targets=='all-linear' else None,bias='none'))
    model.to(args.device)
    model.config.use_cache=False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.enable_input_require_grads()
    model.train()
    trainable={name:p for name,p in model.named_parameters() if p.requires_grad}
    if not trainable or any('lora_' not in name for name in trainable):
        raise ValueError('Only LoRA parameters may receive gradients')
    before={name:p.detach().cpu().clone() for name,p in trainable.items()}
    optimizer=torch.optim.AdamW(list(trainable.values()),lr=args.learning_rate)
    if args.probe_batch:
        longest=sorted(examples,key=lambda item:len(item[1][0]),reverse=True)[:args.batch_size]
        if len(longest)!=args.batch_size:raise ValueError('Insufficient examples for batch probe')
        torch.cuda.reset_peak_memory_stats()
        inputs,labels_tensor,mask=collate_examples(longest,tokenizer.pad_token_id,args.device)
        loss=assistant_loss(model,inputs,labels_tensor,mask)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite batch probe loss')
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize()
        result={'batch_size':args.batch_size,'probe':True,'loss':float(loss.detach()),
            'sequence_lengths':[len(item[1][0]) for item in longest],
            'peak_memory_bytes':torch.cuda.max_memory_reserved(),
            'elapsed_seconds':time.time()-started}
        (args.output/'probe_result.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result),flush=True)
        return
    checkpoint=args.output/'training_checkpoint.pt'
    completed=0
    train_tokens=0
    steps=0
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        for name,value in state['parameters'].items():
            trainable[name].data.copy_(value.to(args.device))
        optimizer.load_state_dict(state['optimizer'])
        completed=state['completed'];steps=state['steps'];train_tokens=state['train_tokens']
    optimizer.zero_grad(set_to_none=True)
    losses=[]
    schedule=list(examples)
    for epoch in range(1,args.epochs):
        extra=list(examples)
        random.Random(args.seed+epoch).shuffle(extra)
        schedule.extend(extra)
    effective_batch=args.gradient_accumulation*args.batch_size
    end=min(len(schedule),args.max_steps*effective_batch)
    total_steps=steps+(end-completed+effective_batch-1)//effective_batch
    group_size=min(effective_batch,end-completed)
    for index in range(completed,end,args.batch_size):
        batch=schedule[index:min(index+args.batch_size,end)]
        inputs,labels_tensor,mask=collate_examples(batch,tokenizer.pad_token_id,args.device)
        loss=assistant_loss(model,inputs,labels_tensor,mask)
        if not torch.isfinite(loss):
            raise RuntimeError(f'Nonfinite training loss at {batch[0][0]}')
        (loss*len(batch)/group_size).backward()
        train_tokens+=sum(label!=-100 for _,(_,labels) in batch for label in labels)
        losses.append(float(loss.detach()))
        finished=index+len(batch)
        if (finished-completed)%effective_batch==0 or finished==end:
            torch.nn.utils.clip_grad_norm_(list(trainable.values()),1.0)
            optimizer.step();optimizer.zero_grad(set_to_none=True);steps+=1
            state={'parameters':{name:p.detach().cpu() for name,p in trainable.items()},
                'optimizer':optimizer.state_dict(),'completed':finished,'steps':steps,'train_tokens':train_tokens}
            tmp=checkpoint.with_suffix('.tmp');torch.save(state,tmp);tmp.replace(checkpoint)
            print(json.dumps({'stage':'l3_training','step':steps,'examples':finished,
                'total_steps':total_steps,'batch_size':args.batch_size,
                'loss':sum(losses)/len(losses),'train_tokens':train_tokens,'time':time.time()}),flush=True)
            losses=[]
            group_size=min(effective_batch,end-finished)
    changed=[name for name,p in trainable.items() if not torch.equal(before[name],p.detach().cpu())]
    if not changed and steps>0:
        raise RuntimeError('Training did not change any LoRA parameters')
    adapter=args.output/'adapter'
    model.save_pretrained(adapter)
    tokenizer.save_pretrained(adapter)
    merged=None
    if args.merge:
        merged=args.output/'merged_model'
        model=model.merge_and_unload()
        model.config.use_cache=True
        model.config.text_config.use_cache=True
        model.eval()
        model.save_pretrained(merged,safe_serialization=True)
        tokenizer.save_pretrained(merged)
        for name in ('preprocessor_config.json','video_preprocessor_config.json'):
            source=args.model/name
            if source.exists():shutil.copy2(source,merged/name)
    summary={'trained':True,'train_steps':steps,'train_tokens':train_tokens,
        'examples':min(end,len(examples)),'changed_parameter_count':len(changed),
        'epochs':args.epochs,'sample_presentations':end,'unique_examples':len(examples),
        'batch_size':args.batch_size,'gradient_accumulation':args.gradient_accumulation,
        'adapter':str(adapter.resolve()),'merged_model':str(merged.resolve()) if merged else None,
        'elapsed_seconds':time.time()-started}
    (args.output/'result.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--rank',type=int,default=16)
    parser.add_argument('--target-modules',type=lambda value: 'all-linear' if value=='all-linear' else value.split(','))
    parser.add_argument('--learning-rate',type=float,default=5e-5)
    parser.add_argument('--max-length',type=int,default=4096)
    parser.add_argument('--max-samples',type=int,default=1024)
    parser.add_argument('--max-steps',type=int,default=128)
    parser.add_argument('--epochs',type=int,default=1)
    parser.add_argument('--gradient-accumulation',type=int,default=2)
    parser.add_argument('--batch-size',type=int,default=4)
    parser.add_argument('--probe-batch',action='store_true')
    parser.add_argument('--allow-batch-resize',action='store_true')
    parser.add_argument('--preserve-data-order',action='store_true')
    parser.add_argument('--seed',type=int,default=6000)
    parser.add_argument('--merge',action='store_true')
    main(parser.parse_args())
