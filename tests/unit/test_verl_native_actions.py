import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict
from verl import DataProto

from recipe.verl.native_segments import action_outputs,install


def test_native_action_outputs_keep_context_ids_loss_masks_and_final_reward():
    segments=[{'turn':i+1,'prompt_ids':[1,10+i],'response_ids':[3+i],
               'response_logprobs':[-.5],'case_ids':[f'case{i}'],'retrieval_audit':'audit'} for i in range(2)]
    result={'extra_fields':{'action_segments':segments,'rollout_id':'episode'},
            'response_ids':[3,4],'reward_score':1.,'metrics':{'generate_sequences':2.}}
    outputs=action_outputs(result)
    assert [output.prompt_ids for output in outputs]==[[1,10],[1,11]]
    assert [output.response_ids for output in outputs]==[[3],[4]]
    assert all(output.response_mask==[1] and output.reward_score==1 for output in outputs)
    assert all(output.extra_fields['episode_generated_tokens']==2 for output in outputs)


def test_native_tq_postprocess_accepts_precomputed_episode_rewards(monkeypatch):
    from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopWorkerTQ
    import transfer_queue as tq
    written=[]
    async def store(**kwargs):written.append(kwargs)
    async def no_op(*args,**kwargs):pass
    monkeypatch.setattr(tq,'async_kv_batch_put',store)
    worker=SimpleNamespace(_compute_score=no_op,_compute_teacher_logprobs=no_op,
        _compute_multi_modal_inputs=lambda *args:{},
        _compute_position_ids=lambda ids,mask,mm:torch.arange(ids.shape[-1])[None,None,:].expand(1,3,-1))
    segments=[{'turn':i+1,'prompt_ids':[1,2+i],'response_ids':[4+i],
               'response_logprobs':[-.5],'case_ids':[],'retrieval_audit':'audit'} for i in range(2)]
    outputs=action_outputs({'extra_fields':{'action_segments':segments},'response_ids':[4,5],
                            'reward_score':1.,'metrics':{'generate_sequences':0.}})
    method=AgentLoopWorkerTQ.__ray_metadata__.modified_class._agent_loop_postprocess
    asyncio.run(method(worker,outputs,False,uid='task',session_id=0,global_steps=1))
    assert written[0]['keys']==['task_0_0','task_0_1']
    assert len(written[0]['fields'])==2


def test_native_grpo_normalizes_eight_episodes_independently_of_action_counts():
    from verl.trainer.ppo.v1.utils import compute_advantage_for_multi_trajectories
    keys=[];rewards=[];sessions=[]
    for session in range(8):
        for action in range(session+1):
            keys.append(f'task_{session}_{action}');rewards.append(float(session>=4));sessions.append(session)
    data=DataProto(batch=TensorDict({'response_mask':torch.ones(len(keys),1),
        'token_level_rewards':torch.tensor(rewards)[:,None]},batch_size=[len(keys)]),
        non_tensor_batch={'uid':np.array(['task']*len(keys),dtype=object)})
    result=compute_advantage_for_multi_trajectories(data,keys,'grpo',num_repeat=8)
    expected=(torch.tensor([0.]*4+[1.]*4)-.5)/(torch.tensor([0.]*4+[1.]*4).std()+1e-6)
    torch.testing.assert_close(result.batch['advantages'][:,0],expected[sessions])


def test_v1_updates_all_native_action_rows_once_and_audits_episode_groups(tmp_path,monkeypatch):
    import transfer_queue as tq
    from verl.utils.tensordict_utils import list_of_dict_to_tensordict
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer
    keys=[];rows=[];tags=[]
    for session in range(8):
        for action in range(2):
            keys.append(f'task_{session}_{action}')
            rows.append({'response_mask':torch.ones(1),'rm_scores':torch.tensor([float(session>=4)]),
                         'extra_fields':{'episode_generated_tokens':2}})
            tags.append({'seq_len':12})
    data=list_of_dict_to_tensordict(rows)
    monkeypatch.setattr(tq,'kv_batch_get',lambda **kwargs:data)
    seen=[]
    def native(self,batch,metrics):
        seen.append(self.config.actor_rollout_ref.actor.ppo_mini_batch_size)
        return batch
    monkeypatch.setattr(PPOTrainer,'_update_actor',native)
    monkeypatch.setattr(PPOTrainer,'_layerevo_complete_action_group',False,raising=False)
    install()
    class Batch:
        partition_id='train'
        def __len__(self):return len(self.keys)
    batch=Batch();batch.keys=keys;batch.tags=tags
    config=OmegaConf.create({'actor_rollout_ref':{'rollout':{'n':8,'max_model_len':32768},
                              'actor':{'ppo_mini_batch_size':1}},
                            'trainer':{'default_local_dir':str(tmp_path/'checkpoints')}})
    trainer=SimpleNamespace(config=config,global_steps=1)
    assert PPOTrainer._update_actor(trainer,batch,{}) is batch
    assert seen==[2] and trainer.config is config
    audit=json.loads((tmp_path/'segment_updates/step0001.json').read_text())
    assert audit['episodes']==8 and audit['optimizer_updates']==1
    assert audit['trained_action_tokens']==16
    assert audit['group_rewards']['task']==[0.]*4+[1.]*4


def test_incomplete_native_episode_group_is_rejected(tmp_path,monkeypatch):
    import transfer_queue as tq
    from verl.utils.tensordict_utils import list_of_dict_to_tensordict
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer
    rows=[{'response_mask':torch.ones(1),'rm_scores':torch.zeros(1),
           'extra_fields':{'episode_generated_tokens':1}} for _ in range(7)]
    monkeypatch.setattr(tq,'kv_batch_get',lambda **kwargs:list_of_dict_to_tensordict(rows))
    monkeypatch.setattr(PPOTrainer,'_layerevo_complete_action_group',False,raising=False)
    monkeypatch.setattr(PPOTrainer,'_update_actor',lambda *args:pytest.fail('must not update incomplete groups'))
    install()
    class Batch:
        keys=[f'task_{session}_0' for session in range(7)]
        tags=[{'seq_len':12}]*7
        partition_id='train'
        def __len__(self):return 7
    trainer=SimpleNamespace(config=OmegaConf.create({'actor_rollout_ref':{'rollout':{'n':8,'max_model_len':32768}}}))
    with pytest.raises(ValueError,match='Incomplete episode'):
        PPOTrainer._update_actor(trainer,Batch(),{})


def test_dynamic_rollout_retrieves_again_after_feedback_and_keeps_all_actions(tmp_path,monkeypatch):
    from recipe.agent_benchmarks import case_retrieval
    from recipe.alfworld import v4_segmented_grpo
    from recipe.verl.dynamic_episode import run_dynamic_episode
    queries=[]
    def retrieve(index,task,messages,folder,digest):
        queries.append(list(messages))
        return {'context':f'case-{len(queries)}','case_ids':[f'c{len(queries)}'],'audit_path':'audit'}
    def context(tokenizer,messages,retrieval,*args):
        return [1,len(queries)],messages+[{'role':'user','content':retrieval['context']}]
    monkeypatch.setattr(case_retrieval,'retrieve_turn',retrieve)
    monkeypatch.setattr(v4_segmented_grpo,'context_ids',context)
    class Env:
        task_id='train-only'
        dynamic_case_state={'_case_memory_index':'index','_case_memory_index_sha256':'hash'}
        turns=0
        closed=False
        def observe_generation(self,*args):pass
        def step(self,response):
            self.turns+=1;return {'done':self.turns==2,'observation':f'feedback-{self.turns}'}
        def score(self):return {'reward':1.}
        def close(self):self.closed=True
    env=Env()
    async def generate(ids,budget,rid):
        return SimpleNamespace(token_ids=[ids[-1]+3],log_probs=[-.4],extra_fields={'global_steps':0})
    tokenizer=SimpleNamespace(eos_token_id=0,decode=lambda ids,**kw:str(ids))
    result=asyncio.run(run_dynamic_episode([{'role':'system','content':'rules'},
        {'role':'user','content':'task'}],tokenizer,generate,env,tmp_path,32768,4096,50))
    assert env.closed and len(queries)==2
    assert queries[1][-1]['content']=='feedback-1'
    assert result['response_ids']==[4,5] and result['response_mask']==[1,1]
    assert [s['case_ids'] for s in result['extra_fields']['action_segments']]==[['c1'],['c2']]
