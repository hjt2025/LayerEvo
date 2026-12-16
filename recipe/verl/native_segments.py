"""Use VERL V1's native multi-trajectory episodes with one update per complete group."""
import hashlib
import json
from pathlib import Path


def replay_output(settings,task,session,step):
    from recipe.verl.dynamic_episode import trajectory_output
    manifest=json.loads(Path(settings['rollout_replay_manifest']).read_text())
    if len(manifest['trajectories'])!=8 or not 0<=int(session)<8:
        raise ValueError('Recovery requires one complete eight-episode group')
    identity={k:v for k,v in settings.items() if k!='rollout_replay_manifest'}
    if (manifest['task_id']!=task or int(step)!=1 or manifest['policy_step']!=0
            or hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()!=manifest['environment_sha256']):
        raise ValueError('Recovery rollout differs from the initial policy or frozen environment')
    if Path(manifest['checkpoint_marker']).read_text().strip()!='0':
        raise ValueError('Initial-policy replay cannot follow an optimizer update')
    source=manifest['trajectories'][int(session)]
    path=Path(source['path'])
    if hashlib.sha256(path.read_bytes()).hexdigest()!=source['sha256']:
        raise ValueError('Recovery trajectory bytes changed')
    record=json.loads(path.read_text())
    if record['task_id']!=task or record['policy_steps']!=[0]:
        raise ValueError('Recovery task or policy version changed')
    result=trajectory_output(record)
    result['extra_fields']['replayed_from']=str(path)
    return result


def action_outputs(result):
    from verl.experimental.agent_loop.agent_loop import AgentLoopOutput
    segments=result['extra_fields']['action_segments']
    outputs=[]
    for segment in segments:
        extra={k:v for k,v in result['extra_fields'].items() if k!='action_segments'}
        extra.setdefault('reward_extra_info',{})
        extra.update(episode_generated_tokens=len(result['response_ids']),action_turn=segment['turn'],
            case_ids=segment['case_ids'],retrieval_audit=segment['retrieval_audit'],
            prompt_sha256=hashlib.sha256(json.dumps(segment['prompt_ids']).encode()).hexdigest(),
            response_sha256=hashlib.sha256(json.dumps(segment['response_ids']).encode()).hexdigest())
        outputs.append(AgentLoopOutput(prompt_ids=segment['prompt_ids'],response_ids=segment['response_ids'],
            response_mask=[1]*len(segment['response_ids']),response_logprobs=segment['response_logprobs'],
            reward_score=result['reward_score'],num_turns=2,
            metrics={k:v/len(segments) for k,v in result['metrics'].items()},extra_fields=extra))
    return outputs


def install():
    import os
    if os.environ.get('LAYEREVO_RESPONSE_ONLY_HEAD') == '1':
        from recipe.verl.response_head import install as install_response_head
        install_response_head()
    pair_budget=int(os.environ.get('LAYEREVO_PAIRED_MICROBATCH_TOKENS','0'))
    if pair_budget:
        from recipe.verl.microbatch_pairs import install as install_pairs
        install_pairs(pair_budget,str(Path(os.environ['VERL_FILE_LOGGER_PATH']).parent.parent/'performance'))
    from omegaconf import OmegaConf
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer
    if getattr(PPOTrainer,'_layerevo_complete_action_group',False):return
    original=PPOTrainer._update_actor

    def update_actor(self,batch,metrics):
        import transfer_queue as tq
        data=tq.kv_batch_get(keys=batch.keys,partition_id=batch.partition_id,
                             select_fields=['response_mask','rm_scores','extra_fields'])
        episodes={};tokens=0;actions=0
        for i,(key,tag) in enumerate(zip(batch.keys,batch.tags,strict=True)):
            if tag.get('is_padding',False):continue
            uid,session,index=key.rsplit('_',2)
            extra=getattr(data['extra_fields'][i],'data',data['extra_fields'][i])
            previous=episodes.get((uid,session))
            if previous is None or int(index)>previous['index']:
                episodes[(uid,session)]={'index':int(index),'tokens':extra['episode_generated_tokens'],
                    'reward':float(data['rm_scores'][i].sum())}
            tokens+=int(data['response_mask'][i].sum());actions+=1
            if tag['seq_len']>self.config.actor_rollout_ref.rollout.max_model_len:
                raise ValueError('An action context exceeds the model budget')
        expected=sum(value['tokens'] for value in episodes.values())
        if tokens!=expected:raise ValueError('Native multi-trajectory batch lost or duplicated action tokens')
        groups={uid:{session for (parent,session) in episodes if parent==uid} for uid,_ in episodes}
        n=self.config.actor_rollout_ref.rollout.n
        if any(len(sessions)!=n for sessions in groups.values()):raise ValueError('Incomplete episode GRPO group')
        if len(batch)%n:raise ValueError('Native action batch is not padded to a complete minibatch')
        config=self.config
        self.config=OmegaConf.create(OmegaConf.to_container(config,resolve=True))
        self.config.actor_rollout_ref.actor.ppo_mini_batch_size=len(batch)//n
        print(f'[LayerEvo native segments] {len(episodes)} episodes, {actions} actions, {tokens} target tokens',flush=True)
        try:result=original(self,batch,metrics)
        finally:self.config=config
        directory=Path(config.trainer.default_local_dir).parent/'segment_updates';directory.mkdir(parents=True,exist_ok=True)
        audit={'global_step':self.global_steps,'episodes':len(episodes),'action_segments':actions,
               'padded_action_rows':len(batch),'episode_generated_tokens':expected,'trained_action_tokens':tokens,
               'group_rewards':{uid:[episodes[(uid,session)]['reward'] for session in sorted(sessions)]
                                for uid,sessions in groups.items()},
               'advantage_grouping':'VERL native compute_advantage_for_multi_trajectories; final episode rewards',
               'optimizer_updates':1,'context_alignment':'native per-action output, exact sampled context IDs'}
        (directory/f'step{self.global_steps:04d}.json').write_text(json.dumps(audit,indent=2)+'\n')
        return result

    PPOTrainer._update_actor=update_actor
    PPOTrainer._layerevo_complete_action_group=True
