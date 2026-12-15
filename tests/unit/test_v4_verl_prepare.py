import json
import sys
from types import ModuleType

import yaml

from recipe.verl.prepare import prepare


def test_native_v4_keeps_bowen_single_node_hardware_controls(tmp_path,monkeypatch):
    rows=[{'task_id':str(i),'prompt':[{'role':'user','content':f'train task {i}'}]} for i in range(6)]
    adapter=ModuleType('test_v4_training_adapter')
    adapter.load_training_rows=lambda config:rows
    adapter.training_metadata=lambda config:{'heldout_used':False}
    monkeypatch.setitem(sys.modules,adapter.__name__,adapter)
    monkeypatch.setattr('recipe.verl.prepare.subprocess.check_output',lambda *a,**kw:'test-revision')
    training=tmp_path/'train.jsonl';training.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    config={'adapter_module':adapter.__name__,'train':str(training),'base_model':str(tmp_path/'base'),
            'max_context':32768,'max_action_tokens':4096,'max_rounds':50,'world_size':8,
            'single_node':True,'nnodes':1,'n_gpus_per_node':8,'offload':False,'train_batch_size':3,
            'rollout_gpu_memory_utilization':.72,'rollout_max_num_seqs':32,'enforce_eager':False,
            'segmented_action_training':True,'lr_warmup_steps_ratio':0.,'total_epochs':3}
    path=tmp_path/'config.json';path.write_text(json.dumps(config));output=tmp_path/'prepared'
    prepare(path,output)
    built=yaml.safe_load((output/'train.yaml').read_text())
    assert built['trainer']['nnodes']==1 and built['trainer']['n_gpus_per_node']==8
    assert built['trainer']['use_v1'] is True
    actor=built['actor_rollout_ref']['actor']
    assert actor['fsdp_config']['fsdp_size']==8 and actor['fsdp_config']['param_offload'] is False
    assert actor['optim']['lr_warmup_steps_ratio']==0
    rollout=built['actor_rollout_ref']['rollout']
    assert rollout['name']=='vllm' and rollout['gpu_memory_utilization']==.72
    assert rollout['max_num_seqs']==32 and rollout['enforce_eager'] is False
    ray=built['ray_kwargs']['ray_init']
    assert 'address' not in ray
    assert 'NCCL_SOCKET_IFNAME' not in ray['runtime_env']['env_vars']
    assert ray['runtime_env']['worker_process_setup_hook']=='recipe.verl.native_segments.install'
