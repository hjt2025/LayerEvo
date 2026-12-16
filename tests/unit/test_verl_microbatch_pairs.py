from contextlib import nullcontext
from copy import deepcopy
from types import MethodType, SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from recipe.verl import microbatch_pairs
from verl.utils import tensordict_utils as tu
from verl.utils.experimental.torch_functional import FusedLinearForPPO
from verl.workers.engine.fsdp import transformer_impl as impl
from verl.workers.utils.padding import no_padding_2_padding


def test_pairing_bounds_padding_and_preserves_nonoverlapping_order():
    assert microbatch_pairs.eligible_pairs([7, 8, 14, 15], 16) == [0]
    assert microbatch_pairs.eligible_pairs([7, 8, 14, 15], 32) == [0, 2]
    assert microbatch_pairs.eligible_pairs([1, 100, 101], 256) == [1]
    assert microbatch_pairs.eligible_pairs([16000, 16000], 16384) == []


def _distributed_pair_worker(rank, init_file, output):
    from datetime import timedelta
    import json
    from pathlib import Path
    torch.set_num_threads(1)
    torch.distributed.init_process_group('gloo',init_method='file://'+init_file,
        rank=rank,world_size=2,timeout=timedelta(seconds=30))
    impl.get_device_id=lambda:'cpu'
    lengths=[7,8,14,15] if rank==0 else [7,8,40,50]
    ids=tu.nested_tensor_from_tensor_list([torch.arange(n) for n in lengths])
    data=TensorDict({'input_ids':ids},batch_size=[4])
    for key,value in {'use_dynamic_bsz':False,'micro_batch_size_per_gpu':1}.items():
        tu.assign_non_tensor_data(data,key,value)
    microbatch_pairs.install(token_budget=32)
    token=microbatch_pairs._settings.set((32,True))
    try:batches,_=impl.prepare_micro_batches(data,dp_group=None)
    finally:microbatch_pairs._settings.reset(token)
    assert len(batches)==3
    observed=[row.tolist() for b in batches for row in b['input_ids'].unbind()]
    assert observed==[list(range(n)) for n in lengths]
    Path(output,f'rank{rank}.json').write_text(json.dumps({'microbatches':len(batches),'rows':len(observed)}))
    torch.distributed.destroy_process_group()


def test_pairing_keeps_two_rank_gloo_microbatch_counts_equal(tmp_path):
    import torch.multiprocessing as mp
    mp.spawn(_distributed_pair_worker,args=(str(tmp_path/'gloo_init'),str(tmp_path)),nprocs=2,join=True)
    assert (tmp_path/'rank0.json').exists() and (tmp_path/'rank1.json').exists()


@pytest.mark.parametrize('forward_only', [False, True])
@pytest.mark.parametrize('loss_kind', ['tokens', 'native_ppo'])
def test_native_pairing_keeps_mrope_outputs_and_global_token_gradients(monkeypatch, tmp_path, forward_only, loss_kind):
    monkeypatch.setattr(impl, 'get_device_id', lambda: 'cpu')
    monkeypatch.setattr(impl, 'get_device_name', lambda: 'cpu')
    def all_reduce(value,*args,**kwargs):
        if kwargs.get('op') == torch.distributed.ReduceOp.MIN:
            value.fill_(1)  # The other rank can merge only one pair.
    monkeypatch.setattr(torch.distributed, 'all_reduce', all_reduce)
    monkeypatch.setattr(torch.distributed, 'get_rank', lambda: 0)
    monkeypatch.setattr(impl.FSDPEngine, '_layerevo_microbatch_pairs', False, raising=False)
    monkeypatch.setattr(impl.FSDPEngine, 'forward_backward_batch', impl.FSDPEngine.forward_backward_batch)
    monkeypatch.setattr(impl, 'prepare_micro_batches', impl.prepare_micro_batches)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(37, 8)
            self.head = torch.nn.Parameter(torch.randn(37, 8), requires_grad=False)

        def forward(self, input_ids, position_ids, **kwargs):
            assert position_ids.shape == (4, *input_ids.shape)
            hidden = self.embed(input_ids).cumsum(1)
            probs, entropy = FusedLinearForPPO(chunk_size=4)(hidden,self.head,input_ids.roll(-1,-1),kwargs['temperature'])
            return SimpleNamespace(log_probs=probs,entropy=entropy)

    def batch():
        rows = [torch.arange(1,n+1) for n in [7,8,14,15]]
        prompts = [row[:-2] for row in rows]
        responses = [row[-2:] for row in rows]
        masks = [torch.ones(2) for _ in rows]
        old_probs = [torch.full((2,),-4.) for _ in rows]
        advantages = [torch.full((2,),(-1.)**i) for i in range(len(rows))]
        positions = [torch.arange(len(row)).expand(4,-1) for row in rows]
        value = TensorDict({key:tu.nested_tensor_from_tensor_list(items) for key,items in
            {'input_ids':rows,'prompts':prompts,'responses':responses,'loss_mask':masks,
             'response_mask':masks,'position_ids':positions,'old_log_probs':old_probs,
             'ref_log_prob':old_probs,'advantages':advantages}.items()},batch_size=[4])
        for key,item in {'temperature':1.,'use_remove_padding':False,'use_fused_kernels':True,
                         'calculate_entropy':False,'use_dynamic_bsz':False,
                         'micro_batch_size_per_gpu':1,'return_model_output':True,'global_batch_size':4}.items():
            tu.assign_non_tensor_data(value,key,item)
        return value

    def loss(model_output,data,dp_group):
        if loss_kind=='native_ppo':
            from verl.workers.utils.losses import ppo_loss
            return ppo_loss(actor_config,model_output,data,dp_group)
        probs = no_padding_2_padding(model_output['log_probs'],data)
        return -probs.sum()/tu.get_non_tensor_data(data,'batch_num_tokens',None), {}

    def engine(model):
        e = object.__new__(impl.FSDPEngineWithLMHead)
        e.module=model; e.engine_config=SimpleNamespace(fsdp_size=1)
        e.ulysses_sequence_parallel_size=1; e.use_remove_padding=False; e.use_ulysses_sp=False
        e.pad_to_length=None; e._autocast_dtype=torch.float32
        e.get_data_parallel_group=MethodType(lambda self:None,e)
        e.get_data_parallel_size=MethodType(lambda self:1,e)
        e.sync_flags=[]
        def sync(self,*,is_last_micro_batch):
            self.sync_flags.append(is_last_micro_batch)
            return nullcontext()
        e._gradient_sync_context=MethodType(sync,e)
        return e

    torch.manual_seed(31)
    from verl.workers.config.actor import ActorConfig
    actor_config=ActorConfig(strategy='fsdp2',rollout_n=8,ppo_mini_batch_size=4,ppo_micro_batch_size_per_gpu=1,
        loss_agg_mode='token-mean',use_kl_loss=True,kl_loss_coef=.02,kl_loss_type='low_var_kl')
    model=Model(); reference=engine(deepcopy(model)); actual=engine(deepcopy(model))
    expected=reference.forward_backward_batch(batch(),loss,forward_only)
    microbatch_pairs.install(token_budget=32,audit_root=str(tmp_path))
    observed=actual.forward_backward_batch(batch(),loss,forward_only)
    observed_probs=no_padding_2_padding(observed['model_output']['log_probs'],batch())
    expected_probs=no_padding_2_padding(expected['model_output']['log_probs'],batch())
    torch.testing.assert_close(observed_probs,expected_probs)
    assert sum(observed['loss']) == pytest.approx(sum(expected['loss']),rel=1e-6)
    if not forward_only:
        torch.testing.assert_close(actual.module.embed.weight.grad,reference.module.embed.weight.grad)
        assert actual.sync_flags == [False,False,True]
    assert (tmp_path/'microbatch_pairs_rank0.jsonl').is_file()
    assert microbatch_pairs._settings.get() is None
