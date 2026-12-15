import math
from types import SimpleNamespace

import pytest
import torch

from recipe.alfworld.v4_segmented_grpo import action_logprobs, group_advantages, objective


def test_grpo_requires_complete_group_and_normalizes_mixed_rewards():
    values=group_advantages([0,0,0,0,1,1,1,1])
    assert sum(values)==pytest.approx(0)
    assert values[0]<0<values[-1]
    assert group_advantages([1]*8)==[0]*8
    with pytest.raises(ValueError):group_advantages([0]*7)
    with pytest.raises(ValueError):group_advantages([0]*7+[math.nan])


def test_segmented_loss_trains_both_action_contexts_and_masks_prompt_targets():
    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding=torch.nn.Embedding(16,4)
            self.head=torch.nn.Linear(4,16)
        def forward(self,input_ids,attention_mask,use_cache,logits_to_keep):
            logits=self.head(self.embedding(input_ids))
            return SimpleNamespace(logits=logits[:,-logits_to_keep:])
    model=TinyModel()
    # Each turn has a different current case in its real prompt.
    first=action_logprobs(model,[1,2,3],[4,5],'cpu')
    second=action_logprobs(model,[1,9,8],[6,7],'cpu')
    assert len(first)==len(second)==2
    old_first=first.detach().clone()
    old_second=second.detach().clone()
    loss=objective(first,old_first,old_first,1.).sum()+objective(second,old_second,old_second,-1.).sum()
    loss.backward()
    assert model.embedding.weight.grad[3].abs().sum()>0
    assert model.embedding.weight.grad[8].abs().sum()>0
    # A token appearing only before the final prompt position predicts no action in this toy.
    assert model.embedding.weight.grad[2].abs().sum()==0
    assert model.head.weight.grad.abs().sum()>0


def test_flat_group_is_reported_as_no_update_instead_of_inventing_rewards():
    current=torch.tensor([-.5,-1.],requires_grad=True)
    loss=objective(current,current.detach(),current.detach(),0.).sum()
    loss.backward()
    assert loss.item()==pytest.approx(0)
    assert torch.all(current.grad==0)


def test_logprob_alignment_errors_fail_before_optimizer_update():
    with pytest.raises(ValueError,match='aligned'):
        objective(torch.zeros(3),torch.zeros(2),torch.zeros(2),1.)
