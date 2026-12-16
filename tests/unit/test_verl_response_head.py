from copy import deepcopy
from types import MethodType

import pytest
import torch
from tensordict import TensorDict

from recipe.verl.response_head import response_projection
from verl.utils import tensordict_utils as tu
from verl.utils.experimental.torch_functional import FusedLinearForPPO
from verl.workers.utils.padding import no_padding_2_padding


@pytest.mark.parametrize('train_head', [False, True])
@pytest.mark.parametrize('temperature', [1., .7])
def test_response_head_matches_full_head_values_and_gradients(train_head, temperature):
    torch.manual_seed(101)
    inputs = torch.randn(2, 11, 8, requires_grad=True)
    weights = torch.randn(37, 8, requires_grad=train_head)
    labels = torch.randint(0, 37, (2, 11))
    prompts, responses = torch.tensor([3, 6]), torch.tensor([4, 2])
    positions = torch.arange(11)[None, :]
    mask = (positions >= prompts[:, None]-1) & (positions < (prompts+responses)[:, None]-1)
    head = FusedLinearForPPO(chunk_size=3)
    hidden = inputs.cumsum(1)  # Earlier prompt tokens must still receive gradients.
    reference = head(hidden, weights, labels, temperature)
    loss = (-reference[0][mask] + .03*reference[1][mask]).sum()
    loss.backward()
    expected_inputs, expected_weights = inputs.grad.clone(), weights.grad.clone() if train_head else None
    inputs.grad = None
    weights.grad = None
    actual = response_projection(FusedLinearForPPO.forward, head, inputs.cumsum(1), weights,
                                 labels, temperature, (prompts, responses))
    for observed, expected in zip(actual, reference, strict=True):
        torch.testing.assert_close(observed[mask], expected[mask])
    (-actual[0][mask] + .03*actual[1][mask]).sum().backward()
    torch.testing.assert_close(inputs.grad, expected_inputs, atol=2e-5, rtol=2e-5)
    assert inputs.grad[:, 0].abs().sum() > 0
    if train_head:
        torch.testing.assert_close(weights.grad, expected_weights, atol=2e-5, rtol=2e-5)


def test_response_head_native_engine_slicing_and_training(monkeypatch):
    from types import SimpleNamespace
    from recipe.verl import response_head
    from verl.workers.engine.fsdp import transformer_impl as impl

    monkeypatch.setattr(impl, 'get_device_id', lambda: 'cpu')
    monkeypatch.setattr(impl, 'get_device_name', lambda: 'cpu')
    monkeypatch.setattr(impl.FSDPEngineWithLMHead, '_layerevo_response_only_head', False, raising=False)
    # Restore patched classes after the test.
    monkeypatch.setattr(impl.FSDPEngineWithLMHead, 'forward_step', impl.FSDPEngineWithLMHead.forward_step)
    monkeypatch.setattr(FusedLinearForPPO, 'forward', FusedLinearForPPO.forward)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(37, 8)
            self.head = torch.nn.Parameter(torch.randn(37, 8), requires_grad=False)

        def forward(self, input_ids, **kwargs):
            hidden = self.embed(input_ids).cumsum(1)
            probs, entropy = FusedLinearForPPO(chunk_size=3)(hidden, self.head,
                input_ids.roll(-1, -1), kwargs['temperature'])
            return SimpleNamespace(log_probs=probs, entropy=entropy)

    def batch():
        prompts = torch.nested.nested_tensor([torch.tensor([1, 2, 3]), torch.tensor([4, 5, 6, 7, 8])], layout=torch.jagged)
        responses = torch.nested.nested_tensor([torch.tensor([9, 10, 11]), torch.tensor([12, 13])], layout=torch.jagged)
        ids = torch.nested.nested_tensor([torch.tensor([1,2,3,9,10,11]), torch.tensor([4,5,6,7,8,12,13])], layout=torch.jagged)
        positions = torch.nested.nested_tensor([torch.arange(6), torch.arange(7)], layout=torch.jagged)
        result = TensorDict({'prompts':prompts,'responses':responses,'input_ids':ids,'position_ids':positions}, batch_size=[2])
        for key, value in {'temperature':1.,'use_remove_padding':False,'use_fused_kernels':True,'calculate_entropy':True}.items():
            tu.assign_non_tensor_data(result, key, value)
        return result

    def loss(model_output, data, dp_group):
        probs = no_padding_2_padding(model_output['log_probs'], data)
        entropy = no_padding_2_padding(model_output['entropy'], data)
        value = -(probs[0,:3].sum()+probs[1,:2].sum())+.03*(entropy[0,:3].sum()+entropy[1,:2].sum())
        return value, {}

    torch.manual_seed(27)
    engine = object.__new__(impl.FSDPEngineWithLMHead)
    engine.module = Model()
    engine.use_remove_padding = False
    engine.ulysses_sequence_parallel_size = 1
    engine.use_ulysses_sp = False
    engine.pad_to_length = None
    engine._autocast_dtype = torch.float32
    engine.get_data_parallel_group = MethodType(lambda self: None, engine)
    other = object.__new__(impl.FSDPEngineWithLMHead)
    other.__dict__.update(engine.__dict__)
    other.module = deepcopy(engine.module)
    expected_loss, expected_output = engine.forward_step(batch(), loss, False)
    expected_loss.backward()
    response_head.install()
    actual_loss, actual_output = other.forward_step(batch(), loss, False)
    actual_loss.backward()
    torch.testing.assert_close(actual_loss, expected_loss)
    torch.testing.assert_close(other.module.embed.weight.grad, engine.module.embed.weight.grad)
    for key in ['log_probs', 'entropy']:
        data = batch()
        a = no_padding_2_padding(actual_output['model_output'][key], data)
        b = no_padding_2_padding(expected_output['model_output'][key], data)
        torch.testing.assert_close(a, b)
    assert response_head._response_lengths.get() is None
    # Calls outside the native engine keep the original full-sequence semantics.
    h, w, labels = torch.randn(1,5,8), torch.randn(37,8), torch.zeros(1,5,dtype=torch.long)
    assert FusedLinearForPPO()(h,w,labels)[0].shape == (1,5)


def test_live_activation_checks_run_identity_before_changing_worker(tmp_path, monkeypatch):
    import hashlib
    from pathlib import Path
    from types import SimpleNamespace
    from recipe.verl import response_head
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    digest = hashlib.sha256(Path(response_head.__file__).read_bytes()).hexdigest()
    folder = tmp_path/'performance'
    monkeypatch.setenv('VERL_FILE_LOGGER_PATH', '/different/job/metrics.jsonl')
    monkeypatch.setattr(response_head, 'install', lambda: pytest.fail('must not patch a different run'))
    with pytest.raises(ValueError, match='different training run'):
        response_head.activate(None, digest, str(folder))
    with pytest.raises(ValueError, match='differs across'):
        response_head.activate(None, 'incorrect digest', str(folder))

    monkeypatch.setenv('VERL_FILE_LOGGER_PATH', str(tmp_path/'train/metrics.jsonl'))
    engine = object.__new__(FSDPEngineWithLMHead)
    engine.use_remove_padding = False
    engine.ulysses_sequence_parallel_size = 1
    engine.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type='qwen3_5'))
    worker = SimpleNamespace(actor=SimpleNamespace(engine=engine), rank=0)
    applied = []
    monkeypatch.setattr(response_head, 'install', lambda: applied.append(True))
    receipt = response_head.activate(worker, digest, str(folder))
    assert applied == [True]
    assert receipt['state'] == 'active' and not receipt['optimizer_restarted']
    assert (folder/'response_head_rank0.json').is_file()
