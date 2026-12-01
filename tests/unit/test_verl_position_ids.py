import pickle

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('verl')
from tensordict import TensorDict
from verl.protocol import deserialize_tensordict, serialize_tensordict
from verl.utils import tensordict_utils as tu


@pytest.mark.parametrize('lengths', [[4288] * 8, [7, 9, 11, 13]])
@pytest.mark.parametrize('transport', ['none', 'pickle', 'protocol'])
def test_position_ids_survive_transport_and_minibatch_selection(lengths, transport):
    rows = [torch.arange(4 * n).reshape(4, n) + i * 10000 for i, n in enumerate(lengths)]
    positions = tu.nested_tensor_from_tensor_list(rows, ragged_idx=2)
    assert positions.shape[1] == 4
    td = TensorDict({'position_ids': positions, 'scores': torch.arange(len(rows))}, batch_size=[len(rows)])
    if transport == 'pickle':
        td = pickle.loads(pickle.dumps(td.consolidate()))
    elif transport == 'protocol':
        td = deserialize_tensordict(serialize_tensordict(td))
    tu.maybe_fix_3d_position_ids(td)
    indices = [len(rows) - 1, 0]
    selected = tu.index_select_tensor_dict(td, indices)
    for actual, index in zip(selected['position_ids'].unbind(), indices):
        assert torch.equal(actual, rows[index])
    assert selected['scores'].tolist() == indices
    chunks = tu.chunk_tensordict(td, 2)
    actual = [row for chunk in chunks for row in chunk['position_ids'].unbind()]
    assert all(torch.equal(a, b) for a, b in zip(actual, rows))


def test_old_uniform_layout_is_repaired_without_changing_positions():
    rows = [torch.arange(4 * 4288).reshape(4, 4288) + i for i in range(8)]
    positions = torch.nested.as_nested_tensor(rows, layout=torch.jagged)
    positions._ragged_idx = 2  # Reproduce the old incomplete repair.
    td = TensorDict({'position_ids': positions}, batch_size=[8])
    tu.maybe_fix_3d_position_ids(td)
    result = tu.index_select_tensor_dict(td, [7, 1])
    assert torch.equal(result['position_ids'].unbind()[0], rows[7])
    assert torch.equal(result['position_ids'].unbind()[1], rows[1])


@pytest.mark.parametrize('same_length', [True, False])
def test_training_padding_transport_and_iteration_keep_positions(same_length):
    from verl.workers.utils.padding import left_right_2_no_padding

    size, width = 8, 4288
    positions = torch.arange(size * 4 * width).reshape(size, 4, width)
    mask = torch.ones(size, width, dtype=torch.long)
    if not same_length:
        for i in range(size):
            mask[i, :i] = 0
    td = TensorDict({'input_ids': torch.ones(size, width, dtype=torch.long),
                     'position_ids': positions, 'attention_mask': mask,
                     'response_mask': torch.ones(size, 4096)}, batch_size=[size])
    td = left_right_2_no_padding(td)
    for rank, shard in enumerate(tu.chunk_tensordict(td, 2)):
        shard = pickle.loads(pickle.dumps(shard.consolidate()))
        tu.maybe_fix_3d_position_ids(shard)
        result = list(tu.make_iterator(shard, mini_batch_size=4, epochs=1))[0]
        for offset, actual in enumerate(result['position_ids'].unbind()):
            index = rank * 4 + offset
            assert torch.equal(actual, positions[index][:, mask[index].bool()])
