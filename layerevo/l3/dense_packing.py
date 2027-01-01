"""Pack length-sorted microbatches within a dense token budget."""
from contextvars import ContextVar
from functools import wraps

import torch


def plan_dense_groups(lengths, token_budget, max_pad_ratio=1.25):
    """Sort sample indices by ascending length and pack into dense micro-batches.

    Every group G guarantees:
      - len(G) * max(L_i) <= token_budget (for multi-sample groups; a single sample > budget stays solo)
      - len(G) * max(L_i) <= max_pad_ratio * sum(L_i)
    """
    n = len(lengths)
    if n <= 1:
        return [[i] for i in range(n)]
    order = sorted(range(n), key=lambda i: (int(lengths[i]), i))
    groups = []
    cur = [order[0]]
    cur_sum = int(lengths[order[0]])
    cur_max = cur_sum
    for idx in order[1:]:
        L = int(lengths[idx])
        cand_len = len(cur) + 1
        cand_max = max(cur_max, L)
        cand_sum = cur_sum + L
        cand_dense = cand_len * cand_max
        if cand_dense <= token_budget and cand_dense <= max_pad_ratio * cand_sum:
            cur.append(idx)
            cur_sum = cand_sum
            cur_max = cand_max
        else:
            groups.append(cur)
            cur = [idx]
            cur_sum = L
            cur_max = L
    groups.append(cur)
    return groups


def reconcile_group_count(groups, lengths, target_count):
    """Split multi-sample groups until len(groups) == target_count, then sort by dense workload desc."""
    groups = [list(g) for g in groups]
    while len(groups) < target_count:
        # Pick the multi-sample group with largest dense work (len * max_len^2) to bisect
        best_i = -1
        best_score = -1
        for i, g in enumerate(groups):
            if len(g) < 2:
                continue
            m = max(int(lengths[x]) for x in g)
            score = len(g) * m * m
            if score > best_score:
                best_score = score
                best_i = i
        if best_i < 0:
            break
        g = groups.pop(best_i)
        mid = len(g) // 2
        groups.append(g[:mid])
        groups.append(g[mid:])
    # Sort descending by dense workload so all DP ranks align heavy/light FSDP barriers together
    groups.sort(
        key=lambda g: (len(g) * (max(int(lengths[x]) for x in g) ** 2), len(g), g[0]),
        reverse=True,
    )
    return groups


_dense_pack_settings = ContextVar('layerevo_dense_pack', default=None)


def install_dense_packing(train_token_budget=65536, infer_token_budget=98304, max_pad_ratio=1.25, audit_root=None):
    """Install length-sorted dense token-budget microbatch packing for FSDP2 (works for any fsdp_size >= 1)."""
    from verl.utils import tensordict_utils as tu
    from verl.utils.seqlen_balancing import restore_dynamic_batch
    from verl.workers.engine.fsdp import transformer_impl as impl

    if getattr(impl.FSDPEngine, '_layerevo_dense_packing', False):
        return
    if audit_root:
        from pathlib import Path
        Path(audit_root).mkdir(parents=True, exist_ok=True)

    original_forward = impl.FSDPEngine.forward_backward_batch
    original_prepare = impl.prepare_micro_batches
    original_postprocess = impl.postprocess_batch_func

    @wraps(original_forward)
    def forward_backward_batch(self, data, loss_function, forward_only=False):
        budget = infer_token_budget if forward_only else train_token_budget
        enabled = (
            budget > 0
            and not self.use_remove_padding
            and self.ulysses_sequence_parallel_size == 1
            and not tu.get_non_tensor_data(data, 'use_dynamic_bsz', True)
            and tu.get_non_tensor_data(data, 'force_group_size', 1) == 1
            and 'input_ids' in data.keys()
            and data['input_ids'].is_nested
            and len(data) > 1
        )
        token = _dense_pack_settings.set((budget, max_pad_ratio, forward_only) if enabled else None)
        try:
            return original_forward(self, data, loss_function, forward_only)
        finally:
            _dense_pack_settings.reset(token)

    @wraps(original_prepare)
    def prepare_micro_batches(data, *args, **kwargs):
        settings = _dense_pack_settings.get()
        if settings is None:
            return original_prepare(data, *args, **kwargs)
        budget, pad_ratio, forward_only = settings
        dp_group = kwargs.get('dp_group')
        n = len(data)
        if torch.distributed.is_initialized() and dp_group is not None:
            n_bounds = torch.tensor([n, -n], device=impl.get_device_id(), dtype=torch.long)
            torch.distributed.all_reduce(n_bounds, op=torch.distributed.ReduceOp.MAX, group=dp_group)
            max_n, min_n = int(n_bounds[0].item()), -int(n_bounds[1].item())
            if max_n != min_n or min_n <= 1:
                return original_prepare(data, *args, **kwargs)
        lengths = [int(x) for x in data['input_ids'].offsets().diff().tolist()]
        groups = plan_dense_groups(lengths, budget, max_pad_ratio=pad_ratio)
        target_count = len(groups)
        if torch.distributed.is_initialized() and dp_group is not None:
            cnt = torch.tensor([target_count], device=impl.get_device_id(), dtype=torch.long)
            torch.distributed.all_reduce(cnt, op=torch.distributed.ReduceOp.MAX, group=dp_group)
            target_count = min(int(cnt.item()), n)
        groups = reconcile_group_count(groups, lengths, target_count)
        micro_batches = [tu.index_select_tensor_dict(data, g) for g in groups]
        if audit_root:
            import json
            from pathlib import Path
            import time
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            receipt = {
                'time': time.time(),
                'rank': rank,
                'forward_only': forward_only,
                'samples': n,
                'packed_microbatches': len(micro_batches),
                'dense_token_budget': budget,
                'max_dense_tokens': max(len(g) * max(lengths[i] for i in g) for g in groups),
                'raw_tokens': sum(lengths),
                'padded_tokens': sum(len(g) * max(lengths[i] for i in g) for g in groups),
            }
            path = Path(audit_root) / f'dense_pack_rank{rank}.jsonl'
            with path.open('a') as stream:
                stream.write(json.dumps(receipt) + '\n')
        return micro_batches, groups

    @wraps(original_postprocess)
    def postprocess_batch_func(output_lst, indices, data):
        out = original_postprocess(output_lst=output_lst, indices=indices, data=data)
        if indices is not None and not tu.get_non_tensor_data(data=data, key='use_dynamic_bsz', default=True):
            for key, val in list(out.get('model_output', {}).items()):
                out['model_output'][key] = restore_dynamic_batch(val, indices)
        return out

    impl.FSDPEngine.forward_backward_batch = forward_backward_batch
    impl.prepare_micro_batches = prepare_micro_batches
    impl.postprocess_batch_func = postprocess_batch_func
    impl.FSDPEngine._layerevo_dense_packing = True
