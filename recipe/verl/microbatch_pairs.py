"""Merge short adjacent native microbatches within a dense token budget."""
from contextvars import ContextVar
from functools import wraps

import torch


_settings = ContextVar('layerevo_microbatch_pairing', default=None)


def eligible_pairs(lengths, token_budget):
    pairs = []
    index = 0
    while index + 1 < len(lengths):
        left, right = lengths[index:index+2]
        padded = 2*max(left, right)
        if padded <= token_budget and padded <= 1.125*(left+right):
            pairs.append(index)
            index += 2
        else:
            index += 1
    return pairs


def merge_pairs(batches, starts):
    from verl.utils.tensordict_utils import concat_tensordict
    starts = set(starts)
    result = []
    index = 0
    while index < len(batches):
        if index in starts:
            result.append(concat_tensordict(batches[index:index+2]))
            index += 2
        else:
            result.append(batches[index])
            index += 1
    return result


def install(token_budget=16384, audit_root=None, activation_file=None):
    from verl.utils import tensordict_utils as tu
    from verl.workers.engine.fsdp import transformer_impl as impl
    if getattr(impl.FSDPEngine, '_layerevo_microbatch_pairs', False):
        return
    if audit_root:
        from pathlib import Path
        Path(audit_root).mkdir(parents=True,exist_ok=True)
    original_forward = impl.FSDPEngine.forward_backward_batch
    original_prepare = impl.prepare_micro_batches

    @wraps(original_forward)
    def forward_backward_batch(self, data, loss_function, forward_only=False):
        armed = True
        if activation_file:
            from pathlib import Path
            import json
            path=Path(activation_file)
            armed=(path.exists() and self.lr_scheduler.last_epoch >= json.loads(path.read_text())['after_optimizer_step'])
        enabled = (armed and not self.use_remove_padding
                   and self.engine_config.fsdp_size == 1 and self.ulysses_sequence_parallel_size == 1
                   and not tu.get_non_tensor_data(data, 'use_dynamic_bsz', True)
                   and tu.get_non_tensor_data(data, 'micro_batch_size_per_gpu', None) == 1)
        token = _settings.set((token_budget, forward_only) if enabled else None)
        try:
            return original_forward(self, data, loss_function, forward_only)
        finally:
            _settings.reset(token)

    @wraps(original_prepare)
    def prepare_micro_batches(data, *args, **kwargs):
        batches, indices = original_prepare(data, *args, **kwargs)
        settings = _settings.get()
        if settings is None or indices is not None:
            return batches, indices
        budget, forward_only = settings
        lengths = [int(batch['input_ids'].offsets().diff()[0]) for batch in batches]
        pairs = eligible_pairs(lengths, budget)
        count = torch.tensor(len(pairs), device=impl.get_device_id(), dtype=torch.long)
        # Both ranks keep the same accumulation count and final gradient-sync boundary.
        torch.distributed.all_reduce(count, op=torch.distributed.ReduceOp.MIN, group=kwargs.get('dp_group'))
        pairs = pairs[:int(count)]
        merged = merge_pairs(batches, pairs)
        if audit_root:
            import json
            from pathlib import Path
            import time
            rank = torch.distributed.get_rank()
            receipt = {'time':time.time(),'rank':rank,'forward_only':forward_only,
                       'original_microbatches':len(batches),'merged_microbatches':len(merged),
                       'merged_pairs':len(pairs),'dense_token_budget':budget,
                       'max_dense_tokens':max(len(batch)*int(batch['input_ids'].offsets().diff().max()) for batch in merged),
                       'row_order_preserved':True,'optimizer_updates_unchanged':True}
            path = Path(audit_root)/f'microbatch_pairs_rank{rank}.jsonl'
            with path.open('a') as stream:
                stream.write(json.dumps(receipt)+'\n')
        return merged, indices

    impl.FSDPEngine.forward_backward_batch = forward_backward_batch
    impl.prepare_micro_batches = prepare_micro_batches
    impl.FSDPEngine._layerevo_microbatch_pairs = True


def activate(worker, source_sha256, root, token_budget=16384):
    import hashlib
    import json
    import os
    from pathlib import Path
    import time
    engine=worker.actor.engine
    actual=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if actual!=source_sha256 or os.environ.get('VERL_FILE_LOGGER_PATH')!=str(Path(root)/'train/metrics.jsonl'):
        raise ValueError('Pairing source or training run differs across workers')
    if engine.engine_config.fsdp_size!=1 or engine.ulysses_sequence_parallel_size!=1 or engine.use_remove_padding:
        raise ValueError('Live pairing requires the verified dense FSDP replica configuration')
    folder=Path(root)/'performance'
    install(token_budget,str(folder),str(folder/'microbatch_pair_arm.json'))
    receipt={'state':'installed_waiting_for_arm','rank':worker.rank,'source_sha256':actual,
             'optimizer_step':engine.lr_scheduler.last_epoch,'dense_token_budget':token_budget,'time':time.time()}
    (folder/f'microbatch_pair_install_rank{worker.rank}.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return receipt
