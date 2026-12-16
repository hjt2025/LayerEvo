"""Restrict the vocabulary projection to response predictors in native VERL."""
from contextvars import ContextVar
from functools import wraps

import torch


_response_lengths = ContextVar('layerevo_response_lengths', default=None)


def response_projection(original, head, hidden_states, vocab_weights, input_ids,
                        temperature, lengths):
    prompts, responses = lengths
    if hidden_states.ndim != 3 or input_ids.shape != hidden_states.shape[:-1]:
        raise ValueError('Response projection requires dense batch/sequence hidden states')
    batch, width = input_ids.shape
    prompts = prompts.to(device=input_ids.device)
    responses = responses.to(device=input_ids.device)
    if (prompts.shape != (batch,) or responses.shape != (batch,)
            or torch.any(prompts < 1) or torch.any(responses < 1)
            or torch.any(prompts + responses > width)):
        raise ValueError('Invalid response predictor boundaries')
    positions = torch.arange(width, device=input_ids.device)[None, :]
    # VERL shifts the token labels left before calling the vocabulary head.
    # Response token j is predicted at prompt_length - 1 + j.
    mask = (positions >= prompts[:, None] - 1) & (positions < (prompts + responses)[:, None] - 1)
    selected_probs, selected_entropy = original(head, hidden_states[mask], vocab_weights,
                                               input_ids[mask], temperature)
    probs = selected_probs.new_zeros(input_ids.shape).masked_scatter(mask, selected_probs)
    entropy = selected_entropy.new_zeros(input_ids.shape).masked_scatter(mask, selected_entropy)
    return probs, entropy


def install():
    from verl.utils import tensordict_utils as tu
    from verl.utils.experimental.torch_functional import FusedLinearForPPO
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    if getattr(FSDPEngineWithLMHead, '_layerevo_response_only_head', False):
        return
    engine_forward = FSDPEngineWithLMHead.forward_step
    head_forward = FusedLinearForPPO.forward

    @wraps(engine_forward)
    def forward_step(self, micro_batch, loss_function, forward_only):
        enabled = (not self.use_remove_padding
                   and self.ulysses_sequence_parallel_size == 1
                   and tu.get_non_tensor_data(micro_batch, 'use_fused_kernels', False)
                   and not tu.get_non_tensor_data(micro_batch, 'distillation_use_topk', False))
        lengths = None
        if enabled:
            prompts, responses = micro_batch['prompts'], micro_batch['responses']
            if not prompts.is_nested or not responses.is_nested:
                raise ValueError('Response projection expects native jagged prompts and responses')
            lengths = (prompts.offsets().diff(), responses.offsets().diff())
        token = _response_lengths.set(lengths)
        try:
            return engine_forward(self, micro_batch, loss_function, forward_only)
        finally:
            _response_lengths.reset(token)

    @wraps(head_forward)
    def forward(self, hidden_states, vocab_weights, input_ids, temperature=1.):
        lengths = _response_lengths.get()
        if lengths is None:
            return head_forward(self, hidden_states, vocab_weights, input_ids, temperature)
        return response_projection(head_forward, self, hidden_states, vocab_weights,
                                   input_ids, temperature, lengths)

    FSDPEngineWithLMHead.forward_step = forward_step
    FusedLinearForPPO.forward = forward
    FSDPEngineWithLMHead._layerevo_response_only_head = True


def activate(worker, source_sha256, receipt_root):
    """Called through VERL's worker RPC between whole worker operations."""
    import hashlib
    import json
    import os
    from pathlib import Path
    import socket
    import time
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    actual = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if actual != source_sha256:
        raise ValueError('Response projection code differs across training workers')
    expected_metrics = Path(receipt_root).parent/'train/metrics.jsonl'
    if os.environ.get('VERL_FILE_LOGGER_PATH') != str(expected_metrics):
        raise ValueError('Worker belongs to a different training run')
    engine = worker.actor.engine
    if (not isinstance(engine, FSDPEngineWithLMHead) or engine.use_remove_padding
            or engine.ulysses_sequence_parallel_size != 1
            or engine.model_config.hf_config.model_type != 'qwen3_5'):
        raise ValueError('Live response projection requires the verified Qwen3.5 dense FSDP engine')
    install()
    receipt = {'state':'active','rank':worker.rank,'host':socket.gethostname(),
               'source_sha256':actual,'time':time.time(),'optimizer_restarted':False,
               'activation_boundary':'between worker RPCs','scope':'response vocabulary projection only'}
    path = Path(receipt_root)/f'response_head_rank{worker.rank}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(receipt, indent=2)+'\n')
    return receipt


def main():
    import argparse
    import hashlib
    import json
    from pathlib import Path
    import time
    import ray
    from recipe.verl.response_head import activate as worker_activate

    parser = argparse.ArgumentParser()
    parser.add_argument('--activate-root', type=Path, required=True)
    args = parser.parse_args()
    root = args.activate_root.resolve()
    state = json.loads((root/'status.json').read_text())
    config = json.loads((root/'train/config.json').read_text())
    if state.get('stage') != 'verl_train' or state.get('state') != 'running' or not config.get('segmented_action_training'):
        raise ValueError('Live optimization requires an active segmented VERL training run')
    folder = root/'performance'
    folder.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    request = {'state':'queued','source_sha256':sha,'time':time.time(),
               'completed_updates':len((root/'train/metrics.jsonl').read_text().splitlines())}
    (folder/'response_head_request.json').write_text(json.dumps(request, indent=2)+'\n')
    ray.init(address=config['ray_address'], logging_level='ERROR')
    try:
        actors = [x for x in ray.util.list_named_actors(all_namespaces=True) if 'WorkerDict' in x['name']]
        if len(actors) != config['world_size'] or len({x['namespace'] for x in actors}) != 1:
            raise ValueError('Cannot uniquely identify all active training workers')
        handles = [ray.get_actor(x['name'], namespace=x['namespace']) for x in actors]
        pending = [h.actor_rollout_execute_with_func_generator.remote(worker_activate, sha, str(folder)) for h in handles]
        print('Queued response-only vocabulary projection after current worker RPCs', flush=True)
        receipts = ray.get(pending)
        result = {**request,'state':'active','activated_at':time.time(),'workers':receipts}
        (folder/'response_head_activation.json').write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(result), flush=True)
    finally:
        ray.shutdown()


if __name__ == '__main__':
    main()
