"""Use PyTorch saved-tensor CPU offload without layer-count dependent bookkeeping."""

import functools


def enable(model, strategy, enable_ckpt=False):
    import torch
    if getattr(model, '_layerevo_cpu_activation', False):
        return
    original = model.forward

    @functools.wraps(original)
    def forward(*args, **kwargs):
        if model.training and torch.is_grad_enabled():
            with torch.autograd.graph.save_on_cpu(pin_memory=True):
                return original(*args, **kwargs)
        return original(*args, **kwargs)

    model.forward = forward
    model._layerevo_cpu_activation = True


def install():
    import os
    from verl.workers.engine.fsdp import transformer_impl
    transformer_impl.enable_activation_offloading = enable
    if os.environ.get('LAYEREVO_SEGMENTED_ROLLOUT')=='1':
        from recipe.verl.native_segments import install as install_segments
        install_segments()
