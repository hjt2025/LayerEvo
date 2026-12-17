"""Enable FlashAttention at a shared optimizer boundary for segmented Qwen3.5."""
import json
from functools import wraps
from pathlib import Path
from time import monotonic, time


BACKEND = 'flash_attention_2'


def load_backend():
    from importlib import invalidate_caches, metadata

    invalidate_caches()
    from flash_attn import flash_attn_varlen_func
    from transformers import modeling_flash_attention_utils as flash
    from transformers.utils import import_utils

    # An existing worker can predate installation of the wheel.
    installed_name = metadata.distribution('flash-attn').metadata['Name']
    distributions = import_utils.PACKAGE_DISTRIBUTION_MAPPING.setdefault('flash_attn', [])
    if installed_name not in distributions:
        distributions.append(installed_name)
    import_utils.is_flash_attn_2_available.cache_clear()
    if not import_utils.is_flash_attn_2_available():
        raise RuntimeError('The training worker cannot load FlashAttention 2')
    (_, varlen, _, _, _), _ = flash.lazy_import_flash_attention(BACKEND)
    if varlen is not flash_attn_varlen_func:
        raise RuntimeError('Transformers did not select the installed FA2 varlen kernel')


def install(tuning_file):
    from verl.utils.experimental import torch_functional
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    engine = FSDPEngineWithLMHead
    if getattr(engine, '_layerevo_flash_attention', False):
        return
    tuning_path = Path(tuning_file)
    audit_dir = tuning_path.parent.parent / 'performance'
    audit_dir.mkdir(exist_ok=True)
    # Installing the wheel also exposes a different fused-head cross entropy.
    # Preserve the Torch log-softmax used before activation, including on resume.
    torch_functional._FLASH_ATTN_CROSS_ENTROPY_AVAILABLE = False
    forward_batch = engine.forward_backward_batch

    @wraps(forward_batch)
    def forward_backward_batch(self, data, loss_function, forward_only=False):
        if not tuning_path.is_file():
            return forward_batch(self, data, loss_function, forward_only)
        tuning = json.loads(tuning_path.read_text())
        step = self.lr_scheduler.last_epoch if self.lr_scheduler is not None else 0
        if step < tuning['after_optimizer_step']:
            return forward_batch(self, data, loss_function, forward_only)
        if not getattr(self, '_layerevo_fa2_ready', False):
            load_backend()
            self._layerevo_fa2_ready = True

        if self.use_ulysses_sp or self.use_remove_padding or self.module.config.model_type != 'qwen3_5':
            raise ValueError('FlashAttention switch requires the dense Qwen3.5 FSDP actor')
        text_config = self.module.config.get_text_config()
        previous_backend = text_config._attn_implementation
        start = monotonic()
        audit_path = audit_dir / f'flash_attention_rank{self.rank}.jsonl'
        receipt = dict(time=time(), step=step + 1, backend=BACKEND,
                       use_remove_padding=False, forward_only=forward_only)
        with audit_path.open('a') as output:
            output.write(json.dumps(dict(receipt, state='started')) + '\n')

        # Keep the same backend during gradient checkpoint recomputation.
        text_config._attn_implementation = BACKEND
        try:
            result = forward_batch(self, data, loss_function, forward_only)
        finally:
            text_config._attn_implementation = previous_backend
        with audit_path.open('a') as output:
            output.write(json.dumps(dict(receipt, state='completed', seconds=monotonic() - start)) + '\n')
        return result

    engine.forward_backward_batch = forward_backward_batch
    engine._layerevo_flash_attention = True
