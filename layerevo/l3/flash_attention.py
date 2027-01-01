"""Enable FlashAttention at a shared optimizer boundary for whole-trajectory training."""
import json
from functools import wraps
from pathlib import Path
import subprocess
import sys
from time import monotonic, time


BACKEND = 'flash_attention_2'
_FA2_SUPPORTED_CACHE = None


def probe_fa2_kernel_supported() -> bool:
    """Probe in an isolated subprocess so a missing sm_90 cubin never taints the worker CUDA context."""
    global _FA2_SUPPORTED_CACHE
    if _FA2_SUPPORTED_CACHE is not None:
        return _FA2_SUPPORTED_CACHE
    code = (
        "import torch; from flash_attn import flash_attn_func; "
        "q = torch.zeros((1, 4, 1, 64), dtype=torch.bfloat16, device='cuda'); "
        "flash_attn_func(q, q, q, causal=True); torch.cuda.synchronize()"
    )
    res = subprocess.run([sys.executable, '-c', code], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _FA2_SUPPORTED_CACHE = (res.returncode == 0)
    return _FA2_SUPPORTED_CACHE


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



def _install_sdpa_large_head_dim_guard():
    """Disable SDPA enable_gqa when head_dim > 256 (e.g. Gemma-4 global_head_dim=512).

    PyTorch FlashAttention rejects head_dim > 256, and Memory-Efficient SDPA rejects
    enable_gqa=True when num_kv_heads != num_heads, silently falling back to the O(S^2)
    math kernel (41+ GiB OOM on long multi-turn trajectories). Falling back to repeat_kv
    keeps exact outputs while unlocking the fused Memory-Efficient kernel (~1-2 GB).
    """
    from transformers.integrations import sdpa_attention

    if getattr(sdpa_attention, '_layerevo_large_head_dim_guard', False):
        return
    orig_use_gqa = sdpa_attention.use_gqa_in_sdpa

    def _safe_use_gqa(attention_mask, key):
        if key is not None and key.shape[-1] > 256:
            return False
        return orig_use_gqa(attention_mask, key)

    sdpa_attention.use_gqa_in_sdpa = _safe_use_gqa
    sdpa_attention._layerevo_large_head_dim_guard = True


def install(tuning_file):
    from verl.utils.experimental import torch_functional
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    engine = FSDPEngineWithLMHead
    _install_sdpa_large_head_dim_guard()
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
        if self.module.config.model_type != 'qwen3_5':
            return forward_batch(self, data, loss_function, forward_only)
        if not getattr(self, '_layerevo_fa2_ready', False):
            if probe_fa2_kernel_supported():
                load_backend()
                self._layerevo_attn_backend = BACKEND
            else:
                # Hopper (sm_90 / H20) fallback when wheel only has sm_80 cubins:
                # PyTorch 2.11+cu130 SDPA dispatches natively to Hopper cuDNN FlashAttention.
                self._layerevo_attn_backend = 'sdpa'
            self._layerevo_fa2_ready = True

        active_backend = getattr(self, '_layerevo_attn_backend', BACKEND)
        if self.use_ulysses_sp or self.use_remove_padding:
            raise ValueError('FlashAttention switch requires the dense Qwen3.5 FSDP actor')
        text_config = self.module.config.get_text_config()
        previous_backend = text_config._attn_implementation
        start = monotonic()
        audit_path = audit_dir / f'flash_attention_rank{self.rank}.jsonl'
        receipt = dict(time=time(), step=step + 1, backend=active_backend,
                       use_remove_padding=False, forward_only=forward_only)
        with audit_path.open('a') as output:
            output.write(json.dumps(dict(receipt, state='started')) + '\n')

        # Keep the same backend during gradient checkpoint recomputation.
        text_config._attn_implementation = active_backend
        try:
            result = forward_batch(self, data, loss_function, forward_only)
        finally:
            text_config._attn_implementation = previous_backend
        with audit_path.open('a') as output:
            output.write(json.dumps(dict(receipt, state='completed', seconds=monotonic() - start)) + '\n')
        return result

    engine.forward_backward_batch = forward_backward_batch
    engine._layerevo_flash_attention = True
