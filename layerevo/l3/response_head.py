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



_softcap_ctx = ContextVar('layerevo_softcap_head_ctx', default=None)


def _chunked_softcap_response_head(lm_head, hidden_states, input_ids, prompts, responses,
                                   temperature, softcap, calculate_entropy, chunk_size=512):
    """Chunked, checkpointed response-only LM head with exact final_logit_softcapping.

    Avoids materializing full [B, S, V] logits/softmax tensors (e.g. V=262144 on Gemma-4)
    while keeping 0.0 numerical difference vs native forward + VERL logprob/entropy.
    """
    import torch.utils.checkpoint as ckpt

    batch, width = input_ids.shape
    prompts = prompts.to(device=input_ids.device)
    responses = responses.to(device=input_ids.device)
    if (prompts.shape != (batch,) or responses.shape != (batch,)
            or torch.any(prompts < 1) or torch.any(responses < 1)
            or torch.any(prompts + responses > width)):
        raise ValueError('Invalid response predictor boundaries')
    positions = torch.arange(width, device=input_ids.device)[None, :]
    mask = (positions >= prompts[:, None] - 1) & (positions < (prompts + responses)[:, None] - 1)
    rolled_ids = torch.roll(input_ids, shifts=-1, dims=-1)

    h_sel = hidden_states[mask]
    ids_sel = rolled_ids[mask]
    if isinstance(temperature, torch.Tensor):
        temp_sel = temperature.to(device=input_ids.device, dtype=torch.float32).view(batch, 1).expand(batch, width)[mask]
    else:
        temp_val = float(temperature)
        temp_sel = None

    use_ckpt = torch.is_grad_enabled() and (
        h_sel.requires_grad or any(param.requires_grad for param in lm_head.parameters())
    )

    def _chunk_fn(hc, ic, tc):
        lg = lm_head(hc)
        if softcap is not None:
            lg = torch.tanh(lg / softcap) * softcap
        lg_f = lg.float()
        if tc is not None:
            lg_f = lg_f / tc.unsqueeze(-1)
        elif temp_val != 1.0:
            lg_f = lg_f / temp_val
        lp = torch.log_softmax(lg_f, dim=-1).gather(-1, ic.unsqueeze(-1)).squeeze(-1)
        if calculate_entropy:
            pd = torch.softmax(lg_f, dim=-1)
            en = (torch.logsumexp(lg_f, dim=-1) - torch.sum(pd * lg_f, dim=-1)).to(hc.dtype)
        else:
            en = hc.new_zeros(hc.shape[0])
        return lp, en

    lps, ents = [], []
    n_tok = h_sel.shape[0]
    for start in range(0, n_tok, chunk_size):
        end = min(start + chunk_size, n_tok)
        hc = h_sel[start:end]
        ic = ids_sel[start:end]
        tc = temp_sel[start:end] if temp_sel is not None else None
        if use_ckpt:
            lp_c, en_c = ckpt.checkpoint(_chunk_fn, hc, ic, tc, use_reentrant=False)
        else:
            lp_c, en_c = _chunk_fn(hc, ic, tc)
        lps.append(lp_c)
        ents.append(en_c)

    if lps:
        sel_lp = torch.cat(lps, dim=0)
        sel_en = torch.cat(ents, dim=0)
    else:
        sel_lp = torch.zeros(0, device=input_ids.device, dtype=torch.float32)
        sel_en = hidden_states.new_zeros(0)

    log_probs = sel_lp.new_zeros(input_ids.shape).masked_scatter(mask, sel_lp)
    entropy = sel_en.new_zeros(input_ids.shape).masked_scatter(mask, sel_en)
    return log_probs, entropy


def _install_gemma4_chunked_softcap_head():
    from verl.models.transformers.dense_common import CausalLMOutputForPPO
    try:
        from transformers.models.gemma4.modeling_gemma4 import (
            Gemma4ForCausalLM,
            Gemma4ForConditionalGeneration,
        )
    except Exception:
        return

    for cls in (Gemma4ForConditionalGeneration, Gemma4ForCausalLM):
        if getattr(cls, '_layerevo_chunked_softcap_head', False):
            continue
        orig_forward = cls.forward

        @wraps(orig_forward)
        def _wrapped_forward(self, *args, _orig=orig_forward, **kwargs):
            ctx = _softcap_ctx.get()
            if ctx is None:
                return _orig(self, *args, **kwargs)
            call_kwargs = dict(kwargs)
            call_kwargs.pop('logits_to_keep', None)
            call_kwargs['return_dict'] = True
            outputs = self.model(*args, **call_kwargs)
            input_ids = call_kwargs.get('input_ids') if 'input_ids' in call_kwargs else args[0]
            log_probs, entropy = _chunked_softcap_response_head(
                self.lm_head,
                outputs.last_hidden_state,
                input_ids,
                ctx['prompts'],
                ctx['responses'],
                ctx['temperature'],
                ctx['softcap'],
                ctx['calculate_entropy'],
            )
            return CausalLMOutputForPPO(
                log_probs=log_probs,
                entropy=entropy,
                past_key_values=outputs.past_key_values,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
            )

        cls.forward = _wrapped_forward
        cls._layerevo_chunked_softcap_head = True


def install():
    from verl.utils import tensordict_utils as tu
    from verl.utils.experimental.torch_functional import FusedLinearForPPO
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    _install_gemma4_chunked_softcap_head()
    if getattr(FSDPEngineWithLMHead, '_layerevo_response_only_head', False):
        return
    from verl.utils.dataset.dataset_utils import DatasetPadMode

    engine_forward = FSDPEngineWithLMHead.forward_step
    engine_prepare_outputs = FSDPEngineWithLMHead.prepare_model_outputs
    head_forward = FusedLinearForPPO.forward

    @wraps(engine_forward)
    def forward_step(self, micro_batch, loss_function, forward_only):
        use_fused = tu.get_non_tensor_data(micro_batch, 'use_fused_kernels', False)
        distill_topk = tu.get_non_tensor_data(micro_batch, 'distillation_use_topk', False)
        distill_only = tu.get_non_tensor_data(micro_batch, 'distillation_only', False)
        sum_pi2 = tu.get_non_tensor_data(micro_batch, 'calculate_sum_pi_squared', False)
        pad_mode = tu.get_non_tensor_data(micro_batch, 'pad_mode', DatasetPadMode.NO_PADDING)

        enabled = (not self.use_remove_padding
                   and self.ulysses_sequence_parallel_size == 1
                   and use_fused
                   and not distill_topk)
        lengths = None
        if enabled:
            prompts, responses = micro_batch['prompts'], micro_batch['responses']
            if not prompts.is_nested or not responses.is_nested:
                raise ValueError('Response projection expects native jagged prompts and responses')
            lengths = (prompts.offsets().diff(), responses.offsets().diff())

        softcap_ctx = None
        if (not self.use_remove_padding
                and self.ulysses_sequence_parallel_size == 1
                and not use_fused
                and pad_mode == DatasetPadMode.NO_PADDING
                and not distill_topk
                and not distill_only
                and not sum_pi2):
            base_mod = self.module.get_base_model() if hasattr(self.module, 'get_base_model') else self.module
            cfg = getattr(base_mod, 'config', None) or getattr(self.module, 'config', None)
            text_cfg = cfg.get_text_config() if hasattr(cfg, 'get_text_config') else cfg
            softcap = getattr(text_cfg, 'final_logit_softcapping', None) if text_cfg is not None else None
            if softcap is not None and 'prompts' in micro_batch.keys() and 'responses' in micro_batch.keys():
                prompts, responses = micro_batch['prompts'], micro_batch['responses']
                if prompts.is_nested and responses.is_nested:
                    temp = micro_batch['temperature'] if 'temperature' in micro_batch.keys() else tu.get_non_tensor_data(micro_batch, 'temperature', 1.0)
                    softcap_ctx = {
                        'prompts': prompts.offsets().diff(),
                        'responses': responses.offsets().diff(),
                        'temperature': temp,
                        'softcap': float(softcap),
                        'calculate_entropy': bool(tu.get_non_tensor_data(micro_batch, 'calculate_entropy', False)),
                    }

        token = _response_lengths.set(lengths)
        sc_token = _softcap_ctx.set(softcap_ctx)
        try:
            return engine_forward(self, micro_batch, loss_function, forward_only)
        finally:
            _softcap_ctx.reset(sc_token)
            _response_lengths.reset(token)

    @wraps(engine_prepare_outputs)
    def prepare_model_outputs(self, output, output_args, micro_batch, logits_processor_func):
        use_fused = tu.get_non_tensor_data(micro_batch, 'use_fused_kernels', False)
        if not use_fused and getattr(output, 'log_probs', None) is not None and not self.use_remove_padding:
            calculate_entropy = tu.get_non_tensor_data(micro_batch, 'calculate_entropy', False)
            input_ids = micro_batch['input_ids']
            cu_seqlens = input_ids.offsets()
            seq_lengths = cu_seqlens.diff()
            arange = torch.arange(output.log_probs.shape[1], device=output.log_probs.device)
            mask = arange < seq_lengths.unsqueeze(1)
            model_output = {
                'log_probs': torch.nested.nested_tensor_from_jagged(output.log_probs[mask], cu_seqlens),
            }
            if calculate_entropy:
                model_output['entropy'] = torch.nested.nested_tensor_from_jagged(output.entropy[mask], cu_seqlens)
            return model_output
        return engine_prepare_outputs(self, output, output_args, micro_batch, logits_processor_func)

    @wraps(head_forward)
    def forward(self, hidden_states, vocab_weights, input_ids, temperature=1.):
        lengths = _response_lengths.get()
        if lengths is None:
            return head_forward(self, hidden_states, vocab_weights, input_ids, temperature)
        return response_projection(head_forward, self, hidden_states, vocab_weights,
                                   input_ids, temperature, lengths)

    FSDPEngineWithLMHead.forward_step = forward_step
    FSDPEngineWithLMHead.prepare_model_outputs = prepare_model_outputs
    FusedLinearForPPO.forward = forward
    FSDPEngineWithLMHead._layerevo_response_only_head = True
