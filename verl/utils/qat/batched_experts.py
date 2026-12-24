# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Batch NVFP4 QDQ across Megatron SequentialMLP experts without sharing their scales."""

import types

import torch
import torch.nn.functional as F
from megatron.core.transformer.mlp import MLP, apply_module

from verl.utils.device import get_torch_device
from verl.utils.qat import modelopt as qat


def _gparam_from_amax(amax: torch.Tensor) -> torch.Tensor:
    """Vectorize generate_gparam(-amax, amax), which reshapes its result to a single element."""
    from compressed_tensors.quantization.quant_args import FP4_E2M1_DATA, FP8_E4M3_DATA

    scale = FP8_E4M3_DATA.max * FP4_E2M1_DATA.max / amax.clamp_min(torch.finfo(amax.dtype).tiny)
    return torch.nan_to_num(scale, nan=1.0, posinf=1.0, neginf=1.0)


def _segment_ids(counts: list[int], device: torch.device) -> torch.Tensor:
    """Map each sorted row to its expert, reusing the mapping for both linears."""
    return torch.repeat_interleave(
        torch.arange(len(counts), device=device), torch.tensor(counts, device=device), output_size=sum(counts)
    )


def batched_nvfp4_input_qdq(
    x2d: torch.Tensor,
    counts: list[int],
    ids: torch.Tensor,
    quantizers,
) -> torch.Tensor:
    """Apply per-expert running scales to sorted rows. Empty experts keep their observers."""
    if x2d.numel() == 0:
        return x2d
    x2d = x2d.contiguous()
    with torch.no_grad():
        row_amax = x2d.abs().amax(dim=-1).float()
        segment_amax = row_amax.new_zeros(len(counts))
        segment_amax.scatter_reduce_(0, ids, row_amax, reduce="amax")
        current = _gparam_from_amax(segment_amax)
        previous = [getattr(q, "_verl_input_global_scale", None) for q in quantizers]
        if any(scale is not None for scale in previous):
            # Observer tensors are not buffers and may still be on the pre-offload device.
            prior = torch.cat(
                [
                    scale.to(current.device).reshape(1) if count and scale is not None else current[i : i + 1]
                    for i, (count, scale) in enumerate(zip(counts, previous, strict=True))
                ]
            )
            current = torch.minimum(prior, current)
    output = qat._Nvfp4FakeQuant.apply(x2d, current[ids].unsqueeze(-1))
    for index, (count, quantizer) in enumerate(zip(counts, quantizers, strict=True)):
        if count:
            quantizer._verl_input_global_scale = current[index : index + 1]
    return output


def batched_nvfp4_weight_qdq(weights) -> torch.Tensor:
    """Fake-quantize ``E`` equally shaped expert matrices with one call; returns ``[E, N, K]``."""
    stack = torch.stack(weights)
    amax = stack.detach().abs().amax(dim=(1, 2)).float()
    gs_row = _gparam_from_amax(amax).repeat_interleave(stack.shape[1])
    return qat._Nvfp4FakeQuant.apply(stack, gs_row.unsqueeze(-1))


def prefill_nvfp4_weight_caches(experts) -> None:
    """Quantize only missing weights, once per linear, inside an eager cache scope."""
    if torch.compiler.is_compiling() or torch.is_inference_mode_enabled():
        return
    first = experts[0].linear_fc1
    if not isinstance(first.weight_quantizer._quantizer_cache, qat._NVFP4WeightCache):
        return
    if first.weight.is_cuda and get_torch_device().is_current_stream_capturing():
        return
    for name in ("linear_fc1", "linear_fc2"):
        missing = []
        for expert in experts:
            linear = getattr(expert, name)
            cache = linear.weight_quantizer._quantizer_cache
            if not isinstance(cache, qat._NVFP4WeightCache):
                return
            weight = linear.weight
            if weight.is_inference() or not weight.is_contiguous():
                # ModelOpt materializes non-contiguous views before calling the backend.
                continue
            key = cache.key_of(weight)
            if cache.needs_fill(key, weight) and cache.owns_storage(weight):
                missing.append((cache, key, weight))
        if not missing:
            continue
        with torch.no_grad():
            quantized = batched_nvfp4_weight_qdq([weight for _, _, weight in missing])
        for (cache, key, weight), result in zip(missing, quantized.unbind(), strict=True):
            cache.prefill(key, weight, result)


def _fc1_activation(mlp, hidden: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
    """``MLP.forward`` up to linear_fc2 for gated SiLU with a per-token scale (fused or unfused)."""
    config = mlp.config
    intermediate, bias = apply_module(mlp.linear_fc1)(hidden)
    if config.bias_activation_fusion:
        # The kernel MLP.forward selects for gated SiLU with a per-token scale; it handles the dtype itself.
        from megatron.core.fusions.fused_bias_swiglu import weighted_bias_swiglu_impl

        return weighted_bias_swiglu_impl(
            intermediate, bias, probs.unsqueeze(-1), config.activation_func_fp8_input_store
        )
    if bias is not None:
        intermediate = intermediate + bias
    x_glu, x_linear = torch.chunk(intermediate, 2, dim=-1)
    intermediate = config.activation_func(x_glu) * (x_linear + config.glu_linear_offset)
    return (intermediate * probs.unsqueeze(-1)).to(intermediate.dtype)


def batched_experts_forward(module, permuted_local_hidden_states, tokens_per_expert, permuted_probs, batch_weights):
    """``SequentialMLP.forward`` with batched NVFP4 input (and optionally weight) QDQ."""
    experts = module.local_experts
    counts = tokens_per_expert.tolist()
    ids = _segment_ids(counts, permuted_local_hidden_states.device)
    fc1_quantizers = [expert.linear_fc1.input_quantizer for expert in experts]
    fc2_quantizers = [expert.linear_fc2.input_quantizer for expert in experts]
    quantizers = fc1_quantizers + fc2_quantizers
    # ModelOpt also records _input_dtype in checkpoint metadata on its disabled path.
    states = [(q._disabled, q._input_dtype) for q in quantizers]
    try:
        for quantizer in quantizers:
            quantizer._disabled = True  # Each input has already been quantized when it reaches the linear.
        if batch_weights:
            prefill_nvfp4_weight_caches(experts)
        x_q = batched_nvfp4_input_qdq(permuted_local_hidden_states, counts, ids, fc1_quantizers)
        probs_list = torch.split(permuted_probs, counts)
        intermediates = [
            _fc1_activation(expert, tokens, probs)
            for expert, tokens, probs in zip(experts, torch.split(x_q, counts), probs_list, strict=True)
        ]
        z_q = batched_nvfp4_input_qdq(torch.cat(intermediates, dim=0), counts, ids, fc2_quantizers)
        outputs = []
        for expert, z in zip(experts, torch.split(z_q, counts), strict=True):
            output, output_bias = apply_module(expert.linear_fc2)(z)
            assert output_bias is None, "batched experts do not support expert bias"
            outputs.append(output)
        return torch.cat(outputs, dim=0), None
    finally:
        for quantizer, state in zip(quantizers, states, strict=True):
            quantizer._disabled, quantizer._input_dtype = state


def _batched_sequential_forward(self, permuted_local_hidden_states, tokens_per_expert, permuted_probs):
    # ModelOpt may change individual quantizers after installation. Decide for the
    # entire layer before disabling any quantizers, observing scales or prefilling.
    if not all(_is_nvfp4_expert(expert) for expert in self.local_experts):
        original = self._verl_original_forward
        if original is None:
            original = type(self).forward.__get__(self)
        return original(permuted_local_hidden_states, tokens_per_expert, permuted_probs)
    return batched_experts_forward(
        self,
        permuted_local_hidden_states,
        tokens_per_expert,
        permuted_probs,
        batch_weights=self._verl_batch_expert_weights,
    )


def _unsupported_reasons(module) -> list[str]:
    """Why ``module`` cannot use the batched path (empty list when it can)."""
    config = module.config
    reasons = []
    if module.num_local_experts <= 1:
        reasons.append("num_local_experts <= 1")
    for flag in ("use_te_activation_func", "add_bias_linear", "moe_apply_probs_on_input"):
        if getattr(config, flag, False):
            reasons.append(f"config.{flag}=True")
    if config.activation_func is not F.silu:
        reasons.append("non-SiLU activation")
    for flag in ("fp8", "fp4"):
        if getattr(config, flag, None):
            reasons.append(f"config.{flag} is set")
    if not getattr(config, "gated_linear_unit", False):
        reasons.append("config.gated_linear_unit=False")
    if getattr(config, "activation_func_clamp_value", None) is not None:
        reasons.append("config.activation_func_clamp_value is set")
    return reasons


def _can_batch(quantizer, backend: str) -> bool:
    """Only bypass ModelOpt's plain fake-quant path, never calibration or transforms."""
    return (
        getattr(quantizer, "backend", None) == backend
        and quantizer.is_enabled
        and getattr(quantizer, "_if_quant", False)
        and not getattr(quantizer, "_if_calib", True)
        and quantizer.fake_quant
        and not quantizer.is_static_block_quant
        and quantizer.pre_quant_scale is None
        and not quantizer.rotate_is_enabled
    )


def _is_nvfp4_expert(expert) -> bool:
    """Both expert linears must currently be running ordinary NVFP4 QDQ."""
    # Calling the linears directly must not skip a custom expert forward or output hook.
    # DDP installs pre-hooks even on parameterless parents; the linear pre-hooks still run.
    if getattr(expert.forward, "__func__", None) is not MLP.forward or expert._forward_hooks:
        return False
    for name in ("linear_fc1", "linear_fc2"):
        linear = getattr(expert, name, None)
        if not _can_batch(getattr(linear, "input_quantizer", None), qat._NVFP4_INPUT_BACKEND):
            return False
        if not _can_batch(getattr(linear, "weight_quantizer", None), qat._NVFP4_WEIGHT_BACKEND):
            return False
    return True


def enable_batched_expert_qdq(model, *, batch_weights: bool = True) -> int:
    """Switch NVFP4-quantized ``SequentialMLP`` modules of ``model`` to the batched path.

    ``model`` is a module or a list of module chunks. Returns the number of patched modules.
    Modules whose experts are not NVFP4-quantized are left alone; a quantized module with an
    unsupported configuration raises ``NotImplementedError``. Idempotent. The patch is an
    instance-level ``forward`` (a bound method, so ``copy.deepcopy`` stays consistent) and does
    not change any parameter, buffer, quantizer flag or state-dict entry outside the forward.
    """
    from megatron.core.transformer.moe.experts import SequentialMLP

    chunks = model if isinstance(model, list) else [model]
    targets = []
    for chunk in chunks:
        # Megatron DDP waits for each parameter bucket in the owning Linear's
        # forward pre-hook. Reading all experts here would precede those waits;
        # a later all-gather into the flat buffer need not bump weight._version.
        # Consult the instantiated wrappers, not just user-supplied overrides.
        overlap = any(
            getattr(getattr(wrapper, "ddp_config", None), "overlap_param_gather", False) for wrapper in chunk.modules()
        )
        for module in chunk.modules():
            if not isinstance(module, SequentialMLP) or not all(_is_nvfp4_expert(e) for e in module.local_experts):
                continue
            reasons = _unsupported_reasons(module)
            if reasons:
                raise NotImplementedError(
                    "batched_expert_qdq is not supported for this SequentialMLP: " + ", ".join(reasons)
                )
            targets.append((module, batch_weights and not overlap))

    # Validate all chunks before replacing any forward.
    for module, prefill in targets:
        if "_verl_original_forward" not in module.__dict__:
            module._verl_original_forward = module.__dict__.get("forward")
        module._verl_batch_expert_weights = prefill
        module.forward = types.MethodType(_batched_sequential_forward, module)
    return len(targets)


def disable_batched_expert_qdq(model) -> int:
    """Undo :func:`enable_batched_expert_qdq`; returns the number of restored modules."""
    chunks = model if isinstance(model, list) else [model]
    restored = 0
    for chunk in chunks:
        for module in chunk.modules():
            if "_verl_batch_expert_weights" in module.__dict__:  # only modules this file patched
                original = module.__dict__.pop("_verl_original_forward")
                if original is None:
                    module.__dict__.pop("forward", None)
                else:
                    module.forward = original
                del module.__dict__["_verl_batch_expert_weights"]
                restored += 1
    return restored
