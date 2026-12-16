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

"""Batched NVFP4 QDQ for Megatron ``SequentialMLP`` experts.

The per-expert QAT path runs one activation QDQ for each expert linear on every forward
(fc1 input and fc2 input) and one weight QDQ per expert linear on every weight-cache fill.
A single QDQ call is about 80 small kernels and six host synchronizations, so with a few
hundred tokens per expert the step is bound by call latency, not by arithmetic.

This module computes the same numbers with one call per layer and linear. Each expert keeps
its own tensor-level global scale and the same running-minimum input scale
(``quantizer._verl_input_global_scale``); only the batching changes. The operations are the
ones compressed-tensors applies in :func:`verl.utils.qat.modelopt._nvfp4_weight_qdq` and
:func:`verl.utils.qat.modelopt._nvfp4_input_backend`, with the global scale broadcast per
row, so results are bit-identical to the per-expert loop.

Scope: NVFP4 QAT on ``SequentialMLP`` experts whose ``MLP`` uses a gated SiLU without bias, with
or without ``bias_activation_fusion`` (the fused case calls the same ``weighted_bias_swiglu_impl``
kernel ``MLP.forward`` selects, so results stay identical). Batched weight QDQ applies while a
weight-cache scope is active (``cache_weight_quantization``); without a cache the weight path stays
per expert. Unsupported configurations raise instead of silently falling back.
"""

import logging
import types

import torch
import torch.nn.functional as F

from verl.utils.device import get_torch_device
from verl.utils.qat import modelopt as qat

logger = logging.getLogger(__name__)

_GROUP_SIZE = 16
_NVFP4_ARGS = None
_INF: dict = {}
_APPLY_MODULE = None


def _nvfp4_args():
    """The ``QuantizationArgs`` that ``_Nvfp4FakeQuant`` rebuilds on every call, built once."""
    global _NVFP4_ARGS
    if _NVFP4_ARGS is None:
        from compressed_tensors.quantization import QuantizationArgs

        _NVFP4_ARGS = QuantizationArgs(
            num_bits=4,
            type="float",
            symmetric=True,
            group_size=_GROUP_SIZE,
            strategy="tensor_group",
            dynamic=False,
            scale_dtype="torch.float8_e4m3fn",
        )
    return _NVFP4_ARGS


def _gparam_from_amax(amax: torch.Tensor) -> torch.Tensor:
    """Vector form of ``generate_gparam(-amax, amax)``: the same operations, elementwise."""
    from compressed_tensors.quantization.quant_args import FP4_E2M1_DATA, FP8_E4M3_DATA

    min_vals = torch.min(-amax, torch.zeros_like(amax))
    max_vals = torch.max(amax, torch.zeros_like(amax))
    max_val_pos = torch.max(torch.abs(min_vals), torch.abs(max_vals))
    max_val_pos = torch.clamp(max_val_pos, min=torch.finfo(max_val_pos.dtype).tiny)
    global_scale = FP8_E4M3_DATA.max * FP4_E2M1_DATA.max / max_val_pos
    global_scale = torch.nan_to_num(global_scale, nan=1.0, posinf=1.0, neginf=1.0)
    return global_scale.to(torch.float32)


def _fake_quant_rows(x2d: torch.Tensor, gs_row: torch.Tensor) -> torch.Tensor:
    """NVFP4 QDQ of ``x2d`` [R, K]; row r uses the global scale ``gs_row[r]``."""
    from compressed_tensors.quantization.lifecycle.forward import fake_quantize
    from compressed_tensors.quantization.utils import calculate_qparams

    args = _nvfp4_args()
    groups = x2d.unflatten(-1, (-1, _GROUP_SIZE))
    min_vals, max_vals = groups.amin(dim=-1), groups.amax(dim=-1)
    scale, zero_point = calculate_qparams(min_vals.float(), max_vals.float(), args, global_scale=gs_row.unsqueeze(-1))
    return fake_quantize(x2d, scale, zero_point, args, global_scale=gs_row.view(-1, 1, 1)).to(x2d.dtype)


class _BatchedNvfp4FakeQuant(torch.autograd.Function):
    """Per-row-scale NVFP4 QDQ with the straight-through gradient of ``_Nvfp4FakeQuant``."""

    @staticmethod
    def forward(ctx, x2d: torch.Tensor, gs_row: torch.Tensor) -> torch.Tensor:
        return _fake_quant_rows(x2d, gs_row)

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def _segment_ids(counts: list[int], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-expert row counts and the expert id of every row (no host sync: the total is known)."""
    counts_t = torch.tensor(counts, device=device)
    ids = torch.repeat_interleave(torch.arange(len(counts), device=device), counts_t, output_size=int(sum(counts)))
    return counts_t, ids


def _inf(device: torch.device) -> torch.Tensor:
    if device not in _INF:
        _INF[device] = torch.full((1,), float("inf"), device=device, dtype=torch.float32)
    return _INF[device]


def batched_nvfp4_input_qdq(
    x2d: torch.Tensor,
    counts: list[int],
    counts_t: torch.Tensor,
    ids: torch.Tensor,
    quantizers,
) -> torch.Tensor:
    """Fake-quantize expert-sorted rows with one call.

    ``x2d`` holds the rows of expert 0, then expert 1, and so on (``counts`` rows each).
    Row amax is taken before upcasting, which is exact (``abs`` and ``max`` commute with the
    widening cast). Each expert's running global scale lives on its own quantizer, as in
    :func:`verl.utils.qat.modelopt._nvfp4_input_backend`; an expert without rows keeps its scale.
    """
    device = x2d.device
    x2d = x2d.contiguous()
    previous_scales = [getattr(quantizer, "_verl_input_global_scale", None) for quantizer in quantizers]
    previous = torch.cat([scale.reshape(1) if scale is not None else _inf(device) for scale in previous_scales])
    with torch.no_grad():
        row_amax = x2d.detach().abs().amax(dim=-1).float()
        segment_amax = torch.zeros(len(counts), device=device, dtype=torch.float32)
        segment_amax.scatter_reduce_(0, ids, row_amax, reduce="amax", include_self=True)
        current = _gparam_from_amax(segment_amax)
        current = torch.where(counts_t > 0, torch.minimum(previous, current), previous)
        gs_row = current[ids]
    output = _BatchedNvfp4FakeQuant.apply(x2d, gs_row)
    for index, quantizer in enumerate(quantizers):
        if counts[index] > 0:
            quantizer._verl_input_global_scale = current[index : index + 1]
    return output


def batched_nvfp4_weight_qdq(weights) -> torch.Tensor:
    """Fake-quantize ``E`` equally shaped expert matrices with one call; returns ``[E, N, K]``."""
    stack = torch.stack(list(weights))
    experts, rows, cols = stack.shape
    amax = stack.detach().abs().amax(dim=(1, 2)).float()
    gs_row = _gparam_from_amax(amax).repeat_interleave(rows)
    return _fake_quant_rows(stack.reshape(experts * rows, cols), gs_row).reshape(experts, rows, cols)


def prefill_nvfp4_weight_caches(experts) -> None:
    """Fill every local expert's active weight cache with one batched QDQ per linear.

    Entries have the same key and value layout as ``_NVFP4WeightCache.quantize`` writes, and
    the per-expert lookups that follow are counted as the fills they replace (see
    ``_NVFP4WeightCache.prefill``), so cache telemetry does not depend on this path. Entries
    that are already current are kept. Nothing is done outside a cache scope, in inference mode, under
    ``torch.compile`` or while a CUDA graph is captured: the per-expert path bypasses the cache
    in those cases.
    """
    if torch.compiler.is_compiling() or torch.is_inference_mode_enabled():
        return
    for name in ("linear_fc1", "linear_fc2"):
        modules = [getattr(expert, name) for expert in experts]
        caches = [module.weight_quantizer._quantizer_cache for module in modules]
        if not all(isinstance(cache, qat._NVFP4WeightCache) for cache in caches):
            return
        weights = [module.weight for module in modules]
        if weights[0].is_inference() or (weights[0].is_cuda and get_torch_device().is_current_stream_capturing()):
            return
        keys = [cache.key_of(weight) for cache, weight in zip(caches, weights, strict=True)]
        missing = [
            index
            for index, (cache, key, weight) in enumerate(zip(caches, keys, weights, strict=True))
            if cache.needs_fill(key, weight)
        ]
        if not missing:
            continue
        with torch.no_grad():
            quantized = batched_nvfp4_weight_qdq([weights[i] for i in missing])
        for position, index in enumerate(missing):
            caches[index].prefill(keys[index], weights[index], quantized[position])


def _apply_module(module):
    global _APPLY_MODULE
    if _APPLY_MODULE is None:
        from megatron.core.transformer import mlp as mlp_module

        _APPLY_MODULE = mlp_module.apply_module
    return _APPLY_MODULE(module)


def _fc1_activation(mlp, hidden: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
    """``MLP.forward`` up to linear_fc2 for gated SiLU with a per-token scale (fused or unfused)."""
    config = mlp.config
    intermediate, bias = _apply_module(mlp.linear_fc1)(hidden)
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
    original_dtype = intermediate.dtype
    intermediate = intermediate * probs.unsqueeze(-1)
    return intermediate.to(original_dtype)


def batched_experts_forward(module, permuted_local_hidden_states, tokens_per_expert, permuted_probs, batch_weights):
    """``SequentialMLP.forward`` with batched NVFP4 input (and optionally weight) QDQ."""
    experts = module.local_experts
    counts = tokens_per_expert.tolist()
    device = permuted_local_hidden_states.device
    quantizers = [linear.input_quantizer for expert in experts for linear in (expert.linear_fc1, expert.linear_fc2)]
    flags = [quantizer._disabled for quantizer in quantizers]
    for quantizer in quantizers:  # the per-expert input QDQ must not run again; restored on exit
        quantizer._disabled = True
    try:
        if batch_weights:
            prefill_nvfp4_weight_caches(experts)
        counts_t, ids = _segment_ids(counts, device)
        fc1_quantizers = [expert.linear_fc1.input_quantizer for expert in experts]
        fc2_quantizers = [expert.linear_fc2.input_quantizer for expert in experts]
        x_q = batched_nvfp4_input_qdq(permuted_local_hidden_states, counts, counts_t, ids, fc1_quantizers)
        probs_list = torch.split(permuted_probs, counts)
        intermediates = [
            _fc1_activation(expert, tokens, probs)
            for expert, tokens, probs in zip(experts, torch.split(x_q, counts), probs_list, strict=True)
        ]
        z_q = batched_nvfp4_input_qdq(torch.cat(intermediates, dim=0), counts, counts_t, ids, fc2_quantizers)
        outputs = []
        for expert, z in zip(experts, torch.split(z_q, counts), strict=True):
            output, output_bias = _apply_module(expert.linear_fc2)(z)
            assert output_bias is None, "batched experts do not support expert bias"
            outputs.append(output)
        return torch.cat(outputs, dim=0), None
    finally:
        for quantizer, flag in zip(quantizers, flags, strict=True):
            quantizer._disabled = flag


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
    if getattr(config, "bias_activation_fusion", False) and config.activation_func is not F.silu:
        reasons.append("config.bias_activation_fusion=True with a non-SiLU activation")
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
    patched = 0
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
            if "_verl_original_forward" not in module.__dict__:
                module._verl_original_forward = module.__dict__.get("forward")
            module._verl_batch_expert_weights = batch_weights and not overlap
            module.forward = types.MethodType(_batched_sequential_forward, module)
            patched += 1
    return patched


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
