# NVFP4 QAT

Last updated: 12/23/2026

verl supports NVFP4 as **W4A4 routed experts** on Blackwell:

- trainer: Megatron + ModelOpt QAT
- rollout: vLLM compressed-tensors
- kernel: FlashInfer CUTLASS
- dense linear layers: BF16 or MXFP8; NVFP4 linear is not supported

W4A16, FSDP NVFP4 and non-CUTLASS NVFP4 backends are not supported by this
path.

## Configuration

```yaml
actor_rollout_ref:
  actor:
    megatron:
      qat:
        enable: true
        mode: nvfp4
        cache_weight_quantization: false
        batched_expert_qdq: false
  rollout:
    quantization:
      linear: null
      moe: NVFP4
```

The weight uses E2M1 values in groups of 16, FP8 E4M3 local scales and one
tensor-level global divisor. Activations use the same NVFP4 hierarchy with
dynamic group scales. Before ModelOpt observes an activation, verl exports the
neutral tensor divisor `1.0`; subsequent syncs use the running QAT value.

ModelOpt fake quantization and compressed-tensors export share the same QDQ
implementation. The exporter also aligns gate/up global scales, as required by
vLLM's fused MoE loader.

## Optional weight QDQ cache

Set `cache_weight_quantization: true` to reuse each expert weight's
quantize-dequantize (QDQ) result across microbatches and recomputation in one
Megatron schedule. Each use preserves the straight-through gradient. Activation
QDQ and its observer still run on every forward. The cache is released on exit,
including on errors, before the optimizer updates weights.

Budget two extra bytes per cached BF16 element, not packed FP4 storage.
Compilation, CUDA graph capture, inference mode and temporary copies of
non-contiguous weights bypass the cache.

`qat_cache/*` is sampled before cleanup on the output ranks (last pipeline
stage, TP and CP rank zero). Across data-parallel ranks, counts (`lookups`,
`hits`, `fills`, `bypasses`) are averaged; retained `entries` and `bytes` use
the maximum. SFT logs these scalars directly; PPO averages them across
mini-batches. These are not whole-model totals.

## Optional batched expert QDQ

Set `batched_expert_qdq: true` to batch activation QDQ across local experts
once per linear, without batching the GEMMs. Each expert keeps its own scales;
empty experts do not update their observers. With the weight cache enabled,
cache fills are also batched unless DDP overlaps parameter gathering. In that
case each linear reads its weights only after its gather hook runs.

This requires a fully NVFP4-quantized `SequentialMLP` with multiple local
experts, bias-free gated SiLU (fused or unfused) and `moe_apply_probs_on_input`
disabled. Unmatched layers are skipped; unsupported configurations on matched
layers raise at setup. If a quantizer is disabled, calibrating or applying a
transform, the layer uses its original forward until ordinary QDQ resumes.
Custom expert forwards and expert output hooks also prevent batching. The
batched path calls the linears directly, so leave it disabled if your model
depends on custom pre-hooks or backward hooks on the enclosing expert MLP.

## Validation

Use CUDA Graph mode; eager-mode results are not representative:

```bash
.venv-vllm/bin/python scripts/rollout_logprob_diff.py \
  --model-path /mnt/efs/model/Qwen/Qwen3.5-35B-A3B --ep 8 \
  --quant-moe NVFP4 --qat-mode nvfp4 \
  '+actor_rollout_ref.rollout.engine_kwargs.vllm.enable_flashinfer_autotune=false'
```

On Qwen3.5-35B-A3B with EP=8, CUDA Graph and no R3, the final validation
measured `k3_kl=0.25778` without QAT and `k3_kl=0.32112` with NVFP4 QAT
(Pearson correlation `0.991763` and `0.981248`, respectively). FlashInfer's
fused finalize is nondeterministic; repeated results ranged from `0.219–0.258`
and `0.263–0.380`. A synthetic single-expert CUTLASS comparison confirmed that
the exported weights and activation QDQ use the expected NVFP4 format, but the
fused kernel still differed from dequantize-then-BF16 matmul by mean absolute
`0.0084` per MoE layer (correlation `0.99855`). This validates the refit
lifecycle and kernel execution, but not numerical acceptance: the accumulated
model-level mismatch remains too large for training.
