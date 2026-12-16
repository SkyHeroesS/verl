# NVFP4 QAT

Last updated: 10/21/2026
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

For Megatron NVFP4 QAT, enable:

```yaml
actor_rollout_ref:
  actor:
    megatron:
      qat:
        enable: true
        mode: nvfp4
        cache_weight_quantization: true
```

Weights do not change while a mini-batch's microbatches accumulate gradients.
This option quantizes each local expert weight once during that schedule and
reuses its detached quantize-dequantize (QDQ) values for subsequent forwards,
including activation recomputation. Each use attaches a fresh straight-through
gradient to the current weight. Activation quantization and the running
activation-scale observer still execute on every forward.

The cache is shared by the schedule's virtual pipeline chunks and released on
normal or exceptional exit before an optimizer update. An expert's storage address, view geometry, dtype, device and
tensor version distinguish its entry from other experts using the same ModelOpt
quantizer. Tensor version checks do not replace this lifetime boundary:
distributed optimizers may update weights through `.data`.

The default is `false`. Cached values use the original weight dtype, usually
BF16, so allow approximately two extra bytes per cached local weight element.
They are not packed four-bit weights. Cache lookup does not change the QDQ
rules, GEMM precision, optimizer, or rollout format. Compiled and CUDA-graph
capture paths bypass the Python cache and retain QDQ in the graph.

Learner metrics prefixed with `qat_cache/` report lookups, hits, fills,
bypasses, clears, retained entries and bytes for each schedule. Intended eager
experiments should observe zero bypasses and one fill per cached weight.

Compare learner wall time and peak allocated memory with this option on and
off at the same microbatch count. Fewer QDQ calls do not by themselves establish
an end-to-end RL speedup; rollout, communication, and optimizer costs remain.

## Optional batched expert QDQ

Megatron NVFP4 QAT runs routed experts through `SequentialMLP`, which calls each expert's two
linears separately. Every call quantizes its input (and, on a weight-cache fill, its weight) with
compressed-tensors: about 80 small kernels and six host synchronizations per call. With a few
hundred tokens per expert the learner step is bound by these calls, not by arithmetic.

```yaml
actor_rollout_ref:
  actor:
    megatron:
      qat:
        enable: true
        mode: nvfp4
        batched_expert_qdq: true
```

With the flag on, each `SequentialMLP` quantizes the whole expert-sorted activation tensor with one
call per linear (fc1 input, then fc2 input). While a weight-cache scope is active
(`cache_weight_quantization`), it also fills that layer's cache with one batched call per linear.
With Megatron DDP `overlap_param_gather`, only activation QDQ is batched: each linear fills
its own weight cache after its parameter all-gather pre-hook has run.
The fast path requires ordinary fake quantization on all local experts. If a quantizer is
disabled, collecting calibration data, or applying a pre-scale or rotation, the whole layer
uses its original forward. Batching resumes automatically when the quantizers are restored.
Each expert keeps its own tensor-level global scale and the same running-minimum activation scale
(`_verl_input_global_scale`, which export reads); an expert without tokens keeps its scale; the
straight-through gradient is unchanged. The operations are those of the per-expert path with the
global scale broadcast per row, so results are bitwise identical. In deterministic mode the losses,
the gradient buffer after the first update and the parameters after two updates matched the
per-expert path exactly with 16 and 128 experts per rank and with full activation recomputation.

Scope: NVFP4 only, `SequentialMLP` experts whose MLP uses a gated SiLU without bias and without
`moe_apply_probs_on_input`, with `bias_activation_fusion` on or off (the fused case calls the same
`weighted_bias_swiglu_impl` kernel `MLP.forward` selects, so results stay identical). Any other
configuration raises at startup. The patch replaces `SequentialMLP.forward` on each module instance, bypasses the
experts' input quantizers only for the duration of that forward, and changes no parameter, buffer
or state-dict entry. `batched_expert_qdq` is independent of `cache_weight_quantization`: without the
cache only the activation QDQ is batched.

Learner step on one MI308X (2 Qwen3-30B-A3B-shaped MoE layers, 4 microbatches, weight cache on,
`OMP_NUM_THREADS=4`; milliseconds, median of three repeats):

| local experts | tokens / microbatch | recompute | no QAT | per-expert QDQ | batched | speedup |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 16 | 4096 | none | 258 | 616 | 378 | 1.6x |
| 128 | 4096 | none | 684 | 3433 | 1079 | 3.2x |
| 16 | 16384 | none | 880 | 1312 | 1198 | 1.1x |
| 128 | 16384 | none | 1129 | 3688 | 1628 | 2.3x |
| 16 | 4096 | full | 334 | 977 | 536 | 1.8x |
| 128 | 16384 | full | 1513 | 6292 | 2401 | 2.6x |

The gain is largest when each expert sees few tokens (256 to 2048 here) and nearly vanishes at
thousands of tokens per expert (16 experts, 16384 tokens: 8192 per expert), where the unfused QDQ is
memory-bandwidth bound rather than call-bound. These are learner-step times of a synthetic layer
stack, not an end-to-end RL speedup.

When timing this, keep `OMP_NUM_THREADS` small. With PyTorch's default thread count on a shared
many-core node the CPU-bound per-expert baseline ran 1.5 to 2.8 times slower and inflated these
speedups to 1.5x to 4.5x.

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
