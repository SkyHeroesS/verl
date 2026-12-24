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

"""Batched NVFP4 expert QDQ must reproduce the per-expert loop bit for bit."""

import copy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("compressed_tensors")
pytest.importorskip("modelopt")
pytest.importorskip("megatron.core")

# Hide an unusable optional FlashAttention-4 package before ModelOpt imports Megatron.
# isort: off
import verl.models.mcore  # noqa: F401
from megatron.core.transformer.mlp import MLP
from megatron.core.transformer.moe.experts import SequentialMLP
from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.nn import TensorQuantizer
from verl.utils.qat import batched_experts as batched
from verl.utils.qat import modelopt as qat
# isort: on

HIDDEN = 64
FFN = 32


def _generator(seed=0):
    return torch.Generator().manual_seed(seed)


def _expert_sorted_rows(counts, width, generator):
    """Rows with a different magnitude per expert and one outlier each, in expert order."""
    scales = torch.logspace(-1.5, 1.0, len(counts))[torch.randperm(len(counts), generator=generator)]
    chunks = []
    for count, scale in zip(counts, scales, strict=True):
        if count == 0:
            continue
        chunk = torch.randn(count, width, generator=generator) * scale
        chunk[0, 0] *= 40
        chunks.append(chunk)
    return torch.cat(chunks).to(torch.bfloat16) if chunks else torch.empty(0, width, dtype=torch.bfloat16)


def _per_expert_input_qdq(rows, counts, quantizers):
    outputs = []
    for quantizer, chunk in zip(quantizers, torch.split(rows, counts), strict=True):
        if chunk.shape[0]:  # the production quantizer returns an empty input untouched
            chunk = qat._nvfp4_input_backend(chunk, quantizer)
        outputs.append(chunk)
    return torch.cat(outputs)


def _batched_input_qdq(rows, counts, quantizers):
    return batched.batched_nvfp4_input_qdq(rows, counts, batched._segment_ids(counts, rows.device), quantizers)


@pytest.mark.parametrize("width", [HIDDEN, FFN])
def test_batched_input_qdq_is_bitwise_equal_to_the_per_expert_loop(width):
    generator = _generator(1)
    counts = [7, 33, 1, 20]
    reference_quantizers = [SimpleNamespace() for _ in counts]
    batched_quantizers = [SimpleNamespace() for _ in counts]
    base = _expert_sorted_rows(counts, width, generator)
    for step_scale in (1.0, 0.4, 2.5):  # later steps exercise the running-minimum global scale
        rows = (base.float() * step_scale).to(torch.bfloat16)
        expected = _per_expert_input_qdq(rows, counts, reference_quantizers)
        actual = _batched_input_qdq(rows, counts, batched_quantizers)
        assert torch.equal(actual, expected)
        for reference, candidate in zip(reference_quantizers, batched_quantizers, strict=True):
            assert torch.equal(reference._verl_input_global_scale, candidate._verl_input_global_scale)


def test_batched_input_qdq_leaves_experts_without_rows_untouched():
    reference = [SimpleNamespace() for _ in range(4)]
    candidate = [SimpleNamespace() for _ in range(4)]
    for counts in ([12, 0, 9, 0], [0, 0, 0, 0], [3, 5, 0, 4]):
        rows = _expert_sorted_rows(counts, HIDDEN, _generator(2))
        assert torch.equal(_batched_input_qdq(rows, counts, candidate), _per_expert_input_qdq(rows, counts, reference))
        for actual, expected in zip(candidate, reference, strict=True):
            torch.testing.assert_close(
                getattr(actual, "_verl_input_global_scale", None),
                getattr(expected, "_verl_input_global_scale", None),
                rtol=0,
                atol=0,
            )


def test_batched_input_qdq_moves_only_active_observers():
    # Simulate an offloaded observer without requiring an accelerator.
    previous = torch.tensor([0.5])
    active = SimpleNamespace(_verl_input_global_scale=SimpleNamespace(to=lambda device: previous.to(device)))
    inactive = SimpleNamespace(_verl_input_global_scale=torch.empty(1, device="meta"))
    rows = torch.ones(2, HIDDEN)
    expected = qat._nvfp4_input_backend(rows, SimpleNamespace(_verl_input_global_scale=previous))
    assert torch.equal(_batched_input_qdq(rows, [2, 0], [active, inactive]), expected)
    assert torch.equal(active._verl_input_global_scale, previous)
    assert inactive._verl_input_global_scale.is_meta


def test_batched_input_qdq_uses_the_straight_through_gradient():
    counts = [5, 6]
    rows = _expert_sorted_rows(counts, HIDDEN, _generator(3)).requires_grad_(True)
    output = _batched_input_qdq(rows, counts, [SimpleNamespace() for _ in counts])
    weights = torch.randn(output.shape, generator=_generator(4)).to(torch.bfloat16)
    (output * weights).sum().backward()
    assert torch.equal(rows.grad, weights)


def test_batched_weight_qdq_is_bitwise_equal_to_the_per_expert_loop():
    generator = _generator(5)
    weights = [(torch.randn(FFN, HIDDEN, generator=generator) * scale).to(torch.bfloat16) for scale in (0.05, 0.4, 3.0)]
    expected = torch.stack([qat._nvfp4_weight_qdq(weight) for weight in weights])
    assert torch.equal(batched.batched_nvfp4_weight_qdq(weights), expected)


def _only_entry(cache):
    (entry,) = cache.entries.values()
    return entry[2]


def test_prefill_fills_every_cache_and_the_next_lookup_counts_as_its_fill():
    experts = _LocalExperts(3, seed=6, cache=True).local_experts
    batched.prefill_nvfp4_weight_caches(experts)

    for expert in experts:
        for linear in (expert.linear_fc1, expert.linear_fc2):
            cache = linear.weight_quantizer._quantizer_cache
            assert len(cache.entries) == 1
            assert (cache.lookups, cache.fills, cache.hits) == (0, 0, 0)  # nothing was looked up yet
            with torch.no_grad():
                expected = qat._nvfp4_weight_qdq(linear.weight)
            assert torch.equal(cache.quantize(linear.weight), expected)
            assert (cache.lookups, cache.fills, cache.hits) == (1, 1, 0)  # the pre-pass computed this fill
            assert torch.equal(cache.quantize(linear.weight), expected)
            assert (cache.lookups, cache.fills, cache.hits) == (2, 1, 1)
            snapshot = cache.snapshot()
            assert snapshot["lookups"] == snapshot["fills"] + snapshot["hits"] + snapshot["bypasses"]

    batched.prefill_nvfp4_weight_caches(experts)  # nothing missing: nothing is left to count as a fill
    assert all(not e.linear_fc1.weight_quantizer._quantizer_cache.prefilled for e in experts)


def test_prefill_recomputes_an_entry_whose_weight_changed():
    experts = _LocalExperts(2, seed=7, cache=True).local_experts
    batched.prefill_nvfp4_weight_caches(experts)
    changed, untouched = (e.linear_fc1.weight_quantizer._quantizer_cache for e in experts)
    old_changed, old_untouched = _only_entry(changed), _only_entry(untouched)
    with torch.no_grad():
        experts[0].linear_fc1.weight.mul_(2.5)  # bumps the version counter
        fresh = qat._nvfp4_weight_qdq(experts[0].linear_fc1.weight)
    assert not torch.equal(fresh, old_changed)

    batched.prefill_nvfp4_weight_caches(experts)

    assert torch.equal(_only_entry(changed), fresh)
    assert _only_entry(changed) is not old_changed
    assert _only_entry(untouched) is old_untouched  # untouched weight: nothing recomputed


def test_a_prefilled_entry_that_goes_stale_before_its_lookup_is_counted_once():
    experts = _LocalExperts(2, seed=9, cache=True).local_experts
    batched.prefill_nvfp4_weight_caches(experts)
    linear = experts[0].linear_fc1
    cache = linear.weight_quantizer._quantizer_cache
    with torch.no_grad():
        linear.weight.mul_(2)  # the prefilled value is stale now, so the lookup recomputes it
        expected = qat._nvfp4_weight_qdq(linear.weight)
    assert torch.equal(cache.quantize(linear.weight), expected)
    assert (cache.lookups, cache.fills, cache.hits, len(cache.prefilled)) == (1, 1, 0, 0)
    cache.quantize(linear.weight)
    assert (cache.lookups, cache.fills, cache.hits) == (2, 1, 1)  # the second lookup is a plain hit


def test_prefill_is_a_noop_outside_a_cache_scope():
    experts = _LocalExperts(2, seed=8, cache=False).local_experts
    with patch.object(batched, "batched_nvfp4_weight_qdq") as qdq:
        batched.prefill_nvfp4_weight_caches(experts)
        qdq.assert_not_called()


def test_prefill_skips_inference_weights_even_on_later_experts():
    model = _LocalExperts(2, seed=9, cache=False)
    linear = model.local_experts[1].linear_fc1
    with torch.inference_mode():
        linear.weight = torch.nn.Parameter(linear.weight.clone(), requires_grad=False)
    with qat.cache_nvfp4_weights(model):
        batched.prefill_nvfp4_weight_caches(model.local_experts)
        assert model.local_experts[0].linear_fc1.weight_quantizer._quantizer_cache.entries
        assert not linear.weight_quantizer._quantizer_cache.entries


def _quantizer(suffix):
    config = next(
        entry["cfg"]
        for entry in qat.build_quantize_config("nvfp4")["quant_cfg"]
        if entry["quantizer_name"].endswith(suffix) and entry.get("enable", True)
    )
    return TensorQuantizer(QuantizerAttributeConfig(**config))


class _FakeQuantLinear(torch.nn.Module):
    """Stands in for a ModelOpt-quantized Megatron linear: (output, bias) with input and weight QDQ."""

    def __init__(self, in_features, out_features, generator, cache):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(out_features, in_features, generator=generator).to(torch.bfloat16))
        self.input_quantizer = _quantizer("input_quantizer")
        self.weight_quantizer = _quantizer("weight_quantizer")
        if cache:
            self.weight_quantizer._quantizer_cache = qat._NVFP4WeightCache()

    def forward(self, hidden):
        return F.linear(self.input_quantizer(hidden), self.weight_quantizer(self.weight)), None


class _LocalExpert(MLP):
    """Use Megatron's forward with local linears instead of a distributed constructor."""

    def __init__(self, config, generator, cache):
        torch.nn.Module.__init__(self)
        self.config = config
        self.activation_func = config.activation_func
        self.linear_fc1 = _FakeQuantLinear(HIDDEN, 2 * FFN, generator, cache)
        self.linear_fc2 = _FakeQuantLinear(FFN, HIDDEN, generator, cache)


class _LocalExperts(SequentialMLP):
    def __init__(self, num_experts, seed, cache, fused=False):
        torch.nn.Module.__init__(self)
        generator = _generator(seed)
        self.config = SimpleNamespace(
            activation_func=F.silu,
            glu_linear_offset=0.0,
            gated_linear_unit=True,
            activation_func_clamp_value=None,
            activation_func_fp8_input_store=False,
            use_te_activation_func=False,
            bias_activation_fusion=fused,
            add_bias_linear=False,
            moe_apply_probs_on_input=False,
            fp8=None,
            fp4=None,
        )
        self.num_local_experts = num_experts
        self.local_experts = torch.nn.ModuleList(
            _LocalExpert(self.config, generator, cache) for _ in range(num_experts)
        )


def _forward_backward(module, batches):
    outputs = []
    for hidden, tokens_per_expert, probs in batches:
        hidden = hidden.clone().requires_grad_(True)
        probs = probs.clone().requires_grad_(True)
        output, _ = module(hidden, tokens_per_expert, probs)
        output.float().square().sum().backward()
        outputs.append((output.detach(), hidden.grad, probs.grad))
    return outputs


def _batches(counts_per_step, generator):
    batches = []
    for counts in counts_per_step:
        hidden = _expert_sorted_rows(counts, HIDDEN, generator)
        probs = torch.rand(sum(counts), generator=generator)
        batches.append((hidden, torch.tensor(counts), probs))
    return batches


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("cache", [False, True])
def test_batched_forward_matches_the_per_expert_forward_and_backward(cache, fused):
    reference = _LocalExperts(num_experts=4, seed=11, cache=cache, fused=fused)
    candidate = copy.deepcopy(reference)
    assert batched.enable_batched_expert_qdq(candidate) == 1
    batches = _batches([[9, 14, 6, 11], [3, 0, 17, 8], [0, 0, 0, 0]], _generator(12))
    expected = _forward_backward(reference, batches)
    with patch.object(batched, "batched_nvfp4_weight_qdq", wraps=batched.batched_nvfp4_weight_qdq) as prefill:
        actual = _forward_backward(candidate, batches)
        assert prefill.call_count == (2 if cache else 0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for ref_expert, cand_expert in zip(reference.local_experts, candidate.local_experts, strict=True):
        for name in ("linear_fc1", "linear_fc2"):
            ref_linear, cand_linear = getattr(ref_expert, name), getattr(cand_expert, name)
            assert cand_linear.input_quantizer.is_enabled
            assert torch.equal(ref_linear.weight.grad, cand_linear.weight.grad)
            ref_state = ref_linear.input_quantizer.get_modelopt_state()
            cand_state = cand_linear.input_quantizer.get_modelopt_state()
            assert cand_state["_input_dtype"] == ref_state["_input_dtype"]
            # The observed activation scale is what QAT export reads; it must match per expert.
            ref_scale = ref_linear.input_quantizer._verl_input_global_scale
            cand_scale = cand_linear.input_quantizer._verl_input_global_scale
            assert torch.equal(ref_scale, cand_scale)
            if cache:
                ref_stats = ref_linear.weight_quantizer._quantizer_cache.snapshot()
                assert cand_linear.weight_quantizer._quantizer_cache.snapshot() == ref_stats
                assert (ref_stats["lookups"], ref_stats["fills"], ref_stats["hits"]) == (3, 1, 2)


def test_overlap_gather_defers_weight_reads_to_linear_hooks():
    reference = _LocalExperts(num_experts=2, seed=31, cache=True)
    candidate = copy.deepcopy(reference)
    ddp = torch.nn.ModuleList([candidate])
    ddp.ddp_config = SimpleNamespace(overlap_param_gather=True)
    ordinary = copy.deepcopy(reference)
    assert batched.enable_batched_expert_qdq([torch.nn.ModuleList([ddp]), ordinary]) == 2
    assert ordinary._verl_batch_expert_weights
    assert not candidate._verl_batch_expert_weights

    # Model a delayed flat-buffer write: the parameter's version does not change.
    for ref, expert in zip(reference.local_experts, candidate.local_experts, strict=True):
        for name in ("linear_fc1", "linear_fc2"):
            linear = getattr(expert, name)
            linear.weight.data.zero_()
            source = getattr(ref, name).weight.detach()

            def sync(module, args, source=source):
                module.weight.data.copy_(source)

            linear.register_forward_pre_hook(sync)

    batches = _batches([[3, 5], [5, 4]], _generator(32))
    expected = _forward_backward(reference, batches)
    actual = _forward_backward(candidate, batches)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for ref, expert in zip(reference.local_experts, candidate.local_experts, strict=True):
        for name in ("linear_fc1", "linear_fc2"):
            linear = getattr(expert, name)
            assert torch.equal(linear.weight.grad, getattr(ref, name).weight.grad)
            cache = linear.weight_quantizer._quantizer_cache
            assert (cache.fills, cache.hits) == (1, 1)


@pytest.mark.parametrize("kind", ["input_quantizer", "weight_quantizer"])
@pytest.mark.parametrize("action", ["disable", "disable_quant"])
def test_runtime_quantizer_change_falls_back_then_resumes(kind, action):
    reference = _LocalExperts(num_experts=2, seed=33, cache=True)
    candidate = copy.deepcopy(reference)
    assert batched.enable_batched_expert_qdq(candidate) == 1
    batches = _batches([[3, 5], [4, 2]], _generator(34))
    with patch.object(batched, "batched_experts_forward", wraps=batched.batched_experts_forward) as fast:
        for model in (reference, candidate):
            getattr(getattr(model.local_experts[1].linear_fc2, kind), action)()
        expected = _forward_backward(reference, batches[:1])
        actual = _forward_backward(candidate, batches[:1])
        fast.assert_not_called()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for model in (reference, candidate):
            q = getattr(model.local_experts[1].linear_fc2, kind)
            if kind == "input_quantizer":
                assert not hasattr(q, "_verl_input_global_scale")
            else:
                assert not q._quantizer_cache.entries
            q.enable()
            q.enable_quant()
        expected = _forward_backward(reference, batches[1:])
        actual = _forward_backward(candidate, batches[1:])
        fast.assert_called_once()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for ref, param in zip(reference.parameters(), candidate.parameters(), strict=True):
            assert torch.equal(ref.grad, param.grad)


@pytest.mark.parametrize("flag", ["_if_calib", "_rotate", "_pre_quant_scale", "_fake_quant"])
def test_runtime_transforms_preserve_original_forward(flag):
    module = _LocalExperts(num_experts=2, seed=35, cache=True)

    def original(*args):
        return "original", None

    module.forward = original
    assert batched.enable_batched_expert_qdq(module) == 1
    assert batched.enable_batched_expert_qdq(module) == 1
    q = module.local_experts[1].linear_fc1.input_quantizer
    setattr(q, flag, torch.ones(HIDDEN) if flag == "_pre_quant_scale" else flag != "_fake_quant")
    assert module(None, None, None) == ("original", None)
    assert batched.disable_batched_expert_qdq(module) == 1
    assert module.forward is original


@pytest.mark.parametrize("override", ["forward", "hook"])
def test_custom_expert_behavior_uses_original_forward(override):
    module = _LocalExperts(2, seed=36, cache=False)
    assert batched.enable_batched_expert_qdq(module) == 1
    expert = module.local_experts[1]
    if override == "forward":
        expert.forward = lambda tokens, probs: (tokens, None)
    else:
        expert.register_forward_hook(lambda module, args, output: (args[0], None))
    hidden, counts, probs = _batches([[3, 5]], _generator(37))[0]
    output, _ = module(hidden, counts, probs)
    assert torch.equal(output[3:], hidden[3:])


def test_batched_forward_restores_quantizer_flags_when_the_forward_raises():
    module = _LocalExperts(num_experts=2, seed=13, cache=False)
    module.local_experts[0].linear_fc1.input_quantizer._input_dtype = torch.float32
    assert batched.enable_batched_expert_qdq(module) == 1
    with (
        patch.object(module.local_experts[1].linear_fc2, "forward", side_effect=RuntimeError("fc2 failed")),
        pytest.raises(RuntimeError, match="fc2 failed"),
    ):
        module(*_batches([[4, 4]], _generator(14))[0])
    for expert in module.local_experts:
        assert expert.linear_fc1.input_quantizer.is_enabled
        assert expert.linear_fc2.input_quantizer.is_enabled
    assert module.local_experts[0].linear_fc1.input_quantizer.get_modelopt_state()["_input_dtype"] == torch.float32
    assert module.local_experts[1].linear_fc1.input_quantizer.get_modelopt_state()["_input_dtype"] is None


def test_enable_and_disable_toggle_the_forward_without_touching_state():
    module = _LocalExperts(num_experts=3, seed=15, cache=True)
    state_before = {key: value.clone() for key, value in module.state_dict().items()}
    model = torch.nn.ModuleList([module])
    hidden = _expert_sorted_rows([5, 7, 4], HIDDEN, _generator(16))
    counts, probs = torch.tensor([5, 7, 4]), torch.rand(16, generator=_generator(17))

    with torch.no_grad():
        expected = module(hidden, counts, probs)[0]
        assert batched.enable_batched_expert_qdq(model) == 1
        assert module.forward.__func__ is batched._batched_sequential_forward
        assert torch.equal(module(hidden, counts, probs)[0], expected)
        clone = copy.deepcopy(module)
        assert clone.forward.__self__ is clone  # the bound method follows a deep copy
        assert batched.enable_batched_expert_qdq(model) == 1  # idempotent
        assert batched.disable_batched_expert_qdq(model) == 1
        assert "forward" not in module.__dict__
        assert batched.disable_batched_expert_qdq(model) == 0

    assert state_before.keys() == module.state_dict().keys()
    assert all(torch.equal(state_before[key], value) for key, value in module.state_dict().items())


@pytest.mark.parametrize(
    "overrides,reason",
    [
        ({"activation_func": F.gelu}, "non-SiLU"),
        ({"activation_func": F.gelu, "bias_activation_fusion": True}, "non-SiLU"),
        ({"add_bias_linear": True}, "add_bias_linear"),
        ({"gated_linear_unit": False}, "gated_linear_unit"),
        ({"moe_apply_probs_on_input": True}, "moe_apply_probs_on_input"),
        ({"fp8": "e4m3"}, "fp8"),
    ],
)
def test_enable_validates_all_chunks_before_patching(overrides, reason):
    valid = _LocalExperts(2, seed=17, cache=False)
    unsupported = _LocalExperts(2, seed=18, cache=False)
    vars(unsupported.config).update(overrides)
    with pytest.raises(NotImplementedError, match=reason):
        batched.enable_batched_expert_qdq([valid, unsupported])
    assert "forward" not in valid.__dict__


def test_enable_rejects_single_expert_and_skips_unquantized_layers():
    with pytest.raises(NotImplementedError, match="num_local_experts"):
        batched.enable_batched_expert_qdq(_LocalExperts(1, seed=18, cache=False))
    unquantized = _LocalExperts(num_experts=2, seed=19, cache=False)
    unquantized.local_experts[0].linear_fc1.input_quantizer.disable()
    assert batched.enable_batched_expert_qdq(torch.nn.ModuleList([unquantized])) == 0
