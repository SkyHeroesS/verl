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

"""Numerical and lifecycle checks using the real ModelOpt NVFP4 QDQ backend."""

import copy
from contextlib import nullcontext
from unittest.mock import patch

import pytest
import torch
from torch.utils.checkpoint import checkpoint

pytest.importorskip("compressed_tensors")
pytest.importorskip("modelopt")

# Hide an unusable optional FlashAttention-4 package before ModelOpt imports Megatron.
# isort: off
import verl.models.mcore  # noqa: F401
from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.nn import TensorQuantizer
from verl.utils.qat import modelopt as qat
# isort: on


def _quantizer_config(suffix):
    return next(
        entry["cfg"]
        for entry in qat.build_quantize_config("nvfp4")["quant_cfg"]
        if entry["quantizer_name"].endswith(suffix) and entry.get("enable", True)
    )


class _Experts(torch.nn.Module):
    """Exercise both packed experts and TE's shared-quantizer, per-expert calls."""

    def __init__(self, dtype=torch.float32, packed=False):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(3, 16, 32, dtype=dtype))
        self.weight_quantizer = TensorQuantizer(QuantizerAttributeConfig(**_quantizer_config("weight_quantizer")))
        self.input_quantizer = TensorQuantizer(QuantizerAttributeConfig(**_quantizer_config("input_quantizer")))
        self.packed = packed

    def forward(self, inputs):
        inputs = self.input_quantizer(inputs)
        if self.packed:
            weights = self.weight_quantizer(self.weight)
        else:
            weights = torch.stack([self.weight_quantizer(weight) for weight in self.weight.unbind(0)])
        return torch.bmm(inputs, weights.transpose(1, 2))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("recompute", [None, "reentrant", "non_reentrant"])
def test_cached_microbatches_match_outputs_gradients_and_adamw_updates(dtype, packed, recompute):
    torch.manual_seed(42)
    baseline = _Experts(dtype, packed)
    cached = copy.deepcopy(baseline)
    optimizers = [torch.optim.AdamW(model.parameters(), lr=0.01) for model in (baseline, cached)]
    qdq_per_fill = 1 if packed else 3

    for _ in range(2):
        inputs = [torch.randn(3, 2, 32, dtype=dtype) for _ in range(4)]
        records = []
        for model, optimizer, use_cache in zip((baseline, cached), optimizers, (False, True), strict=True):
            optimizer.zero_grad(set_to_none=True)
            outputs, input_grads = [], []
            ctx = qat.cache_nvfp4_weights(model) if use_cache else nullcontext()
            with patch.object(qat, "_nvfp4_weight_qdq", wraps=qat._nvfp4_weight_qdq) as weight_qdq:
                with patch.object(
                    model.input_quantizer, "forward", wraps=model.input_quantizer.forward
                ) as input_quantizer:
                    with ctx:
                        for value in inputs:
                            value = value.clone().requires_grad_()
                            output = (
                                model(value)
                                if recompute is None
                                else checkpoint(model, value, use_reentrant=recompute == "reentrant")
                            )
                            output.float().square().mean().backward()
                            outputs.append(output.detach())
                            input_grads.append(value.grad.clone())
                    records.append(
                        (
                            outputs,
                            input_grads,
                            model.weight.grad.clone(),
                            weight_qdq.call_count,
                            input_quantizer.call_count,
                        )
                    )
            assert getattr(model.weight_quantizer, "_quantizer_cache", None) is None
            optimizer.step()

        for expected, actual in zip(records[0][:3], records[1][:3], strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert records[0][3] >= len(inputs) * qdq_per_fill
        assert records[1][3] == qdq_per_fill
        assert records[0][4] == records[1][4]
        torch.testing.assert_close(cached.weight, baseline.weight, rtol=0, atol=0)
        torch.testing.assert_close(
            cached.input_quantizer._verl_input_global_scale,
            baseline.input_quantizer._verl_input_global_scale,
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(optimizers[1].state_dict(), optimizers[0].state_dict(), rtol=0, atol=0)


def test_cache_handles_no_grad_then_independent_backwards():
    model = _Experts(packed=True)
    with patch.object(qat, "_nvfp4_weight_qdq", wraps=qat._nvfp4_weight_qdq) as qdq:
        with qat.cache_nvfp4_weights(model):
            with torch.no_grad():
                model.weight_quantizer(model.weight)
            for _ in range(3):
                model.weight_quantizer(model.weight).sum().backward()
            cache = model.weight_quantizer._quantizer_cache
            assert all(
                source.grad_fn is None and result.grad_fn is None for source, _, result in cache.entries.values()
            )
        assert qdq.call_count == 1
    torch.testing.assert_close(model.weight.grad, torch.full_like(model.weight, 3), rtol=0, atol=0)


def test_cache_distinguishes_expert_views_and_refreshes_in_place_updates():
    model = _Experts()
    with qat.cache_nvfp4_weights(model):
        for weight in (model.weight[0], model.weight[1], model.weight[0].T):
            torch.testing.assert_close(model.weight_quantizer(weight), qat._nvfp4_weight_qdq(weight), rtol=0, atol=0)
        assert len(model.weight_quantizer._quantizer_cache.entries) == 3
        with torch.no_grad():
            model.weight[0].mul_(2)
        torch.testing.assert_close(
            model.weight_quantizer(model.weight[0]), qat._nvfp4_weight_qdq(model.weight[0]), rtol=0, atol=0
        )


def test_cache_snapshot_accounts_for_fills_hits_clears_and_bytes():
    model = _Experts(packed=True)
    with qat.cache_nvfp4_weights(model) as caches:
        cache = caches[0]
        empty = cache.snapshot()
        assert empty == {
            "lookups": 0,
            "hits": 0,
            "fills": 0,
            "bypasses": 0,
            "clears": 0,
            "entries": 0,
            "bytes": 0,
        }

        model.weight_quantizer(model.weight)
        model.weight_quantizer(model.weight)
        populated = cache.snapshot()
        assert populated["lookups"] == 2
        assert populated["fills"] == 1
        assert populated["hits"] == 1
        assert populated["bypasses"] == 0
        assert populated["entries"] == 1
        assert populated["bytes"] == model.weight.numel() * model.weight.element_size()
        assert populated["lookups"] == populated["fills"] + populated["hits"] + populated["bypasses"]

        cache.clear()
        cleared = cache.snapshot()
        assert cleared["clears"] == 1
        assert cleared["entries"] == 0
        assert cleared["bytes"] == 0


def test_scope_releases_cache_on_exception_and_after_checkpoint_restore():
    model = _Experts(packed=True)
    saved = copy.deepcopy(model.state_dict())
    keys = set(saved)
    with pytest.raises(RuntimeError, match="backward failed"):
        with qat.cache_nvfp4_weights(model):
            model.weight_quantizer(model.weight).sum().backward()
            cache = model.weight_quantizer._quantizer_cache
            assert cache.entries
            assert set(model.state_dict()) == keys
            assert "_quantizer_cache" not in model.weight_quantizer.get_modelopt_state()
            raise RuntimeError("backward failed")
    assert not cache.entries
    assert model.weight_quantizer._quantizer_cache is None

    # Distributed optimizers can write through .data without bumping _version.
    # Scope boundaries, rather than version counters alone, guarantee freshness.
    saved["weight"].add_(1)
    model.weight.data.copy_(saved["weight"])
    with qat.cache_nvfp4_weights(model):
        torch.testing.assert_close(
            model.weight_quantizer(model.weight), qat._nvfp4_weight_qdq(model.weight), rtol=0, atol=0
        )
    saved["weight"].mul_(3)
    model.load_state_dict(saved)
    with qat.cache_nvfp4_weights(model):
        torch.testing.assert_close(
            model.weight_quantizer(model.weight), qat._nvfp4_weight_qdq(model.weight), rtol=0, atol=0
        )


def test_nested_scopes_and_virtual_pipeline_chunks_preserve_ownership():
    chunks = [_Experts(packed=True), _Experts(packed=True)]
    with qat.cache_nvfp4_weights(chunks):
        caches = [chunk.weight_quantizer._quantizer_cache for chunk in chunks]
        for chunk in chunks:
            assert chunk.input_quantizer._quantizer_cache is None
            chunk.weight_quantizer(chunk.weight)
        with qat.cache_nvfp4_weights(chunks + [chunks[0]]):
            assert all(
                chunk.weight_quantizer._quantizer_cache is cache for chunk, cache in zip(chunks, caches, strict=True)
            )
        assert all(cache.entries for cache in caches)
    assert all(not cache.entries for cache in caches)
    assert all(chunk.weight_quantizer._quantizer_cache is None for chunk in chunks)


def test_inference_mode_does_not_populate_training_cache():
    model = _Experts(packed=True)
    with qat.cache_nvfp4_weights(model):
        with torch.inference_mode():
            model.weight_quantizer(model.weight)
        assert not model.weight_quantizer._quantizer_cache.entries
        model.weight_quantizer(model.weight).sum().backward()
    torch.testing.assert_close(model.weight.grad, torch.ones_like(model.weight), rtol=0, atol=0)


def test_compiled_path_bypasses_python_cache(monkeypatch):
    model = _Experts(packed=True)
    with qat.cache_nvfp4_weights(model):
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
        model.weight_quantizer(model.weight).sum().backward()
        assert not model.weight_quantizer._quantizer_cache.entries
