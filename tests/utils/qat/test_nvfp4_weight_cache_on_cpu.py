# Copyright 2026 Individual Contributor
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

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from verl.workers.config.engine import McoreEngineConfig, QATEngineConfig


def test_cache_is_opt_in_and_nvfp4_only():
    assert not QATEngineConfig(enable=True, mode="nvfp4").cache_weight_quantization
    for enable, mode in ((False, "nvfp4"), (True, "fp8"), (True, "mxfp4")):
        with pytest.raises(ValueError, match="cache_weight_quantization"):
            QATEngineConfig(enable=enable, mode=mode, cache_weight_quantization=True)
    cfg = QATEngineConfig(enable=True, mode="nvfp4", cache_weight_quantization=True)
    with pytest.raises(ValueError, match="Megatron DDP"):
        McoreEngineConfig(qat=cfg, use_megatron_fsdp=True)


@pytest.fixture
def qat(monkeypatch):
    pytest.importorskip("modelopt.torch.quantization")
    from verl.workers.qat import modelopt
    from verl.workers.qat.kernel import nvfp4

    # Exercise ModelOpt's real backend dispatch and STE. Only the device kernels are substituted.
    monkeypatch.setattr(nvfp4, "fake_quantize_nvfp4", lambda x, scale: (x * 16).round() / 16)
    monkeypatch.setattr(nvfp4, "fake_quantize_nvfp4_per_token", lambda x: (x * 8).round() / 8)
    return modelopt


@pytest.fixture
def expert(qat):
    model = torch.nn.Module()
    model.mlp = torch.nn.Module()
    model.mlp.experts = torch.nn.ModuleList([torch.nn.Linear(16, 16, bias=False)])
    qat.apply_qat(model, "nvfp4")
    return model.mlp.experts[0]


@pytest.mark.parametrize("recompute", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_two_updates_and_independent_backwards(qat, expert, dtype, recompute):
    expert.to(dtype)
    initial = expert.weight.detach().clone()
    inputs = torch.randn(2, 4, 16, generator=torch.Generator().manual_seed(42), dtype=dtype)

    def run(enabled):
        with torch.no_grad():
            expert.weight.copy_(initial)
        optimizer = torch.optim.AdamW(expert.parameters(), lr=0.01, eps=1e-4)
        results = []
        for _ in range(2):
            optimizer.zero_grad()
            with qat.cache_nvfp4_weights([expert]) if enabled else nullcontext() as cache:
                for batch in inputs:
                    x = batch.detach().requires_grad_()
                    y = checkpoint(expert, x, use_reentrant=True) if recompute else expert(x)
                    y.float().square().sum().backward()
                    results.extend([y.detach(), x.grad, expert.weight.grad.clone()])
                if enabled:
                    assert (cache.fills, cache.hits, cache.bypasses) == (1, 3 if recompute else 1, 0)
                    assert cache.nbytes == expert.weight.nbytes
                    assert expert.input_quantizer._quantizer_cache is None
            assert expert.weight_quantizer._quantizer_cache is None
            optimizer.step()
            results.append(expert.weight.detach().clone())
        return results

    for baseline, cached in zip(run(False), run(True), strict=True):
        assert torch.isfinite(cached).all()
        assert torch.equal(baseline.contiguous().view(torch.int16), cached.contiguous().view(torch.int16))


def test_packed_weights_keep_per_expert_scales(qat, expert, monkeypatch):
    from verl.workers.qat.kernel import nvfp4

    scales = []
    original = nvfp4.nvfp4_global_scale

    def trace(x):
        scale = original(x)
        scales.append(scale.item())
        return scale

    monkeypatch.setattr(nvfp4, "nvfp4_global_scale", trace)
    w = torch.nn.Parameter(torch.stack([torch.ones(16, 16), torch.full((16, 16), 4.0)]))
    expert.register_parameter("packed", w)
    with qat.cache_nvfp4_weights([expert]) as cache:
        for _ in range(2):
            qat._nvfp4_weight_backend(w, expert.weight_quantizer).sum().backward()
        assert (cache.fills, cache.hits) == (1, 1)
    assert scales == [2688.0, 672.0]
    assert torch.equal(w.grad, torch.full_like(w, 2))


def test_views_versions_and_scope_cleanup(qat, expert):
    q = expert.weight_quantizer
    weight = expert.weight
    with pytest.raises(RuntimeError, match="interrupted"):
        with qat.cache_nvfp4_weights([expert, expert]) as cache:
            for view in (weight[:8], weight[8:], weight[:8]):
                assert torch.equal(q(view), qat._nvfp4_weight_qdq(view))
            assert (cache.fills, cache.hits) == (2, 1)
            with torch.no_grad():
                weight.add_(1)
            assert torch.equal(q(weight[:8]), qat._nvfp4_weight_qdq(weight[:8]))
            assert cache.fills == 3
            with qat.cache_nvfp4_weights([expert]):
                assert q._quantizer_cache is cache
            raise RuntimeError("interrupted")
    assert q._quantizer_cache is None and not cache.entries and not cache.storages
    # Optimizers may write through .data without incrementing _version.
    weight.data.zero_()
    with qat.cache_nvfp4_weights([expert]) as fresh:
        assert not q(weight).any() and fresh.fills == 1


def test_bypass_and_existing_owner(qat, expert, monkeypatch):
    q = expert.weight_quantizer
    with qat.cache_nvfp4_weights([expert]) as cache:
        q(expert.weight.t())
        with torch.inference_mode():
            q(expert.weight)
        with monkeypatch.context() as patch:
            patch.setattr(torch.compiler, "is_compiling", lambda: True)
            qat._nvfp4_weight_backend(expert.weight, q)
        assert cache.bypasses == 3 and not cache.entries
        q.disable()
        assert q(expert.weight) is expert.weight and not cache.entries
        q.enable()
        q(expert.weight)
        assert cache.fills == 1
    existing = object()
    q._quantizer_cache = existing
    with qat.cache_nvfp4_weights([expert]):
        assert q._quantizer_cache is existing
    assert q._quantizer_cache is existing


@pytest.mark.parametrize("enabled,forward_only", [(False, False), (True, False), (True, True)])
def test_megatron_schedule_boundary(monkeypatch, qat, expert, enabled, forward_only):
    pytest.importorskip("megatron.core")
    from verl.workers.engine.megatron import transformer_impl as impl

    def schedule(**kwargs):
        assert kwargs["forward_only"] == forward_only
        assert (expert.weight_quantizer._quantizer_cache is not None) == (enabled and not forward_only)
        raise RuntimeError("schedule interrupted")

    monkeypatch.setattr(impl, "get_forward_backward_func", lambda: schedule)
    monkeypatch.setattr(impl, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(impl, "_check_dcp_unsupported_features", lambda *a, **kw: None)
    monkeypatch.setattr(impl, "prepare_micro_batches", lambda **kw: ([{}], None))
    monkeypatch.setattr(impl.mpu, "get_virtual_pipeline_model_parallel_world_size", lambda: None)
    monkeypatch.setattr(impl.tu, "get_non_tensor_data", lambda data, key, default: default)
    monkeypatch.setattr(impl.tu, "assign_non_tensor", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    engine = SimpleNamespace(
        module=[expert],
        tf_config=None,
        model_config=None,
        forward_step=lambda: None,
        engine_config=SimpleNamespace(
            context_parallel_size=1, use_remove_padding=False, dynamic_context_parallel=False
        ),
        postprocess_micro_batch_func=lambda: None,
        get_data_parallel_group=lambda: None,
        get_data_parallel_size=lambda: 1,
        _qat_enabled=True,
        _qat_config=QATEngineConfig(enable=True, mode="nvfp4", cache_weight_quantization=enabled),
    )
    with pytest.raises(RuntimeError, match="schedule interrupted"):
        impl.MegatronEngine.forward_backward_batch(engine, {"loss_mask": torch.ones(1)}, None, forward_only)
    assert expert.weight_quantizer._quantizer_cache is None
