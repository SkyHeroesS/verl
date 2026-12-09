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

"""Exercise the real engine entry point with CPU QDQ and a local schedule callback."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from tensordict import TensorDict

pytest.importorskip("compressed_tensors")
pytest.importorskip("modelopt")

# isort: off
import verl.models.mcore  # noqa: F401
from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.nn import TensorQuantizer
from verl.utils.metric.utils import Metric
from verl.utils.qat import modelopt as qat
from verl.workers.config.engine import QATEngineConfig
from verl.workers.engine.megatron import transformer_impl
from verl.workers.engine.megatron.transformer_impl import MegatronEngine
# isort: on


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("forward_only", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_engine_bounds_weight_cache_to_one_schedule(monkeypatch, enabled, forward_only, fail):
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.randn(16, 32))
    weight_cfg = next(
        entry["cfg"]
        for entry in qat.build_quantize_config("nvfp4")["quant_cfg"]
        if entry["quantizer_name"].endswith("weight_quantizer") and entry.get("enable", True)
    )
    model.weight_quantizer = TensorQuantizer(QuantizerAttributeConfig(**weight_cfg))

    engine = object.__new__(MegatronEngine)
    engine.module = [model]
    engine._qat_enabled = True
    engine._qat_config = QATEngineConfig(enable=True, mode="nvfp4", cache_weight_quantization=enabled)
    engine.engine_config = SimpleNamespace(
        context_parallel_size=1,
        dynamic_context_parallel=False,
        pad_bshd_to_minibatch_max=False,
        use_remove_padding=True,
        router_replay=SimpleNamespace(mode="disabled"),
    )
    engine.model_config = SimpleNamespace(mtp=SimpleNamespace(enable=False))
    engine.tf_config = None
    engine.get_data_parallel_group = lambda: None
    engine.get_data_parallel_size = lambda: 1
    engine.is_mp_src_rank_with_outputs = lambda: False

    micro_batches = [TensorDict({"loss_mask": torch.ones(1, 2)}, batch_size=[1]) for _ in range(4)]
    monkeypatch.setattr(transformer_impl, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(transformer_impl.mpu, "get_virtual_pipeline_model_parallel_world_size", lambda: None)
    monkeypatch.setattr(transformer_impl.mpu, "is_pipeline_last_stage", lambda **kwargs: True)
    monkeypatch.setattr(transformer_impl, "prepare_micro_batches", lambda **kwargs: (micro_batches, None))
    monkeypatch.setattr(transformer_impl, "make_batch_generator", lambda *args, **kwargs: iter(micro_batches))
    monkeypatch.setattr(transformer_impl, "postprocess_batch_func", lambda output_lst, **kwargs: output_lst)

    def schedule(**kwargs):
        assert kwargs["forward_only"] == forward_only
        assert (model.weight_quantizer._quantizer_cache is not None) == enabled
        ctx = torch.no_grad() if forward_only else nullcontext()
        with ctx:
            for index in range(kwargs["num_microbatches"]):
                output = model.weight_quantizer(model.weight)
                if not forward_only:
                    output.square().mean().backward()
                if fail and index == 1:
                    raise RuntimeError("schedule failed")
        return [{"metrics": {}} for _ in range(kwargs["num_microbatches"])]

    monkeypatch.setattr(transformer_impl, "get_forward_backward_func", lambda: schedule)
    data = TensorDict({"loss_mask": torch.ones(4, 2)}, batch_size=[4])
    with patch.object(qat, "_nvfp4_weight_qdq", wraps=qat._nvfp4_weight_qdq) as qdq:
        if fail:
            with pytest.raises(RuntimeError, match="schedule failed"):
                engine.forward_backward_batch(data, loss_function=lambda: None, forward_only=forward_only)
        else:
            output = engine.forward_backward_batch(data, loss_function=lambda: None, forward_only=forward_only)
            assert len(output) == 4
        assert qdq.call_count == (1 if enabled else 2 if fail else 4)
    assert model.weight_quantizer._quantizer_cache is None
    assert (model.weight.grad is None) == forward_only


def test_engine_reports_cache_telemetry_as_aggregatable_metrics(monkeypatch):
    """train_mini_batch aggregates per-DP-rank lists of Metric; bare numbers crash it (TypeError)."""
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.randn(16, 32))
    weight_cfg = next(
        entry["cfg"]
        for entry in qat.build_quantize_config("nvfp4")["quant_cfg"]
        if entry["quantizer_name"].endswith("weight_quantizer") and entry.get("enable", True)
    )
    model.weight_quantizer = TensorQuantizer(QuantizerAttributeConfig(**weight_cfg))

    engine = object.__new__(MegatronEngine)
    engine.module = [model]
    engine._qat_enabled = True
    engine._qat_config = QATEngineConfig(enable=True, mode="nvfp4", cache_weight_quantization=True)
    engine.engine_config = SimpleNamespace(
        context_parallel_size=1,
        dynamic_context_parallel=False,
        pad_bshd_to_minibatch_max=False,
        use_remove_padding=True,
        router_replay=SimpleNamespace(mode="disabled"),
    )
    engine.model_config = SimpleNamespace(mtp=SimpleNamespace(enable=False))
    engine.tf_config = None
    engine.get_data_parallel_group = lambda: None
    engine.get_data_parallel_size = lambda: 1
    engine.is_mp_src_rank_with_outputs = lambda: True

    micro_batches = [TensorDict({"loss_mask": torch.ones(1, 2)}, batch_size=[1]) for _ in range(4)]
    monkeypatch.setattr(transformer_impl, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(transformer_impl.mpu, "get_virtual_pipeline_model_parallel_world_size", lambda: None)
    monkeypatch.setattr(transformer_impl.mpu, "is_pipeline_last_stage", lambda **kwargs: True)
    monkeypatch.setattr(transformer_impl, "prepare_micro_batches", lambda **kwargs: (micro_batches, None))
    monkeypatch.setattr(transformer_impl, "make_batch_generator", lambda *args, **kwargs: iter(micro_batches))
    monkeypatch.setattr(transformer_impl, "postprocess_batch_func", lambda output_lst, **kwargs: {"metrics": {}})

    def schedule(**kwargs):
        for _ in range(kwargs["num_microbatches"]):
            model.weight_quantizer(model.weight).square().mean().backward()
        return [{"metrics": {}} for _ in range(kwargs["num_microbatches"])]

    monkeypatch.setattr(transformer_impl, "get_forward_backward_func", lambda: schedule)
    data = TensorDict({"loss_mask": torch.ones(4, 2)}, batch_size=[4])
    output = engine.forward_backward_batch(data, loss_function=lambda: None, forward_only=False)

    expected = {
        "qat_cache/lookups": 4,
        "qat_cache/hits": 3,
        "qat_cache/fills": 1,
        "qat_cache/bypasses": 0,
        "qat_cache/clears": 0,
        "qat_cache/entries": 1,
        "qat_cache/bytes": 16 * 32 * 4,
    }
    metrics = output["metrics"]
    assert {key: metrics[key].values for key in expected} == {key: [value] for key, value in expected.items()}
    assert all(isinstance(metrics[key], Metric) for key in expected)
    # What train_mini_batch does with the per-DP-rank lists these become (two identical ranks here).
    for key, value in expected.items():
        assert float(Metric.aggregate_dp([metrics[key], metrics[key]])) == value
