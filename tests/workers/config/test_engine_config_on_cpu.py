# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

import pytest

from verl.workers.config.engine import FSDPEngineConfig, McoreEngineConfig, QATEngineConfig


@pytest.mark.parametrize("mode", ["fp8", "mxfp8", "mxfp4", "w4a16"])
def test_qat_weight_cache_rejects_unsupported_modes(mode):
    with pytest.raises(ValueError, match="requires enabled Megatron QAT"):
        QATEngineConfig(enable=True, mode=mode, cache_weight_quantization=True)


def test_qat_weight_cache_is_opt_in_and_requires_enabled_nvfp4():
    assert not QATEngineConfig().cache_weight_quantization
    with pytest.raises(ValueError, match="requires enabled Megatron QAT"):
        QATEngineConfig(mode="nvfp4", cache_weight_quantization=True)
    config = QATEngineConfig(enable=True, mode="nvfp4", cache_weight_quantization=True)
    assert config.cache_weight_quantization


@pytest.mark.parametrize("kwargs", [{}, {"enable": True, "mode": "fp8"}, {"enable": True, "mode": "mxfp4"}])
def test_batched_expert_qdq_is_opt_in_and_requires_enabled_nvfp4(kwargs):
    assert not QATEngineConfig().batched_expert_qdq
    with pytest.raises(ValueError, match="batched_expert_qdq requires"):
        QATEngineConfig(batched_expert_qdq=True, **kwargs)
    config = QATEngineConfig(enable=True, mode="nvfp4", batched_expert_qdq=True)
    assert config.batched_expert_qdq
    # Independent of the weight cache: the input QDQ batching also helps without it.
    assert not config.cache_weight_quantization


class TestMcoreEngineConfig:
    def test_default_values(self):
        config = McoreEngineConfig()
        assert config.tensor_model_parallel_size == 1
        assert config.sequence_parallel is False  # Should be auto-corrected
        assert config.seed == 42

    def test_post_init_validation(self):
        # Test TP size 1 forces sequence_parallel=False
        config = McoreEngineConfig(tensor_model_parallel_size=1)
        assert config.sequence_parallel is False

        # Test TP >1 keeps sequence_parallel=True
        config = McoreEngineConfig(tensor_model_parallel_size=2)
        assert config.sequence_parallel is True

    def test_mutable_fields(self):
        config = McoreEngineConfig()
        config.sequence_parallel = True  # Should be mutable
        with pytest.raises(AttributeError):
            config.tensor_model_parallel_size = 2  # Frozen field

    @pytest.mark.parametrize("offload_field", ["param_offload", "optimizer_offload"])
    def test_offload_flags(self, offload_field):
        config = McoreEngineConfig(**{offload_field: True})
        assert getattr(config, offload_field) is True


class TestFSDPEngineConfigCPU:
    def test_default_values(self):
        config = FSDPEngineConfig()
        assert config.param_offload is False
        assert config.optimizer_offload is False
        assert config.fsdp_size == -1
        assert config.use_no_sync_for_gradient_accumulation is True

    def test_gradient_accumulation_sync_can_be_restored_per_micro_batch(self):
        config = FSDPEngineConfig(use_no_sync_for_gradient_accumulation=False)
        assert config.use_no_sync_for_gradient_accumulation is False

    @pytest.mark.parametrize(
        "offload_params",
        [{"param_offload": True}, {"optimizer_offload": True}, {"param_offload": True, "optimizer_offload": True}],
    )
    def test_offload_combinations(self, offload_params):
        config = FSDPEngineConfig(**offload_params)
        assert config.param_offload == offload_params.get("param_offload", False)
        assert config.optimizer_offload == offload_params.get("optimizer_offload", False)

    def test_wrap_policy_configuration(self):
        test_policy = {"layer_class": "TransformerBlock"}
        config = FSDPEngineConfig(wrap_policy=test_policy)
        assert config.wrap_policy == test_policy
