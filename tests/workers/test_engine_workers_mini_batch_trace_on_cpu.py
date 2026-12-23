# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

"""Training worker step boundaries and mini-batch metrics.

The update loop names each iteration ``mini_batch<i>`` and advances the profiler once per
mini-batch: a mini-batch is the unit a ``torch.profiler.schedule`` sub-samples the update loop by
(see ``TorchProfilerScheduleConfig``). The forward-only stages (log-prob / ref / values) run their
batches without advancing the profiler, so a schedule never sub-samples them.

These tests drive the worker methods with mocked engines, so no GPU or ray is needed.
"""

import json
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from tensordict import TensorDict

from verl.utils import tensordict_utils as tu
from verl.utils.metric.utils import Metric
from verl.workers import engine_workers
from verl.workers.engine_workers import TrainingWorker


def _engine(**overrides):
    engine = SimpleNamespace(
        train_mode=lambda **kwargs: nullcontext(),
        eval_mode=lambda **kwargs: nullcontext(),
        infer_batch=lambda data, loss_function=None: {},
        is_mp_src_rank_with_outputs=lambda: False,
        get_data_parallel_rank=lambda: 0,
        get_data_parallel_size=lambda: 1,
    )
    for key, value in overrides.items():
        setattr(engine, key, value)
    return engine


def _worker(engine):
    return SimpleNamespace(
        engine=engine,
        engine_config=SimpleNamespace(
            forward_only=False,
            use_dynamic_bsz=False,
            infer_max_token_len_per_gpu=128,
            infer_micro_batch_size_per_gpu=1,
            max_token_len_per_gpu=128,
            micro_batch_size_per_gpu=1,
            use_fused_kernels=False,
        ),
        model_config={},
        loss_fn=lambda: None,
        profiler=MagicMock(),
    )


def _record_names(monkeypatch):
    """Collect the names of the record_function ranges the worker opens."""
    names = []

    def fake_record_function(name):
        names.append(name)
        return nullcontext()

    monkeypatch.setattr(torch.profiler, "record_function", fake_record_function)
    return names


def test_update_loop_names_each_mini_batch(monkeypatch):
    mini_batches = [TensorDict({}, batch_size=[]) for _ in range(3)]
    monkeypatch.setattr(tu, "make_iterator", lambda data, **kwargs: iter(mini_batches))
    names = _record_names(monkeypatch)

    worker = _worker(_engine())
    worker.train_batch = MagicMock(return_value={})

    data = TensorDict({}, batch_size=[3])
    tu.assign_non_tensor(data, num_mini_batch=3)

    assert TrainingWorker.train_mini_batch(worker, data) is None
    # Numbered from the start of the step: without the index every iteration looks alike.
    assert names == ["mini_batch0", "mini_batch1", "mini_batch2"]
    # The profiler is advanced once per mini-batch -- the unit a torch.profiler.schedule
    # sub-samples the update loop by.
    assert worker.profiler.step.call_count == len(mini_batches)


@pytest.mark.parametrize("distributed", [False, True])
def test_qat_metrics_are_scalars_for_sft_and_reduce_once_for_ppo(monkeypatch, distributed):
    def train_batch(data, loss_function):
        metrics = {"qat_cache/fills": Metric("sum", 2), "qat_cache/bytes": Metric("max", 16)}
        return {"metrics": metrics, "loss": [1.0], "model_output": {}}

    def gather(data, group):
        return {k: [v, Metric(v.aggregation, v.values[0] * 2)] for k, v in data.items()}

    monkeypatch.setattr(engine_workers, "allgather_dict_into_dict", gather)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    device = SimpleNamespace(max_memory_allocated=lambda: 0, max_memory_reserved=lambda: 0)
    monkeypatch.setattr(engine_workers, "get_torch_device", lambda: device)
    engine = _engine(
        train_batch=train_batch,
        is_mp_src_rank_with_outputs=lambda: True,
        get_data_parallel_group=lambda: object() if distributed else None,
        lr_scheduler_step=lambda: None,
    )
    worker = _worker(engine)
    worker.device_name = "cpu"
    worker.profiler.check_enable.return_value = False
    worker.train_batch = partial(TrainingWorker.train_batch, worker)
    worker._postprocess_output = partial(TrainingWorker._postprocess_output, worker)

    expected = {"qat_cache/fills": 3.0 if distributed else 2.0, "qat_cache/bytes": 32.0 if distributed else 16.0}
    direct = tu.get(worker.train_batch(TensorDict({}, batch_size=[1])), "metrics")
    logged = json.loads(json.dumps(direct))
    assert {k: logged[k] for k in expected} == expected

    batches = [TensorDict({}, batch_size=[1]) for _ in range(2)]
    monkeypatch.setattr(tu, "make_iterator", lambda *args, **kwargs: iter(batches))
    data = TensorDict({}, batch_size=[2])
    tu.assign_non_tensor(data, num_mini_batch=2)
    metrics = tu.get(TrainingWorker.train_mini_batch(worker, data), "metrics")
    for key, value in expected.items():
        assert metrics[key] == [value, value]


def test_forward_only_stage_is_not_a_profiler_step():
    data = TensorDict({}, batch_size=[])
    tu.assign_non_tensor(data, global_token_num=[4])
    worker = _worker(_engine())

    assert TrainingWorker.infer_batch(worker, data) is None
    worker.profiler.step.assert_not_called()
