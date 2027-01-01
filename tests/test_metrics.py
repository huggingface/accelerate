# Copyright 2021 The HuggingFace Team. All rights reserved.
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

import unittest
from unittest.mock import patch

import numpy as np
import torch
from packaging import version
from torch.distributed.device_mesh import init_device_mesh
from torch.utils.data import DataLoader

from accelerate import Accelerator, ParallelismConfig, PartialState, debug_launcher
from accelerate.test_utils import (
    DEFAULT_LAUNCH_COMMAND,
    device_count,
    execute_subprocess_async,
    path_in_accelerate_package,
    require_cpu,
    require_huggingface_suite,
    require_multi_device,
    require_single_device,
    run_first,
)
from accelerate.utils import gather, patch_environment


@require_huggingface_suite
@unittest.skipIf(version.parse(np.__version__) >= version.parse("2.0"), "Test requires numpy version < 2.0")
class MetricTester(unittest.TestCase):
    def setUp(self):
        self.test_file_path = path_in_accelerate_package("test_utils", "scripts", "external_deps", "test_metrics.py")

        from accelerate.test_utils.scripts.external_deps import test_metrics  # noqa: F401

        self.test_metrics = test_metrics

    @require_cpu
    def test_metric_cpu_noop(self):
        debug_launcher(self.test_metrics.main, num_processes=1)

    @require_cpu
    def test_metric_cpu_multi(self):
        debug_launcher(self.test_metrics.main)

    @require_single_device
    def test_metric_accelerator(self):
        self.test_metrics.main()

    @run_first
    @require_multi_device
    def test_metric_accelerator_multi(self):
        print(f"Found {device_count} devices.")
        cmd = DEFAULT_LAUNCH_COMMAND + [self.test_file_path]
        with patch_environment(omp_num_threads=1, ACCELERATE_LOG_LEVEL="INFO"):
            execute_subprocess_async(cmd)


def _check_mesh_gather():
    accelerator = Accelerator(cpu=True)
    mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp_shard", "tp"))

    # Opting into data-parallel gathering counts each sample once, including the last batch.
    for device_mesh in (None, mesh):
        accelerator.state.device_mesh = device_mesh
        dataloader = accelerator.prepare(DataLoader(torch.arange(7), batch_size=2))
        for use_world in (False, True):
            tensors, nested, objects, forced_objects = [], [], [], []
            for batch in dataloader:
                tensors.extend(accelerator.gather_for_metrics(batch, use_world=use_world).tolist())
                output = accelerator.gather_for_metrics({"labels": batch + 10}, use_world=use_world)
                nested.extend(output["labels"].tolist())
                objects.extend(accelerator.gather_for_metrics(batch.tolist(), use_world=use_world))
                forced_objects.extend(
                    accelerator.gather_for_metrics(batch, use_gather_object=True, use_world=use_world)
                )
            expected = list(range(7))
            if device_mesh is not None and use_world:
                expected = [0, 1, 0, 1, 2, 3, 2, 3, 4, 5, 4]
            assert tensors == objects == forced_objects == expected
            assert nested == [value + 10 for value in expected]
            if use_world:
                defaults = [value for batch in dataloader for value in accelerator.gather_for_metrics(batch).tolist()]
                assert defaults == expected

    # The general-purpose gather still includes every rank.
    ranks = accelerator.gather(torch.tensor([accelerator.process_index]))
    assert ranks.tolist() == [0, 1, 2, 3]

    # Shapes need to match within each group, even when debug mode is enabled.
    length = mesh.get_local_rank("tp") + 1
    with patch.object(PartialState(), "debug", True):
        output = gather(torch.arange(length), group=mesh.get_group("dp_shard"))
    assert output.tolist() == list(range(length)) * 2

    config = ParallelismConfig(dp_replicate_size=2, dp_shard_size=2)
    accelerator.state.device_mesh = config.build_device_mesh("cpu")
    ranks = accelerator.gather_for_metrics(torch.tensor([accelerator.process_index]), use_world=False)
    assert ranks.tolist() == [0, 1, 2, 3]

    accelerator.state.device_mesh = init_device_mesh("cpu", (4,), mesh_dim_names=("tp",))
    dataloader = accelerator.prepare(DataLoader(torch.arange(7), batch_size=2))
    samples = [value for batch in dataloader for value in accelerator.gather_for_metrics(batch, use_world=False)]
    assert samples == list(range(7))
    ranks = accelerator.gather_for_metrics(torch.tensor([accelerator.process_index]), use_world=True)
    assert ranks.tolist() == [0, 1, 2, 3]


class MeshGatherForMetricsTester(unittest.TestCase):
    def test_gather_for_metrics_device_mesh(self):
        debug_launcher(_check_mesh_gather, num_processes=4)


class _SizedStream(torch.utils.data.IterableDataset):
    def __init__(self, size):
        self.size = size

    def __len__(self):
        return self.size

    def __iter__(self):
        return iter(range(self.size))


def _check_dispatcher_length():
    from accelerate import DataLoaderConfiguration

    accelerator = Accelerator(cpu=True, dataloader_config=DataLoaderConfiguration(dispatch_batches=True))
    tp_mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("tp",))
    mixed_mesh = init_device_mesh("cpu", (1, 2), mesh_dim_names=("dp_shard", "tp"))

    for mesh in (tp_mesh, None):
        accelerator.state.device_mesh = mesh
        cases = [(range, 7, False), (range, 7, True)]
        if mesh is not None:
            cases += [(range, 16, False), (_SizedStream, 7, False), (_SizedStream, 7, True)]
        for dataset_type, size, drop_last in cases:
            loader = accelerator.prepare(DataLoader(dataset_type(size), batch_size=2, drop_last=drop_last))
            batches = [batch.tolist() for batch in loader]
            if mesh is not None:
                expected = [list(range(i, min(i + 2, size))) for i in range(0, size - drop_last, 2)]
            else:
                expected = ([[0, 1], [4, 5]], [[2, 3], [6, 0]])[accelerator.process_index]
                if drop_last:
                    expected = expected[:1]
            assert batches == expected
            assert len(loader) == len(batches)
            if mesh is not None and size == 7 and not drop_last:
                assert loader.batch_size == (2 if dataset_type is _SizedStream else None)
                assert loader.remainder == 2
                resumed = accelerator.skip_first_batches(loader, 1)
                assert [batch.tolist() for batch in resumed] == expected[1:]
                if dataset_type is range:
                    assert len(resumed) == len(expected) - 1

    accelerator.state.device_mesh = mixed_mesh
    loader = accelerator.prepare(DataLoader(range(16), batch_size=2))
    assert len(loader) == 4
    accelerator.end_training()


class DispatcherLengthTester(unittest.TestCase):
    def test_cpu_dispatcher_length(self):
        debug_launcher(_check_dispatcher_length, num_processes=2)
