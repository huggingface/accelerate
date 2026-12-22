# Copyright 2026 The HuggingFace Team. All rights reserved.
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

import torch
from torch.distributed.device_mesh import init_device_mesh
from torch.utils.data import DataLoader, TensorDataset

from accelerate import Accelerator


def _build_mesh():
    mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp_shard", "tp"))
    mesh["dp_shard"]._flatten("dp")
    return mesh


def _collect(accelerator, dataloader, scope, use_gather_object=False, as_objects=False):
    gathered = []
    for (batch,) in dataloader:
        values = batch.tolist() if as_objects else batch
        output = accelerator.gather_for_metrics(values, use_gather_object=use_gather_object, scope=scope)
        if as_objects or use_gather_object:
            gathered.extend(output)
        else:
            gathered.extend(output.tolist())
    return gathered


def main():
    accelerator = Accelerator(cpu=True)
    if accelerator.num_processes != 4:
        raise RuntimeError(f"This test requires 4 processes, got {accelerator.num_processes}.")

    accelerator.state.device_mesh = _build_mesh()
    dataset = TensorDataset(torch.arange(7))
    dataloader = DataLoader(dataset, batch_size=2, shuffle=False)
    dataloader = accelerator.prepare(dataloader)

    world_samples = _collect(accelerator, dataloader, scope="world")
    dp_samples = _collect(accelerator, dataloader, scope="data_parallel")
    object_samples = _collect(accelerator, dataloader, scope="data_parallel", use_gather_object=True, as_objects=True)

    nested = []
    for (batch,) in dataloader:
        gathered_batch, gathered_labels = accelerator.gather_for_metrics((batch, batch + 10), scope="data_parallel")
        nested.append((gathered_batch.tolist(), gathered_labels.tolist()))

    if accelerator.is_main_process:
        assert world_samples == [0, 1, 0, 1, 2, 3, 2, 3, 4, 5, 4], world_samples
        assert dp_samples == [0, 1, 2, 3, 4, 5, 6], dp_samples
        assert object_samples == [0, 1, 2, 3, 4, 5, 6], object_samples
        flat_inputs = [item for batch, _ in nested for item in batch]
        flat_labels = [item for _, batch in nested for item in batch]
        assert flat_inputs == [0, 1, 2, 3, 4, 5, 6], flat_inputs
        assert flat_labels == [10, 11, 12, 13, 14, 15, 16], flat_labels
        print("mesh-aware gather_for_metrics checks passed")

    try:
        accelerator.gather_for_metrics(torch.tensor([1]), scope="invalid")
        raise AssertionError("invalid scope should raise")
    except ValueError:
        pass

    accelerator.state.device_mesh = None
    try:
        accelerator.gather_for_metrics(torch.tensor([1]), scope="data_parallel")
        raise AssertionError("missing mesh should raise")
    except ValueError:
        pass


if __name__ == "__main__":
    main()
