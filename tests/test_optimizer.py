# Copyright 2022 The HuggingFace Team. All rights reserved.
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

import pickle

import torch

from accelerate import Accelerator
from accelerate.optimizer import AcceleratedOptimizer
from accelerate.scheduler import AcceleratedScheduler
from accelerate.test_utils import require_cpu, require_cuda, require_fp16, require_non_cpu
from accelerate.test_utils.testing import AccelerateTestCase


def check_amp_scheduler_step(device):
    Accelerator(cpu=device == "cpu")
    for fused in (False, True):
        param = torch.nn.Parameter(torch.ones(4, device=device))
        raw = torch.optim.AdamW([param], lr=0.1, fused=fused)
        scaler = torch.amp.GradScaler(device)
        optimizer = AcceleratedOptimizer(raw, scaler=scaler)
        lr = torch.optim.lr_scheduler.StepLR(raw, step_size=1, gamma=0.5)
        scheduler = AcceleratedScheduler(lr, optimizer, split_batches=True)

        for overflow, expected_lr in [(False, 0.05), (True, 0.05), (False, 0.025)]:
            optimizer.zero_grad()
            scaler.scale(param.sum()).backward()
            if overflow:
                param.grad[0] = torch.inf
            before = param.detach().clone()
            optimizer.step()
            scheduler.step()
            assert torch.equal(param, before) == overflow
            assert optimizer.step_was_skipped is overflow
            assert raw.param_groups[0]["lr"] == expected_lr


@require_cpu
class CPUOptimizerTester(AccelerateTestCase):
    def test_amp_scheduler_step(self):
        check_amp_scheduler_step("cpu")

    def test_accelerated_optimizer_pickling(self):
        model = torch.nn.Linear(10, 10)
        optimizer = torch.optim.SGD(model.parameters(), 0.1)
        accelerator = Accelerator()
        optimizer = accelerator.prepare(optimizer)
        try:
            pickle.loads(pickle.dumps(optimizer))
        except Exception as e:
            self.fail(f"Accelerated optimizer pickling failed with {e}")


@require_fp16
@require_non_cpu
class OptimizerTester(AccelerateTestCase):
    @require_cuda
    def test_amp_scheduler_step(self):
        check_amp_scheduler_step("cuda")

    def test_accelerated_optimizer_step_was_skipped(self):
        model = torch.nn.Linear(5, 5)
        optimizer = torch.optim.SGD(model.parameters(), 0.1)
        accelerator = Accelerator(mixed_precision="fp16")
        model, optimizer = accelerator.prepare(model, optimizer)

        loss = model(torch.randn(2, 5, device=accelerator.device)).sum()
        accelerator.backward(loss)
        for p in model.parameters():
            # Fake the gradients, as if there's no overflow
            p.grad.fill_(0.01)

        optimizer.step()
        assert optimizer.step_was_skipped is False

        loss = model(torch.randn(2, 5, device=accelerator.device)).sum()
        accelerator.backward(loss)
        for p in model.parameters():
            p.grad.fill_(0.01)
        # Manually set the gradients to be NaN, as if there's an overflow
        p.grad[0] = torch.tensor(float("nan"))

        optimizer.step()
        assert optimizer.step_was_skipped is True

        loss = model(torch.randn(2, 5, device=accelerator.device)).sum()
        accelerator.backward(loss)
        for p in model.parameters():
            p.grad.fill_(0.01)
        # Manually set the gradients to be NaN, as if there's an overflow
        p.grad[0] = torch.tensor(float("nan"))

        optimizer.step()
        assert optimizer.step_was_skipped is True

        loss = model(torch.randn(2, 5, device=accelerator.device)).sum()
        accelerator.backward(loss)
        for p in model.parameters():
            # Fake the gradients, as if there's no overflow
            p.grad.fill_(0.01)

        optimizer.step()
        assert optimizer.step_was_skipped is False
