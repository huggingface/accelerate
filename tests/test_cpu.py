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

import unittest

import torch

from accelerate import Accelerator, debug_launcher
from accelerate.test_utils import require_cpu, test_ops, test_script


@require_cpu
class MultiCPUTester(unittest.TestCase):
    def test_cpu(self):
        debug_launcher(test_script.main)

    def test_ops(self):
        debug_launcher(test_ops.main)


def _prepare_model_after_evaluation(eval_first):
    accelerator = Accelerator()
    model = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.zeros_(model.weight)
    if eval_first:
        model = accelerator.prepare_model(model, evaluation_mode=True)
        assert accelerator.prepare_model(model, evaluation_mode=True) is model
    optimizer = torch.optim.SGD(model.parameters(), lr=0.25)
    model, optimizer = accelerator.prepare(model, optimizer)
    assert isinstance(model, torch.nn.parallel.DistributedDataParallel)
    assert len(accelerator._models) == 1
    loss = (model(torch.ones(1, 1)) - (1 + 2 * accelerator.process_index)).square().mean() / 2
    accelerator.backward(loss)
    optimizer.step()
    weights = accelerator.gather(next(model.parameters()).detach()).flatten()
    assert torch.allclose(weights, torch.full_like(weights, 0.5)), weights


@require_cpu
class PrepareModelAfterEvaluationTester(unittest.TestCase):
    def test_prepare_after_evaluation_wraps_in_ddp(self):
        # Regression test for https://github.com/huggingface/accelerate/issues/4660
        debug_launcher(_prepare_model_after_evaluation, args=(False,))
        debug_launcher(_prepare_model_after_evaluation, args=(True,))
