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


@require_cpu
class PrepareModelAfterEvaluationEdgeCasesTester(unittest.TestCase):
    def setUp(self):
        from accelerate.state import AcceleratorState, PartialState

        AcceleratorState._reset_state(True)
        PartialState._reset_state()

    def tearDown(self):
        self.setUp()

    def test_checkpoint_after_free_memory(self):
        # prepare() after prepare_model(evaluation_mode=True) and free_memory() must register the model again
        from tempfile import TemporaryDirectory

        accelerator = Accelerator(cpu=True)
        model = accelerator.prepare_model(torch.nn.Linear(1, 1, bias=False), evaluation_mode=True)
        accelerator.free_memory()
        model = accelerator.prepare(model)
        self.assertEqual(len(accelerator._models), 1)
        with TemporaryDirectory() as folder, torch.no_grad():
            model.weight.fill_(7)
            accelerator.save_state(folder)
            model.weight.zero_()
            accelerator.load_state(folder)
            self.assertEqual(model.weight.item(), 7.0)

    def test_repeated_prepare_model_with_compile_registers_once(self):
        for dynamo_backend in ("no", "eager"):
            with self.subTest(dynamo_backend=dynamo_backend):
                self.setUp()
                accelerator = Accelerator(cpu=True, dynamo_backend=dynamo_backend)
                model = torch.nn.Linear(1, 1)
                original_model = model
                model = accelerator.prepare_model(model, evaluation_mode=True)
                self.assertEqual(len(accelerator._models), 1)
                model = accelerator.prepare_model(model, evaluation_mode=True)
                self.assertEqual(len(accelerator._models), 1)
                model = accelerator.prepare_model(model)
                self.assertEqual(len(accelerator._models), 1)
                self.assertIs(accelerator.prepare_model(model), model)
                self.assertEqual(len(accelerator._models), 1)
                self.assertIs(accelerator.unwrap_model(model, keep_torch_compile=False), original_model)

    def test_repeated_prepare_after_evaluation_registers_once(self):
        for dynamo_backend in ("no", "eager"):
            with self.subTest(dynamo_backend=dynamo_backend):
                debug_launcher(_prepare_model_after_evaluation_with_compile, args=(dynamo_backend,))

    def test_frozen_teacher_after_evaluation(self):
        debug_launcher(_frozen_teacher_after_evaluation)


def _prepare_model_after_evaluation_with_compile(dynamo_backend):
    accelerator = Accelerator(dynamo_backend=dynamo_backend)
    model = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.zeros_(model.weight)
    original_model = model
    model = accelerator.prepare_model(model, evaluation_mode=True)
    assert len(accelerator._models) == 1
    # Repeated preparation must not register the model again
    assert accelerator.prepare_model(model, evaluation_mode=True) is model
    assert len(accelerator._models) == 1

    optimizer = torch.optim.SGD(model.parameters(), lr=0.25)
    model, optimizer = accelerator.prepare(model, optimizer)
    distributed_model = model if dynamo_backend == "no" else model._orig_mod
    assert isinstance(distributed_model, torch.nn.parallel.DistributedDataParallel), type(model)
    assert accelerator.unwrap_model(model, keep_torch_compile=False) is original_model
    assert len(accelerator._models) == 1
    assert accelerator.prepare_model(model) is model
    assert len(accelerator._models) == 1

    loss = (model(torch.ones(1, 1)) - (1 + 2 * accelerator.process_index)).square().mean() / 2
    accelerator.backward(loss)
    optimizer.step()
    weights = accelerator.gather(next(model.parameters()).detach()).flatten()
    assert torch.allclose(weights, torch.full_like(weights, 0.5)), weights


def _frozen_teacher_after_evaluation():
    accelerator = Accelerator()
    teacher = torch.nn.Linear(1, 1, bias=False)
    student = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.zeros_(student.weight)
    teacher = accelerator.prepare_model(teacher.requires_grad_(False).eval(), evaluation_mode=True)
    # A frozen model is not wrapped in DDP, like on the multi-GPU path
    teacher, student = accelerator.prepare(teacher, student)
    assert not isinstance(teacher, torch.nn.parallel.DistributedDataParallel)
    assert isinstance(student, torch.nn.parallel.DistributedDataParallel)
    assert accelerator.prepare_model(teacher) is teacher
    assert len(accelerator._models) == 2

    optimizer = torch.optim.SGD(student.parameters(), lr=0.25)
    loss = (student(torch.ones(1, 1)) - (1 + 2 * accelerator.process_index)).square().mean() / 2
    accelerator.backward(loss)
    optimizer.step()
    weights = accelerator.gather(next(student.parameters()).detach()).flatten()
    assert torch.allclose(weights, torch.full_like(weights, 0.5)), weights

    # Once unfrozen, preparing the teacher again wraps it in DDP so its gradients are synchronized
    teacher.requires_grad_(True)
    teacher = accelerator.prepare_model(teacher)
    assert isinstance(teacher, torch.nn.parallel.DistributedDataParallel)
    assert len(accelerator._models) == 2
    loss = (teacher(torch.ones(1, 1)) - (1 + 2 * accelerator.process_index)).square().mean() / 2
    accelerator.backward(loss)
    grads = accelerator.gather(next(teacher.parameters()).grad.detach()).flatten()
    assert torch.allclose(grads[0], grads[1]), grads
    assert accelerator.prepare_model(teacher) is teacher
    assert len(accelerator._models) == 2


def _caller_compiled_model_after_evaluation():
    accelerator = Accelerator(dynamo_backend="no")
    original_model = torch.nn.Linear(1, 1, bias=False)
    calls = [0]

    def counting_backend(gm, example_inputs):
        calls[0] += 1
        return gm.forward

    compiled = torch.compile(original_model, backend=counting_backend)
    model = accelerator.prepare_model(compiled, evaluation_mode=True)
    assert model is compiled
    model = accelerator.prepare(model)
    # The caller's torch.compile wrapper is kept, as it is when the model is prepared for training directly
    assert accelerator.unwrap_model(model) is compiled
    assert isinstance(model, torch.nn.parallel.DistributedDataParallel), type(model)
    assert len(accelerator._models) == 1

    calls[0] = 0
    loss = (model(torch.ones(1, 1)) - (1 + 2 * accelerator.process_index)).square().mean() / 2
    assert calls[0] == 1, calls
    accelerator.backward(loss)
    grads = accelerator.gather(original_model.weight.grad.detach()).flatten()
    assert torch.allclose(grads[0], grads[1]), grads


@require_cpu
class CallerCompiledModelAfterEvaluationTester(unittest.TestCase):
    def setUp(self):
        from accelerate.state import AcceleratorState, PartialState

        AcceleratorState._reset_state(True)
        PartialState._reset_state()

    def tearDown(self):
        self.setUp()

    def test_caller_compiled_model_kept_on_single_process(self):
        # With dynamo_backend="no", a torch.compile wrapper supplied by the caller must survive
        # prepare_model(evaluation_mode=True) followed by prepare()
        accelerator = Accelerator(cpu=True)
        compiled = torch.compile(torch.nn.Linear(1, 1), backend="eager")
        model = accelerator.prepare_model(compiled, evaluation_mode=True)
        self.assertIs(accelerator.prepare(model), compiled)
        self.assertEqual(len(accelerator._models), 1)

    def test_caller_compiled_model_kept_on_multi_cpu(self):
        debug_launcher(_caller_compiled_model_after_evaluation)
