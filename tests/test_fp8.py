# Copyright 2025 The HuggingFace Team. All rights reserved.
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

import argparse
import json
import os
import tempfile
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from accelerate import Accelerator
from accelerate.state import AcceleratorState
from accelerate.test_utils import (
    get_launch_command,
    require_cuda_or_hpu,
    require_huggingface_suite,
    require_multi_device,
    require_torchao,
    require_transformer_engine,
    require_transformer_engine_mxfp8,
    run_first,
)
from accelerate.test_utils.testing import require_deepspeed, run_command
from accelerate.utils import (
    AORecipeKwargs,
    TERecipeKwargs,
    check_cuda_fp8_capability,
    has_ao_layers,
    has_transformer_engine_layers,
    patch_environment,
)
from accelerate.utils.dataclasses import FP8BackendType


def can_convert_te_model(from_config=False):
    if not from_config:
        accelerator_kwargs = {"mixed_precision": "fp8", "kwargs_handlers": [TERecipeKwargs()]}
    else:
        accelerator_kwargs = {}

    accelerator = Accelerator(**accelerator_kwargs)
    assert accelerator.fp8_enabled, "FP8 is not enabled"

    dataloader = torch.utils.data.DataLoader(torch.randn(10, 32), batch_size=2)
    model = torch.nn.Sequential(torch.nn.Linear(32, 32), torch.nn.LayerNorm(32, bias=False), torch.nn.Linear(32, 16))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.1)

    model, optimizer, dataloader, scheduler = accelerator.prepare(model, optimizer, dataloader, scheduler)
    assert has_transformer_engine_layers(model)


def maintain_proper_deepspeed_config(expected_version):
    assert AcceleratorState().deepspeed_plugin.zero_stage == expected_version, (
        f"Expected zero stage {expected_version} but got {AcceleratorState().deepspeed_plugin.zero_stage}"
    )


def can_convert_ao_model(from_config=False):
    from transformers import AutoModelForSequenceClassification

    if not from_config:
        accelerator_kwargs = {"mixed_precision": "fp8", "kwargs_handlers": [AORecipeKwargs()]}
    else:
        accelerator_kwargs = {}

    accelerator = Accelerator(**accelerator_kwargs)
    dataloader = torch.utils.data.DataLoader(torch.randn(10, 32), batch_size=2)
    model = AutoModelForSequenceClassification.from_pretrained("bert-base-cased")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.1)

    model, optimizer, dataloader, scheduler = accelerator.prepare(model, optimizer, dataloader, scheduler)
    assert has_ao_layers(model)


@run_first
@require_transformer_engine
@require_cuda_or_hpu
class TestTransformerEngine(unittest.TestCase):
    def test_can_prepare_model_single_gpu(self):
        command = get_launch_command(num_processes=1, monitor_interval=0.1)
        command += ["-m", "tests.test_fp8", "--test_te"]
        run_command(command)

    def test_can_prepare_model_single_gpu_from_config(self):
        with tempfile.TemporaryDirectory() as dir_name:
            config_file = Path(dir_name) / "config.yaml"
            config_file.write_text(
                textwrap.dedent(
                    """
                    distributed_type: "NO"
                    num_processes: 1
                    mixed_precision: fp8
                    fp8_config:
                      backend: TE
                    """
                )
            )
            command = get_launch_command(config_file=str(config_file), monitor_interval=0.1)
            command += ["-m", "tests.test_fp8", "--test_te", "--from_config"]
            run_command(command)

    @require_transformer_engine_mxfp8
    def test_can_prepare_model_with_mxfp8_block_scaling(self):
        with tempfile.TemporaryDirectory() as dir_name:
            config_file = Path(dir_name) / "config.yaml"
            config_file.write_text(
                textwrap.dedent(
                    """
                    distributed_type: "NO"
                    num_processes: 1
                    mixed_precision: fp8
                    fp8_config:
                      backend: TE
                      use_mxfp8_block_scaling: true
                    """
                )
            )
            command = get_launch_command(config_file=str(config_file), monitor_interval=0.1)
            command += ["-m", "tests.test_fp8", "--test_te", "--from_config"]
            run_command(command)

    @require_multi_device
    def test_can_prepare_model_multi_gpu(self):
        command = get_launch_command(num_processes=2, monitor_interval=0.1)
        command += ["-m", "tests.test_fp8", "--test_te"]
        run_command(command)

    @require_deepspeed
    @require_multi_device
    def test_can_prepare_model_multigpu_deepspeed(self):
        for zero_stage in [1, 2, 3]:
            os.environ["ZERO_STAGE"] = str(zero_stage)
            ds_config = {
                "bf16": {"enabled": True},
                "zero_optimization": {
                    "stage": zero_stage,
                    "allgather_partitions": True,
                    "allgather_bucket_size": 2e8,
                    "overlap_comm": True,
                    "reduce_scatter": True,
                    "reduce_bucket_size": 2e8,
                    "contiguous_gradients": True,
                },
                "gradient_accumulation_steps": 1,
                "gradient_clipping": "auto",
                "steps_per_print": 2000,
                "train_batch_size": "auto",
                "train_micro_batch_size_per_gpu": "auto",
                "wall_clock_breakdown": False,
            }

            ds_config = json.dumps(ds_config)

            command = get_launch_command(
                num_processes=2, monitor_interval=0.1, use_deepspeed=True, deepspeed_config_file=ds_config
            )
            command += ["-m", "tests.test_fp8", "--test_te"]
            run_command(command)

    @require_deepspeed
    @require_multi_device
    def test_can_prepare_model_multigpu_deepspeed_from_config(self):
        os.environ["ZERO_STAGE"] = str(1)
        with tempfile.TemporaryDirectory() as dir_name:
            config_file = Path(dir_name) / "config.yaml"
            config_file.write_text(
                textwrap.dedent(
                    """
                    distributed_type: "DEEPSPEED"
                    deepspeed_config:
                      gradient_clipping: 1.0
                      gradient_accumulation_steps: 1
                      offload_optimizer_device: none
                      offload_param_device: none
                      zero3_init_flag: false
                      zero_stage: 1
                      deepspeed_multinode_launcher: standard
                    num_processes: 2
                    mixed_precision: fp8
                    fp8_config:
                      backend: TE
                    """
                )
            )
            command = get_launch_command(config_file=str(config_file), monitor_interval=0.1)
            command += ["-m", "tests.test_fp8", "--test_te", "--from_config"]
            run_command(command)


@require_torchao
@require_huggingface_suite
class TestTorchAO(unittest.TestCase):
    def test_can_prepare_model_single_accelerator(self):
        command = get_launch_command(num_processes=1, monitor_interval=0.1)
        command += ["-m", "tests.test_fp8", "--test_ao"]
        run_command(command)

    def test_can_prepare_model_single_gpu_from_config(self):
        with tempfile.TemporaryDirectory() as dir_name:
            config_file = Path(dir_name) / "config.yaml"
            config_file.write_text(
                textwrap.dedent(
                    """
                    distributed_type: "NO"
                    num_processes: 1
                    mixed_precision: fp8
                    fp8_config:
                      backend: AO
                    """
                )
            )
            command = get_launch_command(config_file=str(config_file), monitor_interval=0.1)
            command += ["-m", "tests.test_fp8", "--test_ao", "--from_config"]
            run_command(command)

    def test_can_prepare_model_single_gpu_from_config_with_additional_params(self):
        with tempfile.TemporaryDirectory() as dir_name:
            config_file = Path(dir_name) / "config.yaml"
            config_file.write_text(
                textwrap.dedent(
                    """
                    distributed_type: "NO"
                    num_processes: 1
                    mixed_precision: fp8
                    fp8_config:
                      backend: AO
                      pad_inner_dim: true
                      enable_fsdp_float8_all_gather: false
                    """
                )
            )
            command = get_launch_command(config_file=str(config_file), monitor_interval=0.1)
            command += ["-m", "tests.test_fp8", "--test_ao", "--from_config"]
            run_command(command)

    @require_multi_device
    def test_can_prepare_model_multi_accelerator(self):
        command = get_launch_command(num_processes=2, monitor_interval=0.1)
        command += ["-m", "tests.test_fp8", "--test_ao"]
        run_command(command)

    @require_deepspeed
    @require_multi_device
    def test_can_prepare_model_multi_accelerator_deepspeed(self):
        for zero_stage in [1, 2, 3]:
            os.environ["ZERO_STAGE"] = str(zero_stage)
            ds_config = {
                "bf16": {"enabled": True},
                "zero_optimization": {
                    "stage": zero_stage,
                    "allgather_partitions": True,
                    "allgather_bucket_size": 2e8,
                    "overlap_comm": True,
                    "reduce_scatter": True,
                    "reduce_bucket_size": 2e8,
                    "contiguous_gradients": True,
                },
                "gradient_accumulation_steps": 1,
                "gradient_clipping": "auto",
                "steps_per_print": 2000,
                "train_batch_size": "auto",
                "train_micro_batch_size_per_gpu": "auto",
                "wall_clock_breakdown": False,
            }

            ds_config = json.dumps(ds_config)

            command = get_launch_command(
                num_processes=2, monitor_interval=0.1, use_deepspeed=True, deepspeed_config_file=ds_config
            )
            command += ["-m", "tests.test_fp8", "--test_ao"]
            run_command(command)


@require_torchao
class TestTorchAOModuleFilter(unittest.TestCase):
    """The layer swap itself needs no accelerator, so this runs in-process rather than
    through the launcher like the rest of the torchao tests above."""

    def test_convert_model_to_fp8_ao_skips_the_first_and_last_linear_layers(self):
        # convert_model_to_fp8_ao documents that it converts every nn.Linear "except the
        # first and last", and find_first_last_linear_layers exists because quantizing
        # those two destabilises training. The default module_filter_func was
        # filter_first_and_last_linear_layers, which re-derives the first and last linear
        # from the module it is handed. torchao hands it one candidate layer at a time, so
        # it always found ("", "") and filtered nothing, and every linear including the
        # first and last was converted.
        from torchao.float8.float8_linear import Float8Linear

        from accelerate.utils.ao import convert_model_to_fp8_ao

        class ToyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embed_proj = torch.nn.Linear(32, 64)
                self.block = torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.ReLU())
                self.lm_head = torch.nn.Linear(64, 32)

        model = ToyModel()
        convert_model_to_fp8_ao(model)

        assert not isinstance(model.embed_proj, Float8Linear)
        assert not isinstance(model.lm_head, Float8Linear)
        assert isinstance(model.block[0], Float8Linear)


class TestFP8CapabilityAndFallback(unittest.TestCase):
    def setUp(self):
        AcceleratorState._reset_state(True)
        check_cuda_fp8_capability.cache_clear()

    def tearDown(self):
        AcceleratorState._reset_state(True)
        check_cuda_fp8_capability.cache_clear()

    def test_check_cuda_fp8_capability_rocm(self):
        cases = [
            # Unsupported architectures
            ("6.4", "gfx1030", False),
            ("10.4.0a20261228", "gfx1030:xnack-", False),
            ("6.4", "gfx1100", False),
            ("6.4", "gfx1100:xnack-", False),
            ("6.4", "gfx90a:sramecc+:xnack-", False),
            ("6.4", "", False),
            # gfx942 (no ROCm minimum version gate)
            ("6.2.41133-dd7f95766", "gfx942", True),
            ("6.4", "gfx942:sramecc+:xnack-", True),
            ("unknown", "gfx942", True),
            # gfx1200 / gfx1201 (ROCm >= 6.3)
            ("6.2.41133-dd7f95766", "gfx1200", False),
            ("6.2.41133-dd7f95766", "gfx1201", False),
            ("6.3.42131-fa1d09cbd", "gfx1200", True),
            ("6.3.42131-fa1d09cbd", "gfx1201:xnack-", True),
            # gfx950 (ROCm >= 6.5)
            ("6.4", "gfx950", False),
            ("6.5.0", "gfx950:sramecc+", True),
            # gfx1250 / gfx1250-strict (ROCm >= 7.14)
            ("7.13.0", "gfx1250", False),
            ("7.14.0-abc123", "gfx1250", True),
            ("7.14.0", "gfx1250-strict:xnack-", True),
            # gfx1170 / gfx1171 (ROCm >= 10.3)
            ("10.2.0", "gfx1170", False),
            ("10.3.0", "gfx1170", True),
            ("10.4.0a20261228", "gfx1171:xnack-", True),
        ]
        for hip_version, arch, expected in cases:
            check_cuda_fp8_capability.cache_clear()
            with (
                patch("torch.version.hip", hip_version),
                patch("torch.cuda.get_device_properties", return_value=SimpleNamespace(gcnArchName=arch)),
                patch(
                    "subprocess.check_output", side_effect=AssertionError("nvidia-smi should not be called on ROCm")
                ),
            ):
                assert check_cuda_fp8_capability() is expected, (
                    f"Failed for ROCm version {hip_version!r} and arch {arch!r}"
                )

    def test_check_cuda_fp8_capability_nvidia(self):
        cases = [
            ((8, 0), False),
            ((8, 6), False),
            ((8, 9), True),
            ((9, 0), True),
            ((12, 0), True),
        ]
        for capability, expected in cases:
            check_cuda_fp8_capability.cache_clear()
            with (
                patch("torch.version.hip", None),
                patch("subprocess.check_output", side_effect=FileNotFoundError),
                patch("torch.cuda.get_device_capability", return_value=capability),
            ):
                assert check_cuda_fp8_capability() is expected, f"Failed for NVIDIA capability {capability}"

            check_cuda_fp8_capability.cache_clear()
            smi_output = f"{capability[0]}.{capability[1]}\n"
            with (
                patch("torch.version.hip", None),
                patch("subprocess.check_output", return_value=smi_output),
            ):
                assert check_cuda_fp8_capability() is expected, f"Failed for nvidia-smi output {smi_output!r}"

    def test_fp8_fallback_disables_fp8_on_unsupported_gpu(self):
        with (
            patch("accelerate.state.is_fp8_available", return_value=True),
            patch("accelerate.accelerator.is_torchao_available", return_value=True),
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.version.hip", None),
            patch("subprocess.check_output", side_effect=FileNotFoundError),
            patch("torch.cuda.get_device_capability", return_value=(8, 0)),
        ):
            accelerator = Accelerator(mixed_precision="fp8", cpu=True)
            assert accelerator.state.mixed_precision == "fp16"
            assert accelerator.fp8_enabled is False
            assert accelerator.has_fp8_handler is False
            assert accelerator.fp8_backend == FP8BackendType.NO
            assert accelerator.ao_recipe_handler is None
            assert accelerator.te_recipe_handler is None

    def test_fp8_fallback_on_unsupported_rocm_gpu(self):
        with (
            patch("accelerate.state.is_fp8_available", return_value=True),
            patch("accelerate.accelerator.is_torchao_available", return_value=True),
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.version.hip", "6.4"),
            patch("torch.cuda.get_device_properties", return_value=SimpleNamespace(gcnArchName="gfx1030")),
        ):
            accelerator = Accelerator(mixed_precision="fp8", cpu=True)
            assert accelerator.state.mixed_precision == "fp16"
            assert accelerator.fp8_enabled is False
            assert accelerator.has_fp8_handler is False
            assert accelerator.fp8_backend == FP8BackendType.NO

    def test_fp8_fallback_clears_explicit_handler_and_env_backend(self):
        with (
            patch_environment(ACCELERATE_FP8_BACKEND="AO"),
            patch("accelerate.state.is_fp8_available", return_value=True),
            patch("accelerate.accelerator.is_torchao_available", return_value=True),
            patch("accelerate.utils.dataclasses.is_torchao_available", return_value=True),
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.version.hip", None),
            patch("subprocess.check_output", side_effect=FileNotFoundError),
            patch("torch.cuda.get_device_capability", return_value=(8, 0)),
        ):
            handler = AORecipeKwargs(config=object())
            accelerator = Accelerator(mixed_precision="fp8", kwargs_handlers=[handler], cpu=True)
            assert accelerator.state.mixed_precision == "fp16"
            assert accelerator.fp8_enabled is False
            assert accelerator.has_fp8_handler is False
            assert accelerator.fp8_backend == FP8BackendType.NO
            assert accelerator.ao_recipe_handler is None

    def test_fp8_handler_without_fp8_mixed_precision_still_raises(self):
        with (
            patch("accelerate.utils.dataclasses.is_torchao_available", return_value=True),
            self.assertRaisesRegex(ValueError, "Passing in an FP8 configuration requires setting"),
        ):
            Accelerator(mixed_precision="no", kwargs_handlers=[AORecipeKwargs(config=object())], cpu=True)

    def test_fp8_enabled_on_supported_rocm_gpu(self):
        with (
            patch("accelerate.state.is_fp8_available", return_value=True),
            patch("accelerate.accelerator.is_torchao_available", return_value=False),
            patch("accelerate.accelerator.is_transformer_engine_available", return_value=True),
            patch("accelerate.utils.dataclasses.is_transformer_engine_available", return_value=True),
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.version.hip", "6.4"),
            patch("torch.cuda.get_device_properties", return_value=SimpleNamespace(gcnArchName="gfx942:sramecc+")),
        ):
            accelerator = Accelerator(mixed_precision="fp8", cpu=True)
            assert accelerator.state.mixed_precision == "fp8"
            assert accelerator.fp8_enabled is True
            assert accelerator.has_fp8_handler is True
            assert accelerator.fp8_backend == FP8BackendType.TE


if __name__ == "__main__":
    # TE suite
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_te", action="store_true", default=False)
    parser.add_argument("--test_ao", action="store_true", default=False)
    parser.add_argument("--from_config", action="store_true", default=False)
    args = parser.parse_args()

    if not args.test_te and not args.test_ao:
        raise ValueError("Must specify at least one of --test_te or --test_ao")

    if args.test_te:
        can_convert_te_model(args.from_config)
        if os.environ.get("ACCELERATE_USE_DEEPSPEED", "false") == "true":
            maintain_proper_deepspeed_config(int(os.environ.get("ZERO_STAGE")))

    # AO suite
    if args.test_ao:
        can_convert_ao_model(args.from_config)
