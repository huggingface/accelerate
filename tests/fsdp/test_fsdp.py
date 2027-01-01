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


import functools
import os
import tempfile
from contextlib import nullcontext
from copy import deepcopy
from unittest.mock import Mock, patch

import torch
from parameterized import parameterized
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from accelerate.accelerator import Accelerator
from accelerate.optimizer import AcceleratedOptimizer
from accelerate.state import AcceleratorState, DistributedType
from accelerate.test_utils.testing import (
    AccelerateTestCase,
    TempDirTestCase,
    execute_subprocess_async,
    get_launch_command,
    path_in_accelerate_package,
    require_fp16,
    require_multi_device,
    require_non_cpu,
    require_non_torch_xla,
    require_peft,
    run_first,
    slow,
)
from accelerate.utils import is_bf16_available, is_fp16_available, is_hpu_available, patch_environment, set_seed
from accelerate.utils.constants import (
    FSDP2_STATE_DICT_TYPE,
    FSDP_AUTO_WRAP_POLICY,
    FSDP_BACKWARD_PREFETCH,
    FSDP_SHARDING_STRATEGY,
    FSDP_STATE_DICT_TYPE,
)
from accelerate.utils.dataclasses import FullyShardedDataParallelPlugin, GradScalerKwargs
from accelerate.utils.fsdp_utils import (
    _get_model_state_dict,
    _set_model_state_dict,
    disable_fsdp_ram_efficient_loading,
    enable_fsdp_ram_efficient_loading,
    fsdp2_prepare_auto_wrap_policy,
    fsdp2_prepare_model,
    load_fsdp_optimizer,
    save_fsdp_optimizer,
)


set_seed(42)


BERT_BASE_CASED = "bert-base-cased"
LLAMA_TESTING = "hf-internal-testing/tiny-random-LlamaForCausalLM"
ESM_TESTING = "hf-internal-testing/tiny-random-EsmModel"
FP16 = "fp16"
BF16 = "bf16"

dtypes = []
if is_fp16_available():
    dtypes.append(FP16)
if is_bf16_available():
    dtypes.append(BF16)


@require_peft
class FSDP2PeftTiedWeightsTest(AccelerateTestCase):
    @parameterized.expand(["wrapped", "injected"])
    def test_prepare_retie_with_lora_embeddings(self, adapter_mode):
        """Retie the base weights before sharding and after loading, keeping the LoRA adapters."""
        from types import SimpleNamespace
        from unittest.mock import patch

        from peft import LoraConfig, get_peft_model, inject_adapter_in_model

        try:
            from transformers import Qwen3Config, Qwen3ForCausalLM
        except ImportError:
            self.skipTest("Qwen3 requires a recent Transformers version")

        from accelerate.utils.fsdp_utils import fsdp2_prepare_model

        config = Qwen3Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            tie_word_embeddings=True,
        )
        model = Qwen3ForCausalLM(config)
        lora_config = LoraConfig(r=4, lora_alpha=8, target_modules=["embed_tokens", "lm_head"])
        if adapter_mode == "wrapped":
            model = get_peft_model(model, lora_config)
        else:
            # Transformers' add_adapter injects the layers without wrapping the model in PeftModel.
            inject_adapter_in_model(lora_config, model)
        input_embeddings = model.get_input_embeddings()
        output_embeddings = model.get_output_embeddings()
        adapter_weights = {name: param.detach().clone() for name, param in model.named_parameters() if "lora_" in name}

        plugin = SimpleNamespace(
            set_auto_wrap_policy=lambda model: None,
            auto_wrap_policy=None,
            reshard_after_forward=True,
            cpu_offload=None,
            mixed_precision_policy=None,
            cpu_ram_efficient_loading=True,
            ignored_modules=None,
        )
        accelerator = SimpleNamespace(
            state=SimpleNamespace(fsdp_plugin=plugin),
            device=torch.device("cpu"),
            is_main_process=True,
            mixed_precision="no",
            torch_device_mesh=None,
        )

        def check_weights_before_sharding(*args, **kwargs):
            self.assertIs(input_embeddings.weight, output_embeddings.weight)

        def load_weights(accelerator, model, state, **kwargs):
            # Loading replaces the meta parameters and breaks their shared identity.
            model.load_state_dict(state, assign=True)
            self.assertIsNot(input_embeddings.weight, output_embeddings.weight)

        with (
            patch("torch.distributed.fsdp.fully_shard", side_effect=check_weights_before_sharding),
            patch("accelerate.utils.fsdp_utils.fsdp2_load_full_state_dict", side_effect=load_weights),
        ):
            fsdp2_prepare_model(accelerator, model)

        self.assertIs(model.get_input_embeddings(), input_embeddings)
        self.assertIs(model.get_output_embeddings(), output_embeddings)
        self.assertIs(input_embeddings.weight, output_embeddings.weight)
        for name, expected in adapter_weights.items():
            torch.testing.assert_close(model.get_parameter(name), expected)


@require_peft
class FSDP2PeftStateDictTest(AccelerateTestCase):
    """
    The FSDP2 adapter-only path must go *through* `sd_options`, not around it.

    Runs single-process on CPU, so it cannot check that each rank's shard survives -- that needs two
    devices and lives in `peft_checkpointing.py`. What it does lock down is the regression itself: the PEFT
    branch used to return before the `sd_options` gather, which under FSDP2 meant rank 0's shard was written
    as if it were the whole tensor.
    """

    def _peft_model(self):
        from peft import LoraConfig, get_peft_model

        class Tiny(torch.nn.Module):
            def __init__(self, dim=32):
                super().__init__()
                self.lin1 = torch.nn.Linear(dim, dim)
                self.lin2 = torch.nn.Linear(dim, dim)

        return get_peft_model(Tiny(), LoraConfig(r=4, target_modules=["lin1", "lin2"]))

    @staticmethod
    def _fill_adapter(model, value):
        with torch.no_grad():
            for name, param in model.named_parameters():
                if "lora_" in name:
                    param.fill_(value)

    def test_adapter_state_dict_is_keyed_by_model_fqns(self):
        """If the PEFT branch returns early, the adapter name is stripped and these no longer match."""
        from torch.distributed.checkpoint.state_dict import StateDictOptions

        model = self._peft_model()
        state_dict = _get_model_state_dict(model, adapter_only=True, sd_options=StateDictOptions(full_state_dict=True))
        trainable = {name for name, param in model.named_parameters() if param.requires_grad}
        assert state_dict.keys() == trainable

    def test_adapter_state_dict_round_trip(self):
        """An adapter-only state dict doesn't cover the frozen base weights, so loading it can't be strict."""
        from torch.distributed.checkpoint.state_dict import StateDictOptions

        sd_options = StateDictOptions(full_state_dict=True)
        model = self._peft_model()
        self._fill_adapter(model, 0.5)

        # a real checkpoint goes through disk; clone to break the aliasing with the live parameters
        state_dict = {
            key: value.detach().clone()
            for key, value in _get_model_state_dict(model, adapter_only=True, sd_options=sd_options).items()
        }
        self._fill_adapter(model, 0.0)
        _set_model_state_dict(model, state_dict, adapter_only=True, sd_options=sd_options)

        restored = {float(param.detach().flatten()[0]) for name, param in model.named_parameters() if "lora_" in name}
        assert restored == {0.5}


def _fsdp2_load_full_state_dict_dtype_worker(rank, init_file, src_dtype, dst_dtype):
    from types import SimpleNamespace

    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    from accelerate.utils.fsdp_utils import fsdp2_load_full_state_dict

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=2)
    try:
        mesh = init_device_mesh("cpu", (2,))

        class _Mixed(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.empty(4, 4, dtype=dst_dtype))
                self.register_buffer("buf", torch.zeros(4, dtype=torch.int64))

        model = fully_shard(_Mixed(), mesh=mesh)
        accelerator = SimpleNamespace(is_main_process=(rank == 0), device=torch.device("cpu"))
        expected_w = torch.tensor([[1.0, 2.0, 3.0, 4.0]] * 4, dtype=src_dtype)
        expected_buf = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
        full_sd = {"weight": expected_w, "buf": expected_buf} if rank == 0 else {}

        fsdp2_load_full_state_dict(accelerator, model, full_sd, cpu_offload=False)

        local_w = model.weight.to_local().detach()
        expected_local = expected_w.to(dst_dtype)[rank * 2 : (rank + 1) * 2]
        assert local_w.dtype == dst_dtype
        torch.testing.assert_close(local_w, expected_local, rtol=0, atol=0)
        torch.testing.assert_close(model.buf, expected_buf, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


class FSDP2LoadFullStateDictDtypeTest(AccelerateTestCase):
    """`fsdp2_load_full_state_dict` must match the broadcast dtype to `sharded_param.dtype` before broadcasting."""

    def test_mismatched_float_dtypes_match_across_ranks(self):
        import torch.multiprocessing as mp

        for src_dtype, dst_dtype in (
            (torch.bfloat16, torch.float16),
            (torch.bfloat16, torch.float32),
            (torch.float32, torch.bfloat16),
        ):
            with self.subTest(src_dtype=src_dtype, dst_dtype=dst_dtype):
                with tempfile.NamedTemporaryFile(delete=False) as init_handle:
                    init_file = init_handle.name
                try:
                    mp.spawn(
                        _fsdp2_load_full_state_dict_dtype_worker,
                        args=(init_file, src_dtype, dst_dtype),
                        nprocs=2,
                        join=True,
                    )
                finally:
                    if os.path.exists(init_file):
                        os.remove(init_file)


class FSDP2OptimizerScalerStateTest(AccelerateTestCase):
    """Checkpointing FSDP2 optimizer state must not step the fp16 `GradScaler`."""

    def setUp(self):
        super().setUp()
        self.accelerator = Accelerator(cpu=True)
        self.plugin = FullyShardedDataParallelPlugin(fsdp_version=2)

    def _build(self, scaler_state=None):
        model = torch.nn.Linear(4, 4)
        scaler = torch.amp.GradScaler("cpu")
        if scaler_state is not None:
            scaler.load_state_dict(scaler_state)
        return model, AcceleratedOptimizer(torch.optim.AdamW(model.parameters()), scaler=scaler), scaler

    def test_save_does_not_step_the_scaler(self):
        model, optimizer, scaler = self._build()
        scaler.scale(torch.zeros(()))  # an already-used scaler, with the optimizer state still empty
        expected = scaler.state_dict()

        with tempfile.TemporaryDirectory() as tmp_dir:
            save_fsdp_optimizer(self.plugin, self.accelerator, optimizer, model, tmp_dir)

        assert scaler.state_dict() == expected

    def test_load_does_not_step_the_scaler(self):
        model, optimizer, scaler = self._build()
        scaler.scale(model(torch.randn(2, 4)).sum()).backward()
        optimizer.step()
        expected = scaler.state_dict()

        with tempfile.TemporaryDirectory() as tmp_dir:
            save_fsdp_optimizer(self.plugin, self.accelerator, optimizer, model, tmp_dir)
            model, optimizer, scaler = self._build(expected)  # a fresh process: the scaler is still lazy
            load_fsdp_optimizer(self.plugin, self.accelerator, optimizer, model, tmp_dir)

        assert scaler.state_dict() == expected
        assert optimizer.state


class FSDP2PrepareModelTest(AccelerateTestCase):
    def setUp(self):
        super().setUp()
        self.accelerator = Accelerator(cpu=True)
        self.accelerator.state.fsdp_plugin = FullyShardedDataParallelPlugin(fsdp_version=2)

    def test_model_without_embedding_accessors(self):
        model = torch.nn.Linear(4, 4)
        model.get_input_embeddings = Mock(side_effect=NotImplementedError)
        model.get_output_embeddings = Mock(side_effect=NotImplementedError)

        with patch("torch.distributed.fsdp.fully_shard") as fully_shard:
            result = fsdp2_prepare_model(self.accelerator, model)

        assert result is model
        assert [call.args[0] for call in fully_shard.call_args_list] == [model]

    def test_output_head_sharded_without_input_embeddings(self):
        head = torch.nn.Linear(4, 4)
        model = torch.nn.Sequential(head)
        model.get_input_embeddings = Mock(side_effect=NotImplementedError)
        model.get_output_embeddings = Mock(return_value=head)

        with patch("torch.distributed.fsdp.fully_shard") as fully_shard:
            fsdp2_prepare_model(self.accelerator, model)

        assert [call.args[0] for call in fully_shard.call_args_list] == [[head], model]


@require_non_cpu
@require_non_torch_xla
class FSDPPluginIntegration(AccelerateTestCase):
    def setUp(self):
        super().setUp()

        self.dist_env = dict(
            MASTER_ADDR="localhost",
            MASTER_PORT="10999",
            RANK="0",
            LOCAL_RANK="0",
            WORLD_SIZE="1",
        )

        self.fsdp1_env = dict(ACCELERATE_USE_FSDP="true", **self.dist_env)
        self.fsdp2_env = dict(ACCELERATE_USE_FSDP="true", **self.dist_env, FSDP_VERSION="2")

        self.fsdp_envs = {
            1: self.fsdp1_env,
            2: self.fsdp2_env,
        }

        self.current_fsdp_version = 1

    def test_sharding_strategy(self):
        from torch.distributed.fsdp.fully_sharded_data_parallel import ShardingStrategy

        SHARDING_STRATEGIES = {
            1: FSDP_SHARDING_STRATEGY,
            2: [True, False],
        }

        SHARDING_STRATEGY_NAMES = {
            1: "FSDP_SHARDING_STRATEGY",
            2: "FSDP_RESHARD_AFTER_FORWARD",
        }

        # check that giving enums works fine
        # Only supported in FSDP1
        for i, strategy in enumerate(FSDP_SHARDING_STRATEGY):
            env = self.fsdp_envs[1].copy()
            env["FSDP_SHARDING_STRATEGY"] = f"{i + 1}"
            with patch_environment(**env):
                fsdp_plugin = FullyShardedDataParallelPlugin()
                assert fsdp_plugin.sharding_strategy == ShardingStrategy(i + 1)
            fsdp_plugin = FullyShardedDataParallelPlugin(sharding_strategy=ShardingStrategy(i + 1))
            assert fsdp_plugin.sharding_strategy == ShardingStrategy(i + 1)

        # check that giving names works fine, also needed for FSDP2
        fsdp_version = self.current_fsdp_version
        for i, strategy in enumerate(SHARDING_STRATEGIES[fsdp_version]):
            env = self.fsdp_envs[fsdp_version].copy()
            env[SHARDING_STRATEGY_NAMES[fsdp_version]] = strategy
            with patch_environment(**env):
                fsdp_plugin = FullyShardedDataParallelPlugin()
            if fsdp_version == 1:
                assert fsdp_plugin.sharding_strategy == ShardingStrategy(i + 1)
                assert fsdp_plugin.reshard_after_forward is None
            else:
                assert fsdp_plugin.reshard_after_forward == strategy
                assert fsdp_plugin.sharding_strategy is None

            env = self.fsdp_envs[fsdp_version].copy()
            with patch_environment(**env):
                if fsdp_version == 1:
                    fsdp_plugin = FullyShardedDataParallelPlugin(sharding_strategy=ShardingStrategy(i + 1))
                    assert fsdp_plugin.sharding_strategy == ShardingStrategy(i + 1)
                    assert fsdp_plugin.reshard_after_forward is None
                else:
                    fsdp_plugin = FullyShardedDataParallelPlugin(reshard_after_forward=strategy)
                    assert fsdp_plugin.reshard_after_forward == strategy
                    assert fsdp_plugin.sharding_strategy is None

    def test_backward_prefetch(self):
        from torch.distributed.fsdp.fully_sharded_data_parallel import BackwardPrefetch

        _warning_message_fsdp2 = "backward_prefetch is not supported in FSDP2. Setting backward prefetch to None."

        fsdp_version = self.current_fsdp_version
        for i, prefetch_policy in enumerate(FSDP_BACKWARD_PREFETCH):
            # FSDP2 warns about backward prefetch and sets to None
            ctx = (
                self.assertLogs("accelerate.utils.dataclasses", level="WARNING")
                if fsdp_version == 2 and prefetch_policy != "NO_PREFETCH"
                else nullcontext()
            )
            expected_value = (
                None if (prefetch_policy == "NO_PREFETCH" or fsdp_version == 2) else BackwardPrefetch(i + 1)
            )
            env = self.fsdp_envs[fsdp_version].copy()
            env["FSDP_BACKWARD_PREFETCH"] = prefetch_policy
            with patch_environment(**env), ctx as cm:
                fsdp_plugin = FullyShardedDataParallelPlugin()
                assert fsdp_plugin.backward_prefetch == expected_value, (
                    f"Actual: {fsdp_plugin.backward_prefetch} != Expected: {expected_value}"
                )
                if cm:
                    self.assertTrue(any(_warning_message_fsdp2 in out for out in cm.output))

            # Check if torch enum works
            env = self.fsdp_envs[fsdp_version].copy()
            with patch_environment(**env), ctx as cm:
                if prefetch_policy != "NO_PREFETCH":
                    fsdp_plugin = FullyShardedDataParallelPlugin(backward_prefetch=BackwardPrefetch(i + 1))
                    assert fsdp_plugin.backward_prefetch == expected_value
                    if cm:
                        self.assertTrue(any(_warning_message_fsdp2 in out for out in cm.output))

            # Check if name works
            with patch_environment(**env), ctx as cm:
                fsdp_plugin = FullyShardedDataParallelPlugin(backward_prefetch=prefetch_policy)
                assert fsdp_plugin.backward_prefetch == expected_value
                if cm:
                    self.assertTrue(any(_warning_message_fsdp2 in out for out in cm.output))

    def test_state_dict_type(self):
        from torch.distributed.fsdp.fully_sharded_data_parallel import StateDictType

        fsdp_version = self.current_fsdp_version
        for i, state_dict_type in enumerate(FSDP_STATE_DICT_TYPE):
            cm = (
                self.assertRaises(ValueError)
                if (fsdp_version == 2 and state_dict_type not in FSDP2_STATE_DICT_TYPE)
                else nullcontext()
            )
            env = self.fsdp_envs[fsdp_version].copy()
            env["FSDP_STATE_DICT_TYPE"] = state_dict_type
            with patch_environment(**env), cm:
                fsdp_plugin = FullyShardedDataParallelPlugin()
                assert fsdp_plugin.state_dict_type == StateDictType(i + 1)
                if state_dict_type == "FULL_STATE_DICT":
                    assert fsdp_plugin.state_dict_config.offload_to_cpu
                    assert fsdp_plugin.state_dict_config.rank0_only

            env = self.fsdp_envs[fsdp_version].copy()
            with patch_environment(**env), cm:
                fsdp_plugin = FullyShardedDataParallelPlugin(state_dict_type=StateDictType(i + 1))
                assert fsdp_plugin.state_dict_type == StateDictType(i + 1)
                if state_dict_type == "FULL_STATE_DICT":
                    assert fsdp_plugin.state_dict_config.offload_to_cpu
                    assert fsdp_plugin.state_dict_config.rank0_only

        # We can also override the state_dict_type,
        # typical case: user trains with sharded, but final save is with full
        fsdp_plugin = FullyShardedDataParallelPlugin(state_dict_type="FULL_STATE_DICT")
        fsdp_plugin.set_state_dict_type("SHARDED_STATE_DICT")
        assert fsdp_plugin.state_dict_type == StateDictType.SHARDED_STATE_DICT

    def test_auto_wrap_policy(self):
        fsdp_version = self.current_fsdp_version
        for model_name in [LLAMA_TESTING, BERT_BASE_CASED]:
            model = AutoModel.from_pretrained(model_name)
            layer_to_wrap = "LlamaDecoderLayer" if model_name == LLAMA_TESTING else "BertLayer"
            for policy in FSDP_AUTO_WRAP_POLICY:
                env = self.fsdp_envs[fsdp_version].copy()
                env["FSDP_AUTO_WRAP_POLICY"] = policy
                transformer_cls_to_wrap = None
                min_num_params = None
                env.pop("FSDP_TRANSFORMER_CLS_TO_WRAP", None)
                env.pop("FSDP_MIN_NUM_PARAMS", None)
                if policy == "TRANSFORMER_BASED_WRAP":
                    env["FSDP_TRANSFORMER_CLS_TO_WRAP"] = layer_to_wrap
                    transformer_cls_to_wrap = layer_to_wrap
                elif policy == "SIZE_BASED_WRAP":
                    env["FSDP_MIN_NUM_PARAMS"] = "2000"
                    min_num_params = 2000
                # First test via env
                with patch_environment(**env):
                    fsdp_plugin = FullyShardedDataParallelPlugin()
                    fsdp_plugin.set_auto_wrap_policy(model)
                if policy == "NO_WRAP":
                    assert fsdp_plugin.auto_wrap_policy is None
                else:
                    assert isinstance(fsdp_plugin.auto_wrap_policy, functools.partial)

                # Then manually set the policy
                env = self.fsdp_envs[fsdp_version].copy()
                with patch_environment(**env):
                    fsdp_plugin = FullyShardedDataParallelPlugin(
                        auto_wrap_policy=policy,
                        transformer_cls_names_to_wrap=transformer_cls_to_wrap,
                        min_num_params=min_num_params,
                    )
                    fsdp_plugin.set_auto_wrap_policy(model)
                    if policy == "NO_WRAP":
                        assert fsdp_plugin.auto_wrap_policy is None
                    else:
                        assert isinstance(fsdp_plugin.auto_wrap_policy, functools.partial)

        env = self.fsdp_envs[fsdp_version].copy()
        env["FSDP_AUTO_WRAP_POLICY"] = "TRANSFORMER_BASED_WRAP"
        env["FSDP_TRANSFORMER_CLS_TO_WRAP"] = "T5Layer"
        with patch_environment(**env):
            fsdp_plugin = FullyShardedDataParallelPlugin()
            with self.assertRaises(Exception) as cm:
                fsdp_plugin.set_auto_wrap_policy(model)
            assert "Could not find the transformer layer class T5Layer in the model." in str(cm.exception)

        env = self.fsdp_envs[fsdp_version].copy()
        with patch_environment(**env):
            fsdp_plugin = FullyShardedDataParallelPlugin(
                auto_wrap_policy="TRANSFORMER_BASED_WRAP",
                transformer_cls_names_to_wrap="T5Layer",
            )
        with self.assertRaises(Exception) as cm:
            fsdp_plugin.set_auto_wrap_policy(model)
        assert "Could not find the transformer layer class T5Layer in the model." in str(cm.exception)

        env = self.fsdp_envs[fsdp_version].copy()
        env["FSDP_AUTO_WRAP_POLICY"] = "SIZE_BASED_WRAP"
        env["FSDP_MIN_NUM_PARAMS"] = "0"
        with patch_environment(**env):
            fsdp_plugin = FullyShardedDataParallelPlugin()
            fsdp_plugin.set_auto_wrap_policy(model)
            assert fsdp_plugin.auto_wrap_policy is None

        env = self.fsdp_envs[fsdp_version].copy()
        with patch_environment(**env):
            fsdp_plugin = FullyShardedDataParallelPlugin(
                auto_wrap_policy="SIZE_BASED_WRAP",
                min_num_params=0,
            )
        fsdp_plugin.set_auto_wrap_policy(model)
        assert fsdp_plugin.auto_wrap_policy is None

    def test_auto_wrap_policy_skips_absent_no_split_modules(self):
        # `EsmModel` lists `EsmFoldTriangularSelfAttentionBlock` in `_no_split_modules`, but only `EsmForProteinFolding`
        # contains it
        model = AutoModel.from_pretrained(ESM_TESTING)
        env = self.fsdp_envs[self.current_fsdp_version].copy()
        with patch_environment(**env):
            fsdp_plugin = FullyShardedDataParallelPlugin(auto_wrap_policy="TRANSFORMER_BASED_WRAP")
        if self.current_fsdp_version == 1:
            fsdp_plugin.set_auto_wrap_policy(model)
            # Transformers stores `_no_split_modules` as a set, so the order changes between runs
            assert sorted(fsdp_plugin.transformer_cls_names_to_wrap) == ["EsmEmbeddings", "EsmLayer"]
        else:
            policy = fsdp2_prepare_auto_wrap_policy(fsdp_plugin, model)
            assert policy(model.encoder.layer[0])
            assert policy(model.embeddings)

    def test_mixed_precision(self):
        fsdp_version = self.current_fsdp_version
        if fsdp_version == 2:
            from torch.amp.grad_scaler import GradScaler as Scaler
            from torch.distributed.fsdp import MixedPrecisionPolicy as MP
        else:
            from torch.distributed.fsdp import MixedPrecision as MP
            from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler as Scaler

        for mp_dtype in dtypes:
            env = self.fsdp_envs[fsdp_version].copy()
            env["ACCELERATE_MIXED_PRECISION"] = mp_dtype
            with patch_environment(**env):
                accelerator = Accelerator()
                if mp_dtype == "fp16":
                    dtype = torch.float16
                elif mp_dtype == "bf16":
                    dtype = torch.bfloat16
                # FSDP2 leaves `output_dtype` unset, so the outputs keep the dtype they were computed in.
                extra_args = {"buffer_dtype": dtype} if fsdp_version == 1 else {}
                mp_policy = MP(param_dtype=dtype, reduce_dtype=dtype, **extra_args)
                assert accelerator.state.fsdp_plugin.mixed_precision_policy == mp_policy
                if mp_dtype == FP16:
                    assert isinstance(accelerator.scaler, Scaler)
                elif mp_dtype == BF16:
                    assert accelerator.scaler is None
                AcceleratorState._reset_state(True)

            env = self.fsdp_envs[fsdp_version].copy()
            with patch_environment(**env):
                plugin = FullyShardedDataParallelPlugin(mixed_precision_policy=mp_dtype)
                assert plugin.mixed_precision_policy == mp_policy
            with patch_environment(**env):
                plugin = FullyShardedDataParallelPlugin(
                    mixed_precision_policy={"param_dtype": dtype, "reduce_dtype": dtype, **extra_args}
                )
                assert plugin.mixed_precision_policy == mp_policy
            with patch_environment(**env):
                accelerator = Accelerator(fsdp_plugin=plugin)
                assert accelerator.state.fsdp_plugin.mixed_precision_policy == mp_policy
            AcceleratorState._reset_state(True)

    def test_mixed_precision_buffer_autocast_override(self):
        from torch.distributed.fsdp.fully_sharded_data_parallel import MixedPrecision
        from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler

        if self.current_fsdp_version == 2:
            return

        # We're not testing this for FSDP2 because FSDP2 doesn't support `buffer_dtype` rather only `output_dtype`
        # TODO(s1ro1): what should we do if `buffer_autocast` is set to True in FSDP2?

        for mp_dtype in dtypes:
            if mp_dtype == "fp16":
                dtype = torch.float16
            elif mp_dtype == "bf16":
                dtype = torch.bfloat16
            mp_policy = MixedPrecision(param_dtype=dtype, reduce_dtype=dtype, buffer_dtype=torch.float32)

            env = self.fsdp_envs[1].copy()
            env["ACCELERATE_MIXED_PRECISION"] = mp_dtype
            with patch_environment(**env):
                accelerator = Accelerator()
                accelerator.state.fsdp_plugin.set_mixed_precision(dtype, buffer_autocast=True, override=True)
                assert accelerator.state.fsdp_plugin.mixed_precision_policy == mp_policy
                if mp_dtype == FP16:
                    assert isinstance(accelerator.scaler, ShardedGradScaler)
                elif mp_dtype == BF16:
                    assert accelerator.scaler is None
                AcceleratorState._reset_state(True)

    def test_cpu_offload(self):
        fsdp_version = self.current_fsdp_version
        if fsdp_version == 2:
            from torch.distributed.fsdp import CPUOffloadPolicy, OffloadPolicy
        else:
            from torch.distributed.fsdp.fully_sharded_data_parallel import CPUOffload

        for flag in [True, False]:
            env = self.fsdp_envs[fsdp_version].copy()
            env["FSDP_OFFLOAD_PARAMS"] = str(flag).lower()

            # FSDP2 has a different class for not offloading, therefore we need to check for both cases
            if fsdp_version == 2 and flag:
                expected_value = CPUOffloadPolicy()
            elif fsdp_version == 2 and not flag:
                expected_value = OffloadPolicy()
            else:
                expected_value = CPUOffload(offload_params=flag)
            with patch_environment(**env):
                fsdp_plugin = FullyShardedDataParallelPlugin()
                assert fsdp_plugin.cpu_offload == expected_value

            env = self.fsdp_envs[fsdp_version].copy()
            with patch_environment(**env):
                fsdp_plugin = FullyShardedDataParallelPlugin(cpu_offload=flag)
                assert fsdp_plugin.cpu_offload == expected_value

    def test_cpu_ram_efficient_loading(self):
        fsdp_version = self.current_fsdp_version
        env = self.fsdp_envs[fsdp_version].copy()
        enable_fsdp_ram_efficient_loading()
        with patch_environment(**env):
            fsdp_plugin = FullyShardedDataParallelPlugin()
            assert fsdp_plugin.cpu_ram_efficient_loading is True
            assert os.environ.get("FSDP_CPU_RAM_EFFICIENT_LOADING") == "True"

        disable_fsdp_ram_efficient_loading()
        env = self.fsdp_envs[fsdp_version].copy()
        with patch_environment(**env):
            fsdp_plugin = FullyShardedDataParallelPlugin()
            assert fsdp_plugin.cpu_ram_efficient_loading is False
            assert os.environ.get("FSDP_CPU_RAM_EFFICIENT_LOADING") == "False"

    def test_load_sharded_optimizer_into_fresh_optimizer(self):
        env = self.fsdp_envs[self.current_fsdp_version].copy()
        env["FSDP_STATE_DICT_TYPE"] = "SHARDED_STATE_DICT"
        with patch_environment(**env):
            accelerator = Accelerator()
            model = torch.nn.Sequential(torch.nn.Linear(8, 8))
            if self.current_fsdp_version == 1:
                model = accelerator.prepare(model)
            model, optimizer = accelerator.prepare(model, torch.optim.AdamW(model.parameters(), lr=0.01))
            accelerator.backward(model(torch.ones(2, 8, device=accelerator.device)).sum())
            optimizer.step()
            optimizer.zero_grad()
            expected = deepcopy(optimizer.state_dict())
            assert expected["state"]

            with tempfile.TemporaryDirectory() as tmp_dir:
                plugin = accelerator.state.fsdp_plugin
                save_fsdp_optimizer(plugin, accelerator, optimizer, model, tmp_dir)
                fresh_optimizer = accelerator.prepare_optimizer(torch.optim.AdamW(model.parameters()))
                assert not fresh_optimizer.state
                load_fsdp_optimizer(plugin, accelerator, fresh_optimizer, model, tmp_dir)

            torch.testing.assert_close(fresh_optimizer.state_dict(), expected, rtol=0, atol=0)

    def test_ignored_modules_regex(self):
        # Check that FSDP's ignored_modules can be a string, in which case it is treated as a regex
        env = self.fsdp_envs[1].copy()
        env["FSDP_IGNORED_MODULES"] = ".*\\.q_proj$"
        with patch_environment(**env):
            accelerator = Accelerator()
            model = AutoModel.from_pretrained(LLAMA_TESTING)
            model = accelerator.prepare(model)
            if self.current_fsdp_version == 1:
                # model has 2 layers
                layers_to_ignore = {model.layers[0].self_attn.q_proj, model.layers[1].self_attn.q_proj}
                assert model._ignored_modules == layers_to_ignore
            else:
                params_to_ignore = {model.layers[0].self_attn.q_proj.weight, model.layers[1].self_attn.q_proj.weight}
                assert model._ignored_params == params_to_ignore


@require_non_cpu
@require_non_torch_xla
class FSDP2PluginIntegration(FSDPPluginIntegration):
    def setUp(self):
        super().setUp()
        self.current_fsdp_version = 2

    def test_clip_grad_value(self):
        """`clip_grad_value_` must unscale FSDP2 gradients before clipping them."""
        with patch_environment(**self.fsdp_envs[2]):
            accelerator = Accelerator(mixed_precision="fp16", kwargs_handlers=[GradScalerKwargs(init_scale=8.0)])
            model = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False))
            model, _ = accelerator.prepare(model, torch.optim.SGD(model.parameters(), lr=0.1))
            accelerator.backward(model(torch.tensor([[3.0, 0.5, -3.0, -0.5]], device=accelerator.device)).sum())
            accelerator.clip_grad_value_(model.parameters(), 1.0)
            assert model[0].weight.grad.full_tensor().tolist() == [[1.0, 0.5, -1.0, -0.5]] * 4

    def test_prepare_model_without_optimizer(self):
        """A model can be prepared without an optimizer, for evaluation, and is sharded."""
        from torch.distributed.fsdp import FSDPModule

        with patch_environment(**self.fsdp_envs[2]):
            accelerator = Accelerator()
            model = accelerator.prepare(torch.nn.Sequential(torch.nn.Linear(4, 4)))
            assert isinstance(model, FSDPModule)
            model(torch.ones(1, 4, device=accelerator.device))

    def test_prepare_model_again_with_optimizer(self):
        """A model prepared without an optimizer, for evaluation, can then be prepared with its optimizer for training,
        without applying activation checkpointing a second time."""
        env = self.fsdp_envs[2].copy()
        env["FSDP_ACTIVATION_CHECKPOINTING"] = "true"
        env["FSDP_AUTO_WRAP_POLICY"] = "TRANSFORMER_BASED_WRAP"
        env["FSDP_TRANSFORMER_CLS_TO_WRAP"] = "Linear"
        with patch_environment(**env):
            accelerator = Accelerator()
            model = accelerator.prepare(torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)))
            names = [name for name, _ in model.named_parameters()]
            model, optimizer = accelerator.prepare(model, torch.optim.SGD(model.parameters(), lr=0.1))
            assert [name for name, _ in model.named_parameters()] == names
            accelerator.backward(model(torch.ones(1, 4, device=accelerator.device)).sum())
            optimizer.step()

    def test_cpu_ram_efficient_loading_keeps_tied_and_separate_weights(self):
        """Tied weights stay tied, and a separate `lm_head` stays separate even if the config says it is tied."""
        env = self.fsdp_envs[2].copy()
        env["FSDP_CPU_RAM_EFFICIENT_LOADING"] = "true"
        config = AutoConfig.from_pretrained(LLAMA_TESTING, tie_word_embeddings=True)
        for tied in [True, False]:
            with self.subTest(tied=tied), patch_environment(**env):
                accelerator = Accelerator()
                model = AutoModelForCausalLM.from_config(config)
                if not tied:
                    model.lm_head.weight = torch.nn.Parameter(torch.randn_like(model.lm_head.weight))
                lm_head = model.lm_head.weight.detach().clone()
                model, _ = accelerator.prepare(model, torch.optim.SGD(model.parameters(), lr=0.1))
                assert (model.lm_head.weight is model.model.embed_tokens.weight) == tied
                assert torch.equal(model.lm_head.weight.full_tensor().cpu(), lm_head)

    def test_param_mapping_error_handling(self):
        """Test FSDP2's defensive error handling for parameter mapping failures in tied/non-tied cases."""
        from unittest.mock import Mock, patch

        fsdp_plugin = FullyShardedDataParallelPlugin(fsdp_version=2)
        accelerator = Accelerator()
        accelerator.state.distributed_type = DistributedType.FSDP
        accelerator.state.fsdp_plugin = fsdp_plugin

        mock_model = Mock(spec=torch.nn.Module)
        mock_model.config = Mock(tie_word_embeddings=True)
        mock_optimizer = Mock(spec=torch.optim.Optimizer)
        mock_optimizer.param_groups = []
        result = [mock_model, mock_optimizer]

        # Tied case
        old_named_params = {"model.embed_tokens.weight": 12345, "lm_head.weight": 67890, "other.weight": 11111}
        new_named_params = {"model.embed_tokens.weight": 12345, "other.weight": 11111}
        with patch.object(accelerator, "_get_named_parameters", side_effect=[old_named_params, new_named_params]):
            with patch("accelerate.accelerator.fsdp2_canonicalize_names", side_effect=lambda x: x):
                with patch("accelerate.accelerator.fsdp2_prepare_model", return_value=mock_model):
                    with patch.object(accelerator.state.fsdp_plugin, "set_auto_wrap_policy"):
                        with self.assertRaises(ValueError) as cm:
                            accelerator._prepare_fsdp2(*result)
                        error_msg = str(cm.exception)
                        self.assertIn("FSDP2 mapping failed", error_msg)
                        self.assertIn("tied embeddings", error_msg)
                        self.assertIn("lm_head.weight", error_msg)
                        self.assertIn("tie_word_embeddings = False", error_msg)

        # Non-tied case
        old_named_params = {"layer1.weight": 12345, "some_other.weight": 67890}
        new_named_params = {"layer1.weight": 12345}
        with patch.object(accelerator, "_get_named_parameters", side_effect=[old_named_params, new_named_params]):
            with patch("accelerate.accelerator.fsdp2_canonicalize_names", side_effect=lambda x: x):
                with patch("accelerate.accelerator.fsdp2_prepare_model", return_value=mock_model):
                    with patch.object(accelerator.state.fsdp_plugin, "set_auto_wrap_policy"):
                        with self.assertRaises(KeyError) as cm:
                            accelerator._prepare_fsdp2(*result)
                        error_msg = str(cm.exception)
                        self.assertIn("Parameters missing after FSDP2 wrapping", error_msg)
                        self.assertIn("some_other.weight", error_msg)

        AcceleratorState._reset_state(True)

    def test_fsdp2_uniform_dtype_upcast_bf16(self):
        """Test that fsdp2_prepare_model upcasts mixed-dtype trainable params to fp32 master weights
        when mixed_precision='bf16'. Many HF models (Llama, Mistral) store norm weights in fp32,
        and FSDP2 requires uniform orig_dtype among trainable params within each FSDP group."""
        from unittest.mock import Mock, patch

        from accelerate.utils.fsdp_utils import fsdp2_prepare_model

        # Create model with mixed dtypes: linear=bf16, norm=fp32 (simulates HF Llama)
        model = torch.nn.Sequential(
            torch.nn.Linear(4, 4),
            torch.nn.LayerNorm(4),
        )
        model[0].to(torch.bfloat16)
        dtypes_before = {p.dtype for p in model.parameters()}
        assert dtypes_before == {torch.bfloat16, torch.float32}

        mock_accelerator = Mock()
        mock_accelerator.mixed_precision = "bf16"
        mock_accelerator.torch_device_mesh = None
        mock_accelerator.device = torch.device("cpu")
        mock_accelerator.is_main_process = True

        mock_mp_policy = Mock()
        mock_mp_policy.param_dtype = torch.bfloat16
        mock_plugin = Mock()
        mock_plugin.mixed_precision_policy = mock_mp_policy
        mock_plugin.reshard_after_forward = True
        mock_plugin.cpu_offload = None
        mock_plugin.cpu_ram_efficient_loading = False
        mock_plugin.ignored_modules = None
        mock_accelerator.state.fsdp_plugin = mock_plugin

        with (
            patch("torch.distributed.fsdp.fully_shard"),
            patch("accelerate.utils.fsdp_utils.is_compiled_module", return_value=False),
            patch("accelerate.utils.fsdp_utils.fsdp2_prepare_auto_wrap_policy", return_value=None),
            patch("accelerate.utils.fsdp_utils.logger"),
        ):
            result = fsdp2_prepare_model(mock_accelerator, model)

        dtypes_after = {p.dtype for p in result.parameters()}
        assert dtypes_after == {torch.float32}, f"Expected all fp32 master weights, got {dtypes_after}"

    def test_fsdp2_uniform_dtype_upcast_fp16(self):
        """Test that fsdp2_prepare_model upcasts mixed-dtype trainable params to fp32 master weights
        when mixed_precision='fp16'."""
        from unittest.mock import Mock, patch

        from accelerate.utils.fsdp_utils import fsdp2_prepare_model

        model = torch.nn.Sequential(
            torch.nn.Linear(4, 4),
            torch.nn.LayerNorm(4),
        )
        model[0].to(torch.float16)
        dtypes_before = {p.dtype for p in model.parameters()}
        assert dtypes_before == {torch.float16, torch.float32}

        mock_accelerator = Mock()
        mock_accelerator.mixed_precision = "fp16"
        mock_accelerator.torch_device_mesh = None
        mock_accelerator.device = torch.device("cpu")
        mock_accelerator.is_main_process = True

        mock_mp_policy = Mock()
        mock_mp_policy.param_dtype = torch.float16
        mock_plugin = Mock()
        mock_plugin.mixed_precision_policy = mock_mp_policy
        mock_plugin.reshard_after_forward = True
        mock_plugin.cpu_offload = None
        mock_plugin.cpu_ram_efficient_loading = False
        mock_plugin.ignored_modules = None
        mock_accelerator.state.fsdp_plugin = mock_plugin

        with (
            patch("torch.distributed.fsdp.fully_shard"),
            patch("accelerate.utils.fsdp_utils.is_compiled_module", return_value=False),
            patch("accelerate.utils.fsdp_utils.fsdp2_prepare_auto_wrap_policy", return_value=None),
            patch("accelerate.utils.fsdp_utils.logger"),
        ):
            result = fsdp2_prepare_model(mock_accelerator, model)

        dtypes_after = {p.dtype for p in result.parameters()}
        assert dtypes_after == {torch.float32}, f"Expected all fp32 master weights, got {dtypes_after}"

    def test_fsdp2_no_dtype_cast_when_no_mixed_precision(self):
        """Test that no dtype cast happens when mixed_precision='no', preserving original model dtypes."""
        from unittest.mock import Mock, patch

        from accelerate.utils.fsdp_utils import fsdp2_prepare_model

        model = torch.nn.Sequential(
            torch.nn.Linear(4, 4),
            torch.nn.LayerNorm(4),
        )
        model[0].to(torch.bfloat16)
        dtypes_before = {p.dtype for p in model.parameters()}
        assert dtypes_before == {torch.bfloat16, torch.float32}

        mock_accelerator = Mock()
        mock_accelerator.mixed_precision = "no"
        mock_accelerator.torch_device_mesh = None
        mock_accelerator.device = torch.device("cpu")
        mock_accelerator.is_main_process = True

        mock_plugin = Mock()
        mock_plugin.mixed_precision_policy = None
        mock_plugin.reshard_after_forward = True
        mock_plugin.cpu_offload = None
        mock_plugin.cpu_ram_efficient_loading = False
        mock_plugin.ignored_modules = None
        mock_accelerator.state.fsdp_plugin = mock_plugin

        with (
            patch("torch.distributed.fsdp.fully_shard"),
            patch("accelerate.utils.fsdp_utils.is_compiled_module", return_value=False),
            patch("accelerate.utils.fsdp_utils.fsdp2_prepare_auto_wrap_policy", return_value=None),
            patch("accelerate.utils.fsdp_utils.logger"),
        ):
            result = fsdp2_prepare_model(mock_accelerator, model)

        dtypes_after = {p.dtype for p in result.parameters()}
        assert dtypes_after == {torch.bfloat16, torch.float32}, f"Expected mixed dtypes preserved, got {dtypes_after}"

    def test_fsdp2_no_dtype_cast_with_params4bit(self):
        """Test that dtype cast is skipped when model has Params4bit (QLoRA),
        to avoid destroying quantized weights."""
        from unittest.mock import Mock, patch

        from accelerate.utils.fsdp_utils import fsdp2_prepare_model

        model = torch.nn.Sequential(
            torch.nn.Linear(4, 4),
            torch.nn.LayerNorm(4),
        )
        model[0].to(torch.bfloat16)
        dtypes_before = {p.dtype for p in model.parameters()}
        assert dtypes_before == {torch.bfloat16, torch.float32}

        # Simulate Params4bit by renaming one parameter's class
        original_class = model[0].weight.__class__
        model[0].weight.__class__ = type("Params4bit", (torch.nn.Parameter,), {})

        mock_accelerator = Mock()
        mock_accelerator.mixed_precision = "bf16"
        mock_accelerator.torch_device_mesh = None
        mock_accelerator.device = torch.device("cpu")
        mock_accelerator.is_main_process = True

        mock_mp_policy = Mock()
        mock_mp_policy.param_dtype = torch.bfloat16
        mock_plugin = Mock()
        mock_plugin.mixed_precision_policy = mock_mp_policy
        mock_plugin.reshard_after_forward = True
        mock_plugin.cpu_offload = None
        mock_plugin.cpu_ram_efficient_loading = False
        mock_plugin.ignored_modules = None
        mock_accelerator.state.fsdp_plugin = mock_plugin

        try:
            with (
                patch("torch.distributed.fsdp.fully_shard"),
                patch("accelerate.utils.fsdp_utils.is_compiled_module", return_value=False),
                patch("accelerate.utils.fsdp_utils.fsdp2_prepare_auto_wrap_policy", return_value=None),
            ):
                result = fsdp2_prepare_model(mock_accelerator, model)

            dtypes_after = {p.dtype for p in result.parameters()}
            assert dtypes_after == {torch.bfloat16, torch.float32}, (
                f"Expected mixed dtypes preserved (Params4bit skip), got {dtypes_after}"
            )
        finally:
            model[0].weight.__class__ = original_class

    def test_compile_regions_fsdp2_preserves_block_class(self):
        """`compile_regions_fsdp2` must use in-place `module.compile()` so module classes are preserved.

        `fsdp2_prepare_model`'s auto_wrap_policy uses `isinstance(module, transformer_cls_to_wrap)`. If
        `OptimizedModule`-wrapped blocks were used (as `compile_regions` does), the isinstance check would
        miss them and only the root model would get FSDP-sharded — losing per-layer all-gather/compute overlap.
        """
        from accelerate.utils import compile_regions_fsdp2

        class Block(torch.nn.Module):
            def __init__(self, dim):
                super().__init__()
                self.linear = torch.nn.Linear(dim, dim)

            def forward(self, x):
                return self.linear(x)

        class Model(torch.nn.Module):
            def __init__(self, dim, n_blocks):
                super().__init__()
                self.layers = torch.nn.ModuleList([Block(dim) for _ in range(n_blocks)])
                self.head = torch.nn.Linear(dim, dim)

            def forward(self, x):
                for layer in self.layers:
                    x = layer(x)
                return self.head(x)

        model = Model(dim=8, n_blocks=4)
        block_cls_before = type(model.layers[0])

        result = compile_regions_fsdp2(model, backend="inductor")

        # In-place: same Python object returned, no wrapper
        assert result is model
        # Class identity preserved on each repeated block (the FSDP2 auto_wrap invariant)
        assert all(type(b) is block_cls_before for b in model.layers)
        assert all(isinstance(b, Block) for b in model.layers)
        assert not any(isinstance(b, torch._dynamo.eval_frame.OptimizedModule) for b in model.layers)
        # And each block + non-repeated leaf is compiled in-place
        assert all(getattr(b, "_compiled_call_impl", None) is not None for b in model.layers)
        assert getattr(model.head, "_compiled_call_impl", None) is not None


@run_first
# Skip this test when TorchXLA is available because accelerate.launch does not support TorchXLA FSDP.
@require_non_torch_xla
@require_multi_device
@slow
class FSDPIntegrationTest(TempDirTestCase):
    test_scripts_folder = path_in_accelerate_package("test_utils", "scripts", "external_deps")

    def setUp(self):
        super().setUp()
        self.performance_lower_bound = 0.70 if is_hpu_available() else 0.82
        self.fsdp1_performance_configs = [
            "fsdp_shard_grad_op_transformer_based_wrap",
            "fsdp_full_shard_transformer_based_wrap",
        ]
        # FSDP2 doesn't currently support other than full_shard/no_shard equivalents
        self.fsdp2_performance_configs = ["fsdp_full_shard_transformer_based_wrap"]
        self.performance_configs = {
            1: self.fsdp1_performance_configs,
            2: self.fsdp2_performance_configs,
        }

        self.fsdp1_peak_memory_usage_upper_bound = {
            "multi_gpu_fp16": 3200,
            "fsdp_shard_grad_op_transformer_based_wrap_fp16": 2000,
            "fsdp_full_shard_transformer_based_wrap_fp16": 1900,
            # Disabling below test as it overwhelms the RAM memory usage
            # on CI self-hosted runner leading to tests getting killed.
            # "fsdp_full_shard_cpu_offload_transformer_based_wrap_fp32": 1500,  # fp16 was leading to indefinite hang
        }
        self.fsdp2_peak_memory_usage_upper_bound = {
            "multi_gpu_fp16": 3200,
            "fsdp_full_shard_transformer_based_wrap_fp16": 1900,
        }
        self.peak_memory_usage_upper_bound = {
            1: self.fsdp1_peak_memory_usage_upper_bound,
            2: self.fsdp2_peak_memory_usage_upper_bound,
        }
        self.n_train = 160
        self.n_val = 160

        self.current_fsdp_version = 1

    def test_fsdp2_mixed_precision_bf16_with_bf16_model_loaded(self):
        """FSDP2 + `mixed_precision=bf16` with the model loaded in bf16."""
        cmd = get_launch_command(
            num_processes=2,
            num_machines=1,
            machine_rank=0,
            use_fsdp=True,
            fsdp_version=2,
            mixed_precision="bf16",
        )
        cmd.extend(
            [
                "--fsdp_reshard_after_forward=true",
                "--fsdp_auto_wrap_policy=TRANSFORMER_BASED_WRAP",
                "--fsdp_transformer_layer_cls_to_wrap=BertLayer",
                "--fsdp_cpu_ram_efficient_loading=true",
                str(self.test_scripts_folder / "test_performance.py"),
                f"--output_dir={self.tmpdir}",
                "--num_epochs=1",
                "--model_dtype=bfloat16",
            ]
        )
        # If the regression returns, this hangs forever — keep the test bounded.
        execute_subprocess_async(cmd, timeout=180)

    @require_fp16
    def test_performance(self):
        self.test_file_path = self.test_scripts_folder / "test_performance.py"
        fsdp_version = self.current_fsdp_version
        cmd = get_launch_command(
            num_processes=2, num_machines=1, machine_rank=0, use_fsdp=True, fsdp_version=self.current_fsdp_version
        )
        for config in self.performance_configs[fsdp_version]:
            cmd_config = cmd.copy()
            cmd_config.append(f"--fsdp_version={fsdp_version}")
            for i, strategy in enumerate(FSDP_SHARDING_STRATEGY):
                if fsdp_version == 2 and strategy != "FULL_SHARD":
                    continue
                if strategy.lower() in config:
                    if fsdp_version == 1:
                        cmd_config.append(f"--fsdp_sharding_strategy={strategy}")
                    else:
                        # FSDP2 uses `reshard_after_forward` instead of `sharding_strategy` and is true unless we test `NO_SHARD` (we don't)
                        cmd_config.append("--fsdp_reshard_after_forward=true")
                    break

            if "fp32" in config:
                cmd_config.append("--mixed_precision=no")
            else:
                cmd_config.append("--mixed_precision=fp16")

            if "cpu_offload" in config:
                cmd_config.append("--fsdp_offload_params=True")

            for policy in FSDP_AUTO_WRAP_POLICY:
                if policy.lower() in config:
                    cmd_config.append(f"--fsdp_auto_wrap_policy={policy}")
                    break

            if policy == "TRANSFORMER_BASED_WRAP":
                cmd_config.append("--fsdp_transformer_layer_cls_to_wrap=BertLayer")
            elif policy == "SIZE_BASED_WRAP":
                cmd_config.append("--fsdp_min_num_params=2000")

            cmd_config.extend(
                [
                    self.test_file_path,
                    f"--output_dir={self.tmpdir}",
                    f"--performance_lower_bound={self.performance_lower_bound}",
                ]
            )

            with patch_environment(omp_num_threads=1):
                execute_subprocess_async(cmd_config)

    @require_fp16
    def test_checkpointing(self):
        self.test_file_path = self.test_scripts_folder / "test_checkpointing.py"
        fsdp_version = self.current_fsdp_version
        # Regression: checkpoint markers in parent paths must not be mistaken for the DCP shard directories.
        checkpoint_output_dir = os.path.join(self.tmpdir, "optimizer_pytorch_model_fsdp_path")
        cmd = get_launch_command(
            num_processes=2,
            num_machines=1,
            machine_rank=0,
            use_fsdp=True,
            mixed_precision="fp16",
            fsdp_transformer_layer_cls_to_wrap="BertLayer",
            fsdp_version=fsdp_version,
        )

        for i, strategy in enumerate(FSDP_SHARDING_STRATEGY):
            fsdp_state_dict_types = FSDP_STATE_DICT_TYPE if fsdp_version == 1 else FSDP2_STATE_DICT_TYPE
            cmd_config = cmd.copy()
            if fsdp_version == 1:
                cmd_config.append(f"--fsdp_sharding_strategy={strategy}")
            else:
                cmd_config.append("--fsdp_reshard_after_forward=true")
            if strategy != "FULL_SHARD":
                continue
            state_dict_config_index = len(cmd_config)
            for state_dict_type in fsdp_state_dict_types:
                # Todo: Currently failing for `LOCAL_STATE_DICT` with error
                # Unexpected key(s) in state_dict: "_fsdp_wrapped_module._flat_param".
                if state_dict_type == "LOCAL_STATE_DICT":
                    continue

                cmd_config = cmd_config[:state_dict_config_index]
                cmd_config.append(f"--fsdp_state_dict_type={state_dict_type}")
                cmd_config.extend(
                    [
                        self.test_file_path,
                        f"--output_dir={checkpoint_output_dir}",
                        "--partial_train_epoch=1",
                    ]
                )
                with patch_environment(omp_num_threads=1):
                    execute_subprocess_async(cmd_config)

                cmd_config = cmd_config[:-1]
                resume_from_checkpoint = os.path.join(checkpoint_output_dir, "epoch_0")
                cmd_config.extend(
                    [
                        f"--resume_from_checkpoint={resume_from_checkpoint}",
                    ]
                )
                with patch_environment(omp_num_threads=1):
                    execute_subprocess_async(cmd_config)

    @require_fp16
    def test_peak_memory_usage(self):
        self.test_file_path = self.test_scripts_folder / "test_peak_memory_usage.py"
        fsdp_version = self.current_fsdp_version
        cmd = get_launch_command(num_processes=2, num_machines=1, machine_rank=0, fsdp_version=fsdp_version)
        for spec, peak_mem_upper_bound in self.peak_memory_usage_upper_bound[fsdp_version].items():
            cmd_config = cmd.copy()
            if "fp16" in spec:
                cmd_config.extend(["--mixed_precision=fp16"])
            else:
                cmd_config.extend(["--mixed_precision=no"])

            if "multi_gpu" in spec:
                continue
            else:
                cmd_config.extend(["--use_fsdp"])
                for i, strategy in enumerate(FSDP_SHARDING_STRATEGY):
                    if fsdp_version == 2 and strategy != "FULL_SHARD":
                        continue
                    if strategy.lower() in spec:
                        if fsdp_version == 1:
                            cmd_config.append(f"--fsdp_sharding_strategy={strategy}")
                        else:
                            cmd_config.append("--fsdp_reshard_after_forward=true")
                        break

                if "cpu_offload" in spec:
                    cmd_config.append("--fsdp_offload_params=True")

                for policy in FSDP_AUTO_WRAP_POLICY:
                    if policy.lower() in spec:
                        cmd_config.append(f"--fsdp_auto_wrap_policy={policy}")
                        break

                if policy == "TRANSFORMER_BASED_WRAP":
                    cmd_config.append("--fsdp_transformer_layer_cls_to_wrap=BertLayer")
                elif policy == "SIZE_BASED_WRAP":
                    cmd_config.append("--fsdp_min_num_params=2000")

            cmd_config.extend(
                [
                    self.test_file_path,
                    f"--output_dir={self.tmpdir}",
                    f"--peak_memory_upper_bound={peak_mem_upper_bound}",
                    f"--n_train={self.n_train}",
                    f"--n_val={self.n_val}",
                ]
            )
            with patch_environment(omp_num_threads=1):
                execute_subprocess_async(cmd_config)


@run_first
# Skip this test when TorchXLA is available because accelerate.launch does not support TorchXLA FSDP.
@require_non_torch_xla
@require_multi_device
@slow
class FSDP2IntegrationTest(FSDPIntegrationTest):
    def setUp(self):
        super().setUp()
        self.current_fsdp_version = 2

    @require_peft
    def test_peft_checkpointing(self):
        """Every rank's shard of the adapter must survive a `save_fsdp_model`/`load_fsdp_model` round-trip."""
        test_file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "peft_checkpointing.py")
        cmd = get_launch_command(
            num_processes=2,
            num_machines=1,
            machine_rank=0,
            use_fsdp=True,
            fsdp_version=2,
            fsdp_auto_wrap_policy="TRANSFORMER_BASED_WRAP",
            fsdp_transformer_layer_cls_to_wrap="Block",
        )
        cmd.append("--fsdp_reshard_after_forward=true")

        for state_dict_type in FSDP2_STATE_DICT_TYPE:
            # `transformers.Trainer` always passes `adapter_only=True`, but the flag is optional for other callers
            for adapter_only in (True, False):
                cmd_config = cmd + [
                    f"--fsdp_state_dict_type={state_dict_type}",
                    test_file_path,
                    f"--output_dir={os.path.join(self.tmpdir, state_dict_type, str(adapter_only))}",
                ]
                if adapter_only:
                    cmd_config.append("--adapter_only")
                with patch_environment(omp_num_threads=1):
                    execute_subprocess_async(cmd_config)
