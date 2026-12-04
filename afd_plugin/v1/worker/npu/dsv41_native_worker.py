# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Native V4.1 control and Prefill adapters for the pinned Ascend runtime."""

from contextlib import AbstractContextManager
from unittest.mock import patch

import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import FusedMoEConfig
from vllm.sequence import IntermediateTensors
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.utils import report_usage_stats
from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils
from vllm.v1.worker.workspace import init_workspace_manager
from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.models.deepseek_v41.mixed_quant_attention import (
    MixedQuantPackedCacheOps,
)
from vllm_ascend.models.deepseek_v41.model import DeepseekV41Attention
from vllm_ascend.ops.fused_moe import moe_comm_method
from vllm_ascend.worker.v2.model_runner import NPUModelRunner as NPUModelRunnerV2
from vllm_ascend.worker.worker import NPUWorker

from afd_plugin.compat.npu.runtime_config import (
    is_deepseek_v41_model,
    uses_deepseek_v41_dspark_pd,
    validate_deepseek_v41_pd,
)
from afd_plugin.compat.patches.npu.dspark_weight_sharing import should_share
from afd_plugin.model_executor.models.npu.dsv41_packed_cache import (
    AFDMixedQuantPackedCacheOps,
)
from afd_plugin.v1.worker.npu.dspark_pd_runner import DsparkPdRunnerMixin


class DSV41NativeEPDSparkControlWorker(NPUWorker):
    """Use a bounded vocabulary comparison in the native EP control."""

    # Upstream: NPUWorker.load_model, worker/worker.py @ Ascend 7e37e29a.
    # Reason: native EP DSpark can exhaust HBM comparing loaded weights.
    # Functionality: scope the comparison override to this worker's model load.
    # Signature: matches upstream; no added parameters.
    # Delegate to native load to retain model, sleep and weight-transfer ownership.
    # Cost: startup CPU copies; inference is unchanged.
    # Removal: retire with the DSpark vocabulary comparison patch.
    def load_model(self) -> None:
        # ### PATCH START: scope native DSpark weight comparison
        speculative = self.vllm_config.speculative_config
        if (
            is_deepseek_v41_model(self.vllm_config)
            and self.vllm_config.parallel_config.enable_expert_parallel
            and speculative is not None
            and speculative.use_dspark()
        ):
            init_logger("vllm.afd_dsv41_native_control").info(
                "Native EP DSpark control uses chunked CPU vocabulary comparisons."
            )
            with patch.object(eagle_utils, "_should_share", should_share):
                super().load_model()
            return
        # ### PATCH END: scope native DSpark weight comparison
        super().load_model()


# Ascend 7e37e29a, ops/fused_moe/moe_comm_method.py:53, exact signature.
# The target and DSpark drafter can own equal expert partitions with distinct
# routing widths. Key native communication state by width so registration of
# the drafter cannot replace the target dispatcher. Remove when upstream keys
# its registry by experts_per_token.
def _dspark_moe_config_key(
    moe_comm_type: MoECommType | None, moe_config: FusedMoEConfig | None
) -> tuple[MoECommType | None, tuple[int, ...]]:
    # ### PATCH START: distinguish DSpark target and draft routing widths
    if moe_config is None:
        return moe_comm_type, (0, 0)
    return moe_comm_type, (
        moe_config.num_experts,
        moe_config.num_local_experts,
        moe_config.experts_per_token,
    )
    # ### PATCH END: distinguish DSpark target and draft routing widths


def _use_dspark_moe_config_key() -> AbstractContextManager:
    return patch.object(moe_comm_method, "_moe_config_key", _dspark_moe_config_key)


class DSV41NativeEPDSparkPDRunner(DsparkPdRunnerMixin, NPUModelRunnerV2):
    """Keep native target/draft execution and publish attested draft prefixes."""

    # Ascend 7e37e29a, worker/v2/model_runner.py:1010, exact signature.
    # Profiling and idle DP ranks both propose dummy draft tokens after
    # execute_model returns. Keep the native keys for the entire dummy call.
    # Delegate native EPLB, coordination and proposal to the upstream owner.
    def _dummy_run(
        self,
        num_tokens: int,
        *args,
        skip_attn: bool = False,
        uniform_decode: bool = False,
        context_len: int = 0,
        skip_eplb: bool = False,
        is_profile: bool = False,
        **kwargs,
    ):
        # ### PATCH START: retain the communication keys across the draft proposal
        with _use_dspark_moe_config_key():
            return super()._dummy_run(
                num_tokens,
                *args,
                skip_attn=skip_attn,
                uniform_decode=uniform_decode,
                context_len=context_len,
                skip_eplb=skip_eplb,
                is_profile=is_profile,
                **kwargs,
            )
        # ### PATCH END: retain the communication keys across the draft proposal

    # Ascend 7e37e29a, worker/v2/model_runner.py:269, exact signature.
    # Bind the loaded target and drafter after native load configures their
    # ModelState. Delegate load to keep native weight and Engram ownership.
    # One startup binding. Remove when Mooncake accepts native prefix writers.
    def load_model(self, load_dummy_weights: bool = False, *args, **kwargs) -> None:
        # ### PATCH START: single-use native DSpark P binding
        if self._dspark_pd_load_started:
            raise RuntimeError("DSpark PD model loading is single-use")
        self._dspark_pd_load_started = True
        # ### PATCH END: single-use native DSpark P binding
        # ### PATCH START: register distinct native target and draft dispatchers
        with _use_dspark_moe_config_key():
            super().load_model(load_dummy_weights, *args, **kwargs)
        # ### PATCH END: register distinct native target and draft dispatchers
        # ### PATCH START: bind the loaded DSpark model
        self._bind_dspark_pd_model()
        # ### PATCH END: bind the loaded DSpark model

    # Ascend 7e37e29a, worker/v2/model_runner.py:352, exact signature.
    # Bind the connector and preserve the native draft groups before the
    # delegated native cache allocation/registration and scratch-page plan.
    # One startup binding. Remove when the native plan owns these draft pages.
    def initialize_kv_cache(
        self,
        kv_cache_config: KVCacheConfig,
        kv_cache_allocation_context: AbstractContextManager | None = None,
    ) -> None:
        # ### PATCH START: retain registered draft pages
        assert self.dspark_pd_consumer is not None
        try:
            self._bind_dspark_pd_cache(kv_cache_config)
            super().initialize_kv_cache(kv_cache_config, kv_cache_allocation_context)
        except BaseException:
            self.dspark_pd_consumer.fail()
            raise
        # ### PATCH END: retain registered draft pages

    # Ascend 7e37e29a, worker/v2/model_runner.py:486, exact signature.
    # Retain the parent allocation through native sampling. Delegate the
    # native Attention/MoE path in full. Adds host ownership checks only.
    # Remove when native execution exposes the original parent to Mooncake.
    @torch.inference_mode()
    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        is_profile: bool = False,
        context_len: int = 0,
        valid_dummy_state_slots: bool = False,
    ):
        # ### PATCH START: retain the native producer parent
        with (
            _use_dspark_moe_config_key(),
            self._dspark_pd_execution(
                scheduler_output, dummy_run=dummy_run, is_profile=is_profile
            ),
        ):
            return super().execute_model(
                scheduler_output,
                intermediate_tensors,
                dummy_run=dummy_run,
                skip_attn_for_dummy_run=skip_attn_for_dummy_run,
                is_profile=is_profile,
                context_len=context_len,
                valid_dummy_state_slots=valid_dummy_state_slots,
            )
        # ### PATCH END: retain the native producer parent

    # Ascend 7e37e29a, worker/v2/model_runner.py:310, exact signature.
    # Delegate native sampling, then do the existing draft prefix projection,
    # write-report agreement and Ready publication. Retire with native Ready.
    def sample_tokens(self, grammar_output):
        # ### PATCH START: publish the complete native draft prefix
        with _use_dspark_moe_config_key(), self._dspark_pd_sampling():
            return super().sample_tokens(grammar_output)
        # ### PATCH END: publish the complete native draft prefix


class DSV41NativeEPDSparkPDProducerWorker(DSV41NativeEPDSparkControlWorker):
    """Native TP1/EP Prefill worker with Mooncake DSpark publication."""

    # Ascend 7e37e29a, worker/worker.py:491, exact signature.
    # Keep native device/workspace initialization and usage reporting. Select
    # the V2 PD runner before weights or caches exist. This changes startup only.
    # Remove when the upstream worker exposes V2 runner injection.
    def init_device(self):
        # ### PATCH START: validate and select the native DSpark P runner
        transfer = self.vllm_config.kv_transfer_config
        if (
            not self.use_v2_model_runner
            or not uses_deepseek_v41_dspark_pd(self.vllm_config)
            or not self.vllm_config.parallel_config.enable_expert_parallel
            or transfer is None
            or transfer.kv_role != "kv_producer"
            or "afd" in self.vllm_config.additional_config
        ):
            raise ValueError("native DSpark PD requires a V2 EP producer")
        validate_deepseek_v41_pd(self.vllm_config)
        # ### PATCH END: validate and select the native DSpark P runner
        self.device = self._init_device()
        num_ubatches = 1
        init_workspace_manager(self.device, num_ubatches)
        # ### PATCH START: select the prefix-aware native runner
        self.model_runner = DSV41NativeEPDSparkPDRunner(self.vllm_config, self.device)
        # ### PATCH END: select the prefix-aware native runner
        if self.rank == 0:
            report_usage_stats(self.vllm_config)

    # Ascend 7e37e29a, worker/worker.py:365, exact signature.
    # Check pending publication before native shutdown releases KV storage.
    # Delegate resource cleanup. Remove with the native producer-ready guard.
    def shutdown(self) -> None:
        # ### PATCH START: guard native producer storage release
        # Native shutdown may run on a worker whose device setup failed.
        runner = getattr(self, "model_runner", None)
        if isinstance(runner, DSV41NativeEPDSparkPDRunner):
            runner._check_dspark_pd_quiescent()
        # ### PATCH END: guard native producer storage release
        super().shutdown()


class DSV41NativeTP4ControlWorker(NPUWorker):
    """Retain native execution and adapt only each packed Attention backend."""

    # Upstream: NPUWorker.load_model, worker/worker.py @ Ascend 7e37e29a.
    # Reason: the TP4 native control supplies 16 heads to a 64-head A5 wheel.
    # Functionality: select the existing head adapter after native weight load,
    # before profiling or inference, without changing native classes globally.
    # Signature: matches upstream exactly; no added parameters.
    # Delegation exception: native load owns sleep pools and weight transfer;
    # duplicating those owners for per-instance backend selection is unsuitable.
    # Cost: one module walk at load; qsmla has the documented 4x head work.
    # Removal: retire this control worker when the A5 wheel accepts 16 heads.
    def load_model(self) -> None:
        # ### PATCH START: native TP4 control scope
        if self.vllm_config.parallel_config.tensor_parallel_size != 4:
            raise ValueError("DSV41 native query-head control requires TP4")
        # ### PATCH END: native TP4 control scope
        super().load_model()
        # ### PATCH START: per-Attention control head adapter
        adapted = 0
        for module in self.model_runner.model.modules():
            if (
                isinstance(module, DeepseekV41Attention)
                and module.packed_cache_ops is MixedQuantPackedCacheOps
            ):
                module.packed_cache_ops = AFDMixedQuantPackedCacheOps
                adapted += 1
        if not adapted:
            raise ValueError("DSV41 native TP4 control found no A5 packed Attention")
        init_logger("vllm.afd_dsv41_native_control").info(
            "Native TP4 control: installed 16-to-64 query-head adapter on %d "
            "Attention layers; native model, MoE and Engram retained.",
            adapted,
        )
        # ### PATCH END: per-Attention control head adapter
