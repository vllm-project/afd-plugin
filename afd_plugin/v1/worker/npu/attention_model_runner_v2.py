# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""NPU Attention-side model runner for AFD ModelRunnerV2 execution."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import replace
from types import MethodType
from typing import TYPE_CHECKING

import torch
import vllm.envs as envs
from vllm.config import CUDAGraphMode, ParallelConfig, VllmConfig
from vllm.forward_context import ForwardContext
from vllm.sequence import IntermediateTensors
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
from vllm.v1.worker.dp_utils import skip_dp_coordination
from vllm.v1.worker.gpu import cudagraph_utils as v2_cudagraph_utils
from vllm.v1.worker.gpu import model_runner as v2_model_runner
from vllm.v1.worker.gpu.dp_utils import DPSyncState
from vllm_ascend.worker.v2.attn_utils import initialize_kernel_block_table_buffers
from vllm_ascend.worker.v2.model_runner import NPUModelRunner as NPUModelRunnerV2
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator

from afd_plugin.compat.npu.profiler import (
    create_afd_npu_profiler,
    step_afd_npu_profiler,
    stop_afd_npu_profiler,
)
from afd_plugin.compat.patches.npu.mrv2_ubatching import (
    use_async_cam_dbo_dispatch,
    use_npu_ubatch_factory,
)
from afd_plugin.config import AFDConfig, parse_afd_config
from afd_plugin.connectors import (
    AFDConnectorBase,
    AFDConnectorFactory,
    AFDForwardContextMetadata,
)
from afd_plugin.forward_context import use_afd_metadata_provider
from afd_plugin.v1.worker.attention_metadata import (
    AFDMetadataProviderMixin,
    _resolve_world_ranks,
)
from afd_plugin.v1.worker.attention_model_runner_v2 import (
    _AFDCaptureEventTracker,
    _use_afd_capture_input_preparation,
    _use_afd_ubatch_preparation,
)
from afd_plugin.v1.worker.npu.dspark_speculator import AFDDSparkSpeculator
from afd_plugin.validation import is_v41_mega_attention

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator

    from afd_plugin.v1.worker.npu.ubatch_runner import NPUUBatchRunner

_AFD_FULLGRAPH_HOOK_MARKER = "_afd_fullgraph_replay_hook_active"


@contextmanager
def _use_afd_fullgraph_replay_hook(
    runner: AFDNPUAttentionModelRunnerV2,
    real_tokens: int,
) -> Iterator[None]:
    """Scope AFD full ACL-graph replay control to one graph manager instance."""

    manager = runner.cudagraph_manager
    if manager is None:
        raise RuntimeError(
            "AFD ACL graph replay hook requires an initialized graph manager",
        )
    manager_state = manager.__dict__
    if _AFD_FULLGRAPH_HOOK_MARKER in manager_state:
        raise RuntimeError("AFD ACL graph replay hook is already active")

    had_instance_override = "run_fullgraph" in manager_state
    previous_instance_override = manager_state.get("run_fullgraph")
    original_run_fullgraph = manager.run_fullgraph
    manager_state[_AFD_FULLGRAPH_HOOK_MARKER] = True

    # Patch reason: native FULL replay bypasses the ordinary forward, so its
    # attention-parameter update needs fresh AFD real/padded token metadata.
    # Patch functionality: stage that metadata on this manager's replay scope;
    # synchronous connectors also publish one padded control payload.
    # Signature: matches the Ascend ModelAclGraphManager.run_fullgraph override.
    # Upstream source: vllm_ascend/worker/v2/aclgraph_utils.py at
    # 86f638ed289d480cac305f2a94b1fdbfbe74f3b5.
    # Delegation exception: native replay remains wholly in the saved bound
    # method; this scope owns only the AFD pre-replay control seam.
    # Removal/upstream plan: delete this hook when vLLM exposes a per-manager
    # callback immediately before FULL graph replay.
    def run_fullgraph(
        self,
        desc: v2_cudagraph_utils.BatchExecutionDescriptor,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        # ### PATCH START: publish one AFD pre-replay payload.
        if desc.num_ubatches > 1:
            # Native execute already prepared live stages and published their
            # complete A/F transaction. Resolve their captured graph tasks at
            # this graph-manager seam without publishing duplicate control.
            assert runner.ubatch_runner is not None
            return runner.ubatch_runner.run_fullgraph(self, desc)
        previous_is_graph_replaying = getattr(
            runner,
            "_afd_is_graph_replaying",
            False,
        )
        try:
            padded_tokens = int(desc.num_tokens)
            metadata = runner.build_afd_metadata(None, real_tokens)
            metadata.tokens_lens = [padded_tokens]
            runner._afd_pending_metadata = metadata
            runner._afd_suppress_metadata_send = True
            runner._is_warmup = False
            runner._afd_is_graph_capturing = False
            runner._afd_is_graph_replaying = True
            if runner.connector.control_plane is not None:
                runner.send_dp_metadata(
                    runner.build_capture_dp_metadata(padded_tokens),
                    None,
                )
            result = original_run_fullgraph(desc)
        finally:
            runner._afd_is_graph_replaying = previous_is_graph_replaying
        # ### PATCH END: publish one AFD pre-replay payload.
        return result

    try:
        manager.run_fullgraph = MethodType(run_fullgraph, manager)
        yield
    finally:
        if had_instance_override:
            manager.run_fullgraph = previous_instance_override
        else:
            del manager.run_fullgraph
        del manager_state[_AFD_FULLGRAPH_HOOK_MARKER]


@contextmanager
def _use_camp2p_dp_padding(attention_size: int, ffn_size: int) -> Iterator[None]:
    """Pad each CAMP2P receiver group equally before input preparation (FFN TP=1)."""
    original_dispatch = v2_model_runner.dispatch_cg_and_sync_dp

    # Patch reason: native execute calls this module-level function before input
    # preparation; no runner method exposes that boundary.
    # Patch functionality: apply CAMP2P group padding to the agreed eager batch.
    # Signature: matches vLLM v0.36.0 dispatch_cg_and_sync_dp exactly.
    # Upstream source: vllm/v1/worker/gpu/dp_utils.py;
    # 770a0d5eab903ce8c34f7fd24334cb190dabae94.
    # Delegation exception: preserve native graph selection and DP collectives.
    # Removal plan: replace when native dispatch exposes a padding callback.
    def dispatch_cg_and_sync_dp(
        cudagraph_manager: v2_cudagraph_utils.CudaGraphManager | None,
        num_reqs: int,
        num_tokens: int,
        uniform_token_count: int | None,
        dp_size: int,
        dp_rank: int,
        max_query_len: int | None = None,
        need_eager: bool = False,
        num_active_loras: int = 0,
        parallel_config: ParallelConfig | None = None,
        allow_ubatching: bool = False,
        uniform_decode: bool = False,
        allow_skip_drafts: bool = False,
        dp_sync_state: DPSyncState | None = None,
    ) -> tuple[v2_cudagraph_utils.BatchExecutionDescriptor, DPSyncState | None]:
        desc, sync = original_dispatch(
            cudagraph_manager,
            num_reqs,
            num_tokens,
            uniform_token_count,
            dp_size,
            dp_rank,
            max_query_len=max_query_len,
            need_eager=need_eager,
            num_active_loras=num_active_loras,
            parallel_config=parallel_config,
            allow_ubatching=allow_ubatching,
            uniform_decode=uniform_decode,
            allow_skip_drafts=allow_skip_drafts,
            dp_sync_state=dp_sync_state,
        )
        # ### PATCH START: equal CAMP2P strides for eager and graph fallback.
        if desc.cg_mode == CUDAGraphMode.NONE and sync is not None:
            attention_tp = attention_size // dp_size
            # Rank a sends to FFN a % ffn_size. Contiguous Attention TP peers
            # must also pad equally; non-aligned TP blocks connect all groups.
            num_groups = ffn_size // attention_tp if ffn_size % attention_tp == 0 else 1
            padded_counts = (
                sync.num_tokens_across_dp.reshape(-1, num_groups)
                .amax(dim=0)
                .repeat(dp_size // num_groups)
            )
            desc = replace(desc, num_tokens=int(padded_counts[dp_rank].item()))
            sync = replace(sync, num_tokens_across_dp=padded_counts)
        # ### PATCH END: equal CAMP2P strides for eager and graph fallback.
        return desc, sync

    try:
        v2_model_runner.dispatch_cg_and_sync_dp = dispatch_cg_and_sync_dp
        yield
    finally:
        v2_model_runner.dispatch_cg_and_sync_dp = original_dispatch


class AFDNPUAttentionModelRunnerV2(AFDMetadataProviderMixin, NPUModelRunnerV2):
    """Thin AFD seam over native vLLM-Ascend ModelRunnerV2.

    Native V2 retains request state, input preparation, Attention/KV handling,
    sampling, and output ownership. The inherited AFD metadata methods are
    pure connector/context plumbing and are reused without porting V1's
    execution, dummy, or graph lifecycle methods.
    """

    afd_expected_role = "attention"
    max_num_tokens: int
    dbo_slot_rows: int
    ubatch_runner: NPUUBatchRunner | None
    speculator: BaseSpeculator | None

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(vllm_config, device)
        connector: AFDConnectorBase | None = None
        try:
            self.afd_config = self.parse_config(self.vllm_config)
            rank, _ = _resolve_world_ranks()
            local_rank = int(device.index)
            connector = AFDConnectorFactory.create_connector(
                rank,
                local_rank,
                self.vllm_config,
                self.afd_config,
            )
            self.connector = connector
            # The connector rendezvous is deferred to the end of ``load_model()``
            # so Attention and FFN weight loading overlap, matching the V1
            # Attention runner lifecycle.
            if connector.control_plane is None and not self.afd_config.async_dp:
                raise RuntimeError(
                    "AFD ModelRunnerV2 requires a control-plane-driven connector",
                )
            self._is_warmup = False
            self._afd_is_graph_capturing = False
            self._afd_is_profile = False
            self._afd_is_graph_replaying = False
            self._afd_pending_metadata: AFDForwardContextMetadata | None = None
            self._afd_suppress_metadata_send = False
            self._afd_transaction_counter = 0
            self.prof = create_afd_npu_profiler("attention")
            if isinstance(self.speculator, AscendDSparkSpeculator):
                # Replace the native speculator before load_model owns any
                # draft weights/KV. Keep Ascend's draft-specific config, which
                # can disable compilation independently of the target model.
                self.speculator = AFDDSparkSpeculator(
                    self.speculator.vllm_config,
                    self.device,
                    afd_context=self._afd_draft_context,
                    afd_runner=self,
                )
                self.speculator.update_stream = self.update_stream
        except BaseException:
            try:
                if connector is not None:
                    connector.close()
            finally:
                super().shutdown()
            raise

    @contextmanager
    def _afd_draft_context(self, dummy_run: bool, is_profile: bool) -> Iterator[None]:
        previous_metadata = self._afd_pending_metadata
        previous_suppress_send = self._afd_suppress_metadata_send
        previous_is_warmup = self._is_warmup
        previous_is_profile = self._afd_is_profile
        self._afd_pending_metadata = None
        self._afd_suppress_metadata_send = False
        self._is_warmup = dummy_run
        self._afd_is_profile = is_profile
        try:
            with (
                skip_dp_coordination(),
                use_afd_metadata_provider(self.install_afd_metadata_on_forward_context),
            ):
                yield
        finally:
            self._afd_pending_metadata = previous_metadata
            self._afd_suppress_metadata_send = previous_suppress_send
            self._is_warmup = previous_is_warmup
            self._afd_is_profile = previous_is_profile

    def _afd_num_tokens_for_context(self, forward_context: ForwardContext) -> int:
        # Ascend 86f638ed NPUModelRunner.execute_model delegates to the vLLM
        # 770a0d5e GPUModelRunner.execute_model token chain:
        # scheduler_output.total_num_scheduled_tokens ->
        # dispatch_cg_and_sync_dp(..., need_eager=is_profile or skip_compiled)
        # -> ordinary ModelCudaGraphManager.dispatch() or the forced-eager
        # descriptor -> BatchExecutionDescriptor.num_tokens ->
        # prepare_inputs(...).num_tokens_after_padding. For eager execution,
        # CAMP2P many-to-one execution pads the descriptor and DP counts before
        # native input preparation, including eager fallback and dummy ranks.
        batch_descriptor = forward_context.batch_descriptor
        if batch_descriptor is None:
            raise RuntimeError(
                "AFD ModelRunnerV2 requires a native eager BatchDescriptor",
            )
        return int(batch_descriptor.num_tokens)

    # Native MRV2 KV maintenance creates a context without a model forward or
    # BatchDescriptor. It must not create/publish an A/F transaction; ordinary
    # compute contexts still require their native eager descriptor.
    def install_afd_metadata_on_forward_context(
        self, forward_context: ForwardContext
    ) -> None:
        if (
            forward_context.batch_descriptor is None
            and forward_context.attn_metadata is None
            and self.vllm_config.kv_transfer_config is not None
        ):
            return
        super().install_afd_metadata_on_forward_context(forward_context)

    @staticmethod
    def parse_config(vllm_config: VllmConfig) -> AFDConfig:
        return parse_afd_config(vllm_config, expected_role="attention")

    # Patch reason: native V2 load_model has no AFD connector lifecycle.
    # Patch functionality: preserve native model loading, then rendezvous the
    # AFD connector after both worker roles have loaded their weights.
    def load_model(
        self,
        load_dummy_weights: bool = False,
        *args,
        **kwargs,
    ) -> None:
        super().load_model(load_dummy_weights, *args, **kwargs)
        if self.connector.is_initialized:
            return
        from afd_plugin.connectors.npu.async_mega import CAMAsyncMegaAFDConnector

        if isinstance(self.connector, CAMAsyncMegaAFDConnector):
            error = None
            try:
                self.connector.prepare_layers(
                    self.model.get_mega_expert_weights(self.connector.role_rank)
                )
            except Exception as exc:
                # Publish conversion failures before peers enter HCCL.
                error = exc
            self.connector.init_afd_connector(preparation_error=error)
            self.dbo_slot_rows = self.connector.capacity
        else:
            self.connector.init_afd_connector()

    # Upstream vllm-ascend 86f638ed worker/v2/model_runner.py::profile_run.
    # Before KV binding the native dummy forward has no ubatch runner. Limit
    # only this profile to one slot and reserve both scratch lanes before the
    # snapshot. Delegate the full native profile to preserve sampler and MC2
    # setup. Remove once profiling understands connector slot capacities.
    def profile_run(self, randomize_inputs: bool = False) -> None:
        # ### PATCH START: pre-KV single-slot profile
        if not (
            is_v41_mega_attention(self.vllm_config, self.afd_config)
            and self.parallel_config.use_ubatching
        ):
            return super().profile_run(randomize_inputs=randomize_inputs)
        parent = self.max_num_tokens
        self.max_num_tokens = min(parent, self.dbo_slot_rows)
        try:
            if self.model.use_flashmla:
                from vllm.v1.worker.workspace import current_workspace_manager

                attn = self.model.model.layers[0].self_attn
                attn.flashmla_prefill_workspace.reserve(attn.head_dim)
                current_workspace_manager().reserve_ubatch_workspaces(lane=0)
            super().profile_run(randomize_inputs=randomize_inputs)
            torch.npu.synchronize()
            free, total = torch.npu.mem_get_info()
            self.dbo_cold_peak = (
                total
                - free
                - torch.npu.memory_reserved()
                + torch.npu.max_memory_reserved()
            )
        finally:
            self.max_num_tokens = parent
        # ### PATCH END: pre-KV single-slot profile

    # Native MRV2 imports its factory by value; scope that binding while
    # preserving Ascend's KV initialization (too large to copy). The native
    # runner reserves kernel mapping storage for its own builders, so extend
    # the same allocation to the stage-local builders before graph capture.
    # Signature matches vllm_ascend/worker/v2/model_runner.py::
    # NPUModelRunner.initialize_kv_cache at 86f638ed, which delegates to
    # vllm/v1/worker/gpu/model_runner.py at 770a0d5e.
    # Restore the alias even on failure.
    def initialize_kv_cache(
        self,
        kv_cache_config: KVCacheConfig,
        kv_cache_allocation_context: AbstractContextManager | None = None,
    ) -> None:
        # ### PATCH START: create the native NPU ubatch adapter.
        with use_npu_ubatch_factory(self):
            super().initialize_kv_cache(kv_cache_config, kv_cache_allocation_context)
        if self.ubatch_runner is not None:
            # Use the native request capacity, including FIA's padding row,
            # and the actual manager widths before any graph uses these tensors.
            max_metadata_reqs = (
                self.pcp_manager.input_buffers.max_num_reqs
                if self.pcp_manager is not None
                else self.max_num_reqs
            ) + 1
            initialize_kernel_block_table_buffers(
                (
                    group
                    for stage in self.ubatch_runner.stage_attn_groups
                    for groups in stage
                    for group in groups
                ),
                max_metadata_reqs,
                [table.gpu.shape[1] for table in self.block_tables.block_tables],
            )
        # ### PATCH END: create the native NPU ubatch adapter.

    # Patch reason: vLLM 770a0d5e prepares FULL graph inputs before each warmup
    # and formal capture forward, outside torch.cuda.graph, but does not expose
    # that lifecycle to AFD's control plane.
    # Patch functionality: temporarily wrap the exact upstream input-preparation
    # symbol so each native FULL descriptor publishes one warmup and one capture
    # payload before its forward, while the provider installs the pending AFD
    # sidecar without sending control from inside torch.cuda.graph.
    # Signature: matches Ascend NPUModelRunner.capture_model and its vLLM
    # GPUModelRunner.capture_model delegate, including profile_only.
    # Upstream: vllm_ascend/worker/v2/model_runner.py at
    # 86f638ed289d480cac305f2a94b1fdbfbe74f3b5; delegated
    # vllm/v1/worker/gpu/model_runner.py at
    # 770a0d5eab903ce8c34f7fd24334cb190dabae94.
    # Delegation exception: Ascend's wrappers and native capture remain in
    # super(); this wrapper owns only the temporary AFD lifecycle seam.
    # Removal/upstream plan: delete this wrapper when vLLM exposes graph
    # warmup/capture metadata hooks around prepare_inputs_to_capture.
    def capture_model(self, *, profile_only: bool = False) -> int:
        # ### PATCH START: publish AFD FULL graph warmup/capture control.
        # Native capture runs the target and then the draft. Both require
        # one eager warmup per descriptor before the paired capture event.
        if envs.VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME:
            raise RuntimeError(
                "AFD ACL graphs warm up every captured shape; unset "
                "VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME",
            )
        manager = self.cudagraph_manager
        # Native graph-memory profiling captures only this descriptor prefix.
        capture_descs = manager._capture_descs.get(CUDAGraphMode.FULL, [])[
            : manager._max_full_descs_to_capture
        ]
        if not capture_descs:
            raise RuntimeError(
                "AFD NPU ModelRunnerV2 ACL graph expected at least one FULL "
                "capture descriptor",
            )
        for desc in capture_descs:
            if desc.cg_mode != CUDAGraphMode.FULL:
                raise RuntimeError(
                    "AFD NPU ModelRunnerV2 ACL graph expected only FULL capture "
                    "descriptors",
                )
        event_tracker = _AFDCaptureEventTracker(capture_descs)
        previous_metadata = self._afd_pending_metadata
        previous_suppress_send = self._afd_suppress_metadata_send
        previous_is_warmup = self._is_warmup
        previous_is_graph_capturing = self._afd_is_graph_capturing
        previous_is_graph_replaying = self._afd_is_graph_replaying
        # Ascend patch/worker/patch_input_batch.py already supplies
        # AscendInputBatch in both native dummy/capture branches.
        try:
            with (
                _use_afd_capture_input_preparation(self, event_tracker),
                _use_afd_ubatch_preparation(self, event_tracker),
                use_afd_metadata_provider(
                    self.install_afd_metadata_on_forward_context,
                ),
            ):
                result = super().capture_model(profile_only=profile_only)
                event_tracker.assert_complete()
            return result
        finally:
            self._afd_pending_metadata = previous_metadata
            self._afd_suppress_metadata_send = previous_suppress_send
            self._is_warmup = previous_is_warmup
            self._afd_is_graph_capturing = previous_is_graph_capturing
            self._afd_is_graph_replaying = previous_is_graph_replaying
        # ### PATCH END: publish AFD FULL graph warmup/capture control.

    # Patch reason: native V2 creates ForwardContext inside execute_model, so
    # AFD must install its sidecar at that exact context-construction seam.
    # Patch functionality: delegate all request/input/Attention/KV/sampling/
    # output work to native V2 while temporarily installing AFD metadata.
    # Signature: match NPUModelRunner.execute_model in vllm_ascend/worker/v2/
    # model_runner.py at 86f638ed289d480cac305f2a94b1fdbfbe74f3b5. Ascend
    # consumes num_dummy_reqs before delegating to vLLM 0.36.0, whose
    # GPUModelRunner.execute_model defines the return type.
    # Delegation exception: keep native execution and use its metadata bypass
    # for idle DBO steps until Ascend supports lightweight V4.1 idle metadata.
    # Async CAM uses the native DP opt-out for requests and profile/dummy
    # execution. The scope leaves TP collectives and the configured topology intact.
    # Removal/upstream plan: delete this wrapper when vLLM exposes a plugin
    # ForwardContext/set_forward_context sidecar/provider hook.
    @torch.inference_mode()
    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        is_profile: bool = False,
        context_len: int = 0,
        num_dummy_reqs: int | None = None,
        valid_dummy_state_slots: bool = False,
        randomize_inputs: bool = False,
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | IntermediateTensors | None:
        # ### PATCH START: scope AFD metadata provider/replay and profiler step.
        step_afd_npu_profiler(self.prof)
        if (
            dummy_run
            and not is_profile
            and self.vllm_config.parallel_config.enable_dbo
            and is_v41_mega_attention(self.vllm_config, self.afd_config)
            and self.model.use_flashmla
            and self.model_state.is_runtime_idle_dp_run
        ):
            # Keep Engram and A/F handoffs, but avoid initializing a third
            # set of full-capacity metadata for an idle, non-DBO forward.
            # An active parent replay still needs prepare() to reset its rows.
            replay = self.model_state.decoder_replay_state
            if replay is None or replay.slots is None:
                skip_attn_for_dummy_run = True
        use_fullgraph_replay_hook = (
            self.vllm_config.compilation_config.cudagraph_mode
            in (CUDAGraphMode.FULL, CUDAGraphMode.FULL_DECODE_ONLY)
            and self.cudagraph_manager is not None
        )
        previous_metadata = self._afd_pending_metadata
        previous_suppress_send = self._afd_suppress_metadata_send
        previous_is_warmup = self._is_warmup
        previous_is_graph_capturing = self._afd_is_graph_capturing
        previous_is_graph_replaying = getattr(self, "_afd_is_graph_replaying", False)
        previous_is_profile = self._afd_is_profile
        self._afd_is_profile = bool(is_profile)
        self._afd_is_graph_replaying = False

        replay_scope = (
            _use_afd_fullgraph_replay_hook(
                self,
                int(scheduler_output.total_num_scheduled_tokens),
            )
            if use_fullgraph_replay_hook
            else nullcontext()
        )
        try:
            with (
                self.connector.attention_step()
                if self.connector is not None
                else nullcontext(),
                skip_dp_coordination() if self.afd_config.async_dp else nullcontext(),
                _use_camp2p_dp_padding(
                    self.afd_config.num_attention_ranks, self.afd_config.num_ffn_ranks
                )
                if not self.afd_config.async_dp
                and self.afd_config.num_attention_ranks > self.afd_config.num_ffn_ranks
                else nullcontext(),
                replay_scope,
                use_async_cam_dbo_dispatch()
                if self.afd_config.async_dp and self.ubatch_runner is not None
                else nullcontext(),
                _use_afd_ubatch_preparation(self),
                use_afd_metadata_provider(
                    self.install_afd_metadata_on_forward_context,
                ),
            ):
                return super().execute_model(
                    scheduler_output,
                    intermediate_tensors,
                    dummy_run=dummy_run,
                    skip_attn_for_dummy_run=skip_attn_for_dummy_run,
                    is_profile=is_profile,
                    context_len=context_len,
                    num_dummy_reqs=num_dummy_reqs,
                    valid_dummy_state_slots=valid_dummy_state_slots,
                    randomize_inputs=randomize_inputs,
                )
        finally:
            self._afd_pending_metadata = previous_metadata
            self._afd_suppress_metadata_send = previous_suppress_send
            self._is_warmup = previous_is_warmup
            self._afd_is_graph_capturing = previous_is_graph_capturing
            self._afd_is_graph_replaying = previous_is_graph_replaying
            self._afd_is_profile = previous_is_profile
        # ### PATCH END: scope AFD metadata provider/replay and profiler step.

    # Patch reason: native V2 shutdown does not know about AFD's profiler,
    # connector, pending metadata sidecar, or stage-local graph inputs.
    # Patch functionality: preserve delegated native cleanup and guarantee all
    # AFD cleanup layers run when any earlier layer raises.
    # Signature: matches Ascend NPUModelRunner.shutdown and its vLLM
    # GPUModelRunner.shutdown delegate.
    # Upstream: vllm_ascend/worker/v2/model_runner.py at
    # 86f638ed289d480cac305f2a94b1fdbfbe74f3b5; delegated
    # vllm/v1/worker/gpu/model_runner.py at
    # 770a0d5eab903ce8c34f7fd24334cb190dabae94.
    # Delegation exception: super().shutdown retains Ascend's C8-view cleanup
    # and native resource release; this override has only AFD-specific finalizers.
    # Removal/upstream plan: delete this wrapper if AFD-owned lifecycle moves
    # to a shared composition/factory owner; it never copies native cleanup.
    def shutdown(self) -> None:
        # ### PATCH START: guarantee profiler/native/connector cleanup.
        try:
            stop_afd_npu_profiler(self.prof)
        finally:
            try:
                if self.ubatch_runner is not None:
                    self.ubatch_runner.abort_pending_run()
            finally:
                try:
                    super().shutdown()
                    # Native shutdown synchronizes and releases its graph
                    # manager. Drop the child owner too: it retains model/KV
                    # state, captured MLA registries and persistent RoPE inputs.
                    # If native completion fails, retain it for process cleanup.
                    self.ubatch_runner = None
                finally:
                    self._afd_pending_metadata = None
                    self.connector.close()
        # ### PATCH END: guarantee profiler/native/connector cleanup.


__all__ = ["AFDNPUAttentionModelRunnerV2"]
