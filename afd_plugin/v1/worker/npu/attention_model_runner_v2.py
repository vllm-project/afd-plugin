# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""NPU Attention-side model runner for AFD ModelRunnerV2 execution."""

from __future__ import annotations

import multiprocessing as mp
import os
import re
from collections.abc import Iterator
from concurrent.futures import Future
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import replace
from os import _exit
from threading import Thread
from types import MethodType
from typing import TYPE_CHECKING, cast

import torch
from vllm.config import CUDAGraphMode, ParallelConfig, VllmConfig
from vllm.forward_context import ForwardContext
from vllm.sequence import IntermediateTensors
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.dp_utils import skip_dp_coordination
from vllm.v1.worker.gpu import cudagraph_utils as v2_cudagraph_utils
from vllm.v1.worker.gpu import model_runner as v2_model_runner
from vllm.v1.worker.gpu.dp_utils import DPSyncState
from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector
from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import (
    global_te,
)
from vllm_ascend.worker.v2.attn_utils import initialize_kernel_block_table_buffers
from vllm_ascend.worker.v2.model_runner import NPUModelRunner as NPUModelRunnerV2

from afd_plugin.compat.npu.profiler import (
    create_afd_npu_profiler,
    step_afd_npu_profiler,
    stop_afd_npu_profiler,
)
from afd_plugin.compat.patches.npu.mrv2_ubatching import (
    use_async_cam_dbo_dispatch,
    use_npu_ubatch_factory,
)
from afd_plugin.compat.patches.npu.v41_full_graph import (
    use_v41_a5_padding_mask,
    use_v41_full_graph_support,
    use_v41_prefill_ubatch_graphs,
)
from afd_plugin.compat.patches.npu.v41_prompt_tail import (
    use_v41_prompt_tail_metadata,
)
from afd_plugin.compat.patches.npu.v41_shutdown import drain_before_engram_shutdown
from afd_plugin.config import AFDConfig, is_v41_attention, parse_afd_config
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

if TYPE_CHECKING:
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector import (
        KVCacheRecvingThread,
        MooncakeConnector,
    )

    from afd_plugin.v1.worker.npu.ubatch_runner import NPUUBatchRunner

_AFD_FULLGRAPH_HOOK_MARKER = "_afd_fullgraph_replay_hook_active"
_HYBRID_DRAIN_TIMEOUT_S = 60.0
_STALLED_KV_EXIT_CODE = 70  # EX_SOFTWARE, as for an undrainable DBO stage.


def _join_hybrid_receiver(
    receiver: KVCacheRecvingThread, parallel_config: ParallelConfig
) -> None:
    """Drain a quiesced Ascend 7dcdb690 receiver under one deadline."""
    completion: Future[None] = Future()

    def drain() -> None:
        try:
            # A peer handler may resubmit to the pool until its last request.
            # task_done() precedes the final notification, so join both.
            receiver.request_queue.join()
            receiver.executor.shutdown(wait=True)
        except BaseException as exc:
            completion.set_exception(exc)
        else:
            completion.set_result(None)

    waiter = Thread(target=drain, name="afd-hybrid-drain", daemon=True)
    waiter.start()
    waiter.join(timeout=_HYBRID_DRAIN_TIMEOUT_S)
    if waiter.is_alive():
        # Unwinding could free storage used by an outstanding transfer.
        # Python also joins executor threads at exit, potentially forever.
        # Only fail-stop a supervised worker. vLLM 62d4bc3c names these in
        # WorkerProc.make_worker_process and CoreEngineProcManager. A uni
        # executor runs its worker in the dedicated DP engine process.
        proc = mp.current_process()
        message = (
            f"AFD Hybrid KV drain timed out after {_HYBRID_DRAIN_TIMEOUT_S}s "
            f"in {proc.name} (pid={os.getpid()}); KV and model still live"
        )
        if mp.parent_process() is not None and (
            (proc.daemon and re.fullmatch(r"VllmWorker-[0-9]+", proc.name))
            or (
                parallel_config.distributed_executor_backend == "uni"
                and re.fullmatch(r"EngineCore_DP[0-9]+", proc.name)
            )
        ):
            # Avoid the logging lock in a stalled process.
            try:
                os.write(
                    2, f"{message}; exiting worker ({_STALLED_KV_EXIT_CODE})\n".encode()
                )
            finally:
                _exit(_STALLED_KV_EXIT_CODE)
        raise TimeoutError(message)
    completion.result(timeout=0)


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
    # Signature: matches the vLLM ModelCudaGraphManager.run_fullgraph base.
    # Upstream source: vllm/v1/worker/gpu/cudagraph_utils.py,
    # ModelCudaGraphManager.run_fullgraph; commit
    # 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca.
    # Delegation exception: native replay remains wholly in the saved bound
    # method; this scope owns only the AFD pre-replay control seam.
    # Removal/upstream plan: delete this hook when vLLM exposes a per-manager
    # callback immediately before FULL graph replay.
    def run_fullgraph(
        self,
        desc: v2_cudagraph_utils.BatchExecutionDescriptor,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]] | IntermediateTensors:
        # ### PATCH START: publish one AFD pre-replay payload.
        if desc.num_ubatches > 1:
            # Native execute already prepared live stages and published their
            # complete A/F transaction. Resolve their captured graph tasks at
            # this graph-manager seam without publishing duplicate control.
            assert runner.ubatch_runner is not None
            session = getattr(runner.connector, "_session", None)
            set_valid = getattr(session, "set_graph_valid_tokens", None)
            set_valid_per_window = getattr(
                session, "set_graph_valid_tokens_per_window", None
            )
            # Native slices include DP/graph padding. Their lengths are
            # execution capacities, not valid payload rows. The prepare seam
            # records the real per-stage extent before replay.
            pending_metadata = runner._afd_pending_metadata
            valid_tokens = getattr(
                pending_metadata, "tokens_unpadded_lens", None
            )
            if valid_tokens is None or len(valid_tokens) != desc.num_ubatches:
                raise RuntimeError(
                    "AFD FULL graph replay requires one unpadded token count "
                    "per microbatch"
                )
            counts = [int(count) for count in valid_tokens]
            prepared = getattr(runner.ubatch_runner, "_prepared_state", None)
            slices = getattr(prepared, "slices", None)
            if slices is None:
                slices = getattr(runner.ubatch_runner, "slices", None)
            if slices is not None:
                if len(slices) != desc.num_ubatches:
                    raise RuntimeError(
                        "AFD FULL graph replay microbatch/metadata count mismatch"
                    )
                capacities = [
                    int(slice_.token_slice.stop - slice_.token_slice.start)
                    for slice_ in slices
                ]
                if any(
                    count < 0 or count > capacity
                    for count, capacity in zip(counts, capacities, strict=True)
                ):
                    raise RuntimeError(
                        "AFD FULL graph replay valid token count exceeds its "
                        "captured microbatch capacity"
                    )
            set_valid_per_stage = getattr(
                session, "set_graph_valid_tokens_per_stage", None
            )
            if callable(set_valid_per_stage):
                set_valid_per_stage(counts)
            elif callable(set_valid):
                for stage_idx, count in enumerate(counts):
                    set_valid(count, stage_idx)
            elif callable(set_valid_per_window):
                set_valid_per_window(counts)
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
            session = getattr(runner.connector, "_session", None)
            set_valid = getattr(session, "set_graph_valid_tokens", None)
            if callable(set_valid):
                set_valid(real_tokens)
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
    # Signature: matches vLLM v0.34.0 dispatch_cg_and_sync_dp exactly.
    # Upstream source: vllm/v1/worker/gpu/dp_utils.py;
    # 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca.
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
    ubatch_runner: NPUUBatchRunner | None
    _afd_shutdown_started = False
    _afd_shutdown_complete = False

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
            if (
                self.speculative_config is not None
                and self.speculative_config.use_dspark()
            ):
                # Replace the native speculator before load_model owns any
                # draft weights/KV. Native sample_tokens remains unchanged.
                self.speculator = AFDDSparkSpeculator(
                    self.vllm_config,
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
        # Ascend 7dcdb690 NPUModelRunner.execute_model delegates to the vLLM
        # 62d4bc3c GPUModelRunner.execute_model token chain:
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
        if not self.connector.is_initialized:
            if (
                self.speculative_config is not None
                and self.speculative_config.use_dspark()
                and self.model_config.hf_text_config.model_type
                in ("deepseek_v41", "deepseek_v41_text")
            ):
                # With Engram in HBM the draft loader's cached blocks can
                # starve HCCL, which allocates outside the PyTorch pool.
                torch.npu.empty_cache()
            self.connector.init_afd_connector()

    # Native MRV2 imports its factory by value; scope that binding while
    # preserving Ascend's KV initialization (too large to copy). The native
    # runner reserves kernel mapping storage for its own builders, so extend
    # the same allocation to the stage-local builders before graph capture.
    # Signature matches vllm_ascend/worker/v2/model_runner.py::
    # NPUModelRunner.initialize_kv_cache at 7dcdb690, which delegates to
    # vllm/v1/worker/gpu/model_runner.py at 62d4bc3c.
    # Restore the alias even on failure.
    def initialize_kv_cache(
        self,
        kv_cache_config: KVCacheConfig,
        kv_cache_allocation_context: AbstractContextManager | None = None,
    ) -> None:
        # ### PATCH START: create the native NPU ubatch adapter.
        full_graph_scope = (
            use_v41_full_graph_support()
            if (
                is_v41_attention(self.vllm_config)
                and self.vllm_config.compilation_config.cudagraph_mode
                == CUDAGraphMode.FULL
            )
            else nullcontext()
        )
        prefill_graph_scope = (
            use_v41_prefill_ubatch_graphs()
            if (
                is_v41_attention(self.vllm_config)
                and self.afd_config.connector_extra_config.get("cam_v2_pd_role") == "pa"
                and self.vllm_config.compilation_config.cudagraph_mode
                == CUDAGraphMode.FULL
            )
            else nullcontext()
        )
        with full_graph_scope, prefill_graph_scope, use_npu_ubatch_factory(self):
            super().initialize_kv_cache(kv_cache_config, kv_cache_allocation_context)
        if self.ubatch_runner is not None:
            # Use the native request capacity, including FIA's padding row,
            # and the actual manager widths before any graph uses these tensors.
            max_metadata_reqs = (
                self.pcp_manager.max_num_local_reqs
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

    # Patch reason: vLLM 62d4bc3c prepares FULL graph inputs before each warmup
    # and formal capture forward, outside torch.cuda.graph, but does not expose
    # that lifecycle to AFD's control plane.
    # Patch functionality: temporarily wrap the exact upstream input-preparation
    # symbol so each native FULL descriptor publishes one warmup and one capture
    # payload before its forward, while the provider installs the pending AFD
    # sidecar without sending control from inside torch.cuda.graph.
    # Signature: matches Ascend NPUModelRunner.capture_model and its vLLM
    # GPUModelRunner.capture_model delegate, including profile_only.
    # Upstream: vllm_ascend/worker/v2/model_runner.py at
    # 7dcdb690caf879a17ab07382880d5773f5202e20; delegated
    # vllm/v1/worker/gpu/model_runner.py at
    # 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca.
    # Delegation exception: Ascend's wrappers and native capture remain in
    # super(); this wrapper owns only the temporary AFD lifecycle seam.
    # Removal/upstream plan: delete this wrapper when vLLM exposes graph
    # warmup/capture metadata hooks around prepare_inputs_to_capture.
    def capture_model(self, *, profile_only: bool = False) -> int:
        # ### PATCH START: publish AFD FULL graph warmup/capture control.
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
                use_v41_prompt_tail_metadata()
                if is_v41_attention(self.vllm_config)
                else nullcontext(),
                use_v41_a5_padding_mask()
                if (
                    is_v41_attention(self.vllm_config)
                    and self.vllm_config.compilation_config.cudagraph_mode
                    == CUDAGraphMode.FULL
                )
                else nullcontext(),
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
    # Signature: matches vLLM GPUModelRunner.execute_model, including
    # randomize_inputs and the dummy-state parameters forwarded by Ascend.
    # Upstream source: vllm/v1/worker/gpu/model_runner.py,
    # GPUModelRunner.execute_model; commit
    # 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca. Ascend delegates this contract
    # in vllm_ascend/worker/v2/model_runner.py at
    # 7dcdb690caf879a17ab07382880d5773f5202e20.
    # Delegation exception: the upstream method is intentionally not copied;
    # only this narrow provider/profiler wrapper is AFD-specific.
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
        valid_dummy_state_slots: bool = False,
        randomize_inputs: bool = False,
    ) -> ModelRunnerOutput | IntermediateTensors | None:
        # ### PATCH START: scope AFD metadata provider/replay and profiler step.
        step_afd_npu_profiler(self.prof)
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
                use_v41_prompt_tail_metadata()
                if is_v41_attention(self.vllm_config)
                else nullcontext(),
                use_v41_a5_padding_mask()
                if (
                    is_v41_attention(self.vllm_config)
                    and self.vllm_config.compilation_config.cudagraph_mode
                    == CUDAGraphMode.FULL
                )
                else nullcontext(),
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

    def _drain_hybrid_kv(self) -> None:
        # Ascend 7dcdb690 leaves the Hybrid consumer daemon parked on its
        # queue. After the final request drains, its strong engine reference
        # can outlive the NPU runtime. Drop only that reference, leaving
        # the process-wide engine under Ascend's ownership. Remove once
        # upstream provides Hybrid worker shutdown.
        if isinstance(self.kv_connector, ActiveKVConnector):
            worker = cast(
                "MooncakeConnector", self.kv_connector.kv_connector
            ).connector_worker
            if worker is not None and worker.kv_recv_thread is not None:
                receiver = worker.kv_recv_thread
                _join_hybrid_receiver(receiver, self.vllm_config.parallel_config)
                receiver.engine = None
        global_te.unregister_buffer()

    def _full_da_release_authorized(self) -> bool:
        """Require this completed benchmark's mapped worker and isolated runtime."""
        import json
        import re
        from pathlib import Path

        tag = os.environ.get("ABC_RUN_TOKEN", "")
        if not re.fullmatch(r"g01[a-zA-Z0-9_-]{1,48}", tag):
            return False
        runtime = Path(__file__).resolve().parents[4]
        if (
            runtime.name != "runtime"
            or runtime.parent.name != "stop_" + tag
            or runtime.parents[1].name != "g01"
        ):
            return False
        run = runtime.parents[2] / tag / "run"
        if (
            run.resolve() != run
            or (run / "abort").exists()
            or (run / "finished").exists()
            or any(run.glob("afd_abort_*.marker"))
            or not (
                (run / "bench.ok").is_file()
                or (
                    (run / "debug.ok").is_file()
                    and (run / "profile.http.ok").is_file()
                )
            )
        ):
            return False
        try:
            workers = json.loads((run / "worker_maps.json").read_bytes())
            if set(workers) != set(map(str, range(8))):
                return False
            mine = [k for k, v in workers.items() if v["ns"] == os.getpid()]
            if len(mine) != 1 or mine[0] not in ("1", "3"):
                return False
            if workers[mine[0]]["role"] != "da":
                return False
            # The launcher updates this snapshot as individual services exit.
            status = run / "exit.json"
            if status.exists():
                codes = json.loads(status.read_bytes())
                if (
                    set(codes) != {"pa", "da", "ffn"}
                    or codes["da"] is not None
                    or any(code not in (None, 0) for code in codes.values())
                ):
                    return False
        except (KeyError, OSError, TypeError, ValueError, AttributeError):
            return False
        return True

    def _release_full_da_transfer(self) -> None:
        """One-shot experiment on idle V4.1 FULL DA, Ascend 7dcdb690 only."""
        config = self.vllm_config
        kv = getattr(config, "kv_transfer_config", None)
        if (
            not kv
            or kv.kv_connector != "MooncakeHybridConnector"
            or kv.kv_role != "kv_consumer"
            or config.compilation_config.cudagraph_mode != CUDAGraphMode.FULL
            or not self.afd_config.async_dp
            or self.afd_config.connector_extra_config.get("cam_v2_pd_role") != "da"
            or not is_v41_attention(config)
            or config.model_config.enforce_eager
        ):
            return

        import sys
        import weakref

        def mark(stage: str) -> None:
            os.write(2, f"AFD_KV_EXIT pid={os.getpid()} stage={stage}\n".encode())

        # Incomplete workload, abort, fatal worker exception or stale
        # process map: preserve the original shutdown, fail this experiment.
        if sys.exc_info()[0] is not None or not self._full_da_release_authorized():
            mark("failed")
            return
        # WorkerProc's RPC loop has ended and DBO has joined. Refuse to tear
        # down a live request or a transport shared with another connector.
        if (
            self.req_states.req_id_to_index
            or self.execute_model_state is not None
            or getattr(config, "ec_transfer_config", None) is not None
            or not isinstance(self.kv_connector, ActiveKVConnector)
        ):
            raise RuntimeError("DA Hybrid KV teardown requires sole idle owner")
        worker = cast(
            "MooncakeConnector", self.kv_connector.kv_connector
        ).connector_worker
        if (
            worker is None
            or worker.kv_recv_thread is None
            or worker.kv_send_thread is not None
        ):
            raise RuntimeError("Expected a dedicated DA Hybrid receiver")
        receiver = worker.kv_recv_thread
        mark("idle")

        # The pinned receiver daemon parks on get(). Its work pool can still
        # issue the last PA notification after the final queue.task_done().
        q = receiver.request_queue
        with q.all_tasks_done:
            if not q.all_tasks_done.wait_for(
                lambda: q.unfinished_tasks == 0, timeout=_HYBRID_DRAIN_TIMEOUT_S
            ):
                raise TimeoutError("DA Hybrid receiver queue did not drain")
        receiver.executor.shutdown(wait=True)
        if (
            q.unfinished_tasks
            or not q.empty()
            or any(receiver.peer_request_queues.values())
            or receiver.active_peer_request_handlers
            or receiver.request_task_counts
            or receiver.finished_request_markers
            or receiver.task_tracker.reqs_to_process
        ):
            raise RuntimeError("DA Hybrid work still pending after pool shutdown")
        mark("drained")
        torch.accelerator.synchronize()
        mark("synced")

        # Keep all registration destinations and the original owners alive
        # through public unregistration, including any disconnect callbacks.
        engine = receiver.engine
        regions = tuple(global_te.registered_buffers)
        if (
            engine is None
            or engine is not worker.engine
            or engine is not global_te.transfer_engine
            or not global_te._initialization_attempted
            or not global_te.is_register_buffer
            or not regions
            or len({ptr for ptr, _ in regions}) != len(regions)
            or any(ptr <= 0 or size <= 0 for ptr, size in regions)
        ):
            raise RuntimeError("DA Hybrid registration or engine owner mismatch")
        watch = weakref.ref(engine)
        # CPython 3.12: receiver, worker, singleton, local and temporary arg.
        # Treat another strong owner as a failed isolation experiment.
        refs = sys.getrefcount(engine)
        if refs != 5:
            raise RuntimeError(f"Unexpected DA Hybrid engine reference count {refs}")
        if not self._full_da_release_authorized():
            raise RuntimeError("DA Hybrid shutdown authorization changed")
        global_te.unregister_buffer()
        mark("unregistered")
        with global_te.transfer_engine_lock, global_te.register_buffer_lock:
            if (
                global_te.is_register_buffer
                or tuple(global_te.registered_buffers) != regions
                or engine is not receiver.engine
                or engine is not worker.engine
                or engine is not global_te.transfer_engine
                or sys.getrefcount(engine) != 5
            ):
                raise RuntimeError("DA Hybrid state changed during unregister")
            # Leave Ascend's initialization-attempt latch set. No teardown
            # retry, engine recreation, hidden native ABI calls or forced exit.
            receiver.engine = None
            worker.engine = None
            global_te.transfer_engine = None
        mark("before_drop")
        # Last reference drops outside both locks, before graph/KV disposal.
        del engine
        if watch() is not None:
            raise RuntimeError("DA Hybrid Python engine still alive")
        mark("python_released")

    def _release_model_resources(self) -> None:
        super().shutdown()
        # Keep child inputs and metadata alive until native completion.
        self.ubatch_runner = None
        self._afd_pending_metadata = None

    # Patch reason: native V2 shutdown does not know about AFD's profiler,
    # connector, pending metadata sidecar, or stage-local graph inputs.
    # Patch functionality: a failed join or transfer drain must retain its
    # dependencies. Only the profiler is independent of the worker lifecycle.
    # Signature: matches Ascend NPUModelRunner.shutdown and its vLLM
    # GPUModelRunner.shutdown delegate.
    # Upstream: vllm_ascend/worker/v2/model_runner.py at
    # 7dcdb690caf879a17ab07382880d5773f5202e20; delegated
    # vllm/v1/worker/gpu/model_runner.py at
    # 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca.
    # Delegation exception: super().shutdown retains Ascend's C8-view cleanup
    # and native resource release; this override has only AFD-specific finalizers.
    # Removal/upstream plan: delete this wrapper if AFD-owned lifecycle moves
    # to a shared composition/factory owner; it never copies native cleanup.
    def shutdown(self) -> None:
        # ### PATCH START: release dependents before their storage.
        if self._afd_shutdown_complete:
            return
        if self._afd_shutdown_started:
            # A partial unregister is not safe to replay on this worker.
            raise RuntimeError("AFD shutdown incomplete; restart the worker group")
        self._afd_shutdown_started = True
        drain_first = drain_before_engram_shutdown(self.vllm_config)
        try:
            stop_afd_npu_profiler(self.prof)
        finally:
            runner = self.ubatch_runner
            if runner is not None:
                shutdown = getattr(runner, "shutdown", None)
                if shutdown is None:
                    runner.abort_pending_run()
                else:
                    shutdown()
            if drain_first:
                # Only a successful quiet handshake allows us to retire KV.
                self.connector.close()
                kv = self.vllm_config.kv_transfer_config
                if kv and kv.kv_connector == "MooncakeHybridConnector":
                    self._drain_hybrid_kv()
                self._release_model_resources()
            else:
                try:
                    self._release_full_da_transfer()
                except Exception:
                    os.write(2, f"AFD_KV_EXIT pid={os.getpid()} stage=failed\n".encode())
                    raise
                # Keep the original model-before-CAM close order.
                try:
                    self._release_model_resources()
                finally:
                    self.connector.close()
            self._afd_shutdown_complete = True
        # ### PATCH END: release dependents before their storage.


__all__ = ["AFDNPUAttentionModelRunnerV2"]
