# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Scoped Ascend seams for vLLM ced6857a's native UBatchRunner.

Ascend baseline: 7e37e29a7803d6897a7113088e2b771f83205bc0.
MRV2 owns preparation, threads, handoff and graph lifecycle.
Temporary bindings are scoped to AFD runners and restored on exit. The EP PD
predicate is installed once per runner process and filters by configuration.
Remove when upstream supports Ascend child inputs, streams and cancellation.
"""

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import torch
from vllm.config import CUDAGraphMode, ParallelConfig, VllmConfig
from vllm.utils import torch_utils
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker import ubatching
from vllm.v1.worker.gpu import model_runner, ubatch_utils
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
)
from vllm.v1.worker.gpu.dp_utils import DPSyncState
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.ubatch_utils import (
    UBatchSlice,
    check_ubatch_thresholds,
    get_num_ubatches,
)
from vllm.v1.worker.utils import AttentionGroup
from vllm_ascend import utils as ascend_utils
from vllm_ascend.worker.v2 import model_runner as ascend_model_runner
from vllm_ascend.worker.v2.input_batch import AscendInputBatch

from afd_plugin.compat.npu.runtime_config import (
    HCCL_ATTESTED_PD_MODULE,
    HCCL_NATIVE_PD_CONNECTOR,
    is_deepseek_v41_model,
)
from afd_plugin.config import (
    HCCL_P2P_CONNECTOR,
    is_afd_async_connector,
    parse_afd_config,
    parse_optional_afd_config,
)

if TYPE_CHECKING:
    from afd_plugin.connectors.npu.hccl_staged_transport import HcclStagedTransport
    from afd_plugin.v1.worker.npu.attention_model_runner_v2 import (
        AFDNPUAttentionModelRunnerV2,
    )
    from afd_plugin.v1.worker.npu.hccl_v41_ubatch_runner import HcclV41GraphOwner


def apply_ep_pd_dp_coordination_patch() -> None:
    """Replace only the native MRV2 target runner's bound predicate."""
    ascend_model_runner.should_skip_allreduce_across_dp_group = (
        should_skip_allreduce_across_dp_group
    )


# Upstream: vllm_ascend/utils.py:1315 at 7e37e29a, imported by MRV2's
# execute_model. EP HCCL needs one native DP stage count and padded geometry
# across all A ranks. The DSpark drafter also reuses that agreement in U1.
# Signature matches upstream; no added parameters. Delegate because the
# shared helper owns hardware, extension and recompute policy used by V1 and
# the drafter. The patch changes only the target MRV2 import binding.
# Remove when Ascend exposes a runner-owned switch for native DP coordination.
def should_skip_allreduce_across_dp_group(
    vllm_config: VllmConfig, is_draft_model: bool = False
) -> bool:
    # ### PATCH START: keep native DP coordination for HCCL EP PD
    transfer = vllm_config.kv_transfer_config
    parallel = vllm_config.parallel_config
    if (
        not is_draft_model
        and transfer is not None
        and transfer.kv_role == "kv_consumer"
        and transfer.kv_connector == HCCL_NATIVE_PD_CONNECTOR
        and transfer.kv_connector_module_path == HCCL_ATTESTED_PD_MODULE
        and parallel.enable_expert_parallel
        and parallel.tensor_parallel_size == 1
        and is_deepseek_v41_model(vllm_config)
    ):
        afd_config = parse_optional_afd_config(vllm_config, validate=False)
        if (
            afd_config is not None
            and afd_config.role == "attention"
            and afd_config.connector == HCCL_P2P_CONNECTOR
        ):
            return False
    # ### PATCH END: keep native DP coordination for HCCL EP PD
    return ascend_utils.should_skip_allreduce_across_dp_group(
        vllm_config, is_draft_model
    )


class NPUUBatchContext(ubatching.UBatchContext):
    """Keep the native registry/handoff, with NPU streams and peer failure wakeup."""

    # Native CUDA API aliases do not update vLLM's cached stream after Ascend
    # replaces torch.cuda.set_stream. Update both views of the stream together.
    def update_stream(self, stream):
        # ### PATCH START: NPU stream and native TLS agree.
        self.current_stream = stream
        torch.npu.set_stream(stream)
        torch_utils._current_stream_tls.value = stream
        # ### PATCH END: NPU stream and native TLS agree.

    def _abort(self):
        self.ready_barrier.abort()
        self.cpu_wait_event.set()
        self.cpu_signal_event.set()

    def _check_cancelled(self):
        if self.ready_barrier.broken:
            raise RuntimeError("NPU DBO peer failed; restart the A/F worker group")

    # Native __enter__ leaves its registry entry behind if barrier/device setup
    # fails. The bounded barrier also catches initialization before __enter__.
    def __enter__(self):
        # ### PATCH START: unwind failed native context entry.
        try:
            torch.npu.set_device(self.compute_stream.device)
            super().__enter__()
            self._check_cancelled()
            return self
        except BaseException:
            self._abort()
            ubatching._THREAD_ID_TO_CONTEXT.pop(threading.get_ident(), None)
            ubatching._CURRENT_CONTEXTS[self.id] = None
            raise
        # ### PATCH END: unwind failed native context entry.

    # Abort the existing handoff on a model or receive-hook failure. Waking a
    # peer does not reclaim a communication window, so this runner cannot retry.
    def __exit__(self, exc_type, exc_val, exc_tb):
        # ### PATCH START: always wake the native peer on failure.
        if exc_type is not None:
            self._abort()
        try:
            return super().__exit__(exc_type, exc_val, exc_tb)
        except BaseException:
            self._abort()
            raise
        finally:
            self.cpu_signal_event.set()
        # ### PATCH END: always wake the native peer on failure.

    # Check the same barrier before and after native yield; do not create a
    # second cancellation registry or change the normal thread schedule.
    def _cpu_yield(self):
        # ### PATCH START: a dead peer cannot park this thread again.
        self._check_cancelled()
        super()._cpu_yield()
        self._check_cancelled()
        # ### PATCH END: a dead peer cannot park this thread again.


@contextmanager
def use_npu_ubatch_sm_control() -> Iterator[None]:
    """Use the existing NPU policy while native UBatchRunner allocates streams.

    Native SMControlContextManager requires CUDA/ROCm. NPU runners and the
    paired Graph component retain their native stream construction without
    creating this unsupported GPU resource manager. Restore the exact binding
    even when construction fails.
    """
    original_sm_control = ubatch_utils.create_sm_control_context
    try:
        ubatch_utils.create_sm_control_context = lambda parallel: nullcontext()
        yield
    finally:
        ubatch_utils.create_sm_control_context = original_sm_control


@contextmanager
def use_npu_ubatch_factory(
    runner: "AFDNPUAttentionModelRunnerV2",
    *,
    hccl_transport: "HcclStagedTransport | None" = None,
    hccl_graph_owner: "HcclV41GraphOwner | None" = None,
) -> Iterator[None]:
    """Scope native construction with explicit HCCL transport/graph ownership.

    Non-HCCL callers omit ``hccl_transport`` and retain their existing
    connector admission. An optional graph owner must belong to that injected
    transport and passes the controlled runner's graph admission checks. This
    injection does not open the V4.1 model guard.
    """
    if hccl_graph_owner is not None and (
        hccl_transport is None or hccl_graph_owner.transport is not hccl_transport
    ):
        raise ValueError("native graph owner must use its injected HCCL transport")
    original_factory = model_runner.maybe_build_ubatch_runner

    # Patch reason: the native factory builds CUDA runners and excludes DP1.
    # Patch functionality: select the NPU runner, with controlled HCCL U2 at
    # DP1 or TP1/DP/EP through this scope's added hccl_transport keyword. Its optional
    # hccl_graph_owner binds the controlled Graph phase session. Ordinary
    # callers retain admission; U1/profile direct model calls are not routed.
    # Signature matches maybe_build_ubatch_runner at ced6857a; no added args
    # on the native factory. Remove when upstream supports NPU runner injection.
    def maybe_build_ubatch_runner(
        vllm_config: VllmConfig,
        device: torch.device,
        model_state: ModelState,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        max_num_reqs: int,
    ) -> ubatch_utils.UBatchRunner | None:
        # ### PATCH START: AFD NPU constructor dispatch.
        from afd_plugin.v1.worker.npu.ubatch_runner import NPUUBatchRunner

        parallel = vllm_config.parallel_config
        if hccl_transport is not None:
            from afd_plugin.v1.worker.npu.hccl_v41_ubatch_runner import (
                HcclV41UBatchRunner,
            )

            return HcclV41UBatchRunner(
                vllm_config,
                device,
                model_state,
                attn_groups,
                kv_cache_config,
                max_num_reqs,
                kernel_block_sizes=runner.kernel_block_sizes,
                timeout_s=parse_afd_config(vllm_config).afd_process_group_timeout_s,
                transport=hccl_transport,
                graph_owner=hccl_graph_owner,
            )
        if not parallel.use_ubatching or (
            parallel.data_parallel_size <= 1 and not is_afd_async_connector(vllm_config)
        ):
            return None
        return NPUUBatchRunner(
            vllm_config,
            device,
            model_state,
            attn_groups,
            kv_cache_config,
            max_num_reqs,
            kernel_block_sizes=runner.kernel_block_sizes,
            timeout_s=parse_afd_config(vllm_config).afd_process_group_timeout_s,
        )
        # ### PATCH END: AFD NPU constructor dispatch.

    try:
        model_runner.maybe_build_ubatch_runner = maybe_build_ubatch_runner
        with use_npu_ubatch_sm_control():
            yield
    finally:
        model_runner.maybe_build_ubatch_runner = original_factory


@contextmanager
def use_async_cam_dbo_dispatch(
    *,
    force_window_u2: bool = False,
    dspark_query_width: int | None = None,
    allow_target_graph: bool = True,
    keep_chunked_prefill: Callable[[], bool] | None = None,
) -> Iterator[None]:
    """Extend native DBO dispatch and keep Window U2 structurally fixed."""
    original_dispatch = model_runner.dispatch_cg_and_sync_dp

    # Patch reason: native dispatch returns early at DP=1 before DBO selection.
    # Patch functionality: apply native DBO eligibility at DP=1. Window DSpark
    # dispatches the local target shape and keeps native DP sync for the draft.
    # HCCL DSpark can keep a single prefill chunk intact before native DP sync.
    # Signature matches dispatch_cg_and_sync_dp at ced6857a.
    # Delegation exception: native descriptor/threshold selection stays upstream.
    # Removal plan: remove when native dispatch supports local DP=1 DBO.
    def dispatch_cg_and_sync_dp(
        cudagraph_manager: CudaGraphManager | None,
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
        dp_sync: DPSyncState | None = None,
    ) -> tuple[BatchExecutionDescriptor, DPSyncState | None]:
        if dspark_query_width is not None:
            # The main model uses Window, so its target batch is local even
            # when idle peers execute dummy steps. Only the A-side draft MoE
            # needs the real DP agreement. All ranks enter one native sync.
            num_ubatches = (
                get_num_ubatches(parallel_config)
                if allow_ubatching and parallel_config is not None
                else 1
            )
            target = BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE,
                num_tokens=max(num_tokens, num_ubatches),
                num_reqs=num_reqs,
                num_ubatches=num_ubatches,
                num_active_loras=num_active_loras,
            )
            if (
                allow_target_graph
                and not need_eager
                and uniform_decode
                and uniform_token_count == dspark_query_width
                and cudagraph_manager is not None
            ):
                candidate = cudagraph_manager.dispatch(
                    num_reqs=num_reqs,
                    num_tokens=num_tokens,
                    uniform_token_count=uniform_token_count,
                    num_active_loras=num_active_loras,
                    max_query_len=max_query_len,
                    num_ubatches=num_ubatches,
                )
                if (
                    candidate.cg_mode == CUDAGraphMode.FULL
                    and candidate.num_active_loras == num_active_loras
                    and candidate in cudagraph_manager.graphs
                ):
                    target = candidate
            _, sync = original_dispatch(
                None,
                num_reqs,
                target.num_tokens,
                uniform_token_count,
                dp_size,
                dp_rank,
                max_query_len=max_query_len,
                need_eager=True,
                num_active_loras=num_active_loras,
                parallel_config=parallel_config,
                allow_ubatching=False,
                uniform_decode=uniform_decode,
                dp_sync=dp_sync,
            )
            return target, sync

        # ### PATCH START: preserve the native chunk of a single DSpark prefill
        if (
            allow_ubatching
            and num_reqs == 1
            and keep_chunked_prefill is not None
            and keep_chunked_prefill()
        ):
            allow_ubatching = False
        # ### PATCH END: preserve the native chunk of a single DSpark prefill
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
            dp_sync=dp_sync,
        )
        # ### PATCH START: fixed Window U2 or native DBO eligibility.
        if force_window_u2:
            if parallel_config is None or get_num_ubatches(parallel_config) != 2:
                raise RuntimeError("Window U2 requires exactly two microbatches")
            # Window allocates two transport slots and cannot dynamically fall
            # back to U1.  Match the verified DSV4 path: a one-token decode is
            # padded to a second model token/request slot so both children run.
            desc = replace(
                desc,
                num_tokens=max(int(desc.num_tokens), int(num_tokens), 2),
                num_reqs=max(int(desc.num_reqs or num_reqs), 2)
                if num_tokens < 2
                else desc.num_reqs,
                num_ubatches=2,
            )
        elif (
            dp_size == 1
            and allow_ubatching
            and parallel_config is not None
            and check_ubatch_thresholds(parallel_config, num_tokens, uniform_decode)
            and num_tokens >= get_num_ubatches(parallel_config)
        ):
            desc = replace(desc, num_ubatches=get_num_ubatches(parallel_config))
        # ### PATCH END: fixed Window U2 or native DBO eligibility.
        return desc, sync

    model_runner.dispatch_cg_and_sync_dp = dispatch_cg_and_sync_dp
    try:
        yield
    finally:
        model_runner.dispatch_cg_and_sync_dp = original_dispatch


@contextmanager
def use_async_cam_child_dp_metadata() -> Iterator[None]:
    """Build native Async contexts without FFN expert DP coordination metadata."""
    original_metadata = ubatch_utils.DPMetadata

    class AsyncCamDPMetadata:
        # Native ced6857a UBatchRunner calls DPMetadata.make unconditionally.
        # Async FFN owns its own DP layout; DP1 without SP also fails that factory.
        # This factory alias is scoped to native child context construction;
        # the real forward_context.DPMetadata class remains untouched.
        # Signature matches DPMetadata.make except its intentional None result.
        # Remove when native UBatchRunner supports optional child DP metadata.
        @staticmethod
        def make(
            parallel_config: ParallelConfig,
            num_tokens: int,
            num_tokens_across_dp_cpu: torch.Tensor,
        ) -> None:
            # ### PATCH START: Async children do not coordinate FFN DP.
            return None
            # ### PATCH END: Async children do not coordinate FFN DP.

    ubatch_utils.DPMetadata = AsyncCamDPMetadata
    try:
        yield
    finally:
        ubatch_utils.DPMetadata = original_metadata


def verification_stage_ranges(
    rows: int, tokens: int, width: int, num_ubatches: int
) -> tuple[tuple[slice, slice], ...]:
    if (
        num_ubatches < 1
        or rows < num_ubatches
        or rows % num_ubatches
        or width < 1
        or tokens != rows * width
    ):
        raise ValueError(f"Invalid verification shape: {rows} rows, {tokens} tokens")
    rows_per_stage = rows // num_ubatches
    return tuple(
        (
            slice(start, start + rows_per_stage),
            slice(start * width, (start + rows_per_stage) * width),
        )
        for start in range(0, rows, rows_per_stage)
    )


@contextmanager
def use_npu_input_batch_slicing(
    *, verification_width: int | None = None
) -> Iterator[None]:
    original_slice = ubatch_utils._slice_input_batch
    original_create = ubatch_utils.create_ubatch_slices

    # Ascend pads query_start_loc by whole rows for a uniform FULL graph.
    # Native slicing clamps an all-padding child back onto the last live
    # request, changing its captured request count and its block-table rows.
    def create_ubatch_slices(input_batch: InputBatch, num_ubatches: int):
        rows = input_batch.num_reqs_after_padding
        tokens = input_batch.num_tokens_after_padding
        assert verification_width is not None
        return [
            UBatchSlice(reqs, toks)
            for reqs, toks in verification_stage_ranges(
                rows, tokens, verification_width, num_ubatches
            )
        ]

    # Native replace() retains the Ascend subtype but leaves seq_lens_np whole.
    # Delegation preserves native query/sequence truncation. Apply exactly its
    # CPU truncation delta to Ascend's exact lengths, including straddling requests.
    # Signature matches _slice_input_batch at ced6857a.
    def _slice_input_batch(
        input_batch: InputBatch,
        ubatch_slice: UBatchSlice,
        query_start_loc_buf: torch.Tensor,
        seq_lens_buf: torch.Tensor,
        dcp_local_seq_lens_buf: torch.Tensor | None = None,
        *,
        dcp_size: int = 1,
        dcp_rank: int = 0,
        cp_interleave: int = 1,
    ) -> InputBatch:
        # ### PATCH START: extend native slicing with Ascend host lengths.
        child = original_slice(
            input_batch,
            ubatch_slice,
            query_start_loc_buf,
            seq_lens_buf,
            dcp_local_seq_lens_buf,
            dcp_size=dcp_size,
            dcp_rank=dcp_rank,
            cp_interleave=cp_interleave,
        )
        assert isinstance(input_batch, AscendInputBatch)
        assert isinstance(child, AscendInputBatch)
        request_slice = ubatch_slice.request_slice
        truncation = (
            input_batch.seq_lens_cpu_upper_bound[request_slice]
            - child.seq_lens_cpu_upper_bound
        ).numpy()
        child.seq_lens_np = input_batch.seq_lens_np[request_slice] - truncation
        return child
        # ### PATCH END: extend native slicing with Ascend host lengths.

    ubatch_utils._slice_input_batch = _slice_input_batch
    if verification_width is not None:
        ubatch_utils.create_ubatch_slices = create_ubatch_slices
    try:
        yield
    finally:
        ubatch_utils._slice_input_batch = original_slice
        ubatch_utils.create_ubatch_slices = original_create


@contextmanager
def use_npu_ubatch_contexts() -> Iterator[None]:
    original_context = ubatching.UBatchContext
    original_stream = ubatching.current_stream
    original_runner_stream = ubatch_utils.current_stream
    try:
        ubatching.UBatchContext = NPUUBatchContext
        ubatching.current_stream = torch.npu.current_stream
        ubatch_utils.current_stream = torch.npu.current_stream
        yield
    finally:
        ubatching.UBatchContext = original_context
        ubatching.current_stream = original_stream
        ubatch_utils.current_stream = original_runner_stream


def cat_ubatch_outputs(
    outputs: list[torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]],
) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
    """Keep Ascend's nested auxiliary-output contract when native threads merge."""
    first = outputs[0]
    if isinstance(first, tuple):
        pairs = [output for output in outputs if isinstance(output, tuple)]
        assert len(pairs) == len(outputs)
        assert all(len(pair[1]) == len(first[1]) for pair in pairs)
        return (
            torch.cat([pair[0] for pair in pairs], dim=0),
            [
                torch.cat([pair[1][index] for pair in pairs], dim=0)
                for index in range(len(first[1]))
            ],
        )
    tensors = [output for output in outputs if isinstance(output, torch.Tensor)]
    assert len(tensors) == len(outputs)
    return torch.cat(tensors, dim=0)


@contextmanager
def use_npu_ubatch_output_merge() -> Iterator[None]:
    """Adapt only Ascend auxiliary-output merging; keep native input slicing."""
    previous_merge = ubatch_utils.merge_ubatch_outputs

    # Patch reason: Ascend auxiliary outputs are (Tensor, list[Tensor]), which
    # native torch.cat(parts) cannot concatenate. Preserve the tensor merge,
    # adapting only that nested contract. Signature matches
    # merge_ubatch_outputs at ced6857. Remove when upstream handles nested aux.
    def merge_ubatch_outputs(outputs: list[Any]) -> Any:
        # ### PATCH START: Ascend nested auxiliary outputs.
        return cat_ubatch_outputs(outputs)
        # ### PATCH END: Ascend nested auxiliary outputs.

    try:
        ubatch_utils.merge_ubatch_outputs = merge_ubatch_outputs
        yield
    finally:
        ubatch_utils.merge_ubatch_outputs = previous_merge
