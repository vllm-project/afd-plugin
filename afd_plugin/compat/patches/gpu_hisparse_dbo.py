# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""HiSparse under CUDA GLM-5.x DBO on vLLM 0.34.0.

Upstream pin: 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca.

HiSparse keeps the attention KV on the host and a hot copy on the GPU. Each
layer's runtime and cache handle hold the state of the running forward (batch
sizes, swap rows, staged-swap flags), and index rank-wide tables (request
state, block tables, resident slot mapping) with the request and token rows of
that forward. DBO micro-batches interleave layer by layer on those same
objects and count their rows from zero, so the second micro-batch reads and
overwrites the first one's rows. Native vLLM 0.34 DBO has the same gap.

``install_hisparse_ubatch_state`` keeps the native runtimes, handles and
index groups and makes their attributes resolve per micro-batch. Per-forward
state gets one value per micro-batch, next to the native one of the step
thread. A step-thread reset clears the micro-batches' handle state.
Rank-wide buffers resolve to the calling micro-batch's rows, at its
token or request offset in the parent batch; these are views, so the residency
kernel on the side stream needs no extra GPU work to wait for. Native forward
code is not copied, apart from the swap-row allocation and the swap reset.

The HiSparse connector builds the whole-step view for host mirroring from
the worker's token count and request IDs on a micro-batched step.

Upstream fix: https://github.com/vllm-project/vllm/pull/71629. Remove when
the pinned vLLM contains it.
"""

from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import Any

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import (
    HiSparseConnector,
)
from vllm.forward_context import ForwardContext
from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup
from vllm.v1.hisparse.runtime import HiSparseCacheHandle, HiSparseRuntime
from vllm.v1.worker.ubatching import dbo_current_ubatch_id, dbo_enabled

from afd_plugin.forward_context import get_afd_metadata_from_forward_context

_NATIVE_START_LOAD_KV = HiSparseConnector.start_load_kv


@dataclass
class _ForwardState:
    dummy_batch: bool = False
    decode_batch: bool = False
    prefetch_decode_group: bool = False
    num_actual_tokens: int = 0
    num_decode_tokens: int = 0
    req_id_per_token: torch.Tensor | None = None
    host_mirror_required: bool = False
    # The step thread submits layer mirrors once for both micro-batches.
    submit_layer_mirror: Callable[[], None] | None = None


@dataclass
class _SwapState:
    _swap_staged: bool = False
    _swap_step: int = 0
    _layer_ready_event: torch.Event | None = None


def ubatch_rows(buffer: torch.Tensor, per_request: bool = False) -> torch.Tensor:
    """The calling micro-batch's rows of a buffer the rank indexes by the
    parent batch's tokens, or by its requests."""
    if not dbo_enabled():
        return buffer
    stage = get_afd_metadata_from_forward_context()
    assert stage is not None
    starts = stage.requests_start_loc if per_request else stage.tokens_start_loc
    return buffer[starts[0] :] if starts[0] else buffer


class _PerUBatch:
    """Expose the flat v0.34 fields backed by one state per micro-batch.

    Existing step-thread attributes stay in place, including those created
    before installation. Reset all related fields together between steps.
    """

    def __init__(
        self, name: str, factory: type[_ForwardState] | type[_SwapState]
    ) -> None:
        self.name = name
        self.factory = factory
        self.key = f"_afd_ubatch_{factory.__name__}"

    def _state(self, obj: object) -> _ForwardState | _SwapState:
        states = vars(obj).setdefault(self.key, {})
        index = dbo_current_ubatch_id()
        if index not in states:
            states[index] = self.factory()
        return states[index]

    def __get__(self, obj: object, owner: type | None = None) -> object:
        if obj is None:
            return self
        if not dbo_enabled():
            return vars(obj)[self.name]
        return getattr(self._state(obj), self.name)

    def __set__(self, obj: object, value: object) -> None:
        if not dbo_enabled():
            vars(obj)[self.name] = value
            # Keep each lane's CUDA event across forwards. begin_forward
            # resets both swap fields on the lane that will use them.
            if self.factory is _ForwardState or self.name == "_layer_ready_event":
                vars(obj).pop(self.key, None)
            return
        setattr(self._state(obj), self.name, value)


class _UBatchRows:
    """A rank-wide buffer that a micro-batch reads from its own first row."""

    def __init__(self, name: str, per_request: bool = False) -> None:
        self.name = name
        self.per_request = per_request

    def __get__(self, obj: object, owner: type | None = None) -> object:
        if obj is None:
            return self
        try:
            buffer = vars(obj)[self.name]
        except KeyError:
            raise AttributeError(self.name) from None
        return buffer if buffer is None else ubatch_rows(buffer, self.per_request)

    def __set__(self, obj: object, value: object) -> None:
        vars(obj)[self.name] = value

    def __delete__(self, obj: object) -> None:
        try:
            del vars(obj)[self.name]
        except KeyError:
            raise AttributeError(self.name) from None


# Patch reason: native swap rows start at row 0 of the group's swap workspace
# for every forward, so both micro-batches would stage into the same rows.
# Patch functionality: a micro-batch takes the rows of its tokens in the parent
# batch.
# Signature: matches HiSparseRuntime._step_rows in vllm/v1/hisparse/runtime.py
# at vLLM v0.34.0 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca.
def _step_rows(self, num_tokens: int) -> slice:
    start = self._swap_step * num_tokens
    # ### PATCH START: offset a micro-batch into the parent batch's rows.
    if dbo_enabled():
        stage = get_afd_metadata_from_forward_context()
        assert stage is not None
        start += stage.tokens_start_loc[0]
    # ### PATCH END: offset a micro-batch into the parent batch's rows.
    stop = start + num_tokens
    if stop > self.max_swap_rows:
        raise ValueError(
            "HiSparse swap rows exceed the configured speculative decode "
            f"capacity: stop={stop}, capacity={self.max_swap_rows}."
        )
    self._swap_step += 1
    return slice(start, stop)


# Patch reason: native begin_forward resets the swap step only, so a swap a
# micro-batch staged and never consumed would be taken for the next forward's.
# Patch functionality: reset the whole swap state of the calling forward.
# Signature: matches HiSparseRuntime.begin_forward in
# vllm/v1/hisparse/runtime.py at vLLM v0.34.0
# 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca.
def begin_forward(self) -> None:
    self._swap_step = 0
    # ### PATCH START: reset the staged flag with the step.
    self._swap_staged = False
    # ### PATCH END: reset the staged flag with the step.


def install_hisparse_ubatch_state() -> None:
    """Make native HiSparse state resolve per DBO micro-batch.

    Binds the vLLM classes of this process, so it holds for the target model
    and for an MTP draft model, whose forward runs on the step thread.
    """
    HiSparseConnector.start_load_kv = start_load_kv
    for field in fields(_SwapState):
        setattr(HiSparseRuntime, field.name, _PerUBatch(field.name, _SwapState))
    for field in fields(_ForwardState):
        setattr(HiSparseCacheHandle, field.name, _PerUBatch(field.name, _ForwardState))
    # A micro-batch numbers its requests from zero, so it reads the request
    # tables from its first request.
    for name in ("request_state_indices", "hot_block_table"):
        setattr(HiSparseRuntime, name, _UBatchRows(name, per_request=True))
    HiSparseCacheHandle.source_block_table = _UBatchRows(
        "source_block_table", per_request=True
    )
    HiSparseCacheHandle.slot_mapping = _UBatchRows("slot_mapping")
    # Micro-batches interleave between a group's leader and its followers.
    for name in ("physical_topk_indices", "valid_topk_counts"):
        setattr(HiSparseMLAIndexGroup, name, _UBatchRows(name))
    HiSparseRuntime._step_rows = _step_rows
    HiSparseRuntime.begin_forward = begin_forward


@dataclass(frozen=True)
class _StepMetadata:
    """What the connector reads of one layer's metadata for a whole step."""

    num_actual_tokens: int
    num_decode_tokens: int
    num_reqs: int
    max_query_len: int
    req_id_per_token: torch.Tensor


# Patch reason: MRV2 omits step-wide attention metadata for DBO.
# Patch functionality: reconstruct the uniform decode view before the native
# connector prepares the host mirrors, as in vllm-project/vllm#71629.
# Signature: HiSparseConnector.start_load_kv in vLLM 0.34.0
# vllm/distributed/kv_transfer/kv_connector/v1/hisparse/connector.py; no
# parameters are added.
# Expansion exception: the native body plans and issues the host mirroring of
# every group for the whole step, so it is unsuitable for local expansion.
# The patch only completes the metadata it reads and then delegates to it.
def start_load_kv(self, forward_context: ForwardContext, **kwargs: Any) -> None:
    num_tokens = int(kwargs.get("num_tokens") or 0)
    # ### PATCH START: rebuild the whole-step decode view for DBO.
    # Eager non-DBO forwards pass metadata only through the context.
    # Their layers prepare the real prefill or mixed batch themselves.
    if (
        num_tokens
        and kwargs.get("attn_metadata") is None
        and forward_context.attn_metadata is None
    ):
        num_reqs = len(kwargs["request_ids"])
        if not num_reqs or num_tokens % num_reqs:
            raise ValueError("HiSparse DBO requires a uniform decode step")
        worker = self.connector_worker
        assert worker is not None
        rows = torch.arange(
            num_tokens, dtype=torch.int32, device=worker._block_row_offsets.device
        )
        query_len = num_tokens // num_reqs
        step = _StepMetadata(
            num_actual_tokens=num_tokens,
            num_decode_tokens=num_tokens,
            num_reqs=num_reqs,
            max_query_len=query_len,
            req_id_per_token=rows // query_len,
        )
        kwargs["attn_metadata"] = {name: step for name, _ in worker._group_leaders}
    # ### PATCH END: rebuild the whole-step decode view for DBO.
    _NATIVE_START_LOAD_KV(self, forward_context, **kwargs)


__all__ = ["install_hisparse_ubatch_state", "ubatch_rows"]
