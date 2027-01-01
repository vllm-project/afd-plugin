# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Scoped FULL CUDA/ACL graph capability patch for pinned V4.1 attention.

Upstream: vllm_ascend/attention/dsa_v41.py::
AscendDSAV41MetadataBuilder.get_cudagraph_support at
7dcdb690caf879a17ab07382880d5773f5202e20.

Patch reason: pinned V4.1 attention declares ``AttentionCGSupport.UNIFORM_BATCH``,
which prevents native ``CUDAGraphMode.FULL`` from capturing/replaying variable
length prefill and mixed prefill+decode batches on PA and DA.

Patch functionality: temporarily declare ``AttentionCGSupport.ALWAYS`` inside
the scoped lifecycle of AFD runners configured with ``CUDAGraphMode.FULL``,
keeping ``FULL_DECODE_ONLY`` and eager execution unchanged.

Removal plan: delete once upstream V4.1 attention declares FULL graph support.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from typing import Any

_LOCK = threading.Lock()
_DEPTH = 0
_PREPARE_DEPTH = 0
_ORIGINAL_GET_CUDAGRAPH_SUPPORT: Any = None
_ORIGINAL_PREPARE_QUERY_INPUTS: Any = None


@contextmanager
def use_v41_prefill_ubatch_graphs() -> Iterator[None]:
    """Keep variable-length PA twins token-keyed during manager construction.

    Upstream 62d4bc3c CudaGraphManager._maybe_ubatch_twin specializes all
    twins to uniform queries. AFD's PA adapter pads each child's request
    metadata to full capacity, so its mixed FULL graphs need no such limit.
    Decode candidates retain the exact upstream behavior. Remove this scope
    when upstream supports variable-length prefill microbatch graphs.
    """
    from vllm.config import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import (
        BatchExecutionDescriptor,
        CudaGraphManager,
    )
    from vllm.v1.worker.ubatch_utils import check_ubatch_thresholds, get_num_ubatches

    original = CudaGraphManager._maybe_ubatch_twin

    # Signature matches the pinned upstream method. Only PA initialization
    # enters this scope, paired with fixed-capacity NPU child metadata.
    def _maybe_ubatch_twin(
        self: CudaGraphManager, desc: BatchExecutionDescriptor
    ) -> BatchExecutionDescriptor | None:
        # ### PATCH START: token-keyed variable-length PA twins.
        if desc.uniform_token_count is not None:
            return original(self, desc)
        parallel = self.vllm_config.parallel_config
        width = get_num_ubatches(parallel)
        # PA FULL varlen metadata pads every stage's request metadata to the
        # full request capacity (64). A twin is only safe when each stage's
        # padded token capacity can hold all desc.num_reqs requests, i.e.
        # desc.num_tokens >= width * desc.num_reqs. Without this guard a
        # 64-token/64-request key split into two 32-token stages would still
        # carry 64 padded request slots per stage, which is not capturable.
        # The native threshold check remains as an additional gate.
        # Remove this guard when upstream PA metadata stops padding request
        # capacity per stage or supports variable-length prefill twins.
        if (
            self.ubatch_runner is None
            or desc.cg_mode != CUDAGraphMode.FULL
            or desc.num_reqs is None
            or desc.num_tokens < width * desc.num_reqs
            or not check_ubatch_thresholds(parallel, desc.num_tokens, False)
        ):
            return None
        return replace(desc, num_ubatches=width)
        # ### PATCH END: token-keyed variable-length PA twins.

    CudaGraphManager._maybe_ubatch_twin = _maybe_ubatch_twin
    try:
        yield
    finally:
        CudaGraphManager._maybe_ubatch_twin = original


def _mask_padded_a5_ori_topk_length(builder: Any, common: Any, req: Any) -> None:
    """Zero ``ori_topk_length`` for graph-padded / negative-index SWA rows.

    ``cann_ops_transformer.mixed_quant_sparse_flash_mla`` raises an AICore
    invalid GM access (errcode 95 / 507015) if a row has ``ori_topk_length > 0``
    while its sparse index is negative or belongs to a zero-length padding
    request. Masking in place preserves the persistent buffer address across
    FULL graph capture and replay.
    """
    import torch

    lengths = getattr(req, "ori_topk_length", None)
    indices = getattr(req, "ori_sparse_indices", None)
    query_start_loc = getattr(common, "query_start_loc", None)
    seq_lens = getattr(req, "seq_lens", None)
    if (
        lengths is None
        or indices is None
        or query_start_loc is None
        or seq_lens is None
        or getattr(builder, "_a5_causal_swa_lengths", None) is None
        or getattr(req, "num_reqs", 0) <= 0
    ):
        return
    total_tokens = lengths.shape[0]
    if total_tokens <= 0:
        return
    num_reqs = int(req.num_reqs)
    batch_cache = getattr(builder, "common_v41_batch_metadata", None)
    dedup_key = (
        int(lengths.data_ptr()),
        int(total_tokens),
        num_reqs,
        int(indices.data_ptr()),
        int(query_start_loc.data_ptr()),
        int(seq_lens.data_ptr()),
    )
    masked: dict[tuple[int, int, int, int, int, int], tuple[Any, ...]] | None = None
    if isinstance(batch_cache, dict):
        masked = batch_cache.setdefault("_afd_a5_masked_ori_topk", {})
        if dedup_key in masked:
            return
    # One explicit host range per executed (not deduplicated) microbatch mask.
    # This makes the optimization measurable in a short torch trace without
    # inferring counts from similar aten operators or capture/replay totals.
    with torch.profiler.record_function("afd::padding_mask_compute"):
        rows = torch.arange(total_tokens, device=lengths.device)
        ends = query_start_loc[1 : num_reqs + 1]
        owners = (rows[:, None] >= ends[None, :]).sum(-1).clamp_max(num_reqs - 1)
        valid = (rows < ends[-1]) & (seq_lens[owners] > 0)
        if indices.ndim == 3 and indices.shape[0] == total_tokens:
            valid = valid & (indices[:, 0, 0] >= 0)
        mask = valid.reshape(lengths.shape[0], *([1] * (lengths.ndim - 1)))
        lengths.copy_(torch.where(mask, lengths, 0))
    if masked is not None:
        masked[dedup_key] = (lengths, indices, query_start_loc, seq_lens)


@contextmanager
def use_v41_a5_padding_mask() -> Iterator[None]:
    """Zero ``ori_topk_length`` for graph-padded A5 SWA rows during capture/replay."""
    global _PREPARE_DEPTH, _ORIGINAL_PREPARE_QUERY_INPUTS
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41SWAMetadataBuilder

    with _LOCK:
        if _PREPARE_DEPTH == 0:
            _ORIGINAL_PREPARE_QUERY_INPUTS = (
                AscendDSAV41SWAMetadataBuilder._prepare_query_inputs
            )

            def _prepare_query_inputs(
                self: Any,
                common: Any,
                req: Any,
                **kwargs: Any,
            ) -> int:
                max_ori_seq_len = _ORIGINAL_PREPARE_QUERY_INPUTS(
                    self, common, req, **kwargs
                )
                _mask_padded_a5_ori_topk_length(self, common, req)
                return max_ori_seq_len

            AscendDSAV41SWAMetadataBuilder._prepare_query_inputs = (
                _prepare_query_inputs
            )
        _PREPARE_DEPTH += 1
    try:
        yield
    finally:
        with _LOCK:
            _PREPARE_DEPTH -= 1
            if _PREPARE_DEPTH == 0 and _ORIGINAL_PREPARE_QUERY_INPUTS is not None:
                AscendDSAV41SWAMetadataBuilder._prepare_query_inputs = (
                    _ORIGINAL_PREPARE_QUERY_INPUTS
                )
                _ORIGINAL_PREPARE_QUERY_INPUTS = None


@contextmanager
def use_v41_full_graph_support() -> Iterator[None]:
    """Declare ``AttentionCGSupport.ALWAYS`` for pinned V4.1 builders."""
    global _DEPTH, _ORIGINAL_GET_CUDAGRAPH_SUPPORT
    from vllm.v1.attention.backend import AttentionCGSupport
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41MetadataBuilder

    with _LOCK:
        if _DEPTH == 0:
            _ORIGINAL_GET_CUDAGRAPH_SUPPORT = (
                AscendDSAV41MetadataBuilder.get_cudagraph_support
            )

            @classmethod  # type: ignore[misc]
            def _get_cudagraph_support(
                cls: type[Any],
                vllm_config: Any,
                kv_cache_spec: Any,
            ) -> AttentionCGSupport:
                del cls, vllm_config, kv_cache_spec
                return AttentionCGSupport.ALWAYS

            AscendDSAV41MetadataBuilder.get_cudagraph_support = (
                _get_cudagraph_support
            )
        _DEPTH += 1
    try:
        yield
    finally:
        with _LOCK:
            _DEPTH -= 1
            if _DEPTH == 0 and _ORIGINAL_GET_CUDAGRAPH_SUPPORT is not None:
                AscendDSAV41MetadataBuilder.get_cudagraph_support = (
                    _ORIGINAL_GET_CUDAGRAPH_SUPPORT
                )
                _ORIGINAL_GET_CUDAGRAPH_SUPPORT = None
