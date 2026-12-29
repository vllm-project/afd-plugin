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
from typing import Any

_LOCK = threading.Lock()
_DEPTH = 0
_PREPARE_DEPTH = 0
_ORIGINAL_GET_CUDAGRAPH_SUPPORT: Any = None
_ORIGINAL_PREPARE_QUERY_INPUTS: Any = None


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
    rows = torch.arange(total_tokens, device=lengths.device)
    ends = query_start_loc[1 : num_reqs + 1]
    owners = (rows[:, None] >= ends[None, :]).sum(-1).clamp_max(num_reqs - 1)
    valid = (rows < ends[-1]) & (seq_lens[owners] > 0)
    if indices.ndim == 3 and indices.shape[0] == total_tokens:
        valid = valid & (indices[:, 0, 0] >= 0)
    mask = valid.reshape(lengths.shape[0], *([1] * (lengths.ndim - 1)))
    lengths.copy_(torch.where(mask, lengths, 0))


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
