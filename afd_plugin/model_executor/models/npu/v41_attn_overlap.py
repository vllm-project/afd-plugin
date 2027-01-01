# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Overlap V4.1 attention-stage Vector work with Cube work on a DA worker.

Upstream ``AscendDSAV41Impl._preprocess`` (vllm-ascend 7dcdb690, serial
branch) runs on one stream, one operator after another:

* ``wkv`` projection, ``kv_norm``, KV RoPE and the SWA cache write, although
  they only need the layer input, wait for ``wq_a``/``q_norm``/``wq_b``;
* the main stream stalls until the indexer weights projection returns;
* the indexer query projection and its RoPE run before ``wq_b`` can be
  overlapped with them.

Upstream's own multi-stream branch (``multistream_dsv4_dsa_overlap``) covers
only the first item. This module uses upstream's DSA overlap stream, the
stream ``_prepare_indexer_inputs`` and ``_quantize_indexer_query`` already
use inside the FULL graph: the KV chain, the indexer weights and the indexer
query chain leave the main stream. The query projection then runs beside
``wq_b`` and only its RoPE and quantization stay behind ``wq_b``.

Every operator is the upstream call with the upstream inputs and only the
stream differs, with one exception that upstream's multi-stream branch makes
as well: ``wq_a`` and ``wkv`` share one quantization of the layer input when
both use the same quantization scheme (``_shared_quantizer``). The three RoPE
calls keep upstream's serial order (KV, Q, indexer query), and each call
rejoins the main stream before it returns, so nothing on the side stream
outlives the layer unordered.

``AFDDeepseekV41Model`` calls ``install_attn_overlap`` for every worker. A
worker is admitted from its configuration alone; there is no environment
setting. Only a DA worker with the FULL cudagraph mode and single-instance
parallelism changes (``_config_reason``). Every other worker, every layer
that upstream did not build as the plain ``AscendDSAV41Impl``, and every
batch that upstream's multi-stream branch excludes as well keep the upstream
attention path.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.config import CUDAGraphMode
from vllm_ascend.attention.dsa_v1 import dsv4_dsa_overlap_stream
from vllm_ascend.attention.dsa_v41 import (
    AscendDSAV41Impl,
    DeepseekV41PreparedIndexer,
)
from vllm_ascend.utils import npu_stream_switch

from afd_plugin.compat.patches.npu.v41_dbo import uses_private_engram_dbo
from afd_plugin.config import parse_afd_config

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from vllm.config import VllmConfig
    from vllm_ascend.models.deepseek_v41.model import DeepseekV41Attention

DA_ROLE = "da"


def _decode_microbatches_share_side_stream(vllm_config: VllmConfig) -> bool:
    """True when a decode step can still split into concurrent DBO stages.

    Decode DBO twins run in two threads. Both would schedule onto the one
    DSA overlap stream, which this module has not been qualified for.
    """
    parallel = vllm_config.parallel_config
    if not parallel.enable_dbo:
        return False
    threshold = parallel.dbo_decode_token_threshold
    if threshold is None:
        return True
    return threshold <= vllm_config.scheduler_config.max_num_seqs


def _config_reason(vllm_config: VllmConfig) -> str | None:
    """Why this worker keeps the upstream attention path, or ``None``."""
    extra = parse_afd_config(vllm_config, validate=False).connector_extra_config or {}
    parallel = vllm_config.parallel_config
    if extra.get("cam_v2_pd_role") != DA_ROLE:
        return "the worker is not a DA"
    if vllm_config.compilation_config.cudagraph_mode != CUDAGraphMode.FULL:
        return "cudagraph_mode is not FULL"
    if (
        parallel.tensor_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
    ):
        return "TP, PP, PCP and DCP must all be 1"
    if parallel.use_sequence_parallel_moe:
        return "sequence-parallel MoE is enabled"
    if vllm_config.lora_config is not None:
        return "LoRA is enabled"
    if vllm_config.speculative_config is not None:
        return "speculative decoding is enabled"
    if uses_private_engram_dbo(vllm_config):
        return "attention keeps per-DBO-stage state"
    if _decode_microbatches_share_side_stream(vllm_config):
        return "decode DBO microbatches would share the side stream"
    return None


def _layer_reason(impl: AscendDSAV41Impl) -> str | None:
    if type(impl) is AFDV41AttnOverlapImpl:
        # Already installed: a repeated install leaves the layer as it is.
        return None
    if type(impl) is not AscendDSAV41Impl:
        return "its impl is not the native AscendDSAV41Impl"
    if impl.multistream_dsv4_dsa_overlap:
        return "upstream multistream_dsv4_dsa_overlap is already enabled"
    return None


def _shared_quantizer(
    attn: DeepseekV41Attention,
) -> Callable[[torch.Tensor], tuple] | None:
    """``quantize`` of the ``wq_a`` CV wrapper when ``wkv`` can share its result.

    Same conditions as upstream ``share_quant`` (dsa_v41.py:548-550): the two
    CV wrappers use the same quantization scheme and no communication. A
    projection layer given ``(quantized, scale)`` skips its own quantization
    (w8a8_mxfp8.py:139-142). TP padding is excluded because ``quantize()``
    does not pad TP groups.

    Tightened to what makes the two quantizations the same operator
    (w8a8_mxfp8.py:97-109): the wrappers own the layers the serial branch
    calls, the scheme exists, and both have one scale algorithm and group
    size. Any doubt keeps two quantizations.
    """
    try:
        wrappers = attn.dsa_attn.dsa_attn.impl
        wq_a, wkv = wrappers.cv_wq_a, wrappers.cv_wkv
        if wq_a.linear is not attn.wq_a or wkv.linear is not attn.wkv:
            return None
        # ModelSlim wraps different quantization schemes in the same adapter.
        q_scheme = getattr(wq_a._quant_method, "quant_method", wq_a._quant_method)
        kv_scheme = getattr(wkv._quant_method, "quant_method", wkv._quant_method)
        if (
            q_scheme is None
            or type(q_scheme) is not type(kv_scheme)
            or q_scheme.dynamic_mx_quant_scale_alg
            != kv_scheme.dynamic_mx_quant_scale_alg
            or q_scheme.group_size != kv_scheme.group_size
            or wq_a._has_communication
            or wkv._has_communication
            or any(getattr(wq_a.linear, "mxfp8_tp_padding", ()))
            or any(getattr(wkv.linear, "mxfp8_tp_padding", ()))
        ):
            return None
        return wq_a.quantize
    except AttributeError:
        # Not the CV wrappers of a W8A8 MXFP8 layer: keep two quantizations.
        return None


class AFDV41AttnOverlapImpl(AscendDSAV41Impl):
    """Upstream V4.1 impl. Only ``_preprocess`` differs, and only after install().

    ``install_attn_overlap`` changes the class of the existing native
    instance, so the object identity and every attribute attached elsewhere
    are preserved.
    """

    # Overwritten per instance by install_attn_overlap(). A directly
    # constructed instance runs upstream code.
    _afd_overlap_enabled: bool = False

    def _runs_indexer(self) -> bool:
        # Upstream's own condition for building the indexer chain
        # (_prepare_indexer_inputs, dsa_v41.py:490).
        return self.role.has_long_context and self.role.is_index_source

    def _plan(self, attn, hidden_states, local_metadata, global_metadata) -> str | None:
        """Why this call keeps the upstream serial path, or ``None``."""
        # Same guards as upstream's multi-stream branch: PCP gathers KV and
        # packaged prefill/mixed cache writes follow the current stream.
        if (
            global_metadata is not local_metadata
            or local_metadata.swa.global_metadata is not None
        ):
            return "replicated-cache metadata"
        if not hidden_states[: local_metadata.swa.num_actual_tokens].shape[0]:
            return "empty batch"
        if self._write_swa_cache_on_main_stream(attn, local_metadata.swa):
            return "the SWA cache write must follow the current stream"
        return None

    # Upstream: AscendDSAV41Impl._preprocess (vllm-ascend 7dcdb690).
    # Patch reason: the serial branch keeps Vector-only work that only needs
    # the layer input behind Cube work, and stalls on the indexer weights.
    # Patch functionality: on an admitted DA worker, run the KV chain, the
    # indexer weights and the indexer query chain on upstream's DSA overlap
    # stream. Same operators, same inputs. Every other call is upstream's.
    # Signature: matches upstream; no added parameters.
    def _preprocess(self, attn, hidden_states, local_metadata, global_metadata):
        # ### PATCH START: DA attention-stage overlap
        if self._afd_overlap_enabled and (
            self._plan(attn, hidden_states, local_metadata, global_metadata) is None
        ):
            return self._overlap_preprocess(
                attn, hidden_states, local_metadata, global_metadata
            )
        # ### PATCH END
        return super()._preprocess(attn, hidden_states, local_metadata, global_metadata)

    def _overlap_preprocess(
        self, attn, hidden_states, local_metadata, global_metadata
    ):
        """Upstream's serial branch with the independent work on a side stream."""
        hidden_states = hidden_states[: local_metadata.swa.num_actual_tokens]
        cos, sin = local_metadata.rope(
            attn.rotary_emb.layername, hidden_states.shape[0]
        )
        # ### PATCH START: optional single quantization, as upstream's share_quant
        # Both projection layers accept (quantized, scale) and skip their own.
        kv_inputs = hidden_states
        quantize = _shared_quantizer(attn)
        if quantize is not None and (
            hidden_states.ndim != 2 or hidden_states.dtype is not torch.bfloat16
        ):
            # apply() returns bfloat16 for a (quantized, scale) input and
            # x.dtype for a tensor one (w8a8_mxfp8.py:139-149). Both agree
            # only for a 2-D bfloat16 batch, which is the decode batch.
            quantize = None
        if quantize is not None:
            kv_inputs = quantize(hidden_states)
        q_a = attn.wq_a(kv_inputs)
        # ### PATCH END
        main_stream = torch.npu.current_stream()
        side_stream = dsv4_dsa_overlap_stream()
        input_ready = main_stream.record_event()
        qr = attn.q_norm(q_a)
        query_ready = main_stream.record_event()
        q = attn.wq_b(qr).unflatten(-1, (-1, attn.head_dim))
        indexer_chain = self._runs_indexer()
        prepared_indexer = None
        try:
            with npu_stream_switch(side_stream, enabled=True):
                # The weights and the KV chain need nothing but the layer input.
                side_stream.wait_event(input_ready)
                if indexer_chain:
                    weights = attn.indexer.project_weights(hidden_states)
                kv = self._project_kv(attn, kv_inputs, cos, sin)
                self._write_swa_cache(attn, local_metadata.swa, kv)
                kv_done = side_stream.record_event()
                if indexer_chain:
                    # ### PATCH START: indexer query projection beside wq_b
                    side_stream.wait_event(query_ready)
                    query = attn.indexer.project_query(qr)
                    prepared_indexer = DeepseekV41PreparedIndexer(
                        query=query, weights=weights
                    )
                    # ### PATCH END
            main_stream.wait_event(kv_done)
            self._apply_rotary(attn, q, cos, sin)
            if indexer_chain:
                # The indexer query RoPE and quantization follow the Q RoPE.
                # ### PATCH START: indexer query RoPE and quantization
                query_rope_done = main_stream.record_event()
                with npu_stream_switch(side_stream, enabled=True):
                    side_stream.wait_event(query_rope_done)
                    attn.indexer.apply_query_rope(query, cos, sin)
                    # Same calls as upstream _quantize_indexer_query, on the
                    # stream the indexer chain already runs on.
                    if self._should_quantize_indexer(prepared_indexer, local_metadata):
                        quantized, scale = attn.indexer.quantize_query(query)
                        prepared_indexer.quantized_query = quantized
                        prepared_indexer.query_scale = scale
                        prepared_indexer.quantize_done = side_stream.record_event()
                # ### PATCH END
            self._prepare_compressed_cache(
                attn,
                hidden_states,
                cos,
                sin,
                local_metadata,
                global_metadata,
                prepared_indexer,
            )
        finally:
            # Also on an error: nothing on the side stream may outlive this call
            # unordered with respect to the caller's stream.
            main_stream.wait_stream(side_stream)
        return q.to(hidden_states.dtype), prepared_indexer


def install_attn_overlap(
    vllm_config: VllmConfig, attentions: Iterable[DeepseekV41Attention]
) -> int:
    """Move the eligible layers of an admitted DA worker to the overlapping impl.

    Returns how many layers are on the overlapping impl. Zero leaves every
    layer exactly as upstream built it. A layer that is already on it is
    counted again and left as it is.
    """
    if _config_reason(vllm_config) is not None:
        return 0
    installed = 0
    for attention in attentions:
        impl = attention.v41_impl
        if _layer_reason(impl) is not None:
            continue
        # ### PATCH START: reclass the live instance; identity and state stay
        impl.__class__ = AFDV41AttnOverlapImpl
        impl._afd_overlap_enabled = True
        # ### PATCH END
        installed += 1
    return installed


__all__ = [
    "AFDV41AttnOverlapImpl",
    "install_attn_overlap",
]
