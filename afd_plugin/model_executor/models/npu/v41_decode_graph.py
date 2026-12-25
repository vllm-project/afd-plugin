# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Runner-owned, one-token decode graphs for V4.1 Async CAM DBO."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from afd_plugin.compat.patches.npu.v41_dbo import (
    is_v41_attention,
    uses_private_engram_dbo,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41Metadata
    from vllm_ascend.ops.rope_dsv4 import RopeDataProxy
    from vllm_ascend.worker.v2.input_batch import AscendInputBatch

    from afd_plugin.model_executor.models.npu.deepseek_v41 import (
        AFDDeepseekV41DecoderLayer,
    )

_CHILDREN = 2
# C2 needs one completed pair before the indexer has a row to read.
_C2_RATIO = 2


def enable_decode_graphs(config: VllmConfig) -> bool:
    """Narrow the existing eager DBO admission, never bypass it."""
    if os.getenv("AFD_V41_DBO_GRAPH") != "1" or not is_v41_attention(config):
        return False

    # Resolve only in the opted-in worker, after Ascend configuration derivation.
    from vllm_ascend.ascend_config import get_ascend_config
    from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

    if (
        not config.use_v2_model_runner
        or not config.model_config.enforce_eager
        or not uses_private_engram_dbo(config)
        or config.parallel_config.num_ubatches != _CHILDREN
        or config.additional_config["afd"].get("ffn_compute_backend") != "mega_ffn"
        or config.additional_config["afd"].get("mega_ffn_execution_mode")
        != "persistent"
    ):
        reason = "requires V4.1 eager MRV2 DBO with Async CAM and persistent MegaFFN"
    elif (
        config.parallel_config.data_parallel_size != 1
        or config.additional_config["afd"].get("num_ffn_ranks") != 1
        or config.parallel_config.use_sequence_parallel_moe
    ):
        reason = "requires standalone 1A1F without sequence parallelism"
    elif (
        config.speculative_config is not None
        or config.kv_transfer_config is not None
        or config.lora_config is not None
    ):
        reason = "speculation, KV transfer and LoRA are unsupported"
    elif get_ascend_device_type() != AscendDeviceType.A5:
        reason = "requires Ascend A5"
    elif get_ascend_config().multistream_dsv4_dsa_overlap:
        reason = "set multistream_dsv4_dsa_overlap=false in additional_config"
    else:
        return True
    _warn_eager(reason)
    return False


def _warn_eager(reason: str) -> None:
    from vllm.logger import init_logger

    init_logger(__name__).warning_once(
        "AFD_V41_DBO_GRAPH falling back to eager execution: %s", reason
    )


def is_decode_pair(batch: AscendInputBatch) -> bool:
    return (
        not batch.is_dummy
        and batch.num_reqs == batch.num_reqs_after_padding == _CHILDREN
        and batch.num_tokens == batch.num_tokens_after_padding == _CHILDREN
        and list(batch.num_scheduled_tokens[:_CHILDREN]) == [1, 1]
        and not any(batch.is_prefilling_np[:_CHILDREN])
        and min(batch.seq_lens_np[:_CHILDREN]) >= _C2_RATIO
    )


def _binding(t: torch.Tensor) -> tuple:
    return t.data_ptr(), t.shape, t.stride(), t.dtype, t.device


def _cache_binding(cache: torch.Tensor | tuple[torch.Tensor, ...] | None) -> tuple:
    if cache is None:
        return ()
    if isinstance(cache, torch.Tensor):
        return _binding(cache)
    return tuple(map(_binding, cache))


def _supports_plane(plane: AscendDSAV41Metadata) -> bool:
    if plane.device_metadata_executor is not None or plane.global_metadata is not None:
        return False
    if plane.cache_kind in ("long_kv", "index_k"):
        return plane.compress_ratio == _C2_RATIO
    return plane.cache_kind in ("swa", "index_k_folded", "compressor_state")


def _rope_binding(rope: RopeDataProxy | dict[str, torch.Tensor] | None) -> tuple:
    if rope is None:
        return ()
    if isinstance(rope, dict):
        return tuple((name, _binding(t)) for name, t in rope.items())
    # Ascend 7dcdb690 proxies select one side of each (cos, sin) pair.
    # The proxy can survive a change to the graph's write destinations.
    return tuple(
        (config, group, _binding(pair[rope.idx]))
        for config, groups in rope._data.items()
        for group, pair in groups.items()
    )


def _metadata_binding(plane: AscendDSAV41Metadata) -> tuple:
    # A5 inline builders in Ascend 7dcdb690. CPU lengths are rebound below.
    # Check device storage once per plane, not once per decoder layer.
    buffers = (
        plane.block_table,
        plane.query_start_loc,
        plane.seq_lens,
        plane.positions,
        plane.slot_mapping,
        plane.flat_slot_mapping,
        plane.cache_seq_lens,
        plane.ori_sparse_indices,
        plane.ori_topk_length,
        plane.cmp_residual,
        plane.qli_metadata,
        plane.smla_metadata,
        plane.c2_ring_metadata,
        plane.c2_complete_mask,
        plane.c2_source_positions,
        plane.c2_source_cos,
        plane.c2_source_sin,
    )
    plans = plane.a5_smla_plans
    return (
        plane.cache_kind,
        plane.compress_ratio,
        plane.storage_block_size,
        _rope_binding(plane.cos),
        _rope_binding(plane.sin),
        tuple(map(_cache_binding, buffers)),
        tuple((ratio, _binding(plan)) for ratio, plan in plans.items())
        if plans
        else (),
    )


def _attention_binding(
    layer: AFDDeepseekV41DecoderLayer,
    context: ForwardContext,
    swa: AscendDSAV41Metadata,
) -> tuple:
    # dsa_v41.py (7dcdb690): _select_sparse_indices and _forward_attention
    # also read another layer's cache. kv_transfer_cache_names is local only.
    attn = layer.self_attn
    impl = attn.v41_impl
    shared = attn.shared_state
    layers = context.no_compile_layers
    names = attn.kv_transfer_cache_names
    if impl.role.has_long_context:
        names += (impl.long_kv_source_prefix,)
        if impl.role.is_index_source:
            names += (impl.index_k_source_prefix,)
            if (
                impl.role.uses_candidate_filter
                and attn.indexer.packed_cache_ops is not None
            ):
                names += (impl.index_k_source_prefix + "_folded",)
    # Source writes dereference the module directly, even when a forward
    # context has replaced an entry under the same name.
    writes: tuple = ()
    if impl.role.is_kv_source:
        folded = attn.indexer.k_cache_folded
        writes = (
            _cache_binding(attn.long_kv_cache.kv_cache),
            _cache_binding(attn.indexer.k_cache.kv_cache),
            _cache_binding(folded.kv_cache if folded is not None else None),
            _cache_binding(attn.compressor.state_cache.kv_cache),
            # compressor.py:pool_projected writes this persistent C2 scratch.
            _binding(attn.compressor._ring_pooled),
        )
    rope = attn.rotary_emb.layername
    return (
        id(shared),
        _cache_binding(shared.topk_indices),
        _cache_binding(shared.topk_lengths),
        _cache_binding(shared.candidates),
        _cache_binding(shared.candidate_lengths),
        _binding(swa.cos[rope]),
        _binding(swa.sin[rope]),
        _cache_binding(attn.dsa_attn.swa_cache_layer.kv_cache),
        tuple(
            (name, _cache_binding(layers[name].kv_cache))
            for name in dict.fromkeys(names)
        ),
        writes,
    )


@dataclass
class _Prefix:
    key: tuple
    graph: torch.npu.NPUGraph
    inputs: tuple[torch.Tensor, ...]
    outputs: tuple[torch.Tensor, ...]


class V41DecodeStage:
    """One slot per child. Only the matching forward context gets its graphs."""

    def __init__(self, index: int):
        self.index = index
        self.metadata: dict[str, AscendDSAV41Metadata] | None = None
        self._graph: torch.npu.NPUGraph | None = None
        self._capture_stream: torch.npu.Stream | None = None
        self._input_key: tuple | None = None
        self._sources: tuple[torch.Tensor, ...] = ()
        self._layers: tuple[tuple[str, AscendDSAV41Metadata], ...] = ()
        self._planes: tuple[tuple[AscendDSAV41Metadata, tuple], ...] = ()
        self._replay_stream: torch.npu.Stream | None = None
        self._prefixes: dict[int, _Prefix] = {}

    def prepare(
        self,
        batch: AscendInputBatch,
        tables: tuple[torch.Tensor, ...],
        slots: torch.Tensor,
        stage_tables: tuple[torch.Tensor, ...],
        builders: tuple,
        build: Callable[[], dict[str, AscendDSAV41Metadata] | None],
    ) -> dict[str, AscendDSAV41Metadata] | None:
        # vLLM-Ascend is only loaded for an opted-in NPU worker.
        from vllm_ascend.attention.dsa_v41 import AscendDSAV41MetadataBuilder

        if (
            batch.is_dummy
            or batch.num_reqs != 1
            or batch.num_tokens != 1
            or batch.is_prefilling_np[0]
            or batch.num_scheduled_tokens[0] != 1
            or batch.seq_lens_np[0] < _C2_RATIO
            or list(batch.query_start_loc_np[:2]) != [0, 1]
        ):
            return build()
        if not builders or not all(
            isinstance(b, AscendDSAV41MetadataBuilder)
            and b._uses_a5_packed_cache
            and not b._device_metadata_enabled
            for b in builders
        ):
            _warn_eager("requires inline A5 packed-cache builders")
            return build()

        # The native child slice refreshes these allocations before every replay.
        # Keep them live and reject a rebind even for equal-shaped views.
        sources = (
            batch.positions,
            batch.query_start_loc,
            batch.seq_lens,
            slots,
            *tables,
            *stage_tables,
        )
        stream = torch.npu.current_stream()
        key = (tuple(map(_binding, sources)), tuple(map(id, builders)), stream)
        if self._input_key != key:
            if self._graph is not None:
                return build()
            # Warm up each new binding until it stabilizes. Only capture
            # freezes the inputs and allocates the child's capture stream.
            result = build()
            if not result or not all(_supports_plane(m) for m in result.values()):
                _warn_eager("requires inline SWA/C2 metadata")
                return result
            self._input_key = key
            return result
        if self._graph is None:
            self._capture_stream = torch.npu.Stream()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=self._capture_stream):
                metadata = build()
            # The eager child builders run inline. A deferred producer would
            # need its own per-step execution and completion events.
            if not metadata or not all(_supports_plane(m) for m in metadata.values()):
                raise RuntimeError(
                    "V4.1 decode capture requires inline SWA/C2 metadata"
                )
            self._sources = sources
            self.metadata = metadata
            # Several layer names can share one builder result. Snapshot the
            # aliases separately so a split or remap cannot reuse the graph.
            self._layers = tuple(metadata.items())
            unique = {id(m): m for m in metadata.values()}
            self._planes = tuple((m, _metadata_binding(m)) for m in unique.values())
            self._replay_stream = stream
            self._graph = graph
        elif not self._metadata_matches():
            return build()

        assert self.metadata is not None
        # Device lengths, slots, RoPE and compressed cache plans are generated
        # by the graph. Python fields are consumed outside it and need rebinding.
        lengths = torch.from_numpy(batch.seq_lens_np)[:1]
        starts = torch.from_numpy(batch.query_start_loc_np)
        prefill = torch.from_numpy(batch.is_prefilling_np)
        for plane, _ in self._planes:
            plane.is_prefilling = prefill
            plane.query_start_loc_cpu = starts
            plane.seq_lens_cpu = lengths
            ratio = (
                plane.compress_ratio
                if plane.cache_kind in ("long_kv", "index_k")
                else 1
            )
            plane.max_cache_seq_len = int(batch.seq_lens_np[0]) // ratio
        self._graph.replay()
        return self.metadata

    def _metadata_matches(self) -> bool:
        metadata = self.metadata
        assert metadata is not None
        if len(metadata) != len(self._layers):
            return False
        for name, plane in self._layers:
            if metadata.get(name) is not plane:
                return False
        for plane, binding in self._planes:
            if not _supports_plane(plane) or _metadata_binding(plane) != binding:
                return False
        return True

    def prefix(
        self,
        layer: AFDDeepseekV41DecoderLayer,
        context: ForwardContext,
        hidden: torch.Tensor,
        mix: torch.Tensor,
        ids: torch.Tensor,
    ) -> tuple[torch.Tensor, ...] | None:
        """None means eager is safe. Never retry after a possible KV write."""
        attn = layer.self_attn
        impl = attn.v41_impl
        if (
            self.metadata is None
            or context.attn_metadata is not self.metadata
            or context.ubatch_idx != self.index
            or hidden.shape[0] != 1
            or ids.numel() != 1
            or impl.multistream_dsv4_dsa_overlap
            or torch.npu.current_stream() != self._replay_stream
            or getattr(context, "device_metadata_executor", None) is not None
        ):
            return None
        m = impl._get_layer_metadata(self.metadata)
        if (
            m.swa.num_actual_tokens != 1
            or m.swa.num_input_tokens != 1
            or m.swa.num_reqs != 1
            or m.swa.num_actual_reqs != 1
            or m.swa.num_prefills
            or m.swa.num_decodes != 1
            or m.swa.max_query_len != 1
            or m.swa.cos is None
            or m.swa.sin is None
            or (impl.role.has_long_context and impl.role.compress_ratio != _C2_RATIO)
            or (m.indexer is not None and m.indexer.cache.max_cache_seq_len <= 0)
        ):
            return None

        inputs = (hidden, mix, ids)
        key = (
            id(layer),
            id(layer.mlp),
            id(impl),
            _attention_binding(layer, context, m.swa),
            tuple((t.shape, t.stride(), t.dtype, t.device) for t in inputs),
        )
        entry = self._prefixes.get(layer.layer_idx)
        if entry is None:
            static = tuple(t.clone() for t in inputs)
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=self._capture_stream):
                outputs = layer.decode_prefix(*static)
            entry = _Prefix(key, graph, static, outputs)
            self._prefixes[layer.layer_idx] = entry
        elif entry.key != key:
            return None
        else:
            for dst, src in zip(entry.inputs, inputs, strict=True):
                dst.copy_(src)
        entry.graph.replay()
        return entry.outputs
