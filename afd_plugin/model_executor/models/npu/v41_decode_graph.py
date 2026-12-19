# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Runner-owned, one-token decode graphs for V4.1 Async CAM DBO."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from afd_plugin.compat.patches.npu.v41_dbo import allows_v41_dbo

if TYPE_CHECKING:
    from collections.abc import Callable

    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41Metadata
    from vllm_ascend.worker.v2.input_batch import AscendInputBatch

    from afd_plugin.model_executor.models.npu.deepseek_v41 import (
        AFDDeepseekV41DecoderLayer,
    )

_CHILDREN = 2
# C2 needs one completed pair before the indexer has a row to read.
_C2_RATIO = 2


def enable_decode_graphs(config: VllmConfig) -> bool:
    """Narrow the existing eager DBO admission, never bypass it."""
    if os.getenv("AFD_V41_DBO_GRAPH") != "1":
        return False
    return (
        allows_v41_dbo(config)
        and config.speculative_config is None
        and config.parallel_config.data_parallel_size == 1
        and not config.parallel_config.use_sequence_parallel_moe
        and config.additional_config["afd"].get("num_ffn_ranks") == 1
        and not config.additional_config.get("multistream_dsv4_dsa_overlap", False)
        and config.kv_transfer_config is None
        and config.lora_config is None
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
        self._key: tuple = ()
        self._sources: tuple[torch.Tensor, ...] = ()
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
            or not builders
            or not all(
                isinstance(b, AscendDSAV41MetadataBuilder)
                and b._uses_a5_packed_cache
                and not b._device_metadata_enabled
                for b in builders
            )
        ):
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
        key = (
            tuple(map(_binding, sources)),
            tuple(map(id, builders)),
            torch.npu.current_stream(),
        )
        if self._capture_stream is None:
            # Warm up the ordinary child path before capturing its builders.
            result = build()
            if result and all(
                m.device_metadata_executor is None
                and (
                    m.cache_kind in ("swa", "index_k_folded", "compressor_state")
                    or (
                        m.cache_kind in ("long_kv", "index_k")
                        and m.compress_ratio == _C2_RATIO
                    )
                )
                for m in result.values()
            ):
                self._capture_stream = torch.npu.Stream()
            return result
        if self._graph is None:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=self._capture_stream):
                metadata = build()
            # The eager child builders run inline. A deferred producer would
            # need its own per-step execution and completion events.
            if not metadata or any(
                m.device_metadata_executor is not None for m in metadata.values()
            ):
                raise RuntimeError("V4.1 decode capture requires inline metadata")
            self._sources = sources
            self._key = key
            self.metadata = metadata
            self._graph = graph
        elif self._key != key:
            return build()

        assert self.metadata is not None
        # Device lengths, slots, RoPE and compressed cache plans are generated
        # by the graph. Python fields are consumed outside it and need rebinding.
        lengths = torch.from_numpy(batch.seq_lens_np)[:1]
        starts = torch.from_numpy(batch.query_start_loc_np)
        prefill = torch.from_numpy(batch.is_prefilling_np)
        for plane in self.metadata.values():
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
            or (m.indexer is not None and m.indexer.cache.max_cache_seq_len <= 0)
        ):
            return None

        inputs = (hidden, mix, ids)
        key = (
            id(layer),
            id(layer.mlp),
            id(impl),
            id(attn.shared_state),
            torch.npu.current_stream(),
            tuple((t.shape, t.stride(), t.dtype, t.device) for t in inputs),
            _binding(attn.dsa_attn.swa_cache_layer.kv_cache),
            tuple(
                _cache_binding(context.no_compile_layers[name].kv_cache)
                for name in attn.kv_transfer_cache_names
            ),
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


def _cache_binding(cache) -> tuple:
    if cache is None:
        return ()
    if isinstance(cache, torch.Tensor):
        return _binding(cache)
    return tuple(_cache_binding(part) for part in cache)
