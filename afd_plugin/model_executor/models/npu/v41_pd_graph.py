# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Runner-owned piecewise decode graphs for V4.1 Async CAM DBO.

The graphs cover the Attention-side prefix (HC pre, attention, HC post, FFN HC
pre, gate routing) and the inline A5 packed-cache attention metadata build.
CAM send/receive and the residual join stay eager. The shared expert can
run in a separate graph after dispatch. Each
microbatch owns its own builders, stage buffers and captured graph entries.
Graph entries are cached per decode shape (including padding and query
length) and replay only when every captured source binding is unchanged.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from afd_plugin.execution_plan import resolve_execution_plan
from afd_plugin.model_executor.models.npu.v41_decode_graph import (
    _binding,
    _cache_binding,
    _metadata_binding,
    _warn_eager,
)

_MAX_LAYOUTS = 16
_MAX_PARENT_REQUESTS = 8


if TYPE_CHECKING:
    from collections.abc import Callable

    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41Metadata
    from vllm_ascend.worker.v2.input_batch import AscendInputBatch

    from afd_plugin.model_executor.models.npu.deepseek_v41 import (
        AFDDeepseekV41DecoderLayer,
    )

# C1 writes one row per token; C2 needs one completed pair before the indexer
# has a row to read. Both use the inline A5 packed-cache metadata builders.
_C1_RATIO = 1
_C2_RATIO = 2
_SUPPORTED_COMPRESSED_RATIOS = frozenset((_C1_RATIO, _C2_RATIO))


def enable_pd_graphs(config: VllmConfig) -> bool:
    """DA-only opt-in. Keep the original 1A1F policy separate."""
    if os.getenv("AFD_V41_PD_GRAPH") != "1" or config is None:
        return False
    spec = config.speculative_config
    if spec is not None:
        from afd_plugin.compat.npu.runtime_config import uses_v41_local_replay

        # Reuse the runtime admission gate. Older runtimes keep every
        # speculative batch on the eager path, even with graph flags set.
        if (
            spec.method != "dspark"
            or not getattr(spec, "num_speculative_tokens", 0)
            or not uses_v41_local_replay(config)
        ):
            return False
    if not resolve_execution_plan(config).uses_dbo:
        return False
    from afd_plugin.config import is_v41_attention, parse_afd_config, uses_shared_engram

    if not is_v41_attention(config):
        return False
    from vllm_ascend.ascend_config import get_ascend_config
    from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

    from afd_plugin.compat.patches.npu.v41_dbo import v41_ubatch_error
    from afd_plugin.distributed.cam_v2_pd import cam_v2_pd_placement

    afd = parse_afd_config(config, validate=False)
    placement = cam_v2_pd_placement(config, afd)
    if placement is None or placement.role != "da":
        return False
    reason = v41_ubatch_error(config)
    if (
        reason
        or not uses_shared_engram(config)
        or not config.use_v2_model_runner
        or config.parallel_config.prefill_context_parallel_size != 1
        or config.parallel_config.use_sequence_parallel_moe
        or config.cache_config.swa_bounded_replay
        or config.lora_config is not None
        or afd.ffn_compute_backend != "mega_ffn"
        or afd.mega_ffn_execution_mode != "persistent"
        or get_ascend_device_type() != AscendDeviceType.A5
        or get_ascend_config().multistream_dsv4_dsa_overlap
    ):
        raise ValueError(
            reason
            or "PD graphs require A5 DA, shared Engram, persistent MegaFFN "
            "and inline decode"
        )
    return True


def _decode_child_contract(
    batch: AscendInputBatch, verify_width: int = 1
) -> tuple[tuple, dict] | None:
    """Return (shape_key, scalar constants) for a graph-eligible child batch."""
    num_reqs = int(getattr(batch, "num_reqs", 0))
    if getattr(batch, "is_dummy", True) or num_reqs < 1:
        return None
    padded_reqs = int(getattr(batch, "num_reqs_after_padding", num_reqs))
    num_tokens = int(getattr(batch, "num_tokens", 0))
    padded_tokens = int(getattr(batch, "num_tokens_after_padding", num_tokens))
    if padded_reqs != num_reqs or num_tokens < 1 or padded_tokens < num_tokens:
        return None
    scheduled_raw = getattr(batch, "num_scheduled_tokens", None)
    if scheduled_raw is None or len(scheduled_raw) < num_reqs:
        return None
    scheduled = tuple(int(x) for x in scheduled_raw[:num_reqs])
    width = scheduled[0]
    if (
        width not in (1, verify_width)
        or width < 1
        or num_tokens != width * num_reqs
        or any(x != width for x in scheduled)
        or (width > 1 and padded_tokens != num_tokens)
    ):
        return None
    prefill_raw = getattr(batch, "is_prefilling_np", None)
    if prefill_raw is None or len(prefill_raw) < num_reqs:
        return None
    prefill = tuple(bool(x) for x in prefill_raw[:num_reqs])
    if any(prefill):
        return None
    seq_lens = getattr(batch, "seq_lens_np", None)
    if seq_lens is None or len(seq_lens) < num_reqs:
        return None
    if min(int(x) for x in seq_lens[:num_reqs]) < width - 1 + _C2_RATIO:
        return None
    qsl = getattr(batch, "query_start_loc_np", None)
    if qsl is None or len(qsl) < num_reqs + 1:
        return None
    qsl_pattern = tuple(int(x) for x in qsl[: num_reqs + 1])
    if qsl_pattern[0] != 0 or qsl_pattern[-1] != num_tokens:
        return None
    if tuple(qsl_pattern[i + 1] - qsl_pattern[i] for i in range(num_reqs)) != scheduled:
        return None
    positions = getattr(batch, "positions", None)
    if positions is not None and int(positions.shape[0]) != padded_tokens:
        return None
    qsl_tensor = getattr(batch, "query_start_loc", None)
    if qsl_tensor is not None and int(qsl_tensor.shape[0]) < num_reqs + 1:
        return None
    seq_lens_tensor = getattr(batch, "seq_lens", None)
    if seq_lens_tensor is not None and int(seq_lens_tensor.shape[0]) < num_reqs:
        return None
    max_query_len = max(scheduled)
    shape_key = (
        num_reqs,
        padded_reqs,
        num_tokens,
        padded_tokens,
        scheduled,
        qsl_pattern,
        max_query_len,
    )
    return shape_key, {
        "num_reqs": num_reqs,
        "num_tokens": num_tokens,
        "padded_tokens": padded_tokens,
        "max_query_len": max_query_len,
    }


def _plane_unsupported_reason(plane: AscendDSAV41Metadata) -> str | None:
    """Explain why a metadata plane cannot be captured, without changing admission."""
    if plane.device_metadata_executor is not None:
        return "deferred_device_metadata_executor"
    if plane.global_metadata is not None:
        return "pcp_global_metadata"
    if plane.cache_kind in ("long_kv", "index_k"):
        if plane.compress_ratio not in _SUPPORTED_COMPRESSED_RATIOS:
            return (
                f"compress_ratio={plane.compress_ratio}; "
                f"supported={sorted(_SUPPORTED_COMPRESSED_RATIOS)}"
            )
        return None
    if plane.cache_kind not in ("swa", "index_k_folded", "compressor_state"):
        return f"unknown_cache_kind={plane.cache_kind}"
    return None


def _supports_plane(plane: AscendDSAV41Metadata) -> bool:
    return _plane_unsupported_reason(plane) is None


def _unsupported_planes(
    metadata: dict[str, AscendDSAV41Metadata],
) -> list[tuple[tuple[str, ...], AscendDSAV41Metadata, str]]:
    """Group aliases of each unsupported plane for one actionable diagnostic."""
    grouped: dict[tuple[int, str], tuple[list[str], AscendDSAV41Metadata, str]] = {}
    for layer_name, plane in metadata.items():
        reason = _plane_unsupported_reason(plane)
        if reason is None:
            continue
        key = (id(plane), reason)
        if key in grouped:
            grouped[key][0].append(layer_name)
        else:
            grouped[key] = ([layer_name], plane, reason)
    return [(tuple(names), plane, reason) for names, plane, reason in grouped.values()]


def _format_plane_failures(
    failures: list[tuple[tuple[str, ...], AscendDSAV41Metadata, str]],
) -> str:
    return "; ".join(
        f"layers={list(names)} cache_kind={plane.cache_kind} "
        f"compress_ratio={plane.compress_ratio} "
        f"reason={reason}"
        for names, plane, reason in failures
    )


def _attention_binding(
    layer: AFDDeepseekV41DecoderLayer,
    context: ForwardContext,
    swa: AscendDSAV41Metadata,
    names_cache: dict[int, tuple] | None = None,
) -> tuple:
    # dsa_v41.py (7dcdb690): _select_sparse_indices and _forward_attention
    # also read another layer's cache. kv_transfer_cache_names is local only.
    attn = context.no_compile_layers[layer.self_attn.v41_layer_name]
    impl = attn.v41_impl
    shared = attn.shared_state
    layers = context.no_compile_layers
    role = impl.role
    base_names = attn.kv_transfer_cache_names
    has_long = role.has_long_context
    is_index_source = role.is_index_source if has_long else False
    uses_filter = role.uses_candidate_filter if is_index_source else False
    packed_cache = attn.indexer.packed_cache_ops is not None if uses_filter else False
    long_prefix = impl.long_kv_source_prefix if has_long else None
    index_prefix = impl.index_k_source_prefix if is_index_source else None
    cached = names_cache.get(id(attn)) if names_cache is not None else None
    flags = (
        has_long,
        is_index_source,
        uses_filter,
        long_prefix,
        index_prefix,
        packed_cache,
    )
    if (
        cached is not None
        and cached[0] is attn
        and cached[1] is base_names
        and cached[2] == flags
    ):
        names = cached[3]
    else:
        names = base_names
        if has_long:
            names += (long_prefix,)
            if is_index_source:
                names += (index_prefix,)
                if uses_filter and packed_cache:
                    names += (index_prefix + "_folded",)
        names = tuple(dict.fromkeys(names))
        if names_cache is not None:
            names_cache[id(attn)] = (attn, base_names, flags, names)
    # Source writes dereference the module directly, even when a forward
    # context has replaced an entry under the same name.
    writes: tuple = ()
    if role.is_kv_source:
        folded = getattr(attn.indexer, "k_cache_folded", None)
        source_writes = [
            _cache_binding(attn.long_kv_cache.kv_cache),
            _cache_binding(attn.indexer.k_cache.kv_cache),
            _cache_binding(folded.kv_cache if folded is not None else None),
        ]
        if role.compress_ratio == _C2_RATIO:
            # Only C2 owns a circular compressor state and pooled ring scratch.
            # C1's compressor is just WKV + RMSNorm and has neither attribute.
            source_writes.extend(
                (
                    _cache_binding(attn.compressor.state_cache.kv_cache),
                    _binding(attn.compressor._ring_pooled),
                )
            )
        writes = tuple(source_writes)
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
        tuple((name, _cache_binding(layers[name].kv_cache)) for name in names),
        writes,
    )


@dataclass
class _MetadataEntry:
    key: tuple
    shape_key: tuple
    graph: torch.npu.NPUGraph
    sources: tuple[torch.Tensor, ...]
    metadata: dict[str, AscendDSAV41Metadata]
    layers: tuple[tuple[str, AscendDSAV41Metadata], ...]
    planes: tuple[tuple[AscendDSAV41Metadata, tuple], ...]
    replay_stream: torch.npu.Stream
    num_reqs: int
    num_tokens: int
    padded_tokens: int
    max_query_len: int
    static_ids: torch.Tensor | None = None


@dataclass
class _Prefix:
    key: tuple
    graph: torch.npu.NPUGraph
    inputs: tuple[torch.Tensor, ...]
    outputs: tuple[torch.Tensor, ...]
    guard: _PrefixGuard | None = None
    ids_ptr: int | None = None
    borrowed_mix_ptr: int | None = None

    def accepts_mix(self, mix: torch.Tensor, from_previous: bool) -> bool:
        # Never let a copy into a borrowed graph input overwrite its producer.
        return self.borrowed_mix_ptr is None or (
            from_previous
            and mix is self.inputs[1]
            and mix.data_ptr() == self.borrowed_mix_ptr
        )


class _MixHandoff:
    """Read-only HC output passed once between adjacent layers of one stage."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._mix = None
        self._next = -1

    def publish(self, layer_idx: int, mix: torch.Tensor):
        self._next = layer_idx + 1
        self._mix = mix

    def take(self, layer_idx: int, mix: torch.Tensor) -> bool:
        matches = layer_idx == self._next and self._mix is mix and mix is not None
        self.reset()
        return matches


class _CapturedSharedGraph:
    """Replay the captured shared-MLP graph in its original eager slot.

    The prefix graph is captured first without shared experts so the eager
    CAM dispatch still runs immediately after attention/routing.  Calling this
    wrapper (as ``shared_experts`` inside ``AFDAsyncCAMMoERunner.forward``)
    replays the shared MLP graph after the dispatch submission, preserving the
    original compute/communication overlap while removing per-layer eager op
    launches.  Opt-in until validated on NPU hardware.
    """

    __slots__ = ("graph", "outputs")

    def __init__(self, graph: torch.npu.NPUGraph, outputs) -> None:
        self.graph = graph
        self.outputs = outputs

    def __call__(self, hidden_states):
        self.graph.replay()
        return self.outputs


class _PrefixGuard:
    """Snapshot of the validated bindings for the O(1) prefix success path.

    The full ``_attention_binding``/key construction remains the slow path.
    This guard only proves the same bindings are still present; any mismatch
    falls through to the complete validation and either replays safely or
    returns None for eager execution.
    """

    __slots__ = (
        "layer",
        "layer_idx",
        "entry",
        "attn",
        "impl",
        "mlp",
        "shared_experts",
        "shared_state",
        "capture_shared",
        "role_flags",
        "base_names",
        "rope_name",
        "binding",
        "layout",
    )

    def __init__(
        self,
        *,
        layer,
        layer_idx: int,
        entry: _MetadataEntry,
        attn,
        impl,
        mlp,
        shared_experts,
        shared_state,
        capture_shared: bool,
        role_flags: tuple,
        base_names,
        rope_name,
        binding: tuple,
        layout: tuple,
    ) -> None:
        self.layer = layer
        self.layer_idx = layer_idx
        self.entry = entry
        self.attn = attn
        self.impl = impl
        self.mlp = mlp
        self.shared_experts = shared_experts
        self.shared_state = shared_state
        self.capture_shared = capture_shared
        self.role_flags = role_flags
        self.base_names = base_names
        self.rope_name = rope_name
        self.binding = binding
        self.layout = layout


def _binding_matches(t: torch.Tensor, expected: tuple) -> bool:
    return (
        len(expected) == 5
        and t.data_ptr() == expected[0]
        and t.shape == expected[1]
        and t.stride() == expected[2]
        and t.dtype == expected[3]
        and t.device == expected[4]
    )


def _value_matches_binding(value: object, expected: tuple) -> bool:
    if value is None:
        return expected == ()
    if isinstance(value, (tuple, list)):
        if len(value) != len(expected):
            return False
        return all(_binding_matches(t, b) for t, b in zip(value, expected, strict=True))
    return _binding_matches(value, expected)


def _prefix_guard_matches(
    guard: _PrefixGuard,
    *,
    layer: AFDDeepseekV41DecoderLayer,
    layer_idx: int,
    entry: _MetadataEntry,
    attn,
    impl,
    mlp,
    shared_experts,
    capture_shared: bool,
    swa: AscendDSAV41Metadata,
    context: ForwardContext,
    inputs: tuple[torch.Tensor, ...],
) -> bool:
    if (
        guard.layer is not layer
        or guard.layer_idx != layer_idx
        or guard.entry is not entry
        or guard.attn is not attn
        or guard.impl is not impl
        or guard.mlp is not mlp
        or guard.shared_experts is not shared_experts
        or guard.capture_shared != capture_shared
    ):
        return False
    role = impl.role
    has_long = role.has_long_context
    is_index_source = role.is_index_source if has_long else False
    uses_filter = role.uses_candidate_filter if is_index_source else False
    packed_cache = attn.indexer.packed_cache_ops is not None if uses_filter else False
    long_prefix = impl.long_kv_source_prefix if has_long else None
    index_prefix = impl.index_k_source_prefix if is_index_source else None
    is_kv_source = role.is_kv_source
    ratio = role.compress_ratio if is_kv_source else -1
    if guard.role_flags != (
        has_long,
        is_index_source,
        uses_filter,
        packed_cache,
        long_prefix,
        index_prefix,
        is_kv_source,
        ratio,
    ):
        return False
    if guard.base_names != attn.kv_transfer_cache_names:
        return False
    binding = guard.binding
    shared = attn.shared_state
    if guard.shared_state is not shared or id(shared) != binding[0]:
        return False
    if not _value_matches_binding(shared.topk_indices, binding[1]):
        return False
    if not _value_matches_binding(shared.topk_lengths, binding[2]):
        return False
    if not _value_matches_binding(shared.candidates, binding[3]):
        return False
    if not _value_matches_binding(shared.candidate_lengths, binding[4]):
        return False
    if attn.rotary_emb.layername != guard.rope_name:
        return False
    rope = guard.rope_name
    if not _binding_matches(swa.cos[rope], binding[5]):
        return False
    if not _binding_matches(swa.sin[rope], binding[6]):
        return False
    if not _value_matches_binding(attn.dsa_attn.swa_cache_layer.kv_cache, binding[7]):
        return False
    layers = context.no_compile_layers
    for name, expected in binding[8]:
        try:
            value = layers[name].kv_cache
        except (KeyError, AttributeError, TypeError):
            return False
        if not _value_matches_binding(value, expected):
            return False
    writes = binding[9]
    if is_kv_source:
        expected_writes = 5 if ratio == _C2_RATIO else 3
        if len(writes) != expected_writes:
            return False
        if not _value_matches_binding(attn.long_kv_cache.kv_cache, writes[0]):
            return False
        if not _value_matches_binding(attn.indexer.k_cache.kv_cache, writes[1]):
            return False
        folded = getattr(attn.indexer, "k_cache_folded", None)
        if not _value_matches_binding(
            folded.kv_cache if folded is not None else None, writes[2]
        ):
            return False
        if ratio == _C2_RATIO:
            if not _value_matches_binding(
                attn.compressor.state_cache.kv_cache, writes[3]
            ):
                return False
            if not _binding_matches(attn.compressor._ring_pooled, writes[4]):
                return False
    elif writes != ():
        return False
    layout = guard.layout
    if len(layout) != len(inputs):
        return False
    for expected, tensor in zip(layout, inputs, strict=True):
        if (
            tensor.shape != expected[0]
            or tensor.stride() != expected[1]
            or tensor.dtype != expected[2]
            or tensor.device != expected[3]
        ):
            return False
    return True


def _build_prefix_guard(
    *,
    layer: AFDDeepseekV41DecoderLayer,
    layer_idx: int,
    entry: _MetadataEntry,
    attn,
    impl,
    mlp,
    shared_experts,
    capture_shared: bool,
    swa: AscendDSAV41Metadata,
    binding: tuple,
    layout: tuple,
) -> _PrefixGuard:
    role = impl.role
    has_long = role.has_long_context
    is_index_source = role.is_index_source if has_long else False
    uses_filter = role.uses_candidate_filter if is_index_source else False
    packed_cache = attn.indexer.packed_cache_ops is not None if uses_filter else False
    long_prefix = impl.long_kv_source_prefix if has_long else None
    index_prefix = impl.index_k_source_prefix if is_index_source else None
    is_kv_source = role.is_kv_source
    ratio = role.compress_ratio if is_kv_source else -1
    return _PrefixGuard(
        layer=layer,
        layer_idx=layer_idx,
        entry=entry,
        attn=attn,
        impl=impl,
        mlp=mlp,
        shared_experts=shared_experts,
        shared_state=attn.shared_state,
        capture_shared=capture_shared,
        role_flags=(
            has_long,
            is_index_source,
            uses_filter,
            packed_cache,
            long_prefix,
            index_prefix,
            is_kv_source,
            ratio,
        ),
        base_names=attn.kv_transfer_cache_names,
        rope_name=attn.rotary_emb.layername,
        binding=binding,
        layout=layout,
    )


def eligible_pd_decode(
    batch: AscendInputBatch, verify_width: int = 1, *, single: bool = False
) -> bool:
    """Only merge whole requests. Validate verification offsets before slicing."""
    if (
        batch.is_dummy
        or not 1 <= batch.num_reqs <= _MAX_PARENT_REQUESTS
        or batch.num_reqs != batch.num_reqs_after_padding
        or batch.num_tokens != batch.num_tokens_after_padding
    ):
        return False
    if batch.num_tokens != batch.num_reqs:
        return (
            verify_width > 1
            and (single or batch.num_reqs >= 2)
            and _decode_child_contract(batch, verify_width) is not None
        )
    return (
        batch.num_reqs >= 2
        and all(n == 1 for n in batch.num_scheduled_tokens[: batch.num_reqs])
        and not any(batch.is_prefilling_np[: batch.num_reqs])
        and min(batch.seq_lens_np[: batch.num_reqs]) >= _C2_RATIO
    )


class V41PDDecodeStage:
    """One slot per child with per-shape graph caches and independent buffers."""

    def __init__(self, index: int, verify_width: int = 1):
        self.index = index
        self.verify_width = verify_width
        self.metadata: dict[str, AscendDSAV41Metadata] | None = None
        self._active: _MetadataEntry | None = None
        self._capture_stream: torch.npu.Stream | None = None
        self._entries: dict[tuple, _MetadataEntry] = {}
        self._pending: dict[tuple, tuple] = {}
        self._prefixes: dict[tuple, _Prefix] = {}
        self._replay_stream: torch.npu.Stream | None = None
        self._attn_names_cache: dict[int, tuple] = {}
        self._layer_meta_cache: dict[int, tuple] = {}
        self._step_ids: torch.Tensor | None = None
        self._reported_stage_ids = False
        self._reported_replay: set[int] = set()
        self._trace = os.getenv("AFD_V41_DBO_GRAPH_TRACE") == "1"
        self._steps = self._metadata_hits = self._prefix_hits = 0
        self._mix_handoff = (
            _MixHandoff() if os.getenv("AFD_V41_PD_REUSE_MIX") == "1" else None
        )
        self._reported_mix = False

    def bind_token_ids(self, ids: torch.Tensor) -> torch.Tensor:
        """Stage one read-only input per child and shape on the replay stream.

        The parent calls this after preparing metadata and before submitting
        either child. The TP1 V4.1 decoder passes this same tensor through
        every layer. Its contents must refresh even when the source address
        and the target graph both survive across steps.
        """
        entry = self._active
        if (
            entry is None
            or self.metadata is not entry.metadata
            or self._step_ids is not None
            or torch.npu.current_stream() != entry.replay_stream
            or ids.shape != (entry.padded_tokens,)
            or not ids.is_contiguous()
        ):
            raise RuntimeError("Stage-local token IDs need one live decode binding")
        target = entry.static_ids
        if target is None:
            target = entry.static_ids = ids.clone()
        else:
            if (
                target.shape != ids.shape
                or target.dtype != ids.dtype
                or target.device != ids.device
                or target.stride() != ids.stride()
            ):
                raise RuntimeError("Stage-local token ID layout changed")
            target.copy_(ids)
        self._step_ids = target
        return target

    def _clear_active(self) -> None:
        self._active = None
        self.metadata = None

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

        self._step_ids = None
        if self._mix_handoff is not None:
            self._mix_handoff.reset()
        contract = _decode_child_contract(batch, self.verify_width)
        if contract is None:
            self._clear_active()
            return build()
        shape_key, values = contract
        if self._trace:
            if self._steps and self._steps % 128 == 0:
                logging.getLogger(__name__).warning(
                    "V4.1 PD stats stage=%d eligible=%d "
                    "metadata_hits=%d prefix_layer_hits=%d",
                    self.index,
                    self._steps,
                    self._metadata_hits,
                    self._prefix_hits,
                )
            self._steps += 1
        # The parent runner slices persistent input buffers by request/token
        # offset. Two parent batch sizes can yield children with the same shape
        # (for example a 3-request parent stage1 and a 4-request parent stage1
        # both have 2 requests / 2 tokens) while reading different view offsets.
        # Include the view layout in the cache identity so each layout owns its
        # own metadata and prefix graphs instead of repeatedly falling back.
        layout_key = (
            batch.positions.storage_offset(),
            batch.query_start_loc.storage_offset(),
            batch.seq_lens.storage_offset(),
            slots.storage_offset(),
            tuple(t.storage_offset() for t in tables),
            tuple(t.storage_offset() for t in stage_tables),
        )
        shape_key = (shape_key, layout_key)
        if not builders or not all(
            isinstance(b, AscendDSAV41MetadataBuilder)
            and b._uses_a5_packed_cache
            and not b._device_metadata_enabled
            for b in builders
        ):
            self._clear_active()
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
        binding_key = tuple(map(_binding, sources))
        key = (shape_key, binding_key, tuple(map(id, builders)), stream)
        entry = self._entries.get(shape_key)
        if entry is not None:
            if entry.key != key:
                self._clear_active()
                _warn_eager("decode inputs rebound after graph capture")
                return build()
            mismatch = self._metadata_mismatch(entry)
            if mismatch is not None:
                self._clear_active()
                _warn_eager(
                    "decode metadata rebound after graph capture: "
                    f"stage={self.index} shape={values} {mismatch}"
                )
                return build()
            self._refresh_cpu_fields(entry, batch)
            # Device lengths, slots, RoPE and compressed cache plans are
            # generated by the graph. Python fields consumed outside it are
            # rebound above.
            entry.graph.replay()
            if self._trace:
                self._metadata_hits += 1
            self.metadata = entry.metadata
            self._active = entry
            self._replay_stream = entry.replay_stream
            return entry.metadata

        if (
            shape_key not in self._pending
            and len(self._entries) + len(self._pending) >= _MAX_LAYOUTS
        ):
            self._clear_active()
            return build()
        pending = self._pending.get(shape_key)
        if pending != key:
            # Warm up each new shape until its binding stabilizes. Only capture
            # freezes the inputs and allocates the child's capture stream.
            result = build()
            failures = _unsupported_planes(result) if result is not None else []
            if result is None or failures:
                if failures:
                    detail = _format_plane_failures(failures)
                    _warn_eager(
                        "requires supported inline SWA/C1/C2 metadata: "
                        f"stage={self.index} shape={values} {detail}"
                    )
                self._clear_active()
                return result
            self._pending[shape_key] = key
            self._clear_active()
            return result

        if self._capture_stream is None:
            self._capture_stream = torch.npu.Stream()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=self._capture_stream):
            metadata = build()
        # The eager child builders run inline. A deferred producer would
        # need its own per-step execution and completion events.
        failures = _unsupported_planes(metadata) if metadata else []
        if not metadata or failures:
            self._pending.pop(shape_key, None)
            detail = _format_plane_failures(failures) if failures else "empty metadata"
            _warn_eager(
                "decode capture produced unsupported metadata: "
                f"stage={self.index} shape={values} {detail}"
            )
            raise RuntimeError(
                "V4.1 decode capture requires supported inline SWA/C1/C2 metadata: "
                + detail
            )
        # Several layer names can share one builder result. Snapshot the
        # aliases separately so a split or remap cannot reuse the graph.
        layers = tuple(metadata.items())
        unique = {id(m): m for m in metadata.values()}
        planes = tuple((m, _metadata_binding(m)) for m in unique.values())
        entry = _MetadataEntry(
            key=key,
            shape_key=shape_key,
            graph=graph,
            sources=sources,
            metadata=metadata,
            layers=layers,
            planes=planes,
            replay_stream=stream,
            num_reqs=values["num_reqs"],
            num_tokens=values["num_tokens"],
            padded_tokens=values["padded_tokens"],
            max_query_len=values["max_query_len"],
        )
        self._entries[shape_key] = entry
        self._pending.pop(shape_key, None)
        self._refresh_cpu_fields(entry, batch)
        self.metadata = metadata
        self._active = entry
        self._replay_stream = stream
        # Capture itself does not execute the recorded graph; the current step
        # still needs fresh metadata, so replay once just like PR #760 did.
        entry.graph.replay()
        return metadata

    def _metadata_mismatch(self, entry: _MetadataEntry) -> str | None:
        metadata = entry.metadata
        if len(metadata) != len(entry.layers):
            return f"layer_count={len(metadata)} expected={len(entry.layers)}"
        for name, plane in entry.layers:
            if metadata.get(name) is not plane:
                return (
                    f"layers=[{name}] cache_kind={plane.cache_kind} "
                    f"compress_ratio={plane.compress_ratio} "
                    "reason=layer_identity_changed"
                )
        for plane, binding in entry.planes:
            reason = _plane_unsupported_reason(plane)
            if reason is not None:
                names = tuple(name for name, item in entry.layers if item is plane)
                return _format_plane_failures([(names, plane, reason)])
            if _metadata_binding(plane) != binding:
                names = tuple(name for name, item in entry.layers if item is plane)
                return (
                    f"layers={list(names)} cache_kind={plane.cache_kind} "
                    f"compress_ratio={plane.compress_ratio} "
                    "reason=device_binding_changed"
                )
        return None

    def _metadata_matches(self, entry: _MetadataEntry) -> bool:
        return self._metadata_mismatch(entry) is None

    @staticmethod
    def _refresh_cpu_fields(entry: _MetadataEntry, batch: AscendInputBatch) -> None:
        num_reqs = entry.num_reqs
        lengths = torch.from_numpy(batch.seq_lens_np)[:num_reqs]
        starts = torch.from_numpy(batch.query_start_loc_np)
        prefill = torch.from_numpy(batch.is_prefilling_np)
        max_seq_len = int(batch.seq_lens_np[:num_reqs].max()) if num_reqs else 0
        for plane, _ in entry.planes:
            plane.is_prefilling = prefill
            plane.query_start_loc_cpu = starts
            plane.seq_lens_cpu = lengths
            ratio = (
                plane.compress_ratio
                if plane.cache_kind in ("long_kv", "index_k")
                else 1
            )
            plane.max_cache_seq_len = max_seq_len // ratio

    def prefix(
        self,
        layer: AFDDeepseekV41DecoderLayer,
        context: ForwardContext,
        hidden: torch.Tensor,
        mix: torch.Tensor,
        ids: torch.Tensor,
    ) -> tuple[torch.Tensor, ...] | None:
        """None means eager is safe. Never retry after a possible KV write."""
        layer_idx = getattr(layer, "layer_idx", -1)
        handoff = self._mix_handoff
        borrow = handoff is not None and handoff.take(layer_idx, mix)
        entry = self._active
        if (
            entry is None
            or self.metadata is None
            or context.attn_metadata is not entry.metadata
            or context.ubatch_idx != self.index
        ):
            return None
        attn = context.no_compile_layers[layer.self_attn.v41_layer_name]
        impl = attn.v41_impl
        if (
            impl.role.has_long_context
            and impl.role.compress_ratio not in _SUPPORTED_COMPRESSED_RATIOS
        ):
            return None
        tokens = entry.padded_tokens
        if (
            hidden.shape[0] != tokens
            or mix.shape[0] != tokens
            or ids.numel() != tokens
            or impl.multistream_dsv4_dsa_overlap
            or torch.npu.current_stream() != entry.replay_stream
            or getattr(context, "device_metadata_executor", None) is not None
        ):
            return None
        meta_key = id(layer)
        cached_meta = self._layer_meta_cache.get(meta_key)
        if (
            cached_meta is not None
            and cached_meta[0] is layer
            and cached_meta[1] is entry
        ):
            swa, cache = cached_meta[2], cached_meta[3]
        else:
            m = impl._get_layer_metadata(entry.metadata)
            swa = m.swa
            indexer = getattr(m, "indexer", None)
            cache = getattr(indexer, "cache", None)
            self._layer_meta_cache[meta_key] = (layer, entry, swa, cache)
        if (
            swa.num_actual_tokens != entry.num_tokens
            or swa.num_input_tokens != entry.num_tokens
            or swa.num_reqs != entry.num_reqs
            or swa.num_actual_reqs != entry.num_reqs
            or swa.num_prefills
            or swa.num_decodes != entry.num_reqs
            or swa.max_query_len != entry.max_query_len
            or swa.cos is None
            or swa.sin is None
        ):
            return None
        if cache is not None and getattr(cache, "max_cache_seq_len", 1) <= 0:
            return None

        inputs = (hidden, mix, ids)
        shared_experts = getattr(layer.mlp, "shared_experts", None)
        capture_shared = bool(getattr(layer, "_capture_shared_experts", False))
        slot = (id(layer), layer_idx, entry.shape_key)
        prefix_entry = self._prefixes.get(slot)
        if prefix_entry is not None and not prefix_entry.accepts_mix(mix, borrow):
            return None
        if (self._step_ids is not None and ids is not self._step_ids) or (
            prefix_entry is not None
            and prefix_entry.ids_ptr is not None
            and (
                ids is not self._step_ids
                or ids is not prefix_entry.inputs[2]
                or ids.data_ptr() != prefix_entry.ids_ptr
            )
        ):
            return None
        guard_matches = False
        if prefix_entry is not None and prefix_entry.guard is not None:
            try:
                guard_matches = _prefix_guard_matches(
                    prefix_entry.guard,
                    layer=layer,
                    layer_idx=layer_idx,
                    entry=entry,
                    attn=attn,
                    impl=impl,
                    mlp=layer.mlp,
                    shared_experts=shared_experts,
                    capture_shared=capture_shared,
                    swa=swa,
                    context=context,
                    inputs=inputs,
                )
            except (AttributeError, KeyError, IndexError, TypeError):
                guard_matches = False
        if guard_matches and prefix_entry is not None:
            for dst, src in zip(prefix_entry.inputs, inputs, strict=True):
                if dst is not src:
                    dst.copy_(src)
            prefix_entry.graph.replay()
            if self._trace:
                self._prefix_hits += 1
            if handoff is not None:
                handoff.publish(layer_idx, prefix_entry.outputs[3])
            if (
                entry.num_reqs == 1
                and entry.max_query_len > 1
                and not getattr(self, "_reported_single_verify", False)
            ):
                logging.getLogger(__name__).warning(
                    "V4.1 single verifier replay stage=%d requests=1 query=%d",
                    self.index,
                    entry.max_query_len,
                )
                self._reported_single_verify = True
            if entry.max_query_len not in self._reported_replay:
                logging.getLogger(__name__).warning(
                    "V4.1 PD prefix replay stage=%d rows=%d requests=%d query=%d",
                    self.index,
                    tokens,
                    entry.num_reqs,
                    entry.max_query_len,
                )
                self._reported_replay.add(entry.max_query_len)
            return prefix_entry.outputs
        layout = tuple((t.shape, t.stride(), t.dtype, t.device) for t in inputs)
        binding = _attention_binding(
            layer, context, swa, names_cache=self._attn_names_cache
        )
        key = (
            id(layer),
            id(layer.mlp),
            id(impl),
            id(shared_experts),
            capture_shared,
            binding,
            layout,
        )
        if prefix_entry is None:
            static = (
                hidden.clone(),
                mix if borrow else mix.clone(),
                ids if ids is self._step_ids else ids.clone(),
            )
            if self._capture_stream is None:
                self._capture_stream = torch.npu.Stream()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=self._capture_stream):
                outputs = layer.decode_prefix(*static, attention=attn)
            if capture_shared:
                shared_experts = getattr(layer.mlp, "shared_experts", None)
                if shared_experts is not None:
                    # Capture shared MLP in its own graph and replay it from
                    # the original eager slot after CAM dispatch submission.
                    shared_graph = torch.npu.NPUGraph()
                    with torch.npu.graph(shared_graph, stream=self._capture_stream):
                        shared_outputs = shared_experts(outputs[4])
                    outputs = (
                        *outputs,
                        _CapturedSharedGraph(shared_graph, shared_outputs),
                    )
            prefix_entry = _Prefix(key, graph, static, outputs)
            if borrow:
                prefix_entry.borrowed_mix_ptr = mix.data_ptr()
                if not self._reported_mix:
                    logging.getLogger(__name__).warning(
                        "V4.1 PD mix reuse stage=%d layer=%d rows=%d",
                        self.index,
                        layer_idx,
                        tokens,
                    )
                    self._reported_mix = True
            if ids is self._step_ids:
                prefix_entry.ids_ptr = ids.data_ptr()
                if not self._reported_stage_ids:
                    logging.getLogger(__name__).warning(
                        "AFD_V41_P27_STAGE_IDS active stage=%d rows=%d",
                        self.index,
                        tokens,
                    )
                    self._reported_stage_ids = True
            self._prefixes[slot] = prefix_entry
        elif prefix_entry.key != key:
            return None
        else:
            for dst, src in zip(prefix_entry.inputs, inputs, strict=True):
                if dst is not src:
                    dst.copy_(src)
        prefix_entry.guard = _build_prefix_guard(
            layer=layer,
            layer_idx=layer_idx,
            entry=entry,
            attn=attn,
            impl=impl,
            mlp=layer.mlp,
            shared_experts=shared_experts,
            capture_shared=capture_shared,
            swa=swa,
            binding=binding,
            layout=layout,
        )
        prefix_entry.graph.replay()
        if handoff is not None:
            handoff.publish(layer_idx, prefix_entry.outputs[3])
        return prefix_entry.outputs
