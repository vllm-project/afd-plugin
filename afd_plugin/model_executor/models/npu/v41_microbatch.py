# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Stage-local state for the text-only V4.1 eager Attention runner."""

from typing import Any

import numpy as np
import torch
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
from vllm.v1.worker.ubatching import dbo_current_ubatch_id


def current_ubatch_index() -> int:
    """Return the active microbatch index for both DBO and serial execution."""
    from vllm.v1.worker.ubatching import dbo_enabled

    if dbo_enabled():
        return dbo_current_ubatch_id()
    try:
        ctx = get_forward_context()
    except AssertionError:
        return dbo_current_ubatch_id()
    idx = getattr(ctx, "ubatch_idx", None)
    return dbo_current_ubatch_id() if idx is None else int(idx)
from vllm_ascend.attention.dsa_v41 import AscendDSAV41MetadataBuilder
from vllm_ascend.models.deepseek_v41.engram.model_state import EngramModelState
from vllm_ascend.models.deepseek_v41.model import DeepseekV41SharedAttentionState
from vllm_ascend.ops.rope_dsv4 import get_cos_and_sin_dsa


class V41StageMetadata(ModelSpecificAttnMetadata):
    """Share RoPE within a stage only, before the next decode overwrites scratch."""

    def __init__(self, positions: torch.Tensor):
        self.rope = get_cos_and_sin_dsa(positions.long(), use_cache=False)

    def get_extra_attn_kwargs(
        self, attn_metadata_builder: Any, num_reqs: int
    ) -> dict[str, Any]:
        if isinstance(attn_metadata_builder, AscendDSAV41MetadataBuilder):
            return {"rope_views": self.rope}
        return {}


class V41AttentionStates:
    """All layers in one stage share one source-to-consumer handoff."""

    def __init__(self, first: DeepseekV41SharedAttentionState):
        second = DeepseekV41SharedAttentionState(
            torch.empty_like(first.topk_indices),
            torch.full_like(first.candidates, -1),
            None
            if first.candidate_lengths is None
            else torch.zeros_like(first.candidate_lengths),
            None
            if first.topk_lengths is None
            else torch.zeros_like(first.topk_lengths),
        )
        self.states = (first, second)

    def current(self) -> DeepseekV41SharedAttentionState:
        index = current_ubatch_index()
        if index not in (0, 1):
            raise IndexError(index)
        return self.states[index]

    def reset(self) -> None:
        self.current().reset()


def validate_engram_slices(slices, padded: int) -> None:
    """Check coverage before scheduling any asynchronous lookup."""
    start = 0
    for stage in slices:
        span = stage.token_slice
        if (
            span.step not in (None, 1)
            or span.start != start
            or not start < span.stop <= padded
        ):
            raise ValueError("Expected contiguous nonempty V4.1 token slices")
        start = span.stop
    if len(slices) != 2 or start != padded:
        raise ValueError("Expected complete two-way partition of padded Engram rows")


def engram_stage_views(parent: dict[str, Any], slices) -> tuple[dict[str, Any], ...]:
    """Slice token rows only. Both consumers wait on the producer's events."""
    padded = slices[-1].token_slice.stop
    rows, mask = parent["engram_lookups"], parent["engram_mask"]
    if (
        not rows
        or mask.shape[0] < padded
        or any(t.shape[0] < padded for t in rows.values())
    ):
        raise RuntimeError("Invalid parent Engram buffer extent")

    return tuple(
        dict(
            parent,
            engram_lookups={layer: t[stage.token_slice] for layer, t in rows.items()},
            engram_mask=mask[stage.token_slice],
        )
        for stage in slices
    )


class AFDEngramModelState(EngramModelState):
    """Prepare one lookup in the parent context and pass views to both children."""

    def prepare_ubatch_parent(self, batch, mode, for_capture):
        if mode != CUDAGraphMode.NONE or for_capture or self.pcp_manager is not None:
            raise ValueError("Engram DBO requires eager execution without PCP")
        if self.decoder_replay_state is not None:
            raise ValueError("Engram DBO does not support decoder replay")
        n = batch.num_reqs
        if not batch.is_dummy and np.any(
            batch.is_prefilling_np[:n]
            & (self._replay_start_np[batch.idx_mapping_np[:n]] != 0)
        ):
            raise ValueError("Engram DBO does not support prefix replay")
        self._cg_mode = mode

    def prepare_ubatch_views(self, slices) -> tuple[dict[str, Any], ...]:
        if get_forward_context().ubatch_slices != slices or self._engram_inputs is None:
            raise RuntimeError(
                "Missing parent forward context or pending Engram inputs"
            )
        padded = self._engram_inputs["padded_tokens"]
        validate_engram_slices(slices, padded)
        parent = self.prepare_engram()
        if set(parent) != {"engram_lookups", "engram_mask"}:
            raise RuntimeError("V4.1 DBO requires synchronous parent lookup and mask")
        return engram_stage_views(parent, slices)

    def _prepare_engram_before_forward(self, model, args, kwargs) -> None:
        if "engram_lookups" in kwargs and self._engram_inputs is None:
            return
        super()._prepare_engram_before_forward(model, args, kwargs)
