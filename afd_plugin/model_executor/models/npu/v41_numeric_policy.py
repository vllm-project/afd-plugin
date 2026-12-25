# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Single numeric-policy boundary for eager V4.1 Gate, mHC and routing."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from vllm.config import VllmConfig

from afd_plugin.config import is_v41_attention, parse_afd_config
from afd_plugin.config_utils import cam_dynamic_quant, cam_version

FLASH_GATE_SHAPE = (384, 5120)
SHORT_PREFILL_TILE = 128
SHORT_PREFILL_MAX_ROWS = 2048
SMALL_DECODE_ROWS = 8


def supports_stable_v41_routing(
    config: VllmConfig,
    gate_dtype: torch.dtype,
) -> bool:
    """Model-level eligibility, independent of transport or attention topology."""
    return (
        config.model_config.enforce_eager
        and config.speculative_config is None
        and config.parallel_config.tensor_parallel_size == 1
        and gate_dtype == torch.bfloat16
    )


def _stable_routing_verified_scope(config: VllmConfig) -> bool:
    """Keep enablement on the deployment scope that has device evidence."""
    if not is_v41_attention(config):
        return False
    afd = parse_afd_config(config, validate=False)
    extra = afd.connector_extra_config
    return (
        afd.async_dp
        and afd.compute_gate_on_attention
        and cam_version(extra, role="attention") == "v2"
        and cam_dynamic_quant(extra) == 0
        and extra.get("attention_topology", "mixed") == "mixed"
    )


def uses_stable_v41_routing(
    config: VllmConfig,
    gate_dtype: torch.dtype,
) -> bool:
    """Enable fused V4.1 routing without widening the verified rollout scope."""
    return supports_stable_v41_routing(
        config, gate_dtype
    ) and _stable_routing_verified_scope(config)


@dataclass(frozen=True)
class V41NumericPolicy:
    """One policy shared by Gate projection, mHC and TopK routing."""

    fused_router: bool
    fixed_prefill_tiles: bool

    @classmethod
    def from_gate(
        cls,
        config: VllmConfig,
        *,
        gate_dtype: torch.dtype,
        gate_shape: tuple[int, ...],
        has_vision_bias: bool,
        norm_topk_prob: bool,
        hardware_supports_fused_router: bool,
    ) -> V41NumericPolicy:
        fused_router = (
            has_vision_bias
            and norm_topk_prob
            and uses_stable_v41_routing(config, gate_dtype)
            and hardware_supports_fused_router
        )
        return cls(
            fused_router=fused_router,
            fixed_prefill_tiles=(
                fused_router
                and config.parallel_config.prefill_context_parallel_size == 1
                and tuple(gate_shape) == FLASH_GATE_SHAPE
                and gate_dtype == torch.bfloat16
            ),
        )

    def tiles_short_prefill(self, rows: int, parent_rows: int) -> bool:
        """Use parent-driven tiles only on the measured short-prefill range."""
        return (
            self.may_tile_short_prefill(rows)
            and SMALL_DECODE_ROWS < parent_rows <= SHORT_PREFILL_MAX_ROWS
        )

    def may_tile_short_prefill(self, rows: int) -> bool:
        """Avoid consulting a parent extent for decode or large children."""
        return self.fixed_prefill_tiles and 0 < rows <= SHORT_PREFILL_MAX_ROWS


__all__ = [
    "FLASH_GATE_SHAPE",
    "SHORT_PREFILL_MAX_ROWS",
    "SHORT_PREFILL_TILE",
    "SMALL_DECODE_ROWS",
    "V41NumericPolicy",
    "supports_stable_v41_routing",
    "uses_stable_v41_routing",
]
