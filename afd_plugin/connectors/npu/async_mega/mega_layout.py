# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""MTE registered payload geometry; mirrors arch35/common/*_peermem.h."""

from dataclasses import dataclass

CONTROL_SLOT_BYTES = 64


def align(value: int, multiple: int) -> int:
    return (value + multiple - 1) // multiple * multiple


@dataclass(frozen=True)
class SplitLayout:
    attention_ranks: int
    moe_ranks: int
    experts: int
    capacity: int
    hidden: int
    top_k: int
    prefetch: bool = False
    combine_quant_mode: int = 0
    is_attention: bool = True
    attn_ranks_per_dp: int = 1

    def __post_init__(self) -> None:
        if (
            self.attention_ranks < 1
            or self.moe_ranks < 1
            or self.world_size > 768
            or not isinstance(self.attn_ranks_per_dp, int)
            or self.attn_ranks_per_dp < 1
            or self.attention_ranks % self.attn_ranks_per_dp
            or self.experts < self.moe_ranks
            or self.experts > 2048
            or self.experts % self.moe_ranks
            or self.local_experts > 1024
            or self.local_experts * self.world_size > 16384
            or not 1 <= self.capacity < 2**24
            or not 1024 <= self.hidden <= 8192
            or self.hidden % 64
            or not 1 <= self.top_k <= min(32, self.experts)
            or self.combine_quant_mode not in (0, 3, 4)
        ):
            raise ValueError(
                "Invalid MTE split geometry; see "
                "docs/npu/CAM_ASYNC_MEGA_CONNECTOR_USER_GUIDE.md#mte-split-geometry"
            )

    @property
    def world_size(self) -> int:
        return self.attention_ranks + self.moe_ranks

    @property
    def local_experts(self) -> int:
        return self.experts // self.moe_ranks

    @property
    def sections(self) -> tuple[tuple[str, int], ...]:
        route_stride = align(self.capacity * 4, 32)
        record_bytes = align(self.hidden, 256) + align((self.hidden + 31) // 32, 32)
        if self.prefetch:
            record_bytes += align(self.top_k * 4, 32)
        result_bytes = self.hidden * 2
        if self.combine_quant_mode:
            result_bytes = align(
                align(self.hidden, 256) + align((self.hidden + 31) // 32, 2), 32
            )
        prefix = (
            ("exception", 60 * 1024),
            ("control", 60 * 1024),
        )
        if not self.is_attention:
            return prefix + (
                (
                    "routes",
                    align(
                        self.local_experts * self.attention_ranks * route_stride,
                        512,
                    ),
                ),
                ("route_task_meta", align(self.attention_ranks * 64, 512)),
                ("counts", align(self.local_experts * self.attention_ranks * 4, 512)),
                (
                    "dp_claims",
                    align(
                        (1 + self.attention_ranks // self.attn_ranks_per_dp) * 4, 512
                    ),
                ),
            )
        return prefix + (
            ("inputs", align(self.capacity * record_bytes, 512)),
            ("results", align(self.capacity * self.top_k * result_bytes, 512)),
        )

    @property
    def ffn_stop_offset(self) -> int:
        """Byte offset of the first unused peer slot in an FFN control area."""
        if self.is_attention:
            raise ValueError("Only a Mega FFN window has a stop word")
        # Only Attention sources write remote signals into this FFN window.
        # At least one slot remains even at the 768-rank limit.
        return (
            dict(self.sections)["exception"] + self.attention_ranks * CONTROL_SLOT_BYTES
        )

    @property
    def buffer_bytes(self) -> int:
        return sum(length for _, length in self.sections)
