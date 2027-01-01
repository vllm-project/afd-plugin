# SPDX-License-Identifier: MIT
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# Description: Submit an FFN claim with optional receipt and profiling buffers.
# Create: 2026-12-22
# Note: Adapted from DeepGEMM-Ascend. See SOURCE_NOTES.md for the upstream MIT notice.
# History: 2026-12-30 document AsyncMega source attribution.

"""Prepost a single FFN claim. No per-ticket CPU readback."""

import torch

from .async_mega import ATTENTION, AsyncMegaBuffer


def async_mega_ffn(
    buffer: AsyncMegaBuffer,
    receipt: torch.Tensor | None = None,
    *,
    profile: torch.Tensor | None = None,
) -> None:
    """Post one claim. Optional int64[32] profile output selects the instrumented JIT.

    The int32 receipt holds one or more (generation, lane, layer, rows, routes)
    records. Idle and close returns only initialize the first three profile words.
    """
    buffer.check_active()
    if buffer.rank < ATTENTION:
        raise ValueError("Only F ranks may post FFN work")
    stream = torch.npu.current_stream()
    if buffer.consumer is not None and buffer.consumer != stream.npu_stream:
        raise RuntimeError("One ordered FFN stream is required per owner")
    if receipt is not None:
        receipt.record_stream(stream)
    if profile is not None:
        profile.record_stream(stream)
    buffer.endpoint.ffn(buffer.serial + 1, receipt, profile)
    buffer.consumer = stream.npu_stream
    buffer.serial += 1
