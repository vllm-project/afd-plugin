"""Prepost a single FFN claim. No per-ticket CPU readback."""

import torch

from .async_mega import ATTENTION, AsyncMegaBuffer


def async_mega_ffn(
    buffer: AsyncMegaBuffer, receipt: torch.Tensor | None = None
) -> None:
    """Optional int32[5] holds generation, DP slot, layer, total rows and F routes."""
    buffer.check_active()
    if buffer.rank < ATTENTION:
        raise ValueError("Only F ranks may post FFN work")
    stream = torch.npu.current_stream()
    if buffer.consumer is not None and buffer.consumer != stream.npu_stream:
        raise RuntimeError("One ordered FFN stream is required per owner")
    if receipt is not None:
        receipt.record_stream(stream)
    buffer.endpoint.ffn(buffer.serial + 1, receipt)
    buffer.consumer = stream.npu_stream
    buffer.serial += 1
