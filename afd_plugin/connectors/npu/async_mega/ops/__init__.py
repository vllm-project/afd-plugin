# SPDX-License-Identifier: MIT
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# Description: Load the AsyncMega extension and expose offline compilation for Ascend.
# Create: 2026-12-22
# Note: Adapted from DeepGEMM-Ascend. See SOURCE_NOTES.md for the upstream MIT notice.
# History: 2026-12-30 document AsyncMega source attribution.

"""Asynchronous 4A4F MegaMoE operators on Ascend."""

from pathlib import Path

import torch  # noqa: F401
import torch_npu  # noqa: F401

from afd_plugin import _C_afd_async_mega as _C
from afd_plugin._C_afd_async_mega import (
    get_dry_run,
    get_jit,
    get_npu_arch,
    get_num_sms,
    set_dry_run,
    set_npu_arch,
    set_num_sms,
)

from .mega import transform_weights_for_mega_moe
from .mega.async_attn_recv import async_attn_recv
from .mega.async_attn_send import async_attn_send
from .mega.async_mega import (
    DEFAULT_SHAPE,
    AsyncMegaBuffer,
    MegaShape,
    Ticket,
    profile_enabled,
    selected_transport,
)
from .mega.async_mega_ffn import async_mega_ffn
from .mega.options import OperatorOptions

__version__ = "0.1.6+afd.fd5d22d"
_ROOT = str(Path(_C.__file__).resolve().parent / "_mega_jit")
_C.init(__version__, _ROOT)
__all__ = [
    "transform_weights_for_mega_moe",
    "get_dry_run",
    "get_jit",
    "get_npu_arch",
    "get_num_sms",
    "set_dry_run",
    "set_npu_arch",
    "set_num_sms",
    "precompile_async",
    "AsyncMegaBuffer",
    "MegaShape",
    "Ticket",
    "async_attn_send",
    "async_mega_ffn",
    "async_attn_recv",
]


def precompile_async(
    *,
    arch: int,
    shape: MegaShape = DEFAULT_SHAPE,
    attn_ranks_per_dp: int = 1,
    combine_transport: str | None = None,
    dispatch_transport: str | None = None,
) -> dict[str, Path]:
    """Build the 4A4F kernels without creating a process group or loading an ELF."""
    options = OperatorOptions.resolve(
        dispatch_transport, selected_transport(combine_transport)
    )
    return {
        name: Path(entry)
        for name, entry in _C._precompile_async(
            __version__,
            _ROOT,
            arch,
            attn_ranks_per_dp,
            options.dispatch == "urma",
            options.combine == "urma",
            profile_enabled(),
            bool(options.mesh_readers),
            options.bucket,
            bool(options.combine_mesh),
            options.early_reduce,
            _C._AsyncLayout(*shape),
        ).items()
    }
