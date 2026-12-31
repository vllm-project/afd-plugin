# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""GPU-specific AFD connector implementations."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from afd_plugin.connectors.gpu.async_nvshmem.connector import GpuAsyncAFDConnector


def __getattr__(name: str):
    if name != "GpuAsyncAFDConnector":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f"{__name__}.async_nvshmem.connector"), name)


__all__ = ["GpuAsyncAFDConnector"]
