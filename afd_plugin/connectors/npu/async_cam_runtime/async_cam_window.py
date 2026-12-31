# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Inspect the local HCCL window while both CAM groups are still live."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass

_ADDRESS_LIMIT = 1 << (8 * ctypes.sizeof(ctypes.c_void_p))


@dataclass(frozen=True)
class HCCLWindow:
    """A borrowed device range. HCCL owns its storage and its lifetime."""

    address: int
    size: int

    def __post_init__(self) -> None:
        if (
            self.address <= 0
            or self.size <= 0
            or self.address + self.size > _ADDRESS_LIMIT
        ):
            raise ValueError("invalid local HCCL window range")


def query_hccl_window(group_name: str, rank: int) -> HCCLWindow:
    """Resolve the backend's communicator name on the worker's current device.

    Use the same A3 ABI as csrc/npu/pybind/afd_async_mega/hccl_common.h.
    A Python process group alone cannot establish device allocation.
    """
    if not group_name or "\0" in group_name:
        raise ValueError("invalid HCCL communicator name")

    # Load only on the opt-in recovery path. Neither handles nor addresses
    # can be reused across communicator destruction.
    hccl = ctypes.CDLL("libhccl.so")
    framework = ctypes.CDLL("libhccl_fwk.so")
    lookup = framework.HcclCommGetHandleWithName
    lookup.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
    lookup.restype = ctypes.c_int
    comm = ctypes.c_void_p()
    status = lookup(group_name.encode(), ctypes.byref(comm))
    if status or not comm.value:
        raise RuntimeError(f"HcclCommGetHandleWithName failed (status {status})")

    get_rank = hccl.HcclGetRankId
    get_rank.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    get_rank.restype = ctypes.c_int
    local_rank = ctypes.c_uint32(-1)
    status = get_rank(comm, ctypes.byref(local_rank))
    if status or local_rank.value != rank:
        raise RuntimeError(f"HcclGetRankId failed for rank {rank} (status {status})")

    get_buffer = hccl.HcclGetHcclBuffer
    get_buffer.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    get_buffer.restype = ctypes.c_int
    address = ctypes.c_void_p()
    size = ctypes.c_uint64()
    status = get_buffer(comm, ctypes.byref(address), ctypes.byref(size))
    if status:
        raise RuntimeError(f"HcclGetHcclBuffer failed (status {status})")
    return HCCLWindow(address.value or 0, size.value)


def ensure_independent_windows(old: HCCLWindow, new: HCCLWindow) -> None:
    """Reject any shared byte, including a range contained in the other."""
    if old.address < new.address + new.size and new.address < old.address + old.size:
        raise RuntimeError("old and new CAM windows overlap")
