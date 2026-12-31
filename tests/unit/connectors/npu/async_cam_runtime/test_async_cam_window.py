# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Exercise the HCCL C interface with host functions and synthetic ranges."""

import ctypes
from types import SimpleNamespace

import pytest

from afd_plugin.connectors.npu.async_cam_runtime.async_cam_window import (
    HCCLWindow,
    ensure_independent_windows,
    query_hccl_window,
)


@pytest.fixture
def hccl(monkeypatch):
    # Deliberately exceed 32 bits for the communicator, address and size.
    api = SimpleNamespace(comm=1 << 35, address=1 << 40, size=1 << 33, rank=2, status=0)
    pointer = ctypes.c_void_p

    @ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_char_p, ctypes.POINTER(pointer))
    def lookup(name, comm):
        comm[0] = api.comm
        return 0 if name == b"world-a" else 1

    @ctypes.CFUNCTYPE(ctypes.c_int, pointer, ctypes.POINTER(ctypes.c_uint32))
    def rank(comm, result):
        result[0] = api.rank
        return 0 if comm == api.comm else 1

    @ctypes.CFUNCTYPE(
        ctypes.c_int, pointer, ctypes.POINTER(pointer), ctypes.POINTER(ctypes.c_uint64)
    )
    def buffer(comm, address, size):
        address[0] = api.address
        size[0] = api.size
        return api.status if comm == api.comm else 1

    libs = {
        "libhccl_fwk.so": SimpleNamespace(HcclCommGetHandleWithName=lookup),
        "libhccl.so": SimpleNamespace(HcclGetRankId=rank, HcclGetHcclBuffer=buffer),
    }
    monkeypatch.setattr(ctypes, "CDLL", libs.__getitem__)
    return api


def test_query_uses_the_named_communicator_and_local_rank(hccl):
    assert query_hccl_window("world-a", 2) == HCCLWindow(1 << 40, 1 << 33)
    with pytest.raises(RuntimeError, match="HcclGetRankId"):
        query_hccl_window("world-a", 1)
    with pytest.raises(RuntimeError, match="HcclCommGetHandleWithName"):
        query_hccl_window("other", 2)
    with pytest.raises(ValueError, match="communicator name"):
        query_hccl_window("world-a\0other", 2)


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("comm", 0, "HcclCommGetHandleWithName"),
        ("status", 5, "HcclGetHcclBuffer"),
        ("address", 0, "window range"),
        ("size", 0, "window range"),
        ("size", (1 << 64) - 1, "window range"),
    ],
)
def test_missing_or_invalid_window_is_not_ready(hccl, field, value, reason):
    setattr(hccl, field, value)
    with pytest.raises((RuntimeError, ValueError), match=reason):
        query_hccl_window("world-a", 2)


@pytest.mark.parametrize(
    "new", [HCCLWindow(100, 20), HCCLWindow(119, 3), HCCLWindow(106, 4)]
)
def test_overlap_is_rejected_in_both_directions(new):
    old = HCCLWindow(100, 20)
    with pytest.raises(RuntimeError, match="overlap"):
        ensure_independent_windows(old, new)
    with pytest.raises(RuntimeError, match="overlap"):
        ensure_independent_windows(new, old)


def test_adjacent_windows_are_independent():
    ensure_independent_windows(HCCLWindow(100, 20), HCCLWindow(120, 30))
