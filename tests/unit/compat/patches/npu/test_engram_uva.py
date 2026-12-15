# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Host-only failure injection for segmented private and DP-shared tables."""

import ctypes
from types import SimpleNamespace

import pytest


@pytest.fixture
def uva():
    pytest.importorskip("torch")
    pytest.importorskip("vllm")
    pytest.importorskip("vllm_ascend")
    from afd_plugin.compat.patches.npu import engram_uva

    return engram_uva


class Library:
    def __init__(self, fault):
        self.live = []
        self.freed = 0
        self.fault = fault
        self.storage = None

    def aclrtMallocHost(self, out, n, flags):  # noqa: N802 - CANN ABI
        self.storage = ctypes.create_string_buffer(n)
        out._obj.value = ctypes.addressof(self.storage)
        return 0

    def aclrtHostRegisterV2(self, host, n, flags):  # noqa: N802 - CANN ABI
        if self.fault == "reg" and len(self.live) == 1:
            return 7
        self.live.append((host.value, n))
        return 0

    def aclrtHostGetDevicePointer(self, host, out, flags):  # noqa: N802 - CANN ABI
        if self.fault == "lookup" and len(self.live) == 2:
            return 12
        out._obj.value = len(self.live) * 123456789
        return 0

    def aclrtHostUnregister(self, host):  # noqa: N802 - CANN ABI
        assert host.value == self.live[-1][0]
        if self.fault == "unreg" and len(self.live) == 2:
            self.fault = None
            return 5
        self.live.pop()
        return 0

    def aclrtFreeHost(self, ptr):  # noqa: N802 - CANN ABI
        assert not self.live and ptr.value == ctypes.addressof(self.storage)
        self.freed += 1
        return 0


@pytest.mark.parametrize("fault", ["reg", "lookup", "unreg", None])
@pytest.mark.parametrize("cap", [1, 2])
def test_segments(uva, monkeypatch, fault, cap):
    import torch

    npu = uva.npu
    lib = Library(fault)
    monkeypatch.setattr(npu, "CHUNK_ROWS", 4096)
    monkeypatch.setattr(npu, "_host_library", lambda: lib)
    monkeypatch.setattr(npu.DeviceOperator, "host_register_flags", lambda: 0)
    monkeypatch.setenv("P2_ENGRAM_REGISTER_MIB", str(cap))
    owner = torch.nn.Module()
    if fault in ("lookup", "reg"):
        with pytest.raises(RuntimeError, match="failed"):
            uva.AFDHostUvaBuffer((16387, 256), torch.uint8, "cpu", "codes", owner)
    else:
        v = uva.AFDHostUvaBuffer((16387, 256), torch.uint8, "cpu", "codes", owner)
        assert v.ptrs.tolist() == [
            123456789 * (1 + i // cap) + (i % cap) * (1 << 20) for i in range(5)
        ]
        assert lib.live[-1][1] == 768
        assert sum(n for _, n in lib.live) == 16387 * 256
        if fault == "unreg":
            with pytest.raises(RuntimeError, match="Unregister"):
                v.close()
            assert len(lib.live) == 2 and not lib.freed
        v.close()
        v.close()
    assert lib.freed == 1 and not lib.live


def test_shared_mapping_releases_each_chunk_and_restores_factories(uva, monkeypatch):
    import torch

    lib = Library(None)
    monkeypatch.setattr(uva.npu, "CHUNK_ROWS", 4)
    monkeypatch.setattr(uva.npu, "_host_library", lambda: lib)
    monkeypatch.setattr(uva.npu.DeviceOperator, "host_register_flags", lambda: 0)
    monkeypatch.setenv("P2_ENGRAM_REGISTER_MIB", "1")
    monkeypatch.setattr(
        uva,
        "dist",
        SimpleNamespace(
            get_global_rank=lambda *args: 0,
            broadcast_object_list=lambda *args, **kw: None,
            all_gather_object=lambda errors, error, **kw: errors.__setitem__(0, error),
            barrier=lambda **kw: None,
        ),
    )
    group = SimpleNamespace(cpu_group=None, rank_in_group=0, world_size=1)
    cfg = SimpleNamespace(
        additional_config={
            "afd": dict(role="attention", connector="CAMAsyncAFDConnector")
        },
        model_config=SimpleNamespace(architecture="DeepseekV41ForCausalLM"),
        engram_config=SimpleNamespace(cpu_offload=True),
    )
    original = uva.embedding.SharedUvaBuffer
    with (
        pytest.raises(ValueError, match="stop construction"),
        uva.use_chunked_registration(cfg),
    ):
        table = uva.embedding.SharedUvaBuffer(
            (9, 2), torch.uint8, "cpu", group, "codes", torch.nn.Module()
        )
        raise ValueError("stop construction")
    assert uva.embedding.SharedUvaBuffer is original
    try:
        assert [size for _, size in lib.live] == [8, 8, 2]
        assert table.ptrs.tolist() == [123456789, 246913578, 370370367]
    finally:
        table.close()
    table.close()
    assert not lib.live and lib.freed == 0
