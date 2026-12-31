# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scoped registration of large V4.1 host tables on Ascend 7dcdb690."""

import ctypes
import os
import threading
import weakref
from contextlib import contextmanager, suppress
from multiprocessing import shared_memory
from unittest.mock import patch

import torch
import torch.distributed as dist

# 7dcdb690 initializes fused MoE before DeviceOperator via the model entry
# point. Importing device_op first recursively imports the unfinished class.
from vllm_ascend.models.deepseek_v41 import model as _v41_model  # noqa: F401
from vllm_ascend.models.deepseek_v41.engram import embedding, npu

from afd_plugin.compat.patches.npu.engram_shared import (
    AFDCrossServiceSharedUvaBuffer,
)
from afd_plugin.compat.patches.npu.v41_dbo import is_v41_attention

_REGISTRATION_LOCK = threading.RLock()
_HOST_ALIGNMENT = 64 * 1024


@contextmanager
def use_chunked_registration(config):
    """Install AFD's scoped Engram host-buffer replacements for model init.

    Registration is independent of DBO. Leave HBM, VMM, remote tables and
    unconfigured models on their native paths. The legacy opt-in registration
    cap takes precedence; otherwise AFD V4.1 attention tables are shared across
    independent PA/DA service processes through /dev/shm + flock.
    """
    enabled = (
        is_v41_attention(config)
        and config.engram_config is not None
        and config.engram_config.cpu_offload
    )
    chunk_mib = int(os.getenv("P2_ENGRAM_REGISTER_MIB", "0") or "0")
    chunked = enabled and chunk_mib > 0
    # Sharing is deliberately opt-in until checkpoint identity and lifecycle
    # invariants have been configured by the deployment.
    cross_service = (
        enabled
        and not chunked
        and os.getenv("AFD_ENGRAM_SHARED_ACROSS_SERVICES", "0") == "1"
        and bool(os.getenv("VLLM_ASCEND_SHARED_ENGRAM_NAMESPACE"))
        and bool(os.getenv("VLLM_ASCEND_SHARED_ENGRAM_CHECKPOINT_ID"))
    )
    if not chunked and not cross_service:
        yield
        return
    # A worker builds models synchronously. Protect nested construction and
    # delegate any concurrent unrelated allocations to the native class.
    with _REGISTRATION_LOCK:
        owner = threading.get_ident()

        def local_factory(replacement, original):
            def create(*args, **kwargs):
                cls = replacement if threading.get_ident() == owner else original
                return cls(*args, **kwargs)

            return create

        replacements = {}
        if cross_service:
            replacements["SharedUvaBuffer"] = local_factory(
                AFDCrossServiceSharedUvaBuffer, npu.SharedUvaBuffer
            )
        else:
            replacements["HostUvaBuffer"] = local_factory(
                AFDHostUvaBuffer, npu.HostUvaBuffer
            )
            replacements["SharedUvaBuffer"] = local_factory(
                AFDSharedUvaBuffer, npu.SharedUvaBuffer
            )
        with patch.multiple(embedding, **replacements):
            if cross_service:
                # Registering the shared pages is the cross-service path; the
                # process-private VMM mapping cannot be shared with a peer.
                # Keep the override tied to the construction thread. Any
                # nested or unrelated construction keeps the native result.
                native_local_vmm_available = embedding.local_vmm_available

                def scoped_local_vmm_available(group):
                    if threading.get_ident() == owner:
                        return False
                    return native_local_vmm_available(group)

                with patch.object(
                    embedding, "local_vmm_available", scoped_local_vmm_available
                ):
                    yield
            else:
                yield


def _register(owner, base, rows: int, *, shared: bool) -> list[int]:
    # Keep complete gather chunks inside each mapping. A different mapping
    # may have an unrelated device VA, including on another local DP rank.
    chunk = npu.CHUNK_ROWS
    limit = int(os.getenv("P2_ENGRAM_REGISTER_MIB", "0")) << 20
    if limit < 0 or (limit and limit < owner.row_bytes * chunk and not shared):
        raise ValueError("Registration cap must cover a complete Engram address chunk")
    step = chunk if shared else (limit // (chunk * owner.row_bytes)) * chunk
    addresses = []
    for start in range(0, rows, step or rows):
        count = min(rows - start, step or rows)
        ptr = ctypes.c_void_p(base.value + start * owner.row_bytes)
        rc = owner.lib.aclrtHostRegisterV2(
            ptr, count * owner.row_bytes, npu.DeviceOperator.host_register_flags()
        )
        if rc:
            raise RuntimeError(f"aclrtHostRegisterV2 failed: {rc=} {start=}")
        owner.registered.append(ptr)
        address = ctypes.c_void_p()
        rc = owner.lib.aclrtHostGetDevicePointer(ptr, ctypes.byref(address), 0)
        if rc or not address.value:
            raise RuntimeError(f"aclrtHostGetDevicePointer failed: {rc=} {start=}")
        addresses.extend(
            address.value + i * owner.row_bytes for i in range(0, count, chunk)
        )
    return addresses


def _unregister(owner) -> None:
    if owner.registered and owner.ptrs is not None and owner.ptrs.device.type == "npu":
        torch.npu.synchronize()
    # Do not drop the failed mapping or its backing. A second close can retry.
    while owner.registered:
        rc = owner.lib.aclrtHostUnregister(owner.registered[-1])
        if rc:
            raise RuntimeError(f"aclrtHostUnregister failed: {rc=}")
        owner.registered.pop()


# Upstream: models/deepseek_v41/engram/npu.py (Ascend 7dcdb690).
# Both constructors allocate and register inline. Preserve ownership, error
# rollback and collectives until native buffers offer segmented registration.
class AFDHostUvaBuffer(npu.HostUvaBuffer):
    """Host memory the device gathers from directly."""

    def __init__(self, shape, dtype, device, buffer_name, module):
        self.lib = npu._host_library()
        self.registered: list[ctypes.c_void_p] = []
        self.ptrs = None
        self.tensor = None
        self.buffer = None
        rows = int(shape[0])
        row_elements = int(torch.Size(shape[1:]).numel())
        self.row_bytes = row_elements * torch.empty((), dtype=dtype).element_size()
        size = rows * self.row_bytes
        # Align the payload to avoid incorrect device reads observed on A3/CANN 9.2;
        # retain the original allocation for free.
        alignment = _HOST_ALIGNMENT
        self._allocation_pointer = ctypes.c_void_p()
        rc = self.lib.aclrtMallocHost(
            ctypes.byref(self._allocation_pointer), size + alignment - 1, 0
        )
        if rc:
            raise RuntimeError(f"aclrtMallocHost failed: rc={rc} size={size}")
        allocation_address = self._allocation_pointer.value
        if allocation_address is None:
            raise RuntimeError("aclrtMallocHost returned a NULL pointer")
        self.pointer = ctypes.c_void_p(
            (allocation_address + alignment - 1) // alignment * alignment
        )
        try:
            self.buffer = (ctypes.c_char * size).from_address(self.pointer.value)
            self.tensor = torch.frombuffer(self.buffer, dtype=dtype).reshape(shape)
            # ### PATCH START: per-mapping address table
            device_ptrs = _register(self, self.pointer, rows, shared=False)
            # ### PATCH END
            self.ptrs = torch.tensor(device_ptrs, dtype=torch.int64, device=device)
            # Own the address table on the owning module: it is a device tensor
            # built while the sleep-mode weights mem-pool is active, and
            # level-2 sleep backs up nothing while restoring only
            # ``named_buffers()``, so an unregistered table comes back empty and
            # the gather kernel then dereferences garbage.  Registering here
            # rather than at the call site keeps every construction covered.
            module.register_buffer(f"{buffer_name}_ptrs", self.ptrs, persistent=False)
        except Exception as initialization_error:
            try:
                self.close()
            except Exception as cleanup_error:
                # Assignment to the caller's owner has not completed. Retain
                # this allocation on the exception rather than lose the only
                # handle capable of retrying unregister/free.
                raise npu.HostUvaBufferCleanupError(
                    self, initialization_error, cleanup_error
                ) from cleanup_error
            raise

    def close(self):
        """Unregister and release the host range; safe to call more than once.

        The NPU gathers out of this range through the device address the
        registration published, so the mapping must not go away while work that
        reads it is still in flight.
        """
        if self.pointer is None or not self.pointer.value:
            return
        _unregister(self)
        # A failed free must remain retryable without unregistering twice.
        rc = self.lib.aclrtFreeHost(self._allocation_pointer)
        if rc:
            raise RuntimeError(f"aclrtFreeHost failed: rc={rc}")
        self.tensor = None
        self.buffer = None
        self.ptrs = None
        self.pointer = ctypes.c_void_p()


class AFDSharedUvaBuffer(npu.SharedUvaBuffer):
    """One host range mapped and registered by every rank of a local group.

    The leader creates the SharedMemory segment; every rank registers its own
    mapping with CANN. The leader unlinks it after all ranks have attached.
    """

    def __init__(self, shape, dtype, device, group, buffer_name, module):
        self.lib = npu._host_library()
        self.group = group
        rows = int(shape[0])
        row_elements = int(torch.Size(shape[1:]).numel())
        self.row_bytes = row_elements * torch.empty((), dtype=dtype).element_size()
        size = rows * self.row_bytes
        self.shm = None
        self.tensor = None
        self.ptrs = None
        self.registered: list[ctypes.c_void_p] = []

        self._owns_name = False
        # ### PATCH START: group setup itself may fail after a local registration.
        self._module_ref = weakref.ref(module)
        self._ptrs_name = f"{buffer_name}_ptrs"
        try:
            self._attach(shape, dtype, device, module, size, rows, row_elements)
        except BaseException as initialization_error:
            try:
                self.close()
            except Exception as cleanup_error:
                raise npu.HostUvaBufferCleanupError(
                    self, initialization_error, cleanup_error
                ) from cleanup_error
            raise
        # ### PATCH END

    def _attach(self, shape, dtype, device, module, size, rows, row_elements):
        group = self.group
        cpu_group = group.cpu_group
        leader = dist.get_global_rank(cpu_group, 0)
        payload: list[str | None] = [None]
        if group.rank_in_group == 0:
            try:
                self.shm = shared_memory.SharedMemory(create=True, size=size)
                self._owns_name = True
                payload = [self.shm.name]
            except Exception as exc:  # noqa: BLE001 - reported to the group
                payload = [f"ERROR: {type(exc).__name__}: {exc}"]
        dist.broadcast_object_list(payload, src=leader, group=cpu_group)
        name = payload[0]
        if name is None or name.startswith("ERROR:"):
            raise RuntimeError(f"Engram shared backing creation failed: {name}")

        error = None
        try:
            if self.shm is None:
                # Python 3.12 tracks attachments as owners. Match vLLM's
                # SharedMemory attach path so only the creator unlinks it.
                with patch(
                    "multiprocessing.resource_tracker.register",
                    lambda *args, **kwargs: None,
                ):
                    self.shm = shared_memory.SharedMemory(name=name)
            assert self.shm.size >= size
            address_of_mapping = ctypes.c_void_p(
                ctypes.addressof(ctypes.c_char.from_buffer(self.shm.buf))
            )
            npu._madvise_hugepage(self.shm, size)
            # ### PATCH START: map the same host storage separately on each rank
            addresses = _register(self, address_of_mapping, rows, shared=True)
            # ### PATCH END
            self.tensor = torch.frombuffer(
                self.shm.buf, dtype=dtype, count=rows * row_elements
            ).reshape(shape)
            self.ptrs = torch.tensor(
                addresses,
                dtype=torch.int64,
                device=device,
            )
            # Keep registration inside the vote so peers also see a local
            # register_buffer failure. A level-2 wake restores named_buffers().
            module.register_buffer(self._ptrs_name, self.ptrs, persistent=False)
        except Exception as exc:  # noqa: BLE001 - aggregated below
            error = f"{type(exc).__name__}: {exc}"

        errors: list[str | None] = [None] * group.world_size
        dist.all_gather_object(errors, error, group=cpu_group)
        failures = "; ".join(
            f"rank {rank}: {failure}"
            for rank, failure in enumerate(errors)
            if failure is not None
        )
        # Fence every mapping (or every failure) before the leader unlinks.
        dist.barrier(group=cpu_group)
        # Unlink while the leader still owns the SharedMemory handle: close()
        # clears it. Existing mappings remain valid until each rank closes them.
        self._unlink_owned_name()
        if failures:
            raise RuntimeError(
                f"Engram shared-memory initialization failed: {failures}"
            )

    def _unlink_owned_name(self) -> None:
        if self._owns_name:
            with suppress(FileNotFoundError):
                self.shm.unlink()
            self._owns_name = False

    def close(self) -> None:
        """A local stream fence precedes detach. POSIX frees the last mapping."""
        # No step or shutdown collective: a failed peer may already be gone.
        # Withdraw the table before even a partial unregister can invalidate
        # its entries. A cleanup retry must not delete a replacement table.
        module = self._module_ref()
        if (
            module is not None
            and self.ptrs is not None
            and getattr(module, self._ptrs_name, None) is self.ptrs
        ):
            delattr(module, self._ptrs_name)
        self._unlink_owned_name()
        _unregister(self)
        self.tensor = None
        self.ptrs = None
        if self.shm is not None:
            self.shm.close()
            self.shm = None
