# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""AFD-only Engram host-table sharing across independent PA/DA services.

The first AFD attention process to allocate a table creates a deterministic
/dev/shm backing file under an flock lease.  Later PA/DA ranks attach to the
same pages, and only the first allocator reads the checkpoint into them.
This module is installed from afd_plugin's model wrapper; vLLM-Ascend's own
source tree is not modified or patched globally.
"""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import json
import mmap
import os
import time
import types
import weakref
from pathlib import Path

import torch
from vllm.logger import logger
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.models.deepseek_v41.engram import embedding
from vllm_ascend.models.deepseek_v41.engram.npu import CHUNK_ROWS, _host_library


def _token(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:32]


def _table_key(module) -> str:
    # Geometry alone is not a sufficient identity for a shared weight table.
    # The caller must provide a stable, host-local model/checkpoint identity.
    namespace = os.environ.get("VLLM_ASCEND_SHARED_ENGRAM_NAMESPACE")
    checkpoint = os.environ.get("VLLM_ASCEND_SHARED_ENGRAM_CHECKPOINT_ID")
    if not namespace or not checkpoint:
        raise RuntimeError(
            "Cross-service Engram sharing requires "
            "VLLM_ASCEND_SHARED_ENGRAM_NAMESPACE and "
            "VLLM_ASCEND_SHARED_ENGRAM_CHECKPOINT_ID"
        )
    layer_key = getattr(module, "prefix", None) or getattr(
        module, "layer_hash_index", None
    )
    if layer_key is None:
        raise RuntimeError("Engram shared table requires an immutable layer key")
    return (
        f"namespace={namespace}|checkpoint={checkpoint}|"
        f"layer={layer_key}|slot={module.layer_hash_index}|rows={module.part_num_embeddings}|"
        f"dim={module.dim}|heads={module.n_hash_cols}|head_start={module.head_start}|"
        f"tp={module.tp_size}|dtype={module.storage_dtype}|block={module.block_size}"
    )


class AFDCrossServiceSharedUvaBuffer:
    """One host table shared by the first AFD PA/DA rank that allocates it."""

    def __init__(self, shape, dtype, device, group, buffer_name, module):
        self.lib = _host_library()
        self.group = group
        self._registered = False
        self.ptrs = None
        self.tensor = None
        self.mm = None
        self.shm = None
        self.pointer = ctypes.c_void_p()
        self._lock_fd = None
        self._backing_fd = None
        self.shared_owner = False
        self._status_written = False
        self._is_primary = buffer_name == "_codes_uva"
        self._module_ref = weakref.ref(module)
        self._ptrs_name = f"{buffer_name}_ptrs"

        rows = int(shape[0])
        row_elements = int(torch.Size(shape[1:]).numel())
        self.row_bytes = row_elements * torch.empty((), dtype=dtype).element_size()
        size = rows * self.row_bytes

        root = Path(os.environ.get("VLLM_ASCEND_SHARED_ENGRAM_ROOT", "/dev/shm/vllm-ascend-engram"))
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        shared_key = _table_key(module)
        table_token = _token(shared_key)
        self._table_token = table_token
        buffer_token = _token(
            f"{shared_key}|{buffer_name}|{tuple(shape)}|{dtype}|{self.row_bytes}"
        )
        self._lock_path = str(root / f"{buffer_token}.lock")
        self._backing_path = str(root / f"{buffer_token}.data")
        self._ready_path = str(root / f"{table_token}.ready")
        self.shared_ready_path = self._ready_path

        self._acquire_or_create(size)
        if self._is_primary and self.shared_owner:
            self._write_status("creating")
        try:
            self.mm = mmap.mmap(
                self._backing_fd,
                size,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )
            try:
                self.mm.madvise(mmap.MADV_HUGEPAGE, 0, size)
            except (AttributeError, OSError) as exc:
                logger.warning("madvise(MADV_HUGEPAGE) failed for shared Engram: %s", exc)

            address_of_mapping = ctypes.c_void_p(
                ctypes.addressof(ctypes.c_char.from_buffer(self.mm))
            )
            rc = self.lib.aclrtHostRegisterV2(
                address_of_mapping, size, DeviceOperator.host_register_flags()
            )
            if rc:
                raise RuntimeError(f"aclrtHostRegisterV2 failed: rc={rc} size={size}")
            self.pointer = address_of_mapping
            self._registered = True

            address = ctypes.c_void_p()
            rc = self.lib.aclrtHostGetDevicePointer(
                self.pointer, ctypes.byref(address), 0
            )
            if rc:
                raise RuntimeError(f"aclrtHostGetDevicePointer failed: rc={rc}")

            self.tensor = torch.frombuffer(
                self.mm, dtype=dtype, count=rows * row_elements
            ).reshape(shape)
            self.ptrs = torch.tensor(
                [
                    address.value + start * self.row_bytes
                    for start in range(0, rows, CHUNK_ROWS)
                ],
                dtype=torch.int64,
                device=device,
            )
            module.register_buffer(self._ptrs_name, self.ptrs, persistent=False)
        except BaseException as initialization_error:
            if self._is_primary and self.shared_owner:
                try:
                    self._write_status(
                        "error",
                        f"{type(initialization_error).__name__}: {initialization_error}",
                    )
                except Exception as status_error:
                    logger.error("Failed to publish Engram initialization error: %s", status_error)
            try:
                self.close()
            except Exception as cleanup_error:
                logger.error("Engram shared-buffer cleanup failed: %s", cleanup_error)
            raise

        if self._is_primary:
            logger.info(
                "AFD Engram shared table %s: %s (pid=%d)",
                table_token[:12],
                "allocated by this rank" if self.shared_owner else "attached to existing allocation",
                os.getpid(),
            )

    def _acquire_or_create(self, size: int) -> None:
        """Take a shared lease, creating a new backing file only if none is live."""
        retry = 0
        while True:
            fd = os.open(self._lock_path, os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                # Another process holds a shared lease. Blocking SH also waits
                # out a previous owner that is currently removing the backing.
                try:
                    fcntl.flock(fd, fcntl.LOCK_SH)
                    bfd = os.open(self._backing_path, os.O_RDWR)
                except FileNotFoundError:
                    os.close(fd)
                    retry += 1
                    if retry > 100:
                        raise TimeoutError("Engram shared backing disappeared repeatedly")
                    time.sleep(0.01)
                    continue
                except BaseException:
                    os.close(fd)
                    raise
                if os.fstat(bfd).st_size != size:
                    actual = os.fstat(bfd).st_size
                    os.close(bfd)
                    os.close(fd)
                    raise RuntimeError(
                        f"Engram shared backing size mismatch: expected {size}, got {actual}"
                    )
                self._lock_fd = fd
                self._backing_fd = bfd
                self.shared_owner = False
                return

            try:
                # We are the only live user: discard any orphan from a crash.
                try:
                    os.unlink(self._backing_path)
                except FileNotFoundError:
                    pass
                if self._is_primary:
                    try:
                        os.unlink(self._ready_path)
                    except FileNotFoundError:
                        pass
                bfd = os.open(
                    self._backing_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600
                )
                try:
                    os.ftruncate(bfd, size)
                except BaseException:
                    os.close(bfd)
                    raise
                # Downgrade before publishing the mapping. Waiting peers can
                # acquire SH only after the file exists and its size is set.
                fcntl.flock(fd, fcntl.LOCK_SH)
            except BaseException:
                os.close(fd)
                raise
            self._lock_fd = fd
            self._backing_fd = bfd
            self.shared_owner = True
            return

    def _write_status(self, state: str, message: str = "") -> None:
        tmp = f"{self._ready_path}.{os.getpid()}.{time.time_ns()}.tmp"
        with open(tmp, "w", encoding="utf-8") as stream:
            json.dump(
                {
                    "state": state,
                    "generation": self._table_token,
                    "pid": os.getpid(),
                    "message": message,
                },
                stream,
            )
        os.replace(tmp, self._ready_path)
        self._status_written = True

    def mark_shared_ready(self) -> None:
        if self._is_primary:
            self._write_status("ready")

    def mark_shared_error(self, message: str) -> None:
        if self._is_primary:
            self._write_status("error", message)

    def wait_shared_ready(self, timeout: float | None = None) -> None:
        """Wait until the rank that allocated the table has loaded its weights."""
        if not self._is_primary:
            return
        if timeout is None:
            timeout = float(os.environ.get("VLLM_ASCEND_SHARED_ENGRAM_LOAD_TIMEOUT", "1800"))
        deadline = time.monotonic() + timeout
        while True:
            try:
                with open(self._ready_path, encoding="utf-8") as stream:
                    status = json.load(stream)
            except (FileNotFoundError, json.JSONDecodeError, OSError):
                status = None
            if status is not None:
                if status.get("generation") != self._table_token:
                    raise RuntimeError("Engram shared-table generation does not match this attachment")
                if status.get("state") == "ready":
                    return
                if status.get("state") == "error":
                    raise RuntimeError(
                        "Engram shared table owner failed to load weights: "
                        + str(status.get("message", "unknown error"))
                    )
                if status.get("state") == "aborted":
                    raise RuntimeError(
                        "Engram shared table owner aborted initialization: "
                        + str(status.get("message", "unknown error"))
                    )
                owner_pid = status.get("pid")
                if owner_pid and int(owner_pid) != os.getpid():
                    try:
                        os.kill(int(owner_pid), 0)
                    except ProcessLookupError as exc:
                        raise RuntimeError(
                            "Engram shared table owner exited before publishing readiness"
                        ) from exc
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out after {timeout:.0f}s waiting for Engram shared table owner to load weights"
                )
            time.sleep(0.25)

    def _release_lock(self) -> None:
        fd = self._lock_fd
        self._lock_fd = None
        if fd is None:
            return
        try:
            try:
                # Upgrade only if no other live process still holds SH.
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return
            try:
                os.unlink(self._backing_path)
            except FileNotFoundError:
                pass
            # Keep an error/aborted marker visible to peers. A future owner
            # removes stale status before creating the next generation.
        finally:
            os.close(fd)

    def close(self) -> None:
        errors = []
        unregister_ok = True
        module = self._module_ref()
        if module is not None and self.ptrs is not None and getattr(module, self._ptrs_name, None) is self.ptrs:
            delattr(module, self._ptrs_name)
        if self.pointer is not None and self.pointer.value:
            if self.ptrs is not None and self.ptrs.device.type == "npu":
                torch.npu.synchronize()
            try:
                rc = self.lib.aclrtHostUnregister(self.pointer)
                if rc:
                    raise RuntimeError("aclrtHostUnregister failed for shared Engram: rc=%d" % rc)
            except Exception as exc:
                errors.append(exc)
                unregister_ok = False
            else:
                self.pointer = ctypes.c_void_p()
        if not unregister_ok:
            # Keep the mapping and file descriptors live so a later close can
            # retry the unregister operation without losing its only handle.
            raise RuntimeError(
                "Engram shared-buffer cleanup failed: " + "; ".join(map(str, errors))
            ) from errors[0]
        self.tensor = None
        self.ptrs = None
        if self.mm is not None:
            try:
                self.mm.close()
            except Exception as exc:
                errors.append(exc)
            else:
                self.mm = None
        if self._backing_fd is not None:
            try:
                os.close(self._backing_fd)
            except Exception as exc:
                errors.append(exc)
            else:
                self._backing_fd = None
        try:
            self._release_lock()
        except Exception as exc:
            errors.append(exc)
        if errors:
            raise RuntimeError("Engram shared-buffer cleanup failed: " + "; ".join(map(str, errors))) from errors[0]


_NATIVE_LOAD_CHECKPOINT = embedding.AscendParallelEngramEmbedding.load_checkpoint


def _afd_load_checkpoint(self, model_path, key, chunk_rows=65536):
    if getattr(self, "_remote_reader", None) is not None or getattr(self, "_shared_pool_client", None) is not None:
        return _NATIVE_LOAD_CHECKPOINT(self, model_path, key, chunk_rows)
    if not isinstance(getattr(self, "_codes_uva", None), AFDCrossServiceSharedUvaBuffer):
        return _NATIVE_LOAD_CHECKPOINT(self, model_path, key, chunk_rows)
    previous_load = getattr(self, "_afd_shared_load_identity", None)
    current_load = (os.fspath(model_path), str(key), int(chunk_rows))
    if previous_load is not None:
        if previous_load != current_load:
            raise RuntimeError(
                "Engram shared table cannot be reloaded with a different "
                "checkpoint, key, or chunk size"
            )
        return
    if not getattr(self, "_shared_table_owner", False):
        logger.info("Engram table %s is waiting for the shared table owner to finish loading", key)
        self._codes_uva.wait_shared_ready()
        self._afd_shared_load_identity = current_load
        return
    try:
        self._load_into_storage(model_path, key, chunk_rows)
    except Exception as exc:
        self._codes_uva.mark_shared_error(f"{type(exc).__name__}: {exc}")
        raise
    self._afd_shared_load_identity = current_load
    self._codes_uva.mark_shared_ready()


def install_cross_service_engram_loaders(model) -> int:
    """Bind the shared-table loader only on AFD V4.1 Engram modules in this model."""
    installed = 0
    for module in model.modules():
        if not isinstance(module, embedding.AscendParallelEngramEmbedding):
            continue
        if not isinstance(getattr(module, "_codes_uva", None), AFDCrossServiceSharedUvaBuffer):
            continue
        if getattr(module, "_afd_cross_service_loader", False):
            continue
        module._shared_table_owner = module._codes_uva.shared_owner
        module.load_checkpoint = types.MethodType(_afd_load_checkpoint, module)
        module._afd_cross_service_loader = True
        installed += 1
    return installed
