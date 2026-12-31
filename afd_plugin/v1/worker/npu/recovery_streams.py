# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""NPU stream operations for a single fenced AFD generation."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch_npu.npu import Stream

# CANN acl/error_codes/rt_error_codes.h. torch-npu includes the ACL code
# in RuntimeError text via NPU_CHECK_ERROR in NPUException.h.
ACL_ERROR_RT_STREAM_ABORT = 107023


def ensure_host_queue_drained() -> None:
    """Require direct launch before reading handles or synchronizing the NPU.

    Reading npu_stream can itself wait for a host queue to empty. An enabled
    queue could submit more old work after abort, so even a momentarily empty
    queue would not suffice. Never change the process-wide mode in recovery.
    """
    from torch_npu.npu import get_task_queue_enable

    mode = get_task_queue_enable()
    if type(mode) is not int or mode != 0:
        raise RuntimeError("AFD recovery requires the NPU task queue to be disabled")


def _handle(stream: Stream) -> int:
    handle = stream.npu_stream
    if type(handle) is not int or handle <= 0:
        raise ValueError("invalid NPU stream handle")
    return handle


def abort_recovery_streams(
    streams: Iterable[Stream], cancel_stream: Stream
) -> set[int]:
    """Abort each distinct busy execution stream, preserving the cancel copy."""
    import acl

    ensure_host_queue_drained()
    seen = {_handle(cancel_stream)}
    aborted: set[int] = set()
    failure: Exception | None = None
    for stream in streams:
        try:
            handle = _handle(stream)
            if handle in seen:
                continue
            seen.add(handle)
            try:
                if stream.query() is True:
                    continue
            except RuntimeError:
                # An inconclusive query cannot establish that the stream is idle.
                pass
            status = acl.rt.stream_abort(handle)
            if status != 0:
                raise RuntimeError(f"aclrtStreamAbort failed with error {status}")
            aborted.add(handle)
        except Exception as exc:
            # A dependent stream may still be blocked on a discarded event.
            # Attempt the rest even when another stream could not be aborted.
            if failure is None:
                failure = exc
    if failure is not None:
        raise failure
    return aborted


def is_stream_abort(exc: BaseException, stream: Stream, aborted: set[int]) -> bool:
    """Only recognize a synchronization error on a stream aborted this round."""
    if not isinstance(exc, RuntimeError) or not aborted:
        return False
    codes = re.findall(r"\berror code is (\d+)\b", str(exc))
    if codes:
        if set(codes) != {str(ACL_ERROR_RT_STREAM_ABORT)}:
            return False
    elif str(exc) != "ACL_ERROR_RT_STREAM_ABORT":
        return False
    try:
        return _handle(stream) in aborted
    except (AttributeError, RuntimeError, ValueError):
        # Keep the original execution error when the stream identity is lost.
        return False
