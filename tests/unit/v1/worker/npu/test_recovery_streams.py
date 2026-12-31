# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Assert the stream handles sent to CANN and classification of wait errors."""

import sys
from types import SimpleNamespace

import pytest

from afd_plugin.v1.worker.npu.recovery_streams import (
    abort_recovery_streams,
    is_stream_abort,
)


@pytest.fixture
def runtime(monkeypatch):
    aborted: list[int] = []

    def stream_abort(handle):
        aborted.append(handle)
        return 0

    rt = SimpleNamespace(stream_abort=stream_abort)
    npu = SimpleNamespace(get_task_queue_enable=lambda: 0)
    monkeypatch.setitem(sys.modules, "acl", SimpleNamespace(rt=rt))
    monkeypatch.setitem(sys.modules, "torch_npu.npu", npu)
    return SimpleNamespace(npu=npu, rt=rt, aborted=aborted)


def stream(handle, *, idle=False):
    return SimpleNamespace(npu_stream=handle, query=lambda: idle)


def test_abort_covers_dependencies_once_and_protects_cancel_copy(runtime):
    def unknown():
        raise RuntimeError("cannot query stream")

    copy = SimpleNamespace(npu_stream=22, query=unknown)
    streams = [stream(11), stream(33, idle=True), stream(44), stream(11), copy]
    assert abort_recovery_streams(streams, stream(44)) == {11, 22}
    assert runtime.aborted == [11, 22]


@pytest.mark.parametrize("mode", [1, 2, None])
def test_unproven_host_queue_rejects_before_reading_any_stream(runtime, mode):
    runtime.npu.get_task_queue_enable = lambda: mode
    with pytest.raises(RuntimeError, match="task queue"):
        abort_recovery_streams([object()], object())
    assert runtime.aborted == []


def test_abort_error_preserved_after_attempting_dependent_stream(runtime):
    def fail_main(handle):
        runtime.aborted.append(handle)
        return 1 if handle == 11 else 0

    runtime.rt.stream_abort = fail_main
    with pytest.raises(RuntimeError, match="aclrtStreamAbort failed with error 1"):
        abort_recovery_streams([stream(11), stream(22)], stream(44))
    assert runtime.aborted == [11, 22]


def test_invalid_cancel_stream_never_authorizes_device_abort(runtime):
    with pytest.raises(ValueError, match="stream handle"):
        abort_recovery_streams([stream(11)], stream(0))
    assert runtime.aborted == []


def test_only_matching_acl_wait_errors_count_as_expected_cancellation():
    wait = RuntimeError("aclrtSynchronizeEvent, error code is 107023\n[ERROR] PTA")
    assert is_stream_abort(wait, stream(22), {11, 22})
    assert not is_stream_abort(wait, stream(22), {11})
    assert not is_stream_abort(wait, stream(22), set())
    assert not is_stream_abort(RuntimeError("request 107023"), stream(22), {22})
    unrelated = RuntimeError("error code is 507002, error code is 107023")
    assert not is_stream_abort(unrelated, stream(22), {22})
