# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CAMAsyncMegaAFDConnector worker loop and shutdown lifecycle."""

import threading
from types import SimpleNamespace

import pytest

from tests.unit.fakes.npu_runtime import new_ffn_worker as _new_ffn_worker


def test_npu_ffn_worker_drives_mega_runner_without_device_sync(monkeypatch):
    worker = _new_ffn_worker()
    from afd_plugin.v1.worker.npu import ffn_worker

    event = threading.Event()
    calls: list[str | tuple[str, SimpleNamespace]] = []

    def execute_connector_driven_step():
        calls.append("step")
        event.set()

    worker._ffn_shutdown_event = event
    worker.device = SimpleNamespace(type="cpu")
    worker.model_runner = object.__new__(ffn_worker.MegaNPUFFNModelRunner)
    worker.model_runner.execute_connector_driven_step = execute_connector_driven_step

    monkeypatch.setattr(
        ffn_worker.torch.npu,
        "set_device",
        lambda device: calls.append(("bind", device)),
    )
    monkeypatch.setattr(
        ffn_worker.torch.npu, "synchronize", lambda: calls.append("sync")
    )
    worker._run_ffn_server_loop()

    # The connector limits queue depth; the worker must not fence each submission.
    assert calls == [("bind", worker.device), "step"]


@pytest.fixture
def stopping_mega_worker():
    worker = _new_ffn_worker()
    from afd_plugin.v1.worker.npu import ffn_worker

    shutdown = threading.Event()
    worker._ffn_shutdown_event = shutdown
    events: list[str] = []

    def stop_after_attention():
        assert not shutdown.is_set()
        events.append("drain")

    class StoppingThread:
        alive = False

        def join(self, timeout):
            assert shutdown.is_set()
            assert timeout == ffn_worker.FFN_SHUTDOWN_TIMEOUT_SECONDS
            events.append("join")

        def is_alive(self):
            return self.alive

    runner = object.__new__(ffn_worker.MegaNPUFFNModelRunner)
    runner.mega_connector = SimpleNamespace(stop_after_attention=stop_after_attention)
    runner.shutdown = lambda: events.append("release")
    thread = StoppingThread()
    worker._ffn_thread = thread
    worker.model_runner = runner
    return worker, thread, events


def test_npu_ffn_worker_joins_mega_loop_before_connector_release(stopping_mega_worker):
    worker, _, events = stopping_mega_worker

    worker.stop_ffn_server_loop()

    assert events == ["drain", "join", "release"]


def test_npu_ffn_worker_retains_mega_resources_while_step_is_pending(
    stopping_mega_worker,
):
    worker, thread, events = stopping_mega_worker
    thread.alive = True

    with pytest.raises(RuntimeError, match="retain resources"):
        worker.stop_ffn_server_loop()

    assert events == ["drain", "join"]
