# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Exercise the queue shared by the EngineCore input and inference threads."""

import sys
from concurrent.futures import ThreadPoolExecutor
from queue import Empty
from threading import Barrier
from types import SimpleNamespace

import pytest

from afd_plugin.v1.fault_tolerance.attention_output_queue import AFDAttentionOutputQueue


@pytest.fixture
def output_queue(monkeypatch):
    # Stand in only for the wire records. STOP is zero in vLLM.
    engine = SimpleNamespace(
        EngineCoreOutputs=SimpleNamespace,
        EngineCoreOutput=SimpleNamespace,
        FinishReason=SimpleNamespace(ABORT="abort", ERROR="error"),
    )
    monkeypatch.setitem(sys.modules, "vllm.v1.engine", engine)
    return AFDAttentionOutputQueue()


def batch(request_id, *, finish=None):
    item = SimpleNamespace(
        request_id=request_id, finish_reason=finish, new_token_ids=[7]
    )
    return SimpleNamespace(outputs=[item], finished_requests=None)


def rejected_add(request_id, *, error=None, missing_hashes=None):
    # vLLM sends a list for validation/preprocessing errors and a set for
    # cache misses. Neither path puts the request on the scheduler queue.
    output = SimpleNamespace(
        request_id=request_id,
        new_token_ids=[],
        finish_reason="error",
        error=error,
        mm_cache_miss_hashes=missing_hashes,
    )
    finished = {request_id} if missing_hashes else [request_id]
    return SimpleNamespace(outputs=[output], finished_requests=finished)


def test_cutover_preserves_queued_output_and_aborts_only_unfinished_requests(
    output_queue,
):
    for rid in ("done", "stream", "waiting", "client-aborted", "dp-finished"):
        assert output_queue.track(rid, 0)
    output_queue.discard(["client-aborted"])
    final = batch("done", finish=0)
    partial = batch("stream")
    partial.finished_requests = {"dp-finished"}
    output_queue.put_nowait((0, final))
    output_queue.put_nowait((0, partial))

    output_queue.close()
    output_queue.put_nowait((0, batch("stream", finish=0)))
    output_queue.put_nowait((0, rejected_add("stream")))
    output_queue.close()

    assert output_queue.get_nowait() == (0, final)
    assert output_queue.get_nowait() == (0, partial)
    client, marker = output_queue.get_nowait()
    assert client == 0
    assert marker.finished_requests == {"stream", "waiting"}
    assert {output.request_id for output in marker.outputs} == marker.finished_requests
    assert len(marker.outputs) == 2
    for output in marker.outputs:
        assert output.finish_reason == "abort"
        assert output.new_token_ids == []
    with pytest.raises(Empty):
        output_queue.get_nowait()


def test_paused_engine_rejects_late_add_but_delivers_control_messages(output_queue):
    output_queue.close()
    assert not output_queue.track("late", 1)
    client, marker = output_queue.get_nowait()
    assert client == 1 and marker.finished_requests == {"late"}
    output_queue.discard(["late"])
    assert not output_queue.track("late", 1)
    output_queue.put_nowait((1, rejected_add("late")))
    control = SimpleNamespace(
        outputs=[], finished_requests=None, utility_output="ready"
    )
    output_queue.put_nowait((1, control))
    assert output_queue.get_nowait() == (1, control)
    output_queue.resume()
    assert output_queue.track("fresh", 1)
    result = batch("fresh", finish=0)
    output_queue.put_nowait((1, result))
    assert output_queue.get_nowait() == (1, result)
    output_queue.close()
    output_queue.put_nowait(b"ENGINE_CORE_DEAD")
    assert output_queue.get_nowait() == b"ENGINE_CORE_DEAD"


@pytest.mark.parametrize(
    "details",
    [{}, {"error": "validation_error"}, {"missing_hashes": ["missing"]}],
)
def test_preprocessing_failure_before_add_still_finishes_during_cutover(
    output_queue, details
):
    output_queue.close()
    rejected = rejected_add("untracked", **details)
    output_queue.put_nowait((1, rejected))
    assert output_queue.get_nowait() == (1, rejected)
    output_queue.put_nowait((1, rejected))
    assert not output_queue.track("untracked", 1)

    output_queue.resume()
    assert output_queue.track("fresh", 1)
    final = batch("fresh", finish=0)
    output_queue.put_nowait((1, final))
    output_queue.close()
    assert output_queue.get_nowait() == (1, final)
    with pytest.raises(Empty):
        output_queue.get_nowait()


def test_closed_queue_drops_late_executor_error_even_for_an_untracked_id(output_queue):
    assert output_queue.track("old", 0)
    output_queue.discard(["old"])
    output_queue.close()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(output_queue.put_nowait, (0, rejected_add("old"))).result()
    with pytest.raises(Empty):
        output_queue.get_nowait()


def test_final_result_racing_cutover_has_exactly_one_terminal_output(output_queue):
    start = Barrier(2)
    assert output_queue.track("request", 0)

    def publish():
        start.wait()
        output_queue.put_nowait((0, batch("request", finish=0)))

    with ThreadPoolExecutor(max_workers=1) as pool:
        final = pool.submit(publish)
        start.wait()
        output_queue.close()
        final.result()

    client, result = output_queue.get_nowait()
    assert client == 0
    (output,) = result.outputs
    assert output.request_id == "request"
    assert output.finish_reason in (0, "abort")
    with pytest.raises(Empty):
        output_queue.get_nowait()
