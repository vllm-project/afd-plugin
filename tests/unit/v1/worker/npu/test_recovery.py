# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Exercise the worker protocol with host-only NPU and CAM boundaries."""

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import pytest

from afd_plugin.connectors.npu.async_cam_runtime.async_cam_startup import (
    CandidatePlanRejectedError,
)
from afd_plugin.v1.fault_tolerance import worker_control_channel
from afd_plugin.v1.fault_tolerance.worker_control_channel import RecoverCommand
from afd_plugin.v1.worker.npu.recovery import CAMReceiverStoppedError
from tests.unit.fakes.async_cam import RecoveryTestWorld
from tests.unit.fakes.async_cam_startup import startup_world
from tests.unit.fakes.async_ffn import (
    HostAsyncOutput,
    load_async_modules,
    load_ffn_owners,
    load_host_module,
    recovery_ffn_backend,
)
from tests.unit.fakes.fault_tolerance import CHANGE, NEXT

WAIT = 10
RANK = 1


def stream(handle):
    return SimpleNamespace(npu_stream=handle, query=lambda: False)


class Session:
    requires_drain = False
    registered_work = None

    def __init__(self, events):
        self.events = events
        self.entered = Event()
        self.cancelled = Event()
        self.drained = True

    def submission(self):
        return nullcontext(True)

    def stop_submitting(self):
        self.events.append("fence")

    def issue_cancel_copy(self):
        self.events.append("copy")
        self.cancelled.set()
        return stream(90)

    def wait_submissions_stopped(self, deadline):
        self.events.append("idle")
        return self.drained

    def confirm_shutdown(self):
        assert self.drained and self.cancelled.is_set()

    def before_first_step(self):
        self.events.append("start")

    def keep_serving(self, shutdown):
        return not shutdown


class Connector:
    has_pending_attention = False
    dynamic_quant = 1
    is_initialized = True
    topology = None
    max_num_batched_tokens = topk = tp_size = 1
    comm_args: object
    group_name: str

    def __init__(self):
        self.extra_info = SimpleNamespace(ffn_mega_moe=False)
        self.events: list[str | tuple] = []
        self.session = Session(self.events)
        self.world_rank = RANK
        self.graph_startup = SimpleNamespace(
            online_capable=True,
            fail=lambda exc: self.events.append(str(exc)),
            deadline=time.monotonic() + WAIT * 2,
            uses_graph=False,
        )
        self.retired = True
        self.verified = True

    def ffn_session(self):
        return self.session

    def prepare_online_session(self, change_id, host, port, deadline, *, pause):
        return 42

    def fail_candidate(self, change_id, error):
        self.events.append(("failure", change_id, str(error)))

    def activate_online_session(self, change_id, *, release_graph=None):
        if release_graph:
            release_graph()
        self.events.append("activate")
        self.session = Session(self.events)
        return True

    def recv_attn_output(self):
        session = self.session
        session.entered.set()
        assert session.cancelled.wait(WAIT)
        raise CAMReceiverStoppedError(session)

    def rebuild_session(self, change_id, host, port, deadline, *, release_graph=None):
        if release_graph:
            release_graph()
        self.events.append(("rebuild", change_id, host, port, deadline))
        if self.retired:
            self.session = Session(self.events)
        return self.retired

    def verify_session(self, change_id, deadline):
        self.events.append(("verify", change_id, deadline))
        return self.verified

    def commit_graph_startup(self):
        pass

    def close(self):
        self.events.append("close")
        self.session.cancelled.set()


@pytest.fixture
def workers(monkeypatch):
    _, runner, ffn = load_ffn_owners(monkeypatch, load_async_modules(monkeypatch))
    monkeypatch.setitem(
        sys.modules,
        "afd_plugin.v1.worker.npu.attention_model_runner_v2",
        SimpleNamespace(AFDNPUAttentionModelRunnerV2=object),
    )
    attention = load_host_module(
        monkeypatch, "afd_plugin.v1.worker.npu.attention_worker"
    )
    ffn.torch.npu.current_stream.return_value = stream(10)
    monkeypatch.setitem(
        sys.modules, "torch_npu.npu", SimpleNamespace(get_task_queue_enable=lambda: 0)
    )
    acl = SimpleNamespace(stream_abort=lambda handle: 0)
    monkeypatch.setitem(sys.modules, "acl", SimpleNamespace(rt=acl))

    def make(
        *,
        receiver=False,
        replacement=None,
        bind=True,
        tp_rank=None,
        graph=False,
        feature=None,
        connector=None,
    ):
        if connector is None:
            connector = Connector()
            connector.graph_startup.uses_graph = graph
        if receiver:
            worker = ffn.AFDNPUFFNWorker.__new__(ffn.AFDNPUFFNWorker)
            worker._ffn_thread = worker._ffn_loop_error = None
            worker._cpu_binding_attempted = True
            model = runner.AsyncNPUFFNModelRunner.__new__(runner.AsyncNPUFFNModelRunner)
            model.__dict__.update(
                model=object(),
                prof=None,
                layer_ids=(1,),
                session=connector.ffn_session(),
                effective_mode="eager",
                _first_step=True,
                _is_shutdown=False,
                _failure=None,
                _graph=None,
                _compute_backend=recovery_ffn_backend(monkeypatch, connector),
            )
        else:
            worker = attention.AFDNPUAttentionWorker.__new__(
                attention.AFDNPUAttentionWorker
            )
            slots: dict[str, int] = {}

            def finish_requests(output):
                for request_id in output.finished_req_ids:
                    slots.pop(request_id, None)

            model = SimpleNamespace(
                req_states=SimpleNamespace(req_id_to_index=slots),
                finish_requests=finish_requests,
                main_stream=stream(11),
                output_copy_stream=stream(12),
                speculator=None,
                sync_spec_pp_cpu_counts=False,
                execute_model=lambda step: None,
                execute_model_state=None,
            )
        if graph and not receiver:
            model.release_afd_graph = lambda: connector.events.append("release")
            model.recover_afd_graph = lambda: connector.events.append("capture")
            model.verify_afd_graph = lambda: connector.events.append("replay")
        model.connector = connector
        model.afd_config = SimpleNamespace(change_id=replacement)
        worker.device = "npu:0"
        worker.model_config = SimpleNamespace(enforce_eager=not graph)
        worker.model_runner = model
        worker.rank = tp_rank or 0
        worker.parallel_config = SimpleNamespace(
            data_parallel_rank=RANK,
            tensor_parallel_size=2 if tp_rank is not None else 1,
        )
        worker.synchronize_device = lambda: connector.events.append("sync")
        worker.vllm_config = SimpleNamespace(
            model_config=worker.model_config,
            parallel_config=worker.parallel_config,
            scheduler_config=SimpleNamespace(async_scheduling=feature == "async"),
            speculative_config=SimpleNamespace(enforce_eager=True)
            if feature == "draft"
            else None,
        )
        worker.parallel_config.__dict__.update(
            enable_dbo=feature == "dbo",
            use_ubatching=False,
            use_sequence_parallel_moe=False,
        )
        if bind:
            worker.bind_afd_recovery(RANK)
            if receiver:
                model.compute_backend.bind_recovery(worker.afd_recovery.check_running)
        return worker

    return SimpleNamespace(make=make, acl=acl)


@pytest.fixture
def command():
    return RecoverCommand(str(CHANGE), 0, RANK, time.monotonic() + WAIT)


def prepare(worker, command):
    events = worker.model_runner.connector.events
    worker.prepare_afd_recovery(command, lambda: events.append("accepted"))


def rebuild(worker, command):
    return worker.rebuild_afd_group(
        command.change_id, command.generation, "store", 13501, command.deadline
    )


def test_candidate_build_keeps_old_model_runnable(workers, command):
    worker = workers.make()
    runner = worker.model_runner
    entered, release = Event(), Event()

    def build(*args, **kwargs):
        entered.set()
        assert release.wait(WAIT)
        return 42

    runner.connector.prepare_online_session = build
    runner.execute_model = lambda step: "old result"
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            rpc = pool.submit(
                worker.prepare_afd_candidate, command, "store", 13501, False
            )
            future = rpc.result(WAIT)
            assert entered.wait(WAIT) and not future.done()
            assert (
                worker.execute_model(SimpleNamespace(num_scheduled_tokens={"old": 1}))
                == "old result"
            )
            assert worker.afd_generation == 0
        finally:
            release.set()
    assert future.result(WAIT) == (RANK, 42)
    prepare(worker, command)
    assert rebuild(worker, command) == (RANK, True)
    assert worker.afd_generation == 1


@pytest.mark.parametrize("tp_rank", [None, 1])
def test_online_expiry_stops_old_cam_without_authorizing_rebuild(
    workers, command, monkeypatch, tp_rank
):
    worker = workers.make(tp_rank=tp_rank)
    runner = worker.model_runner
    session = runner.connector.session
    workers.acl.stream_abort = lambda _: pytest.fail("no stream abort on expiry")
    clock = SimpleNamespace(monotonic=lambda: command.deadline - 1)
    monkeypatch.setattr(worker_control_channel, "time", clock)
    # Even a locally complete candidate can time out waiting for other engines.
    assert worker.prepare_afd_candidate(command, "store", 13501, False).result(
        WAIT
    ) == (RANK, 42)

    def forward(_):
        session.entered.set()
        assert session.cancelled.wait(WAIT)
        return SimpleNamespace(kv_connector_output=None, sampled_token_ids=[[7]])

    runner.execute_model = forward
    with ThreadPoolExecutor(max_workers=1) as pool:
        step = SimpleNamespace(num_scheduled_tokens={"old": 1})
        result = pool.submit(worker.execute_model, step)
        try:
            assert session.entered.wait(WAIT)
            clock.monotonic = lambda: command.deadline
            worker.expire_afd_candidate(replace(command, change_id=str(NEXT)))
            assert not session.cancelled.is_set()
            worker.expire_afd_candidate(command)
            worker.expire_afd_candidate(command)
            output = result.result(WAIT)
        finally:
            session.cancelled.set()
    assert output.req_ids == ["old"] and not getattr(output, "sampled_token_ids", None)
    assert runner.connector.events == ["fence", "copy"]
    assert worker.afd_generation == 0
    with pytest.raises(RuntimeError, match="PREPARED"):
        rebuild(worker, replace(command, deadline=command.deadline + 1))


@pytest.mark.parametrize("pause", [False, True])
def test_worker_can_replace_rejected_candidate_under_new_id(
    workers, command, pause, monkeypatch
):
    worker = workers.make()
    connector = worker.model_runner.connector

    def reject(*args, **kwargs):
        raise CandidatePlanRejectedError("invalid plan")

    connector.prepare_online_session = reject
    if pause:
        prepare(worker, command)
    first = worker.prepare_afd_candidate(command, "store", 13500, pause)
    assert first.result(WAIT) == (RANK, 0)
    if not pause:
        monkeypatch.setattr(
            worker_control_channel,
            "time",
            SimpleNamespace(monotonic=lambda: command.deadline),
        )
        worker.expire_afd_candidate(command)
        assert not connector.session.cancelled.is_set()
    retry = replace(command, change_id=str(NEXT), deadline=command.deadline + 1)
    connector.prepare_online_session = lambda *args, **kwargs: 43
    assert worker.prepare_afd_candidate(retry, "store", 13501, pause).result(WAIT) == (
        RANK,
        43,
    )
    if not pause:
        prepare(worker, retry)
    assert rebuild(worker, retry) == (RANK, True)
    assert worker.afd_generation == 1


def test_concurrent_workers_do_not_share_locks_or_consume_prepared_twice(
    workers, command
):
    one, two = workers.make(), workers.make()
    syncing, release = Event(), Event()

    def synchronize():
        syncing.set()
        assert release.wait(WAIT)

    one.synchronize_device = synchronize
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(prepare, one, command)
        try:
            assert syncing.wait(WAIT)
            with pytest.raises(RuntimeError, match="PREPARED"):
                rebuild(one, command)
            pool.submit(prepare, two, command).result(WAIT)
            assert rebuild(two, command) == (RANK, True)
        finally:
            release.set()
        first.result(WAIT)
        attempts = [pool.submit(rebuild, one, command) for _ in range(2)]
        errors = [attempt.exception(WAIT) for attempt in attempts]
        assert errors.count(None) == 1
        assert sum(isinstance(e, RuntimeError) for e in errors) == 1
    assert one.afd_generation == two.afd_generation == 1
    with pytest.raises(RuntimeError, match="stale"):
        prepare(one, command)
    assert one.model_runner.connector.events == [
        "fence",
        "accepted",
        "copy",
        "idle",
        ("rebuild", str(CHANGE), "store", 13501, command.deadline),
        ("verify", str(CHANGE), command.deadline),
    ]


@pytest.mark.parametrize("bad_stream", [False, True])
def test_attention_wait_checks_the_actual_aborted_copy_stream(
    workers, command, bad_stream
):
    worker = workers.make()
    runner = worker.model_runner
    events = runner.connector.events
    waiting, wake = Event(), Event()

    class Output(HostAsyncOutput):
        def get_output(self):
            waiting.set()
            assert wake.wait(WAIT)
            raise RuntimeError("ACL_ERROR_RT_STREAM_ABORT")

        def get_kv_connector_output(self):
            return "kv-finished"

    def abort(handle):
        events.append(("abort", handle))
        wake.set()
        return 0

    if bad_stream:
        runner.output_copy_stream.query = lambda: True
    workers.acl.stream_abort = abort
    runner.sample_tokens = lambda grammar: Output()
    worker.execute_model(SimpleNamespace(num_scheduled_tokens={"one": 1}))
    pending = worker.sample_tokens(None)
    with ThreadPoolExecutor(1) as pool:
        result = pool.submit(pending.get_output)
        assert waiting.wait(WAIT)
        if bad_stream:
            with pytest.raises(RuntimeError, match="ACL_ERROR_RT_STREAM_ABORT"):
                prepare(worker, command)
            with pytest.raises(RuntimeError, match="ACL_ERROR_RT_STREAM_ABORT"):
                result.result(WAIT)
            assert "sync" not in events
            return
        prepare(worker, command)
        output = result.result(WAIT)
    assert output.req_ids == ["one"] and output.kv_connector_output == "kv-finished"
    assert events == [
        "fence",
        "accepted",
        "copy",
        ("abort", 11),
        ("abort", 12),
        "idle",
        "sync",
    ]


def test_attention_cancels_between_forward_and_sampling_and_rejects_late_output(
    workers, command
):
    worker = workers.make()
    runner = worker.model_runner
    runner.sample_tokens = lambda grammar: SimpleNamespace(result="fresh")
    assert (
        worker.execute_model(SimpleNamespace(num_scheduled_tokens={"old": 1})) is None
    )
    runner.execute_model_state = object()
    runner.req_states.req_id_to_index.update(old=0, previous=1)
    prepare(worker, command)
    assert worker.sample_tokens(None).req_ids == ["old"]
    assert worker.execute_model(
        SimpleNamespace(num_scheduled_tokens={"queued": 1})
    ).req_ids == ["queued"]
    assert worker.sample_tokens(None).req_ids == ["queued"]
    assert rebuild(worker, command) == (RANK, True)
    assert runner.execute_model_state is None
    assert not runner.req_states.req_id_to_index
    assert worker.sample_tokens(None).result == "fresh"


@pytest.mark.parametrize("tp_rank,pause", [(None, None), (0, False), (1, True)])
def test_graph_drain_precedes_retirement_and_replay_precedes_probe(
    workers, command, tp_rank, pause
):
    worker = workers.make(graph=True, tp_rank=tp_rank)
    rank = RANK if tp_rank is None else tp_rank
    workers.acl.stream_abort = lambda _: pytest.fail("graph streams must drain")
    runner = worker.model_runner
    events = runner.connector.events
    runner.execute_model = lambda _: events.append("forward")
    runner.sample_tokens = lambda _: SimpleNamespace(
        kv_connector_output=None, sampled_token_ids=[[7]]
    )

    def candidate():
        assert worker.prepare_afd_candidate(command, "store", 13501, pause).result(
            WAIT
        ) == (RANK, 42)

    if pause is False:
        candidate()
    prepare(worker, command)
    assert (
        worker.execute_model(SimpleNamespace(num_scheduled_tokens={"old": 1})) is None
    )
    assert worker.sample_tokens(None).req_ids == ["old"]
    with pytest.raises(RuntimeError, match="PREPARED"):
        rebuild(worker, command)
    assert worker.finish_afd_execution(command.change_id, 0, command.deadline) == rank
    if pause is True:
        candidate()
    assert rebuild(worker, command) == (rank, True)
    assert [e[0] if isinstance(e, tuple) else e for e in events] == [
        "fence",
        "accepted",
        "copy",
        "forward",
        "idle",
        "sync",
        "release",
        "rebuild" if pause is None else "activate",
        "capture",
        "replay",
        "verify",
    ]


@pytest.mark.parametrize("online", [False, True])
def test_failed_recapture_isolates_the_installed_session(workers, command, online):
    worker = workers.make(graph=True)
    runner = worker.model_runner

    def fail():
        raise RuntimeError("recapture failed")

    runner.recover_afd_graph = fail
    if online:
        worker.prepare_afd_candidate(command, "store", 13501, False).result(WAIT)
    prepare(worker, command)
    worker.finish_afd_execution(command.change_id, 0, command.deadline)
    with pytest.raises(RuntimeError, match="recapture failed"):
        rebuild(worker, command)
    assert runner.connector.events[-1] == "recapture failed"
    assert worker.afd_generation == 0
    with pytest.raises(RuntimeError, match="PREPARED"):
        rebuild(worker, command)


@pytest.mark.parametrize("before_forward", [True, False])
@pytest.mark.parametrize("feature", ["tp", "dbo", "async", "draft"])
def test_cancel_preserves_paired_execution_until_ordered_finish(
    workers, command, before_forward, feature
):
    worker = workers.make(tp_rank=0 if feature == "tp" else None, feature=feature)
    reply = 0 if feature == "tp" else RANK
    runner = worker.model_runner
    workers.acl.stream_abort = lambda _: pytest.fail("TP streams must drain naturally")
    events = runner.connector.events
    runner.execute_model = lambda _: events.append("forward")

    def sample(_):
        events.append("sample")
        return SimpleNamespace(kv_connector_output="kv", sampled_token_ids=[[7]])

    runner.sample_tokens = sample
    step = SimpleNamespace(num_scheduled_tokens={"old": 1})
    if before_forward:
        prepare(worker, command)
    assert worker.execute_model(step) is None
    if not before_forward:
        prepare(worker, command)
    result = worker.sample_tokens(None)
    assert (result.req_ids, result.kv_connector_output) == (["old"], "kv")
    assert not getattr(result, "sampled_token_ids", None)
    assert events.index("forward") < events.index("sample")
    assert "copy" in events and "sync" not in events
    with pytest.raises(RuntimeError, match="PREPARED"):
        rebuild(worker, command)
    args = command.change_id, command.generation, command.deadline
    assert worker.finish_afd_execution(*args) == reply
    assert events[-1] == "sync"
    with pytest.raises(RuntimeError, match="matching cancellation"):
        worker.finish_afd_execution(*args)
    assert rebuild(worker, command) == (reply, True)
    assert worker.sample_tokens(None).sampled_token_ids == [[7]]


@pytest.mark.parametrize("online", [False, True])
def test_unpaired_dbo_receive_prevents_retirement(workers, command, online):
    worker = workers.make(feature="dbo")
    if online:
        worker.prepare_afd_candidate(command, "store", 13501, False).result(WAIT)
    worker.model_runner.connector.has_pending_attention = True
    prepare(worker, command)
    with pytest.raises(RuntimeError, match="Unpaired CAM receive"):
        worker.finish_afd_execution(command.change_id, 0, command.deadline)
    with pytest.raises(RuntimeError, match="PREPARED"):
        rebuild(worker, command)


@pytest.mark.parametrize("online", [False, True])
def test_lazy_async_batches_discard_old_copies_and_preserve_request_ids(
    workers, command, online
):
    worker = workers.make(feature="async")

    class Output(HostAsyncOutput):
        def get_output(self):
            pytest.fail("fenced output entered the native D2H wait")

        def get_kv_connector_output(self):
            return "complete"

    worker.model_runner.sample_tokens = lambda _: Output()
    outputs = []
    for name in ("one", "two"):
        worker.execute_model(SimpleNamespace(num_scheduled_tokens={name: 1}))
        outputs.append(worker.sample_tokens(None))
    if online:
        worker.prepare_afd_candidate(command, "store", 13501, False).result(WAIT)
    prepare(worker, command)
    assert outputs[0].get_output().req_ids == ["one"]
    assert worker.finish_afd_execution(command.change_id, 0, command.deadline) == RANK
    assert rebuild(worker, command) == (RANK, True)
    late = outputs[1].get_output()
    assert late.req_ids == ["two"] and late.kv_connector_output == "complete"


def test_tp_prepare_failure_cannot_skip_an_already_broadcast_forward(workers, command):
    worker = workers.make(tp_rank=1)
    runner = worker.model_runner

    def fail():
        raise RuntimeError("cancel copy failed")

    runner.connector.session.issue_cancel_copy = fail
    with pytest.raises(RuntimeError, match="cancel copy failed"):
        prepare(worker, command)
    assert (
        worker.execute_model(SimpleNamespace(num_scheduled_tokens={"old": 1})) is None
    )
    with pytest.raises(RuntimeError, match="cancel copy failed"):
        worker.finish_afd_execution(
            command.change_id, command.generation, command.deadline
        )
    with pytest.raises(RuntimeError, match="PREPARED"):
        rebuild(worker, command)


def test_tp_finish_propagates_non_output_rank_execution_failure(workers, command):
    worker = workers.make(tp_rank=1)
    prepare(worker, command)

    def fail(_):
        raise RuntimeError("collective failed")

    worker.model_runner.sample_tokens = fail
    with pytest.raises(RuntimeError, match="collective failed"):
        worker.sample_tokens(None)
    with pytest.raises(RuntimeError, match="collective failed"):
        worker.finish_afd_execution(
            command.change_id, command.generation, command.deadline
        )
    with pytest.raises(RuntimeError, match="PREPARED"):
        rebuild(worker, command)


def test_receiver_exits_without_close_then_restarts_once_on_new_session(
    workers, command
):
    worker = workers.make(receiver=True)
    connector = worker.model_runner.connector
    old = connector.session
    worker.start_ffn_server_loop()
    try:
        assert old.entered.wait(WAIT)
        prepare(worker, command)
        assert connector.events == [
            "start",
            "fence",
            "accepted",
            "copy",
            "idle",
            "sync",
        ]
        assert rebuild(worker, command) == (RANK, True)
        assert connector.session is not old and connector.session.entered.wait(WAIT)
        with pytest.raises(RuntimeError, match="PREPARED"):
            rebuild(worker, command)
        worker.raise_ffn_loop_error_if_any()
        assert connector.events.count("start") == 2
        assert "close" not in connector.events
    finally:
        worker.stop_ffn_server_loop()


@pytest.mark.parametrize("fail_sync", [False, True])
@pytest.mark.parametrize("draft", [False, True])
def test_cancelled_pull_publication_is_retained_until_device_fence(
    workers, monkeypatch, command, fail_sync, draft
):
    module = sys.modules["afd_plugin.connectors.npu.async_cam"]
    world = RecoveryTestWorld(
        monkeypatch, module, mega=True, features=("draft",) if draft else ()
    )
    world.torch.npu.set_device = lambda device: None
    worker = workers.make(bind=False, feature="draft" if draft else None)
    cam = worker.model_runner.connector = world.members[0]
    worker.bind_afd_recovery(RANK)
    context = module.AFDTransferContext(module.AFDTransferMetadata(3, 0, [1]))
    cam.send_attn_output(
        world.torch.ones((1, 16), dtype="bf16"),
        context,
        topk_ids=world.torch.ones((1, 2), dtype="int32"),
        topk_weights=world.torch.ones((1, 2), dtype="fp32"),
    )

    def synchronize():
        assert cam.has_pending_attention
        if fail_sync:
            raise OSError("device fence failed")

    worker.synchronize_device = synchronize
    # No model stream is active in this host fixture.
    monkeypatch.setattr(
        "afd_plugin.v1.worker.npu.recovery_streams.abort_recovery_streams",
        lambda streams, cancel: set(),
    )

    def cancel():
        worker.prepare_afd_recovery(command, lambda: None)
        if draft:
            assert cam.has_pending_attention
            worker.finish_afd_execution(command.change_id, 0, command.deadline)

    if fail_sync:
        with pytest.raises(OSError, match="device fence failed"):
            cancel()
    else:
        cancel()
    assert cam.has_pending_attention is fail_sync


def test_pull_draft_interrupted_in_sample_discards_tokens_before_ordered_fence(
    workers, monkeypatch, command
):
    module = sys.modules["afd_plugin.connectors.npu.async_cam"]
    world = RecoveryTestWorld(monkeypatch, module, mega=True, features=("draft",))
    world.torch.npu.set_device = lambda device: None
    worker = workers.make(bind=False, feature="draft")
    runner = worker.model_runner
    cam = runner.connector = world.members[0]
    worker.bind_afd_recovery(RANK)
    runner.speculator = object()
    runner.num_computed_tokens_stream = stream(13)
    runner.draft_tokens_handler = SimpleNamespace(copy_stream=stream(14))
    workers.acl.stream_abort = lambda _: pytest.fail("ordered streams must drain")

    def propose(_):
        worker.prepare_afd_recovery(command, lambda: None)
        raise CAMReceiverStoppedError(cam.ffn_session())

    runner.sample_tokens = propose
    worker.synchronize_device = lambda: None
    step = SimpleNamespace(num_scheduled_tokens={"old": 1})
    assert worker.execute_model(step) is None
    result = worker.sample_tokens(None)
    assert result.req_ids == ["old"] and not getattr(result, "sampled_token_ids", None)
    assert worker.take_draft_token_ids() is None
    assert worker.finish_afd_execution(command.change_id, 0, command.deadline) == RANK


def test_pull_tp2_receiver_fences_selected_work_without_aborting_stream(
    workers, monkeypatch, command
):
    module = sys.modules["afd_plugin.connectors.npu.async_cam"]
    world = RecoveryTestWorld(monkeypatch, module, mega=True, tp=2)
    world.torch.npu.set_device = lambda device: None
    cam = world.members[-1]
    worker = workers.make(receiver=True, connector=cam)
    worker.get_afd_recovery_streams = lambda: (stream(9),)
    workers.acl.stream_abort = lambda _: pytest.fail("fused work must drain")
    worker.synchronize_device = lambda: None
    worker.prepare_afd_recovery(command, lambda: None)
    assert cam.comm_args.words[104] == 1
    assert not world.torch.destroyed


@pytest.fixture
def idle_push(workers, monkeypatch):
    module = sys.modules["afd_plugin.connectors.npu.async_cam"]
    world = RecoveryTestWorld(monkeypatch, module)
    world.torch.npu.set_device = lambda device: None
    connector = world.members[-1]
    worker = workers.make(receiver=True, connector=connector)
    entered, cancelled = Event(), Event()

    class Copies(list):
        def append(self, item):
            super().append(item)
            cancelled.set()

    def wait_for_cancel():
        entered.set()
        assert cancelled.wait(WAIT)

    world.torch.copies = Copies()
    world.torch.npu.synchronize = wait_for_cancel
    worker.start_ffn_server_loop()
    try:
        assert entered.wait(WAIT)
        yield worker, world
    finally:
        cancelled.set()


@pytest.mark.parametrize("fail_sync", [False, True])
def test_idle_push_shutdown_fences_receiver_before_releasing_group(
    idle_push, fail_sync
):
    worker, world = idle_push
    connector = worker.model_runner.connector
    group = connector.cam_pg
    with pytest.raises(RuntimeError, match="active Push"):
        connector.close()

    def synchronize():
        assert world.torch.copies and not world.torch.destroyed
        with pytest.raises(RuntimeError, match="not running"):
            worker.check_afd_execution()
        if fail_sync:
            raise OSError("device fence failed")

    worker.synchronize_device = synchronize
    if fail_sync:
        with pytest.raises(OSError, match="device fence failed"):
            worker.stop_ffn_server_loop()
        with pytest.raises(RuntimeError, match="fenced"):
            connector.close()
        assert not world.torch.destroyed
    else:
        worker.stop_ffn_server_loop()
        assert world.torch.destroyed == [group]
        worker.raise_ffn_loop_error_if_any()


def test_rearmed_mega_executor_uses_new_group_and_state(workers):
    connector = Connector()
    connector.extra_info.ffn_mega_moe = True
    model = workers.make(receiver=True, connector=connector).model_runner
    connector.comm_args, connector.group_name = object(), "old"
    model.compute_backend.start(connector)
    assert model.compute_backend.execute_step() == (connector.comm_args, "old")
    connector.session = Session(connector.events)
    connector.comm_args, connector.group_name = object(), "rebuilt"
    model.rebind_afd_session()
    assert model.session is connector.session
    assert model.compute_backend.execute_step() == (connector.comm_args, "rebuilt")
    assert not model.receiver_exited


@pytest.mark.parametrize("failure", ["drain", "sync", "retirement", "verify"])
def test_failure_seals_the_round_and_retains_original_error(workers, command, failure):
    worker = workers.make()
    connector = worker.model_runner.connector
    connector.session.drained = failure != "drain"
    connector.retired = failure != "retirement"
    connector.verified = failure != "verify"
    if failure == "sync":

        def fail():
            raise OSError("device failure")

        worker.synchronize_device = fail
    if failure in ("drain", "sync"):
        with pytest.raises(OSError if failure == "sync" else RuntimeError):
            prepare(worker, command)
        assert not any(isinstance(e, tuple) for e in connector.events)
    else:
        prepare(worker, command)
        with pytest.raises(RuntimeError, match="retirement|verification"):
            rebuild(worker, command)
    with pytest.raises(RuntimeError, match="PREPARED"):
        rebuild(worker, command)
    with pytest.raises(RuntimeError, match="overlapping"):
        prepare(worker, command)
    assert worker.afd_generation == 0


def test_expiry_after_device_sync_prevents_rebuild(monkeypatch, workers, command):
    worker = workers.make()
    clock = SimpleNamespace(monotonic=lambda: command.deadline - 1)
    monkeypatch.setattr(worker_control_channel, "time", clock)
    worker.synchronize_device = lambda: setattr(
        clock, "monotonic", lambda: command.deadline
    )
    with pytest.raises(TimeoutError):
        prepare(worker, command)
    with pytest.raises(RuntimeError, match="PREPARED"):
        worker.rebuild_afd_group(
            command.change_id, 0, "store", 13501, command.deadline + 1
        )


def test_expiry_at_acceptance_still_wakes_cam_without_preparing(
    monkeypatch, workers, command
):
    clock = SimpleNamespace(monotonic=lambda: command.deadline - 1)
    monkeypatch.setattr(worker_control_channel, "time", clock)
    worker = workers.make()
    worker.prepare_afd_candidate(command, "store", 13501, False).result(WAIT)

    def accepted():
        clock.monotonic = lambda: command.deadline

    with pytest.raises(TimeoutError):
        worker.prepare_afd_recovery(command, accepted)
    worker.expire_afd_candidate(command)
    assert worker.model_runner.connector.events[:2] == ["fence", "copy"]
    with pytest.raises(RuntimeError, match="PREPARED"):
        rebuild(worker, replace(command, deadline=command.deadline + 1))


def test_worker_rejects_expired_replacement_even_with_a_fresh_rpc_budget(
    workers, command
):
    worker = workers.make(replacement=command.change_id)
    connector = worker.model_runner.connector
    connector.graph_startup.deadline = 0
    with pytest.raises(TimeoutError):
        worker.verify_afd_replacement(command.change_id, 0, command.deadline)
    assert "verify" not in [event[0] for event in connector.events]
    with pytest.raises(RuntimeError, match="unexpected AFD replacement"):
        worker.verify_afd_replacement(command.change_id, 0, command.deadline)


def test_replacement_verifies_only_the_configured_change(workers, command):
    worker = workers.make(replacement=command.change_id)
    with pytest.raises(RuntimeError, match="unexpected"):
        worker.verify_afd_replacement(str(NEXT), 0, command.deadline)
    assert worker.verify_afd_replacement(command.change_id, 0, command.deadline) == RANK
    assert worker.afd_generation == 0
    assert worker.model_runner.connector.events == [
        ("verify", command.change_id, command.deadline)
    ]


@pytest.mark.parametrize(
    "method,args",
    [
        ("determine_available_memory", ()),
        ("initialize_from_config", (None,)),
        ("compile_or_warm_up_model", ()),
    ],
)
@pytest.mark.parametrize("graph", [True, False])
def test_replacement_attention_failure_before_binding_reaches_peer(
    workers, command, monkeypatch, method, args, graph
):
    worker = workers.make(graph=graph, replacement=command.change_id, bind=False)
    startup, peer = startup_world(1, 1)
    startup.recovery = True
    worker.model_runner.connector.graph_startup = startup

    def fail(*args):
        raise OSError("replacement initialization failed")

    monkeypatch.setattr(type(worker).__base__, method, fail, raising=False)
    with pytest.raises(OSError, match="replacement initialization failed"):
        getattr(worker, method)(*args)
    with pytest.raises(RuntimeError, match="replacement initialization failed"):
        peer.check_failure()


@pytest.mark.parametrize("replacement", [True, False])
@pytest.mark.parametrize("graph", [True, False])
def test_receiver_failure_interrupts_probe_and_keeps_failed_worker_isolated(
    workers, command, replacement, graph
):
    worker = workers.make(
        receiver=True,
        graph=graph,
        replacement=command.change_id if replacement else None,
    )
    connector = worker.model_runner.connector
    peer, startup = startup_world(1, 1)
    startup.deadline = command.deadline
    startup.uses_graph = True
    connector.graph_startup = startup
    verifying = Event()

    def fail_receiver(shutdown):
        assert verifying.wait(WAIT)
        raise OSError("graph completion failed")

    def verify(change, deadline):
        verifying.set()
        startup.phase("probe", deadline)
        return True

    worker.model_runner.execute_connector_driven_step = fail_receiver
    connector.verify_session = verify
    if replacement:
        worker.start_ffn_server_loop()
    else:
        worker.model_runner.release_afd_graph = lambda: None
        prepare(worker, command)
    with pytest.raises(OSError, match="graph completion failed"):
        if replacement:
            worker.verify_afd_replacement(command.change_id, 0, command.deadline)
        else:
            rebuild(worker, command)
    with pytest.raises(RuntimeError, match="worker loop failed"):
        worker.wait_afd_execution_exit(command)
    with pytest.raises(RuntimeError, match="graph completion failed"):
        peer.check_failure()
    worker.raise_ffn_loop_error_if_any()
    with pytest.raises(RuntimeError, match="worker loop failed"):
        worker.check_afd_execution()
    assert "close" not in connector.events


def test_replacement_receiver_failure_before_verify_reaches_peer(workers, command):
    worker = workers.make(receiver=True, graph=True, replacement=command.change_id)
    peer, startup = startup_world(1, 1)
    startup.deadline = command.deadline
    startup.uses_graph = True
    worker.model_runner.connector.graph_startup = startup

    def fail_receiver(shutdown):
        raise OSError("receiver launch failed")

    worker.model_runner.execute_connector_driven_step = fail_receiver
    worker.start_ffn_server_loop()
    with pytest.raises(RuntimeError, match="worker loop failed"):
        worker.wait_afd_execution_exit(command)
    with pytest.raises(RuntimeError, match="receiver launch failed"):
        peer.check_failure()
    with pytest.raises(OSError, match="receiver launch failed"):
        worker.verify_afd_replacement(command.change_id, 0, command.deadline)


def test_unclaimed_output_does_not_wait_on_a_retired_copy_event(workers, command):
    worker = workers.make()

    class Output(HostAsyncOutput):
        def get_output(self):
            pytest.fail("old copy event must never be read")

        def get_kv_connector_output(self):
            return None

    worker.model_runner.sample_tokens = lambda grammar: Output()
    worker.execute_model(SimpleNamespace(num_scheduled_tokens={"old": 1}))
    pending = worker.sample_tokens(None)
    prepare(worker, command)
    assert rebuild(worker, command) == (RANK, True)
    worker.execute_model(SimpleNamespace(num_scheduled_tokens={"fresh": 1}))
    assert pending.get_output().req_ids == ["old"]


def test_unrelated_receiver_failure_is_not_an_expected_cancel(workers, command):
    worker = workers.make(receiver=True)
    connector = worker.model_runner.connector
    session = connector.session

    def fail():
        session.entered.set()
        assert session.cancelled.wait(WAIT)
        raise CAMReceiverStoppedError(Session([]))

    connector.recv_attn_output = fail
    worker.start_ffn_server_loop()
    assert session.entered.wait(WAIT)
    with pytest.raises(CAMReceiverStoppedError) as caught:
        prepare(worker, command)
    assert caught.value.session is not session
    assert "sync" not in connector.events
    with pytest.raises(RuntimeError, match="PREPARED"):
        rebuild(worker, command)


def test_prepared_round_rejects_an_unrelated_deadline_or_changed_session(
    workers, command
):
    worker = workers.make()
    connector = worker.model_runner.connector
    prepare(worker, command)
    with pytest.raises(RuntimeError, match="PREPARED"):
        worker.rebuild_afd_group(str(CHANGE), 0, "store", 13501, command.deadline + 1)
    connector.session = Session([])
    with pytest.raises(RuntimeError, match="changed"):
        rebuild(worker, command)
    assert connector.events[-1] == "sync"


def test_ordered_cancel_during_draft_read_drops_retired_tokens(workers, command):
    worker = workers.make(feature="draft")
    runner = worker.model_runner
    runner.draft_tokens_handler = SimpleNamespace(copy_stream=stream(13))
    tokens = SimpleNamespace(req_ids=["old"], draft_token_ids=[[17]])
    runner.take_draft_token_ids = lambda: tokens
    assert worker.take_draft_token_ids() is tokens

    def read():
        prepare(worker, command)
        return tokens

    runner.take_draft_token_ids = read
    assert worker.take_draft_token_ids() is None
    assert worker.finish_afd_execution(command.change_id, 0, command.deadline) == RANK


def test_model_streams_include_speculative_copy_dependencies(workers, command):
    worker = workers.make()
    runner = worker.model_runner
    runner.speculator = object()
    runner.draft_tokens_handler = SimpleNamespace(copy_stream=stream(13))
    runner.num_computed_tokens_stream = stream(14)
    aborted = []

    def abort(handle):
        aborted.append(handle)
        return 0

    workers.acl.stream_abort = abort
    worker.execute_model(SimpleNamespace(num_scheduled_tokens={"old": 1}))
    prepare(worker, command)
    assert set(aborted) == {11, 12, 13, 14}


@pytest.mark.parametrize("asynchronous", [False, True])
def test_cancellation_as_sampling_returns_keeps_kv_completion(
    workers, command, asynchronous
):
    worker = workers.make()
    runner = worker.model_runner
    sampling = Event()
    session = runner.connector.session

    class Output(HostAsyncOutput):
        def get_kv_connector_output(self):
            return "kv-finished"

    def sample(grammar):
        sampling.set()
        assert session.cancelled.wait(WAIT)
        if asynchronous:
            return Output()
        return SimpleNamespace(
            kv_connector_output="kv-finished", sampled_token_ids=[[7]]
        )

    runner.sample_tokens = sample
    worker.execute_model(SimpleNamespace(num_scheduled_tokens={"old": 1}))
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(worker.sample_tokens, None)
        assert sampling.wait(WAIT)
        prepare(worker, command)
        result = pending.result(WAIT)
    assert result.req_ids == ["old"]
    assert result.kv_connector_output == "kv-finished"
    assert not getattr(result, "sampled_token_ids", [])


def test_binding_rejects_a_connector_without_rebuild_and_verification(workers):
    worker = workers.make(bind=False)
    worker.model_runner.connector = SimpleNamespace(ffn_session=lambda: Session([]))
    with pytest.raises(RuntimeError, match="connector does not support recovery"):
        worker.bind_afd_recovery(RANK)
