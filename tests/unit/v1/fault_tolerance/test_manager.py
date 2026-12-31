# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
import asyncio

import pytest

from afd_plugin.config import parse_afd_config
from afd_plugin.v1.fault_tolerance.manager import (
    AFDTopologyManager,
    TopologyConflictError,
)
from afd_plugin.v1.fault_tolerance.replacement import ReplacementBudget
from afd_plugin.v1.fault_tolerance.topology import FFNTarget, TargetTopology
from tests.unit.fakes.fault_tolerance import (
    CHANGE,
    NEXT,
    PausedClient,
    ft_wire,  # noqa: F401
    make_replacement_service,  # noqa: F401
    service_config,
    target,
)
from tests.unit.fakes.fault_tolerance import anyio_backend as anyio_backend

pytestmark = pytest.mark.anyio


@pytest.fixture
def core():
    return PausedClient()


@pytest.fixture
async def manager(core):
    return await AFDTopologyManager.connect(parse_afd_config(service_config()), 2, core)


def recovery_messages(change, generation, deadline, port):
    return [
        (
            "handle_fault_tolerance",
            "recover_afd",
            str(change),
            {"generation": generation, "deadline": deadline},
        ),
        ("afd_barrier", str(change), generation, deadline),
        ("afd_rebuild", str(change), generation, deadline, "a0", port),
        ("afd_resume", str(change), generation, deadline),
    ]


@pytest.mark.parametrize("pause", [False, True])
async def test_rejected_plan_retries_without_repeating_a_completed_fence(pause):
    core = PausedClient(
        fail_at="afd_prepare_candidate",
        failure=[[0, 0], [1, 0]],
        pause_at="afd_prepare_candidate",
    )
    core.online = True
    manager = await AFDTopologyManager.connect(
        parse_afd_config(service_config()), 2, core
    )
    first = target().model_copy(update={"pause": pause})
    manager.on_topology(first)
    await core.started.wait()
    assert manager.accepting_requests is not pause
    with pytest.raises(TopologyConflictError):
        manager.on_topology(target(change_id=NEXT, port=12503))
    core.release.set()
    await core.finished.wait()
    assert manager.on_topology(first).status == "failed"
    assert manager.accepting_requests is not pause
    if pause:
        with pytest.raises(TopologyConflictError):
            manager.on_topology(
                target(change_id=NEXT, port=12503).model_copy(update={"pause": False})
            )
    core.fail_at = None
    core.finished.clear()
    following = target(change_id=NEXT, port=12503).model_copy(update={"pause": pause})
    manager.on_topology(following)
    await core.finished.wait()
    assert manager.accepting_requests and manager.get_change(NEXT).status == "ready"
    assert manager.on_topology(first).status == "failed"
    cancellations = [
        message[2]
        for message in core.messages
        if message[0] == "handle_fault_tolerance"
    ]
    assert cancellations == [str(CHANGE if pause else NEXT)]


@pytest.mark.parametrize(
    "result",
    [[[0, 0], [1, 44]], [[0, False], [1, False]], [[1, 0]], RuntimeError("no Store")],
)
async def test_ambiguous_candidate_result_isolates_and_blocks_retry(result):
    core = PausedClient(fail_at="afd_prepare_candidate", failure=result)
    core.online = True
    manager = await AFDTopologyManager.connect(
        parse_afd_config(service_config()), 2, core
    )
    core.release.set()
    manager.on_topology(target().model_copy(update={"pause": False}))
    await core.finished.wait()
    assert manager.get_change(CHANGE).status == "failed"
    assert not manager.accepting_requests
    with pytest.raises(TopologyConflictError):
        manager.on_topology(target(change_id=NEXT, port=12503))


async def test_retries_share_one_deadline_and_never_replay_retired_changes(core):
    now = 1.0
    config = parse_afd_config(service_config())
    manager = await AFDTopologyManager.connect(config, 2, core, clock=lambda: now)
    change = manager.on_topology(target())
    await core.started.wait()
    assert change.status == "pending"
    assert not manager.accepting_requests
    now += 10
    following = target(change_id=NEXT, port=12503)
    assert manager.on_topology(target()) == change
    with pytest.raises(TopologyConflictError):
        manager.on_topology(target(port=12503))
    with pytest.raises(TopologyConflictError, match="not ready"):
        manager.on_topology(following)
    core.release.set()
    await core.finished.wait()
    assert manager.accepting_requests
    assert manager.get_change(CHANGE).status == "ready"
    with pytest.raises(TopologyConflictError, match="new Store"):
        manager.on_topology(target(change_id=NEXT))
    core.finished.clear()
    manager.on_topology(following)
    assert manager.on_topology(target()).status == "ready"
    assert not manager.accepting_requests
    await core.finished.wait()
    assert core.messages == [
        ("afd_recovery_rank",),
        *recovery_messages(CHANGE, 0, 31, 12502),
        *recovery_messages(NEXT, 1, 41, 12503),
    ]


@pytest.mark.parametrize(
    "fields",
    [
        {"num_attention_ranks": 4},
        {"num_ffn_ranks": 2},
        {"dp_rank_offset": 1},
        {"port": 12501},
    ],
)
async def test_conflicts_leave_admission_open(manager, fields):
    with pytest.raises(TopologyConflictError):
        manager.on_topology(target(**fields))
    assert manager.accepting_requests
    assert manager.get_change(CHANGE) is None


@pytest.mark.parametrize("pause", [True, False])
async def test_survivor_and_replacement_use_new_group_capability(
    core, replacement_service, pause
):
    survivor = await AFDTopologyManager.connect(
        parse_afd_config(service_config()), 2, core
    )
    # The rebuilt group can prepare online; the original group could not.
    core.online = True
    core.release.set()
    survivor.on_topology(target())
    await core.finished.wait()
    assert survivor.get_change(CHANGE).status == "ready"

    config = parse_afd_config(replacement_service())
    new_core = PausedClient()
    new_core.online = True
    new_core.release.set()
    manager = await AFDTopologyManager.connect(config, 2, new_core)
    await new_core.finished.wait()
    assignment = {
        "host": "a0",
        "port": 12502,
        "num_attention_ranks": 3,
        "num_ffn_ranks": 3,
        "ep_rank_offset": 1,
    }
    startup = TargetTopology(change_id=CHANGE, target=FFNTarget(**assignment))
    assert manager.on_topology(startup).status == "ready"
    assignment["port"] = 12503
    for service, client, local in (
        (survivor, core, target(port=12503).target),
        (manager, new_core, FFNTarget(**assignment)),
    ):
        client.finished.clear()
        client.messages.clear()
        service.on_topology(TargetTopology(change_id=NEXT, target=local, pause=pause))
        await client.finished.wait()
        assert service.get_change(NEXT).status == "ready"
        assert service.accepting_requests
        expected = [
            "handle_fault_tolerance",
            "afd_barrier",
            "afd_rebuild",
            "afd_resume",
        ]
        expected.insert(2 if pause else 0, "afd_prepare_candidate")
        assert [m[0] for m in client.messages] == expected


@pytest.mark.parametrize("capability", [False, 1])
async def test_inconsistent_rebuilt_capability_never_resumes(capability):
    core = PausedClient(fail_at="afd_rebuild", failure=[(0, True), (1, capability)])
    manager = await AFDTopologyManager.connect(
        parse_afd_config(service_config()), 2, core
    )
    core.release.set()
    manager.on_topology(target())
    await core.finished.wait()
    assert manager.get_change(CHANGE).status == "failed"
    assert not manager.accepting_requests
    assert core.messages[-1][0] == "afd_rebuild"


@pytest.mark.parametrize(
    "pause_at", ["handle_fault_tolerance", "afd_rebuild", "afd_prepare_candidate"]
)
async def test_expired_round_does_not_advance_on_a_late_reply(pause_at):
    core = PausedClient(pause_at=pause_at)
    core.online = pause_at == "afd_prepare_candidate"
    now = 10.0
    config = parse_afd_config(service_config())
    manager = await AFDTopologyManager.connect(config, 2, core, clock=lambda: now)
    request = target().model_copy(update={"pause": not core.online})
    manager.on_topology(request)
    await core.started.wait()
    sent = list(core.messages)
    assert sent[-1][0] == pause_at
    now += config.control_timeout_s
    failure = manager.get_change(CHANGE)
    assert failure.status == "failed"
    await core.cancelled.wait()
    core.release.set()
    await core.finished.wait()
    assert manager.on_topology(request) == failure
    assert core.messages == sent
    assert not manager.accepting_requests


@pytest.mark.parametrize(
    "failure",
    [
        [0],
        [0, 0],
        [False, 1],
        [1, 0],
        RuntimeError("private"),
        asyncio.CancelledError(),
    ],
)
async def test_prepare_failure_never_rebuilds(failure):
    core = PausedClient(fail_at="handle_fault_tolerance", failure=failure)
    manager = await AFDTopologyManager.connect(
        parse_afd_config(service_config()), 2, core
    )
    core.release.set()
    manager.on_topology(target())
    await core.finished.wait()
    result = manager.get_change(CHANGE)
    assert result.status == "failed" and result.phase == "prepare"
    assert "private" not in result.error
    assert [msg[0] for msg in core.messages] == [
        "afd_recovery_rank",
        "handle_fault_tolerance",
    ]
    assert not manager.accepting_requests


@pytest.mark.parametrize(
    ("fail_at", "phase"),
    [
        ("afd_barrier", "prepare"),
        ("afd_rebuild", "rebuild"),
        ("afd_resume", "rebuild"),
    ],
)
async def test_missing_rank_stops_the_round_and_keeps_service_paused(fail_at, phase):
    core = PausedClient(fail_at=fail_at)
    config = parse_afd_config(service_config())
    manager = await AFDTopologyManager.connect(config, 2, core)
    core.release.set()
    manager.on_topology(target())
    await core.finished.wait()
    result = manager.get_change(CHANGE)
    assert result.status == "failed" and result.phase == phase
    assert core.messages[-1][0] == fail_at
    assert not manager.accepting_requests


async def test_tp_replacement_budget_covers_each_local_worker_and_isolates_slots(
    replacement_service, tmp_path
):
    config = service_config()
    config.additional_config["afd"].update(
        change_id=str(CHANGE),
        num_attention_ranks=8,
        dp_rank_offset=2,
        connector_extra_config={"attn_ranks_per_dp": 2},
    )
    attention = parse_afd_config(config)
    ffn = parse_afd_config(replacement_service(80, 81))
    for rank in range(4, 8):
        ReplacementBudget(attention, 2).publish(rank, 100 - rank)
    assert ReplacementBudget(attention, 2).earliest(consume=True) == 93
    assert ReplacementBudget(ffn, 2).earliest(consume=True) == 80
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("deadlines", [(120, 125), (125, 120)])
async def test_replacement_probe_spends_the_earliest_worker_budget(
    replacement_service, deadlines
):
    core = PausedClient(pause_at="afd_recovery_rank")
    config = parse_afd_config(replacement_service(*deadlines))
    now = 90
    connect = asyncio.create_task(
        AFDTopologyManager.connect(config, 2, core, clock=lambda: now)
    )
    await core.started.wait()
    now = 110
    core.release.set()
    manager = await connect
    await core.finished.wait()
    assert manager.get_change(CHANGE).status == "ready"
    assert manager.accepting_requests
    assert core.messages == [
        ("afd_recovery_rank",),
        ("afd_verify_replacement", str(CHANGE), 0, 120),
    ]


@pytest.mark.parametrize("pause_at", ["afd_recovery_rank", "afd_verify_replacement"])
async def test_late_replacement_ack_never_opens_admission(
    replacement_service, pause_at
):
    core = PausedClient(pause_at=pause_at)
    config = parse_afd_config(replacement_service(100, 120))
    now = 90
    connect = asyncio.create_task(
        AFDTopologyManager.connect(config, 2, core, clock=lambda: now)
    )
    await core.started.wait()
    now = 100
    core.release.set()
    manager = await connect
    if pause_at == "afd_verify_replacement":
        await core.finished.wait()
    assert manager.get_change(CHANGE).status == "failed"
    assert not manager.accepting_requests
    assert core.messages[-1][0] == pause_at


@pytest.mark.parametrize(
    ("deadlines", "error"),
    [
        ((90, 100), TimeoutError),
        ((100,), FileNotFoundError),
        ((100, float("nan")), ValueError),
    ],
)
async def test_invalid_replacement_budget_rejects_startup(
    core, replacement_service, deadlines, error
):
    config = parse_afd_config(replacement_service(*deadlines))
    with pytest.raises(error):
        await AFDTopologyManager.connect(config, 2, core, clock=lambda: 90)
    assert not core.messages
