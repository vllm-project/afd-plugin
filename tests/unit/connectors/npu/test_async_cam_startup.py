# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Pure host negotiation tests; no device or model runner initialization."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial

import pytest

from afd_plugin.connectors.npu.async_cam_runtime.async_cam_startup import (
    AsyncCAMGraphStartup,
    FFNGraphPlan,
    resolve_ffn_mode,
)
from afd_plugin.validation import cam_receive_capacity
from tests.unit.fakes.async_cam_startup import MemoryStore, startup_world


def test_startup_import_needs_no_torch_or_vllm_in_clean_process():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; "
            "sys.modules.update(torch=None, vllm=None, "
            "torch_npu=None, vllm_ascend=None); "
            "from afd_plugin.connectors.npu.async_cam_runtime.async_cam_startup "
            "import AsyncCAMGraphStartup; "
            "from afd_plugin.connectors.npu.async_cam_runtime.async_cam_session "
            "import PullCAMSession, PushCAMSession; "
            "assert AsyncCAMGraphStartup(0, 1, 2).mode == 'eager'; "
            "assert PullCAMSession.requires_drain; "
            "assert not PushCAMSession.requires_drain",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def full_plan(**changes):
    return replace(
        FFNGraphPlan(requested="full", signature="weights/capacity", layer_ids=(2, 5)),
        **changes,
    )


def negotiate(owners, plans, signatures):
    with ThreadPoolExecutor(max_workers=len(owners)) as pool:
        futures = [
            pool.submit(owner._negotiate, plan, signature)
            for owner, plan, signature in zip(owners, plans, signatures, strict=True)
        ]
        return [future.exception(timeout=3) for future in futures]


@pytest.mark.parametrize("counts, expected", [((1, 1), 1), ((3, 3), 3), ((2, 3), None)])
def test_da_owner_count_is_negotiated_before_registration(counts, expected):
    store = MemoryStore()
    owners = startup_world(attn=2, ffn=2, store=store)
    for owner in owners[2:]:
        owner.plan = full_plan(requested="eager")
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(
                owner.initialize,
                store,
                "native_a5_single_batch:da-mb",
                da_offer=(3, count),
            )
            for owner, count in zip(owners, (*counts, 0, 0), strict=True)
        ]
        errors = [future.exception(timeout=3) for future in futures]
    if expected is None:
        assert all(
            error is not None and "microbatch count" in str(error) for error in errors
        )
    else:
        assert errors == [None] * 4
        assert [owner.da_window_count for owner in owners] == [expected] * 4


@pytest.mark.parametrize("world", [4, 16])
def test_shared_failure_check_uses_one_store_request(world, monkeypatch):
    owners = startup_world(attn=world - 2, ffn=2)
    assert not any(
        negotiate(
            owners,
            [None] * (world - 2) + [full_plan(requested="eager")] * 2,
            ["wire"] * world,
        )
    )
    calls = []
    original = owners[0]._store.check

    def check(keys):
        calls.append(keys)
        return original(keys)

    monkeypatch.setattr(owners[0]._store, "check", check)
    owners[-1].check_failure()
    assert len(calls) == 1
    owners[0].fail(RuntimeError("source failed"))
    for owner in owners:
        with pytest.raises(RuntimeError, match="source failed"):
            owner.check_failure()


def test_legacy_peer_keeps_per_rank_failure_detection(monkeypatch):
    owners = startup_world()
    original = owners[0]._publish

    def legacy_publish(stage, value="ready"):
        if stage == "plan":
            fields = json.loads(value)
            fields.pop("shared_errors")
            value = json.dumps(fields)
        original(stage, value)

    monkeypatch.setattr(owners[0], "_publish", legacy_publish)
    assert not any(
        negotiate(
            owners, [None, None] + [full_plan(requested="eager")] * 2, ["wire"] * 4
        )
    )
    owners[0]._store.set(owners[0]._keys("error", range(1))[0], "legacy failure")
    for owner in owners:
        with pytest.raises(RuntimeError, match="legacy failure"):
            owner.check_failure()


def test_shared_failure_survives_compatibility_write_failure(monkeypatch):
    owners = startup_world()
    original = owners[0]._store.set

    def fail_rank_error(key, value):
        if key.endswith("error/0"):
            raise ConnectionError("connection lost")
        original(key, value)

    monkeypatch.setattr(owners[0]._store, "set", fail_rank_error)
    with pytest.raises(ConnectionError):
        owners[0].fail(RuntimeError("original failure"))
    with pytest.raises(RuntimeError, match="original failure"):
        owners[-1].check_failure()


def test_mixed_requested_modes_are_not_silently_downgraded():
    with pytest.raises(ValueError, match="same execution mode"):
        resolve_ffn_mode([full_plan(), FFNGraphPlan()])


@pytest.mark.parametrize("mode", ["eager", "full"])
def test_executor_error_reaches_all_attention_and_ffn_ranks(mode):
    owners = startup_world()
    plan = full_plan(requested=mode)
    failed = replace(plan, executor_error="unsupported FFN weights")
    errors = negotiate(owners, [None, None, plan, failed], ["same-wire"] * 4)
    assert all(
        isinstance(error, (ValueError, RuntimeError))
        and "unsupported FFN weights" in str(error)
        for error in errors
    ), errors


def test_whole_world_agrees_before_service_readiness():
    owners = startup_world()
    assert (
        negotiate(owners, [None, None, full_plan(), full_plan()], ["same-wire"] * 4)
        == [None] * 4
    )
    assert all(owner.mode == "full" and owner.warmup_layer_id == 2 for owner in owners)
    for owner in owners[2:]:
        owner.service_ready()
    for owner in owners[:2]:
        owner.wait_service_ready()


@pytest.mark.parametrize("mode", ["eager", "full"])
def test_transport_check_preserves_eager_scope(mode):
    owners = startup_world(1, 1)
    plan = full_plan(requested=mode)
    errors = negotiate(owners, [None, plan], ["a", "b"])
    if mode == "full":
        assert all(
            isinstance(error, (ValueError, RuntimeError))
            and "transport signatures" in str(error)
            for error in errors
        ), errors
    else:
        assert errors == [None, None]
        assert all(owner.mode == "eager" for owner in owners)


@pytest.mark.parametrize("failure", ["timeout", "publication"])
def test_nonowner_attention_failure_is_visible_to_late_ffn(monkeypatch, failure):
    owners = startup_world()
    attention, ffn = owners[1], owners[2]
    monkeypatch.setattr(attention, "_wait", partial(attention._wait, timeout_seconds=0))
    if failure == "publication":
        original = attention._store.set

        def fail_plan(key, value):
            if key.endswith("plan/1"):
                raise RuntimeError("plan publication failed")
            original(key, value)

        monkeypatch.setattr(attention._store, "set", fail_plan)
    with pytest.raises((TimeoutError, RuntimeError)):
        attention._negotiate(None, "same-wire")
    # Late plan and ready publications must not conceal the first failure.
    with pytest.raises(RuntimeError):
        ffn._negotiate(full_plan(), "same-wire")
    assert ffn.mode == "eager"
    with pytest.raises(RuntimeError):
        ffn.service_ready()


def test_capacity_matches_native_float32_factor(monkeypatch):
    monkeypatch.setenv("BATCH_SIZE_FACTOR", "0.000061035156249")
    # Python float truncates to 15; native std::stof rounds this to 16 rows.
    assert cam_receive_capacity() == 16


@pytest.mark.parametrize(
    "protocol", ["pull_v1:", "afd_async_v2:", "native_a5_single_batch:pd_v1:"]
)
def test_transport_requires_agreement_even_in_eager_mode(protocol):
    owners = startup_world(1, 1)
    errors = negotiate(
        owners, [None, full_plan(requested="eager")], [protocol + "layout", "push"]
    )
    assert all("transport signatures" in str(error) for error in errors)


@pytest.mark.parametrize(
    ("ffn_signature", "matches"),
    [
        ("native_a5_single_batch:pd_v1:(32768, 512)", True),
        ("native_a5_single_batch:pd_v1:(32768, 1024)", False),
    ],
)
def test_native_eager_negotiates_window_geometry(ffn_signature, matches):
    owners = startup_world(1, 1)
    errors = negotiate(
        owners,
        [None, full_plan(requested="eager", requires_service_start=True)],
        ["native_a5_single_batch:pd_v1:(32768, 512)", ffn_signature],
    )
    if matches:
        assert errors == [None, None]
    else:
        assert all("transport signatures" in str(error) for error in errors), errors


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (FFNGraphPlan(), "signatures differ"),
        (full_plan(requested="eager", layer_ids=(3,)), "layer tables"),
    ],
)
def test_pull_eager_validates_executor_and_layer_tables(bad, message):
    owners = startup_world(1, 2)
    errors = negotiate(
        owners,
        [None, full_plan(requested="eager"), bad],
        ["pull_v1:layout"] * 3,
    )
    assert all(message in str(error) for error in errors), errors


@pytest.mark.parametrize("stage", ["validated", "warmup", "captured"])
def test_phase_requires_all_ranks_and_failure_wins_over_ready(stage):
    owners = startup_world()
    # Every earlier participant waits until the final participant publishes.
    for owner in owners[:-1]:
        with pytest.raises(TimeoutError):
            owner.phase(stage, timeout_seconds=0)
    owners[-1].phase(stage)
    owners[0].fail(RuntimeError("peer failed"))
    with pytest.raises(RuntimeError, match="peer failed"):
        owners[-1].phase(stage)
    with pytest.raises(RuntimeError, match="peer failed"):
        owners[-1].service_ready()


def test_attention_waits_for_every_ffn_service():
    attention, _, first_ffn, last_ffn = startup_world()
    first_ffn.service_ready()
    with pytest.raises(TimeoutError):
        attention.wait_service_ready(timeout_seconds=0)
    last_ffn.service_ready()
    attention.wait_service_ready()
    last_ffn.fail(RuntimeError("receiver failed"))
    with pytest.raises(RuntimeError, match="receiver failed"):
        attention.wait_service_ready(timeout_seconds=0)


def test_initialize_owns_nonce_and_plan_negotiation():
    store = MemoryStore()
    owners = [AsyncCAMGraphStartup(rank, 1, 2) for rank in range(2)]
    owners[1].plan = full_plan()
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(owner.initialize, store, "wire") for owner in owners]
        for future in futures:
            future.result(timeout=3)
    assert all(owner.mode == "full" and owner.warmup_layer_id == 2 for owner in owners)
    nonce = store.get("ffn_graph/nonce").decode()
    assert all(
        key.startswith(f"ffn_graph/{nonce}/")
        for key in store.values
        if key != "ffn_graph/nonce"
    )


@pytest.mark.parametrize("mode", ["eager", "full"])
@pytest.mark.parametrize(
    "plans,message",
    [
        (
            [full_plan(), full_plan(executor_error="unsupported executor")],
            "unsupported executor",
        ),
        ([full_plan(), full_plan(signature="other")], "signatures differ"),
        ([full_plan(), full_plan(layer_ids=(2, 6))], "layer tables"),
        ([full_plan(signature="")], "loaded executor"),
    ],
)
def test_startup_rejects_incompatible_execution_plans(mode, plans, message):
    with pytest.raises(ValueError, match=message):
        resolve_ffn_mode([replace(plan, requested=mode) for plan in plans])


def test_pd_da_width_and_all_eight_persistent_services_gate_attention():
    store = MemoryStore()
    owners = startup_world(attn=8, ffn=8, store=store)
    for owner in owners[8:]:
        owner.plan = full_plan(requested="eager", requires_service_start=True)
    with ThreadPoolExecutor(max_workers=16) as pool:
        futures = [
            pool.submit(
                owner.initialize,
                store,
                "native_a5_single_batch:pd-persistent",
                da_offer=(0xF0, 2 if 4 <= rank < 8 else 0),
            )
            for rank, owner in enumerate(owners)
        ]
        for future in futures:
            future.result(timeout=3)
    for owner in owners:
        assert owner.da_window_count == 2
        assert owner.requires_service_start
    for owner in owners[8:-1]:
        owner.service_ready()
    for owner in owners[:8]:
        with pytest.raises(TimeoutError):
            owner.wait_service_ready(timeout_seconds=0)
    owners[-1].service_ready()
    for owner in owners[:8]:
        owner.wait_service_ready(timeout_seconds=0)
