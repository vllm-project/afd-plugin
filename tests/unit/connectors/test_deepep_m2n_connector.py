# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU-only tests for ``DeepEPM2NAFDConnector``: config, layout, plans, handshake."""

from __future__ import annotations

import contextlib
import itertools
import logging
import socket
import threading
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from vllm.platforms.interface import set_assigned_physical_gpu_ids  # noqa: E402

from afd_plugin.config import afd_config_from_mapping  # noqa: E402
from afd_plugin.connectors import (  # noqa: E402
    AFDConnectorFactory,
    AFDControlPayload,
    AFDDPMetadata,
    AFDTransferContext,
    AFDTransferMetadata,
)
from afd_plugin.connectors.base import AFDControlPlaneClosedError  # noqa: E402
from afd_plugin.connectors.gpu.deepep_m2n import (  # noqa: E402
    connector as connector_module,
)
from afd_plugin.connectors.gpu.deepep_m2n.connector import (  # noqa: E402
    AgreedExperts,
    DeepEPM2NConfig,
    HandshakeResult,
    StagePlan,
    bucket_ladder,
    handshake_network,
    ignored_options,
    local_handshake_info,
    local_model_info,
    plan_stage,
    precompile_buckets,
    resolve_bucket_num_sms,
    resolve_capacity_tokens_per_rank,
    resolve_expert_hidden_size,
    resolve_num_lanes,
    tokens_per_attention_rank,
    validate_handshake,
    validate_model_infos,
)
from tests.unit.fakes.afdep import (  # noqa: E402
    FakeConfig,
    FakeLanes,
    install_fake_afdep,
    uninstall_fake_afdep,
)

# Only the afdEP-comm transport module imports afdEP, so the stand-in has to exist for
# that import only. It is removed again on both paths: the bound names keep working,
# and the rest of the session sees the package as absent.
install_fake_afdep()
try:
    from afd_plugin.connectors.gpu.deepep_m2n import (  # noqa: E402
        afdep_comm as afdep_comm_module,
    )
finally:
    uninstall_fake_afdep()
from afd_plugin.connectors.gpu.deepep_m2n.layout import (  # noqa: E402
    DeepEPM2NLayout,
    RankPlacement,
    plan_transport_layout,
)
from afd_plugin.connectors.gpu.deepep_m2n.nccl import NcclTransport  # noqa: E402
from afd_plugin.connectors.gpu.deepep_m2n.network import (  # noqa: E402
    NetworkConfig,
    RankTopology,
)
from afd_plugin.connectors.gpu.deepep_m2n.transport import (  # noqa: E402
    AFDEP_TRANSPORT_TRAITS,
    NIXL_AFD_TRANSPORT_TRAITS,
    M2NTransport,
    TransportTraits,
    load_transport,
)
from afd_plugin.connectors.metadata import ExpertsSpec  # noqa: E402
from tests.unit.fakes.platform import cuda_like_platform  # noqa: E402
from tests.unit.fakes.vllm_config import (  # noqa: E402
    M2N_HIDDEN_SIZE,
    M2N_NUM_EXPERTS,
    M2N_TOP_K,
    M2NTopology,
    m2n_vllm_config,
)

CONNECTOR = "DeepEPM2NAFDConnector"
HOPPER = (9, 0)


def _dp(*tokens: int) -> AFDDPMetadata:
    return AFDDPMetadata(num_tokens_across_dp_cpu=torch.tensor(tokens))


def _connector(
    role: str,
    role_rank: int,
    topology: M2NTopology,
    extra: dict | None = None,
    local_rank: int = 0,
):
    vllm_config = m2n_vllm_config(topology, role, role_rank, extra or {}, port=12345)
    afd_config = afd_config_from_mapping(vllm_config.additional_config["afd"])
    return AFDConnectorFactory.create_connector(0, local_rank, vllm_config, afd_config)


def _ffn_deployment(layout: DeepEPM2NLayout) -> dict:
    """A valid FFN deployment: linear EP over the FFN ranks, idle all2all."""
    return {
        "expert_parallel": True,
        "ep_size": layout.ffn_size,
        "tensor_parallel_size": 1,
        "expert_placement_strategy": "linear",
        "eplb": False,
        "all2all_backend": "allgather_reducescatter",
    }


def _handshake(
    layout: DeepEPM2NLayout,
    overrides: dict | None = None,
    hosts: str | None = None,
    attn_tp_size: int = 1,
    config: DeepEPM2NConfig | None = None,
    traits: TransportTraits = AFDEP_TRANSPORT_TRAITS,
) -> list[dict]:
    """Handshake infos; rank r runs on host hosts[r] (one NVLink domain per host).

    Attention ranks report their TP size, a capacity of 256 and a bucket
    ladder (8, 16, 64); FFN ranks report none, as without an explicit capacity.
    """
    hosts = hosts or "a" * layout.union_size
    infos = []
    for world_rank in range(layout.union_size):
        is_ffn = world_rank < layout.ffn_size
        info = local_handshake_info(
            role="ffn" if is_ffn else "attention",
            role_rank=world_rank if is_ffn else world_rank - layout.ffn_size,
            world_rank=world_rank,
            config=config or DeepEPM2NConfig(),
            traits=traits,
            hidden_size=M2N_HIDDEN_SIZE,
            dtype=torch.bfloat16,
            num_experts=layout.num_experts,
            top_k=8,
            num_lanes=1,
            capacity_tokens_per_rank=None if is_ffn else 256,
            bucket_ladder=None if is_ffn else (8, 16, 64),
            attn_tp_size=None if is_ffn else attn_tp_size,
            compute_gate_on_attention=True,
            ffn_deployment=_ffn_deployment(layout) if is_ffn else None,
            sm=HOPPER,
            topology=RankTopology(
                world_rank=world_rank,
                host=hosts[world_rank],
                nvlink_domain=f"host:{hosts[world_rank]}",
            ),
        )
        infos.append(info)
    for (world_rank, key), value in (overrides or {}).items():
        infos[world_rank][key] = value
    return infos


def test_config_defaults_and_round_trip():
    """An empty config gives the afdEP-comm transport and survives
    to_mapping/from_mapping unchanged.

    Why: defaults are what deployments get, and the handshake compares
    serialized configs.
    """
    config = DeepEPM2NConfig.from_mapping(None)

    assert config.transport == "afdep"
    assert config.combine_sm_handoff is False
    assert DeepEPM2NConfig.from_mapping(config.to_mapping()) == config


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"bogus": 1}, "unknown DeepEPM2NAFDConnector options"),
        # gloo stays unsupported: a transport only moves rows, and gloo cannot
        # cancel a blocked receive.
        ({"transport": "gloo"}, "transport must be one of"),
        # Not options: --moe-backend picks the kernel, the kernel the layout.
        (
            {"expert_backend": "deepgemm"},
            "unknown DeepEPM2NAFDConnector options.*expert_backend",
        ),
        (
            {"receive_layout": "expert"},
            "unknown DeepEPM2NAFDConnector options.*receive_layout",
        ),
        # Removed in Phase 4b (now under ``network``): rejected, not ignored.
        ({"num_lanes": 3}, "num_lanes"),
        ({"capacity_tokens_per_rank": 0}, "capacity_tokens_per_rank"),
        ({"bucket_granularity": 0}, "bucket_granularity"),
        ({"cpu_sync_min_tokens": -1}, "cpu_sync_min_tokens"),
        # Removed (gloo could not cancel a blocked receive): rejected, not ignored.
        (
            {"control_backend": "nccl"},
            "unknown DeepEPM2NAFDConnector options.*control_backend",
        ),
        ({"network": {"gin": "maybe"}}, "network.gin"),
        # The connector no longer plans NICs: NCCL picks them.
        ({"num_qps": -1}, "num_qps"),
        ({"expert_num_sms": -2}, "expert_num_sms"),
        ({"expert_num_sms": 131}, "expert_num_sms"),
        ({"cpu_timeout_s": 0}, "cpu_timeout_s"),
        ({"combine_sm_handoff": "yes"}, "combine_sm_handoff"),
        # afdEP-comm removed the switch: the transport is always role-specialized.
    ],
)
def test_config_rejects_invalid_options(raw, message):
    """Each bad or stale option (unknown or removed key, bad enum, zero or
    negative size, bad network option, bad timeout) raises a ValueError
    naming the field.

    Why: typos and removed keys must fail at startup, not be ignored.
    """
    with pytest.raises(ValueError, match=message):
        DeepEPM2NConfig.from_mapping(raw)


def test_config_ignores_the_deprecated_payload_format_with_a_warning(caplog):
    """A config that still sets ``payload_format`` loads with a deprecation
    warning; the other options parse as given.

    Why: the wire now follows the FFN's experts kernels, as vLLM's DeepEP V2
    dispatch does; existing deployments must keep starting.
    """
    with caplog.at_level(
        logging.WARNING, logger="afd_plugin.connectors.gpu.deepep_m2n.connector"
    ):
        config = DeepEPM2NConfig.from_mapping(
            {"payload_format": "fp8_block128_fp32", "cpu_sync_min_tokens": 512}
        )

    assert "'payload_format' is deprecated and ignored" in caplog.text
    assert config == DeepEPM2NConfig(cpu_sync_min_tokens=512)


class _TransportLoadedError(Exception):
    """Stops init_afd_connector once it reaches the transport import."""


def _stop_at_transport(name):
    raise _TransportLoadedError


@pytest.mark.parametrize(
    ("role", "expert_num_sms", "expected"),
    [("ffn", 0, []), ("ffn", 130, [130]), ("attention", 130, [])],
)
def test_expert_num_sms_sizes_vllm_deepgemm_grid_on_ffn(
    monkeypatch, role, expert_num_sms, expected
):
    """``expert_num_sms`` defaults to all SMs and, when set, sizes vLLM's
    DeepGEMM persistent grid once on FFN ranks, before any collective.

    Why: under DBO a grid that needs every SM straggles behind the other
    lane's waiting transport kernel.
    """
    calls: list[int] = []
    monkeypatch.setattr(connector_module, "set_num_sms", calls.append)
    monkeypatch.setattr(connector_module, "load_transport", _stop_at_transport)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(multi_processor_count=132),
    )
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    extra = {"expert_num_sms": expert_num_sms}
    connector = _connector(role, 0, M2NTopology(ffn_size=1, attn_size=1), extra)

    with pytest.raises(_TransportLoadedError):
        connector.init_afd_connector()

    assert calls == expected


def test_expert_num_sms_above_the_device_fails_before_communicating(monkeypatch):
    monkeypatch.setattr(connector_module, "set_num_sms", lambda num_sms: None)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(multi_processor_count=132),
    )
    connector = _connector(
        "ffn", 0, M2NTopology(ffn_size=1, attn_size=1), {"expert_num_sms": 134}
    )

    with pytest.raises(ValueError, match="exceeds the device"):
        connector.init_afd_connector()
    assert connector.bootstrap_group is None


def test_plan_stage_skips_host_sync_below_threshold():
    """With a threshold of 256, an eager 255-token step skips the host sync
    and a 256-token step keeps it.

    Why: pins the boundary of the small-batch no-sync shortcut.
    """

    def plan(tokens: int):
        return plan_stage(
            _dp(tokens),
            attn_size=1,
            attn_tp_size=1,
            capacity_tokens_per_rank=1024,
            bucket_granularity=1,
            graph_mode=False,
            bucket_ladder=(255,),
            cpu_sync_min_tokens=256,
        )

    assert not plan(255).do_cpu_sync
    assert plan(256).do_cpu_sync


def test_layout_is_ffn_first_with_identity_expert_ids():
    """2F3A with 128 experts: 64 experts per FFN rank, FFN ranks first in
    world order, FFN 1 owning experts 64-127.

    Why: real expert ids must equal DeepEP ids in the plugin's rank order.
    """
    layout = DeepEPM2NLayout(ffn_size=2, attn_size=3, num_experts=128)

    assert layout.experts_per_rank == 64
    assert layout.world_rank("ffn", 1) == 1
    assert layout.world_rank("attention", 0) == 2
    assert layout.expert_range(1) == range(64, 128)


def test_layout_rejects_indivisible_experts():
    """128 experts over 3 FFN ranks is rejected.

    Why: uneven expert splits are unsupported and must be refused.
    """
    with pytest.raises(ValueError, match="divisible"):
        DeepEPM2NLayout(ffn_size=3, attn_size=1, num_experts=128)


def test_tokens_per_attention_rank_splits_each_dp_rank_over_its_tp_peers():
    """Without TP each Attention rank dispatches its DP rank's count; with TP
    each TP peer dispatches a ceil(count / TP) slice; a count list that does
    not cover the Attention ranks raises.

    Why: TP peers hold the same tokens; dispatching them all from every peer
    would run each token's experts TP times.
    """
    assert tokens_per_attention_rank(_dp(3, 5), attn_size=2, attn_tp_size=1) == (
        3,
        5,
    )
    assert tokens_per_attention_rank(_dp(3, 5), attn_size=4, attn_tp_size=2) == (
        2,
        2,
        3,
        3,
    )
    assert tokens_per_attention_rank(_dp(1, 0), attn_size=8, attn_tp_size=4) == (
        1,
        1,
        1,
        1,
        0,
        0,
        0,
        0,
    )
    with pytest.raises(ValueError, match="token counts"):
        tokens_per_attention_rank(_dp(3, 5, 7), attn_size=2, attn_tp_size=1)
    # Two counts with TP 1 do not cover four ranks: no TP is guessed.
    with pytest.raises(ValueError, match="token counts"):
        tokens_per_attention_rank(_dp(3, 5), attn_size=4, attn_tp_size=1)


@pytest.mark.parametrize("tokens", [8, 40])
def test_plan_stage_bucket_does_not_depend_on_the_rank_s_mode(tokens):
    """A step planned as graph on one rank and eager on another gets the same
    bucket, both on the ladder (8 tokens) and above it (40).

    Why: DeepEP needs the same bucket on every rank whatever mode a rank plans
    the step in; a capacity bucket chosen by the sync decision once broke
    ranks that planned the same step in different modes.
    """
    buckets = {
        plan_stage(
            _dp(tokens),
            attn_size=1,
            attn_tp_size=1,
            capacity_tokens_per_rank=64,
            bucket_granularity=1,
            graph_mode=graph_mode,
            bucket_ladder=(8, 16),
            cpu_sync_min_tokens=sync_min,
        ).bucket
        for graph_mode in (False, True)
        for sync_min in (0, 10)
    }

    assert len(buckets) == 1


@pytest.mark.parametrize(
    ("sizes", "tp", "granularity", "sync_min", "capacity", "expected"),
    [
        ((1, 2, 4, 8, 16, 24, 32), 1, 1, 0, 1024, (1, 2, 4, 8, 16, 24, 32)),
        ((1, 2, 4, 8, 16, 24, 32), 2, 1, 0, 1024, (1, 2, 4, 8, 12, 16)),
        ((1, 2, 4, 8, 16, 24, 32), 1, 8, 0, 1024, (8, 16, 24, 32)),
        ((1, 2, 4, 8, 16, 24, 32), 1, 1, 100, 1024, (1, 2, 4, 8, 16, 24, 32, 99)),
        ((1, 2, 4, 8, 16, 24, 32), 1, 1, 0, 20, (1, 2, 4, 8, 16, 20)),
        ((), 1, 1, 0, 1024, ()),
    ],
    ids=["plain", "tp2", "granularity8", "sync-threshold", "capped", "no-graphs"],
)
def test_bucket_ladder(sizes, tp, granularity, sync_min, capacity, expected):
    """The ladder holds each capture size's TP slice, rounded to the
    granularity, plus the no-sync limit as its top rung, capped at capacity;
    without graphs or a sync threshold it is empty.

    Why: graph steps must land on a rung, the top rung sizes the combine zero
    buffer, and an empty ladder sends every eager step to the capacity.
    """
    ladder = bucket_ladder(
        capacity_tokens_per_rank=capacity,
        cudagraph_capture_sizes=sizes,
        attn_tp_size=tp,
        bucket_granularity=granularity,
        cpu_sync_min_tokens=sync_min,
    )

    assert ladder == expected


@pytest.mark.parametrize(
    ("ladder", "sync_min", "expected"),
    [
        ((8, 16, 32), 0, ((8, True), (16, True), (32, True), (64, True))),
        (
            (8, 16, 32),
            20,
            ((32, True), (64, True), (8, False), (16, False), (32, False)),
        ),
        ((), 0, ((64, True),)),
    ],
    ids=["all-synced", "sync-threshold", "no-ladder"],
)
def test_precompile_buckets(ladder, sync_min, expected):
    """Synced eager steps can land on rungs at or above the sync threshold
    and on the capacity (64); steps below the threshold skip the sync on any
    rung up to the first one covering the threshold.

    Why: every pair plan_stage can give an eager step must be compiled at
    startup, or nvcc runs on the request path again.
    """
    assert precompile_buckets(ladder, 64, sync_min) == expected


class _RecordingLane:
    """An afdEP-comm ``Buffer`` stand-in that records each side's calls as the
    dispatch and combine they are on the wire."""

    topk_idx_dtype = torch.int64

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def source_dispatch(
        self, x, ids, weights, x_scale=None, *, bucket, read_host_counts
    ):
        assert ids.dtype == self.topk_idx_dtype and weights.dtype == torch.float32
        self.calls.append(("dispatch", bucket, read_host_counts, x.shape[0]))

    def source_collect(self):
        self.calls.append(("combine", (0, M2N_HIDDEN_SIZE)))

    def worker_receive(self, *, bucket, read_host_counts):
        self.calls.append(("dispatch", bucket, read_host_counts, 0))
        return SimpleNamespace(handle=SimpleNamespace(recv_shape=(0, M2N_HIDDEN_SIZE)))

    def worker_reply(self, rows, receipt):
        assert tuple(rows.shape) == receipt.recv_shape
        self.calls.append(("combine", tuple(rows.shape)))


def test_precompile_runs_the_same_empty_steps_on_attention_and_ffn(monkeypatch):
    """Attention and FFN each run one empty dispatch and combine per lane for
    every precompile bucket, in the same order.

    Why: dispatch and combine are collectives; ranks that warm up different
    buckets would hang at startup.
    """
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    topology = M2NTopology(ffn_size=2, attn_size=2)
    calls = {}
    for role in ("attention", "ffn"):
        connector = _connector(role, 0, topology, {"capacity_tokens_per_rank": 64})
        connector.device = torch.device("cpu")
        connector.capacity_tokens_per_rank = 64
        connector.bucket_ladder = (8, 16, 64)
        connector.lanes = [_RecordingLane(), _RecordingLane()]
        connector._precompile_dispatch_kernels()
        calls[role] = [lane.calls for lane in connector.lanes]

    expected = [
        call
        for bucket in (8, 16, 64)
        for call in (("dispatch", bucket, True, 0), ("combine", (0, M2N_HIDDEN_SIZE)))
    ]
    assert calls["attention"] == calls["ffn"] == [expected, expected]


def test_plan_stage_rejects_bucket_above_capacity():
    """65 tokens against a capacity of 64 raises.

    Why: an overflow must be an error, not memory corruption in DeepEP.
    """
    with pytest.raises(ValueError, match="exceeds capacity"):
        plan_stage(
            _dp(65),
            attn_size=1,
            attn_tp_size=1,
            capacity_tokens_per_rank=64,
            bucket_granularity=1,
            graph_mode=False,
            bucket_ladder=(64,),
        )


@pytest.mark.parametrize("attn_size,tp_size", [(2, 1), (4, 2)])
def test_handshake_resolves_attention_transport_settings(attn_size, tp_size):
    """FFN ranks report no TP size, capacity or bucket ladder; the result
    carries Attention's.

    Why: the FFN runs without TP or Attention's CUDA graphs, so only
    Attention knows its TP size, the capacity of a TP slice and its graph
    buckets; both roles must size buffers and pick buckets alike.
    """
    layout = DeepEPM2NLayout(ffn_size=2, attn_size=attn_size, num_experts=128)

    result = validate_handshake(
        _handshake(layout, attn_tp_size=tp_size),
        layout,
        NetworkConfig(),
        AFDEP_TRANSPORT_TRAITS,
    )

    assert (
        result.attn_tp_size,
        result.capacity_tokens_per_rank,
        result.bucket_ladder,
    ) == (tp_size, 256, (8, 16, 64))
    assert not result.network_plan.use_gin


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({(3, "attn_tp_size"): 2}, "disagree on their TP size"),
        ({(2, "attn_tp_size"): 3, (3, "attn_tp_size"): 3}, "does not divide"),
        ({(3, "capacity_tokens_per_rank"): 128}, "capacity_tokens_per_rank"),
        ({(0, "capacity_tokens_per_rank"): 128}, "capacity_tokens_per_rank"),
        ({(3, "bucket_ladder"): [8, 32]}, "bucket_ladder"),
        ({(0, "cpu_sync_min_tokens"): 128}, "disagree on cpu_sync_min_tokens"),
        ({(0, "bucket_granularity"): 16}, "disagree on bucket_granularity"),
    ],
)
def test_handshake_rejects_attention_tp_and_capacity_mismatches(overrides, message):
    """Attention ranks that disagree on TP, a TP size that does not divide
    the Attention ranks, or a capacity some rank disagrees with (an FFN rank
    reports one only when configured explicitly) fail the handshake.

    Why: ranks that plan different slices or buffer sizes would hang or
    overflow DeepEP buffers.
    """
    layout = DeepEPM2NLayout(ffn_size=2, attn_size=2, num_experts=128)

    with pytest.raises(RuntimeError, match=message):
        validate_handshake(
            _handshake(layout, overrides),
            layout,
            NetworkConfig(),
            AFDEP_TRANSPORT_TRAITS,
        )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({(3, "hidden_size"): 4096}, "disagree on hidden_size"),
        ({(2, "transport"): "other"}, "disagree on transport"),
        ({(0, "role"): "attention"}, "expected 'ffn'"),
        ({(2, "sm"): [8, 0]}, "SM90 or newer"),
        # Protocol 1 ranks may still build a gloo control group.
        ({(1, "protocol"): "deepep_m2n/1"}, "disagree on protocol"),
    ],
)
def test_handshake_rejects_mismatches(overrides, message):
    """One rank's record differs (hidden size, transport, role order, a
    pre-Hopper GPU, or the handshake protocol): the handshake raises.

    Why: disagreeing ranks would corrupt data or hang; fail before buffers.
    """
    layout = DeepEPM2NLayout(ffn_size=2, attn_size=2, num_experts=128)

    with pytest.raises(RuntimeError, match=message):
        validate_handshake(
            _handshake(layout, overrides),
            layout,
            NetworkConfig(),
            AFDEP_TRANSPORT_TRAITS,
        )


def test_handshake_plans_gin_across_nvlink_domains():
    """Ranks on hosts ``aabb`` (role-split pods) give a plan of 2 domains of 2
    ranks with GIN, and keep the role world as the transport order.

    Why: the handshake must hand the network plan the right domains, and the
    role-split layouts that run today must take the unchanged transport.
    """
    layout = DeepEPM2NLayout(ffn_size=2, attn_size=2, num_experts=128)

    result = validate_handshake(
        _handshake(layout, hosts="aabb"),
        layout,
        NetworkConfig(),
        AFDEP_TRANSPORT_TRAITS,
    )

    assert result.network_plan.use_gin
    assert (result.network_plan.num_domains, result.network_plan.ranks_per_domain) == (
        2,
        2,
    )
    assert result.transport.is_identity


def test_handshake_gives_interleaved_pods_the_per_domain_transport():
    """FFN 0 and FFN 1 on hosts ``a`` and ``b``, each with one Attention rank
    (``1A1F,1A1F``), give a per-domain transport ``[F0, A0, F1, A1]`` over 2
    domains of 2 ranks.

    Why: afdEP-comm's lanes must see the ranks domain by domain with each
    domain's FFN rank first; the network plan is checked in that order.
    """
    layout = DeepEPM2NLayout(ffn_size=2, attn_size=2, num_experts=128)

    result = validate_handshake(
        _handshake(layout, hosts="abab"),
        layout,
        NetworkConfig(),
        AFDEP_TRANSPORT_TRAITS,
    )

    assert result.transport.order == (
        ("ffn", 0),
        ("attention", 0),
        ("ffn", 1),
        ("attention", 1),
    )
    assert result.transport.ffn_ranks_per_domain == 1
    assert (result.network_plan.num_domains, result.network_plan.ranks_per_domain) == (
        2,
        2,
    )


@pytest.mark.parametrize(
    ("ffn_size", "attn_size", "hosts", "message"),
    [
        (2, 2, "aaab", "same number of ranks"),
        # Host a holds F0, A0, A1 and host b F1, F2, A2.
        (3, 3, "abbaab", "same number of FFN ranks"),
    ],
)
def test_handshake_rejects_unsupported_domain_layouts(
    ffn_size, attn_size, hosts, message
):
    """Hosts with unequal rank counts, or with FFN counts that differ while
    the FFN ranks do not fill the first hosts, raise.

    Why: DeepEP needs equal NVLink domains, and afdEP-comm finds FFN ranks
    only as a prefix or as the same count in every domain.
    """
    layout = DeepEPM2NLayout(ffn_size=ffn_size, attn_size=attn_size, num_experts=96)

    with pytest.raises(RuntimeError, match=message):
        validate_handshake(
            _handshake(layout, hosts=hosts),
            layout,
            NetworkConfig(),
            AFDEP_TRANSPORT_TRAITS,
        )


def test_handshake_rejects_mismatched_network_config():
    """One rank with a different ``network`` config fails the handshake.

    Why: every rank must derive the same network plan (GIN and hybrid mode).
    """
    layout = DeepEPM2NLayout(ffn_size=1, attn_size=1, num_experts=128)
    infos = _handshake(layout)
    infos[1]["network"] = "something else"

    with pytest.raises(RuntimeError, match="disagree on network"):
        validate_handshake(infos, layout, NetworkConfig(), AFDEP_TRANSPORT_TRAITS)


ADA = (8, 9)
NCCL_CONFIG = DeepEPM2NConfig.from_mapping({"transport": "nccl"})


@pytest.mark.parametrize(
    ("ffn_size", "attn_size", "hosts"),
    [(2, 2, "aaaa"), (2, 2, "aaab"), (3, 3, "abbaab"), (2, 2, "abab")],
    ids=["one-host", "unequal-hosts", "uneven-ffn-per-host", "interleaved"],
)
def test_nccl_handshake_takes_any_placement_in_role_order_on_ada(
    ffn_size, attn_size, hosts
):
    """Purpose: with ``transport: nccl``, SM89 ranks in any host placement
    should pass the handshake, with the role-world layout and no GIN."""
    layout = DeepEPM2NLayout(ffn_size=ffn_size, attn_size=attn_size, num_experts=96)
    infos = _handshake(
        layout, hosts=hosts, config=NCCL_CONFIG, traits=NcclTransport.traits
    )
    for info in infos:
        info["sm"] = list(ADA)

    result = validate_handshake(infos, layout, NetworkConfig(), NcclTransport.traits)

    assert result.transport.is_identity
    assert not result.network_plan.use_gin


def test_nccl_handshake_still_rejects_pre_ampere_gpus():
    """Purpose: with ``transport: nccl``, an SM75 rank should fail the
    handshake with an SM80 message."""
    layout = DeepEPM2NLayout(ffn_size=1, attn_size=1, num_experts=128)

    with pytest.raises(RuntimeError, match="SM80 or newer"):
        validate_handshake(
            _handshake(
                layout,
                {(1, "sm"): [7, 5]},
                config=NCCL_CONFIG,
                traits=NcclTransport.traits,
            ),
            layout,
            NetworkConfig(),
            NcclTransport.traits,
        )


@pytest.mark.parametrize("sm", [HOPPER, ADA], ids=["sm90", "sm89"])
@pytest.mark.parametrize("nccl_role", ["ffn", "attention"])
def test_handshake_rejects_mixed_afdep_and_nccl_ranks(nccl_role, sm):
    """Purpose: when one role selects ``nccl`` and the other ``afdep``,
    every rank (whichever transport's traits it applies) should fail on the
    transport disagreement, also on SM89 where ``afdep`` ranks are too old."""
    layout = DeepEPM2NLayout(ffn_size=2, attn_size=2, num_experts=96)
    afdep = _handshake(layout)
    nccl = _handshake(layout, config=NCCL_CONFIG, traits=NcclTransport.traits)
    infos = [
        nccl_info if nccl_info["role"] == nccl_role else afdep_info
        for afdep_info, nccl_info in zip(afdep, nccl, strict=True)
    ]
    for info in infos:
        info["sm"] = list(sm)

    for traits in (AFDEP_TRANSPORT_TRAITS, NcclTransport.traits):
        with pytest.raises(RuntimeError, match="ranks disagree on transport"):
            validate_handshake(infos, layout, NetworkConfig(), traits)


def test_nccl_transport_reports_the_deepep_options_it_ignores():
    """Purpose: options set that ``nccl`` does not use should be reported;
    options it uses should not."""
    config = DeepEPM2NConfig.from_mapping(
        {
            "transport": "nccl",
            "num_sms": 20,
            "network": {"gin": "on"},
            "num_lanes": 2,
            "expert_num_sms": 100,
        }
    )

    assert ignored_options(config, NcclTransport.traits) == ["network", "num_sms"]
    assert ignored_options(config, load_transport("afdep").traits) == []


def test_nixl_afd_transport_reports_the_options_it_ignores():
    """Purpose: with ``transport: nixl_afd``, ``num_sms``, ``num_qps`` and
    ``network`` set away from their defaults should be accepted and reported
    as ignored, and the handshake should plan with the default network, so
    ``network.gin=off`` cannot fail a plan across NVLink domains."""
    config = DeepEPM2NConfig.from_mapping(
        {
            "transport": "nixl_afd",
            "num_sms": 24,
            "num_qps": 8,
            "network": {"gin": "off"},
            "num_lanes": 2,
        }
    )

    assert ignored_options(config, NIXL_AFD_TRANSPORT_TRAITS) == [
        "network",
        "num_qps",
        "num_sms",
    ]
    assert handshake_network(config, NIXL_AFD_TRANSPORT_TRAITS) == NetworkConfig()
    assert handshake_network(config, AFDEP_TRANSPORT_TRAITS) == config.network


def _handshake_with_network_on_one_role(
    transport: str, traits: TransportTraits, role: str
) -> HandshakeResult:
    """Validate 2A2F records where only ``role`` sets ``network.gin=off``."""
    layout = DeepEPM2NLayout(ffn_size=2, attn_size=2, num_experts=128)
    plain, with_network = (
        _handshake(
            layout,
            config=DeepEPM2NConfig.from_mapping({"transport": transport, **extra}),
            traits=traits,
        )
        for extra in ({}, {"network": {"gin": "off"}})
    )
    infos = [
        changed if changed["role"] == role else default
        for default, changed in zip(plain, with_network, strict=True)
    ]
    return validate_handshake(infos, layout, NetworkConfig(), traits)


@pytest.mark.parametrize("role", ["ffn", "attention"])
@pytest.mark.parametrize(
    ("transport", "traits"),
    [("nccl", NcclTransport.traits), ("nixl_afd", NIXL_AFD_TRANSPORT_TRAITS)],
    ids=["nccl", "nixl_afd"],
)
def test_handshake_accepts_an_ignored_network_on_one_role(transport, traits, role):
    """Purpose: with a transport that ignores ``network``, setting it on one
    role only should pass the handshake, as the warning promises."""
    result = _handshake_with_network_on_one_role(transport, traits, role)

    assert not result.network_plan.use_gin


@pytest.mark.parametrize("role", ["ffn", "attention"])
def test_afdep_handshake_rejects_network_on_one_role(role):
    """Purpose: ``afdep`` reads ``network``, so setting it on one role only
    should still fail every rank."""
    with pytest.raises(RuntimeError, match="ranks disagree on network"):
        _handshake_with_network_on_one_role("afdep", AFDEP_TRANSPORT_TRAITS, role)


def test_every_transport_declares_its_own_traits():
    """Purpose: each registered transport should carry its own traits
    (afdEP-comm and NIXL AFD SM90 with NVLink placement, NCCL SM80 in any
    placement), and defining a transport without traits should fail instead
    of inheriting another transport's requirements. NIXL AFD's registry entry
    is checked in ``test_deepep_m2n_nixl_afd.py``, against a NIXL stand-in."""
    assert load_transport("afdep").traits is AFDEP_TRANSPORT_TRAITS
    assert load_transport("nccl").traits is NcclTransport.traits
    assert (
        AFDEP_TRANSPORT_TRAITS.min_compute_capability,
        AFDEP_TRANSPORT_TRAITS.nvlink_placement,
    ) == ((9, 0), True)
    assert (
        NcclTransport.traits.min_compute_capability,
        NcclTransport.traits.nvlink_placement,
    ) == ((8, 0), False)
    assert NIXL_AFD_TRANSPORT_TRAITS is not AFDEP_TRANSPORT_TRAITS
    assert (
        NIXL_AFD_TRANSPORT_TRAITS.min_compute_capability,
        NIXL_AFD_TRANSPORT_TRAITS.nvlink_placement,
        NIXL_AFD_TRANSPORT_TRAITS.expert_major_receive,
    ) == ((9, 0), True, True)

    with pytest.raises(TypeError, match="must set traits"):

        class _NoTraits(M2NTransport):
            def build_lanes(self, context):
                raise NotImplementedError


def test_config_parses_network_section_and_tunables():
    """The ``network`` section, ``num_qps`` and timeouts parse and survive a
    round trip.

    Why: the options must reach the connector intact.
    """
    config = DeepEPM2NConfig.from_mapping(
        {
            "network": {"gin": "on", "hybrid": "off", "rdma_traffic_class": 5},
            "num_qps": 33,
            "gpu_timeout_s": 60,
        }
    )

    assert (config.network.gin, config.network.hybrid) == ("on", "off")
    assert config.network.rdma_traffic_class == 5
    assert (config.num_qps, config.gpu_timeout_s) == (33, 60)
    assert DeepEPM2NConfig.from_mapping(config.to_mapping()) == config


def test_connector_constructs_without_initialization():
    """Constructing Attention and FFN connectors computes world ranks without
    initializing. Attention knows its TP size and capacity; the FFN learns
    both in the handshake unless the capacity is explicit.

    Why: construction must not communicate, and rank math must be right.
    """
    topology = M2NTopology(ffn_size=2, attn_size=3)
    attention = _connector("attention", 1, topology, {"capacity_tokens_per_rank": 64})
    default_attention = _connector("attention", 0, topology)
    ffn = _connector("ffn", 1, topology)
    explicit_ffn = _connector("ffn", 0, topology, {"capacity_tokens_per_rank": 64})

    assert attention.is_initialized is False
    assert attention.world_rank == 3
    assert (attention.attn_tp_size, attention.capacity_tokens_per_rank) == (1, 64)
    # scheduler max_num_batched_tokens
    assert default_attention.capacity_tokens_per_rank == 8192
    assert ffn.world_rank == 1
    assert (ffn.attn_tp_size, ffn.capacity_tokens_per_rank) == (None, None)
    assert explicit_ffn.capacity_tokens_per_rank == 64


@pytest.mark.parametrize(
    ("visible_devices", "assigned_ids", "expected_indices"),
    [
        (None, None, (0, 1)),
        ("2,3", None, (0, 1)),
        (None, [4, 5], (4, 5)),
        ("4,5", [5, 4], (1, 0)),
    ],
)
def test_connector_uses_the_device_vllm_gives_the_worker(
    monkeypatch, visible_devices, assigned_ids, expected_indices
):
    """The runner passes vLLM's logical local rank; the connector runs on the
    visible CUDA ordinal vLLM's ``Worker.init_device`` maps it to.

    Why: with ``--device-ids 4,5`` (registered by vLLM before the runner is
    built) or a reordered CUDA_VISIBLE_DEVICES, the logical rank names another
    worker's GPU, so the buffers would sit apart from the model's tensors.
    """
    monkeypatch.setattr(
        connector_module, "current_platform", cuda_like_platform(monkeypatch)
    )
    if visible_devices is not None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible_devices)
    if assigned_ids is not None:
        set_assigned_physical_gpu_ids(assigned_ids)
    topology = M2NTopology(ffn_size=1, attn_size=2)

    devices = tuple(
        _connector("attention", rank, topology, local_rank=rank).device
        for rank in range(2)
    )

    assert devices == tuple(torch.device("cuda", i) for i in expected_indices)


def test_control_plane_requires_the_handshake_on_ffn():
    """An FFN connector cannot plan a step before the handshake.

    Why: it does not know the Attention TP size until then.
    """
    connector = _connector("ffn", 0, M2NTopology(ffn_size=1, attn_size=1))
    payload = AFDControlPayload(
        dp_metadata_list={0: _dp(1)},
        is_graph_capturing=False,
        is_warmup=False,
    )

    with pytest.raises(RuntimeError, match="before the handshake"):
        connector.control_plane.update_state_from_dp_metadata(payload)


def test_connector_rejects_non_bf16_model():
    """An FP16 model is rejected at construction.

    Why: only BF16 hidden states are supported.
    """
    topology = M2NTopology(ffn_size=1, attn_size=1)
    vllm_config = m2n_vllm_config(topology, "ffn", 0, {}, port=12345)
    vllm_config.model_config.dtype = torch.float16
    afd_config = afd_config_from_mapping(vllm_config.additional_config["afd"])

    with pytest.raises(ValueError, match="bfloat16"):
        AFDConnectorFactory.create_connector(0, 0, vllm_config, afd_config)


def test_control_plane_derives_one_plan_per_stage():
    """An eager control payload with counts (5, 9) leaves stage 0 with a
    host sync and bucket 16, the next rung of the ladder Attention derives
    from its capture sizes (1, 2, 4, 8, 16, ... capped at capacity 64).

    Why: the runtime path from control payload to plan must work.
    """
    connector = _connector(
        "attention",
        0,
        M2NTopology(ffn_size=1, attn_size=2),
        {"capacity_tokens_per_rank": 64},
    )
    payload = AFDControlPayload(
        dp_metadata_list={0: _dp(5, 9)},
        is_graph_capturing=False,
        is_warmup=False,
    )

    connector.control_plane.update_state_from_dp_metadata(payload)

    assert connector.stage_plans[0].bucket == 16
    assert connector.stage_plans[0].do_cpu_sync


def test_control_plane_rejects_more_stages_than_lanes():
    """Two stages on a one-lane connector raise.

    Why: each in-flight micro-batch needs its own buffer.
    """
    connector = _connector("ffn", 0, M2NTopology(ffn_size=1, attn_size=1))
    payload = AFDControlPayload(
        dp_metadata_list={0: _dp(1), 1: _dp(1)},
        is_graph_capturing=False,
        is_warmup=False,
    )

    with pytest.raises(ValueError, match="num_lanes"):
        connector.control_plane.update_state_from_dp_metadata(payload)


def test_close_without_init_is_safe():
    """``close()`` on a never-initialized connector succeeds, twice.

    Why: runtimes call close() on every exit path, including before init.
    """
    connector = _connector("ffn", 0, M2NTopology(ffn_size=1, attn_size=1))

    connector.close()
    connector.close()

    assert connector.is_initialized is False


def _tcp_pair() -> tuple[socket.socket, socket.socket]:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        port = listener.getsockname()[1]
        client = socket.create_connection(("127.0.0.1", port), timeout=5)
        server, _ = listener.accept()
    return server, client


def test_tcp_control_plane_delivers_payloads_including_coalesced_frames():
    """Attention rank 0 delivers binary-packed payloads over TCP to every FFN
    rank without touching CUDA, handling back-to-back coalesced frames.
    """
    topology = M2NTopology(ffn_size=2, attn_size=2)
    attn0 = _connector("attention", 0, topology)
    attn1 = _connector("attention", 1, topology)
    ffn0 = _connector("ffn", 0, topology)
    ffn1 = _connector("ffn", 1, topology)
    s0, c0 = _tcp_pair()
    s1, c1 = _tcp_pair()
    attn0.control_plane._attach_send_sockets([s0, s1])
    ffn0.control_plane._attach_recv_socket(c0)
    ffn1.control_plane._attach_recv_socket(c1)

    p1 = AFDControlPayload(
        dp_metadata_list={0: AFDDPMetadata([12, 12])},
        is_graph_capturing=False,
        is_warmup=False,
        is_graph_replaying=True,
    )
    p2 = AFDControlPayload(
        dp_metadata_list={0: AFDDPMetadata([24, 24]), 1: AFDDPMetadata([8, 8])},
        is_graph_capturing=False,
        is_warmup=True,
    )
    try:
        # Non-sender Attention rank ignores send_dp_metadata_list without sockets.
        attn1.control_plane.send_dp_metadata_list(p1)
        attn0.control_plane.send_dp_metadata_list(p1)
        attn0.control_plane.send_dp_metadata_list(p2)

        for ffn in (ffn0, ffn1):
            r1 = ffn.control_plane.recv_dp_metadata_list()
            r2 = ffn.control_plane.recv_dp_metadata_list()
            assert r1.dp_metadata_list[0].num_tokens_across_dp_cpu.tolist() == [12, 12]
            assert r1.is_graph_replaying is True
            assert sorted(r2.dp_metadata_list) == [0, 1]
            assert r2.dp_metadata_list[1].num_tokens_across_dp_cpu.tolist() == [8, 8]
            assert r2.is_warmup is True
    finally:
        attn0.close()
        attn1.close()
        ffn0.close()
        ffn1.close()


def test_close_cancels_the_control_receive_but_not_the_lanes_group():
    """``close()`` wakes a blocked TCP control receive via its pipe without
    touching the bootstrap group the lanes use, and later receives raise the
    cancellation error.
    """
    topology = M2NTopology(ffn_size=1, attn_size=1)
    connector = _connector("ffn", 0, topology)
    bootstrap = SimpleNamespace()
    connector.bootstrap_group = bootstrap
    sender_sock, recv_sock = _tcp_pair()
    connector.control_plane._attach_recv_socket(recv_sock)
    caught: list[BaseException] = []
    started = threading.Event()

    def receive() -> None:
        started.set()
        try:
            connector.control_plane.recv_dp_metadata_list()
        except BaseException as exc:
            caught.append(exc)

    thread = threading.Thread(target=receive, daemon=True)
    thread.start()
    try:
        assert started.wait(timeout=5)
        connector.control_plane.close()
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert len(caught) == 1
        assert isinstance(caught[0], AFDControlPlaneClosedError)
        assert connector.bootstrap_group is bootstrap

        connector.close()
        connector.close()
        with pytest.raises(AFDControlPlaneClosedError):
            connector.control_plane.recv_dp_metadata_list()
    finally:
        sender_sock.close()


def test_close_destroys_the_distinct_transport_group_after_lanes(monkeypatch):
    """A per-domain transport group is destroyed once, after its lanes.

    Why: afdEP-comm leaves the caller-owned Gloo group alive; keeping it
    registered leaks process-group state across connector lifetimes.
    """
    events = []

    class OpenLanes:
        def close(self):
            events.append("lanes")

    monkeypatch.setattr(
        connector_module.dist,
        "destroy_process_group",
        lambda group: events.append("transport"),
    )
    connector = _connector("ffn", 0, M2NTopology(ffn_size=2, attn_size=2))
    orig_close = connector.control_plane.close

    def close_control_plane() -> None:
        events.append("control")
        orig_close()

    monkeypatch.setattr(connector.control_plane, "close", close_control_plane)
    connector.bootstrap_group = SimpleNamespace()
    connector.transport_group = SimpleNamespace()
    connector.lanes = OpenLanes()

    connector.close()
    connector.close()

    assert events == ["control", "lanes", "transport", "control"]


def test_receive_failure_is_a_cancellation_only_after_a_local_close():
    """An unexpected peer EOF raises a transport error rather than
    ``AFDControlPlaneClosedError``; only a local close translates to
    cancellation.
    """
    connector = _connector("ffn", 0, M2NTopology(ffn_size=1, attn_size=1))
    sender_sock, recv_sock = _tcp_pair()
    connector.control_plane._attach_recv_socket(recv_sock)
    try:
        sender_sock.close()
        with pytest.raises(RuntimeError, match="peer closed"):
            connector.control_plane.recv_dp_metadata_list()
    finally:
        connector.close()


def test_data_path_requires_initialization():
    """``send_attn_output`` before init raises "not initialized".

    Why: misuse must give a clear Python error, not a native crash.
    """
    connector = _connector("attention", 0, M2NTopology(ffn_size=1, attn_size=1))
    context = AFDTransferContext(
        metadata=AFDTransferMetadata.create_attention_metadata(
            layer_idx=0, stage_idx=0, seq_len=1
        )
    )

    with pytest.raises(RuntimeError, match="not initialized"):
        connector.send_attn_output(
            torch.zeros(1, M2N_HIDDEN_SIZE),
            context,
            topk_ids=torch.zeros(1, 8, dtype=torch.int64),
            topk_weights=torch.zeros(1, 8),
        )


# ---------------------------------------------------------------------------
# Bring-up: defaults, FFN deployment in the handshake, post-load checks
# ---------------------------------------------------------------------------

SMALL_HIDDEN = 256
SMALL_INTERMEDIATE = 128
FP8_BLOCK = 128
SMALL_LAYOUT = DeepEPM2NLayout(ffn_size=2, attn_size=1, num_experts=8)
MOE_LAYERS = [1, 3]


def _ffn_vllm_config():
    return m2n_vllm_config(M2NTopology(ffn_size=1, attn_size=1), "ffn", 0, {}, port=1)


@pytest.mark.parametrize(
    ("capture_size", "tp_size", "explicit", "expected"),
    [
        (512, 1, None, 8192),
        (16384, 1, None, 16384),
        (16384, 1, 64, 64),
        (512, 2, None, 4096),
        (512, 3, None, 2731),
        (512, 2, 64, 64),
    ],
)
def test_capacity_covers_prefill_budget_and_largest_graph(
    capture_size, tp_size, explicit, expected
):
    """Default capacity is the larger of max_num_batched_tokens (8192) and
    the largest CUDA-graph capture size, divided (rounded up) by the
    Attention TP size; an explicit value wins.

    Why: a decode graph larger than the prefill budget must still fit, and
    with TP each rank dispatches only its slice.
    """
    vllm_config = _ffn_vllm_config()
    vllm_config.compilation_config.max_cudagraph_capture_size = capture_size
    vllm_config.parallel_config.tensor_parallel_size = tp_size
    config = DeepEPM2NConfig(capacity_tokens_per_rank=explicit)

    assert resolve_capacity_tokens_per_rank(config, vllm_config) == expected


@pytest.mark.parametrize(
    ("use_ubatching", "num_ubatches", "explicit", "expected"),
    [(False, 1, None, 1), (True, 2, None, 2), (True, 2, 1, 1)],
)
def test_num_lanes_follows_vllm_micro_batches(
    use_ubatching, num_ubatches, explicit, expected
):
    """One lane without micro-batching, two under DBO; explicit wins.

    Why: a DBO deployment needs a buffer per in-flight micro-batch.
    """
    vllm_config = _ffn_vllm_config()
    vllm_config.parallel_config.use_ubatching = use_ubatching
    vllm_config.parallel_config.num_ubatches = num_ubatches

    lanes = resolve_num_lanes(DeepEPM2NConfig(num_lanes=explicit), vllm_config)

    assert lanes == expected


def test_num_lanes_rejects_more_micro_batches_than_lanes():
    vllm_config = _ffn_vllm_config()
    vllm_config.parallel_config.use_ubatching = True
    vllm_config.parallel_config.num_ubatches = 3

    with pytest.raises(ValueError, match="at most 2 lanes"):
        resolve_num_lanes(DeepEPM2NConfig(), vllm_config)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("expert_parallel", False),
        ("ep_size", 4),
        ("tensor_parallel_size", 2),
        ("expert_placement_strategy", "round_robin"),
        ("eplb", True),
        ("all2all_backend", "deepep_low_latency"),
    ],
)
def test_handshake_rejects_ffn_deployments_that_misplace_experts(key, value):
    """An FFN rank whose vLLM deployment would hold other experts or run
    vLLM's own all-to-all fails the handshake on every rank.

    Why: rows would reach the wrong experts with no error later.
    """
    layout = DeepEPM2NLayout(ffn_size=2, attn_size=2, num_experts=128)
    infos = _handshake(layout)
    infos[1]["ffn_deployment"] = {**infos[1]["ffn_deployment"], key: value}

    with pytest.raises(
        RuntimeError, match=f"FFN world rank 1 is deployed with .*{key}"
    ):
        validate_handshake(infos, layout, NetworkConfig(), AFDEP_TRANSPORT_TRAITS)


def test_handshake_requires_gate_on_attention():
    """Both roles must route on Attention; a mix, or false everywhere, fails.

    Why: DeepEP M2N dispatches by top-k ids computed on Attention.
    """
    layout = DeepEPM2NLayout(ffn_size=1, attn_size=1, num_experts=128)
    mixed = _handshake(layout, {(0, "compute_gate_on_attention"): False})
    neither = _handshake(
        layout,
        {(rank, "compute_gate_on_attention"): False for rank in range(2)},
    )

    with pytest.raises(RuntimeError, match="disagree on compute_gate_on_attention"):
        validate_handshake(mixed, layout, NetworkConfig(), AFDEP_TRANSPORT_TRAITS)
    with pytest.raises(RuntimeError, match="compute_gate_on_attention=true"):
        validate_handshake(neither, layout, NetworkConfig(), AFDEP_TRANSPORT_TRAITS)


TRITON_EXPERTS = {"experts": "TritonExperts"}


def _experts_spec(
    expert_ids: range,
    *,
    payload_format: str = "bf16",
    fp8_use_ue8m0: bool = False,
    descriptor: dict | None = None,
    expert_alignment: int = 1,
    grouped_rows: bool | None = None,
) -> ExpertsSpec:
    return ExpertsSpec(
        expert_ids={layer: tuple(expert_ids) for layer in MOE_LAYERS},
        payload_format=payload_format,
        fp8_use_ue8m0=fp8_use_ue8m0,
        descriptor=descriptor or TRITON_EXPERTS,
        expert_alignment=expert_alignment,
        grouped_rows=grouped_rows,
    )


def _model_infos(
    *,
    ffn_ranges: tuple[range, range] = (range(0, 4), range(4, 8)),
    attention_layers: list[int] = MOE_LAYERS,
    descriptors: tuple[dict, dict] = (TRITON_EXPERTS, TRITON_EXPERTS),
    alignments: tuple[int, int] = (1, 1),
    **spec_kwargs,
) -> list:
    infos = [
        local_model_info(
            MOE_LAYERS,
            _experts_spec(
                experts,
                descriptor=descriptor,
                expert_alignment=alignment,
                **spec_kwargs,
            ),
        )
        for experts, descriptor, alignment in zip(
            ffn_ranges, descriptors, alignments, strict=True
        )
    ]
    infos.append(local_model_info(attention_layers, None))
    return infos


@pytest.mark.parametrize(
    ("payload_format", "fp8_use_ue8m0"),
    [("bf16", False), ("fp8_block128_fp32", False), ("fp8_block128_fp32", True)],
    ids=["bf16", "fp8", "fp8-ue8m0"],
)
def test_model_check_accepts_placement_and_adopts_the_ffn_wire(
    payload_format, fp8_use_ue8m0
):
    """FFN ranks holding experts [0, 4) and [4, 8) of layers 1 and 3 pass the
    check, which returns the wire format and FP8 scale rounding their experts
    report.

    Why: every rank must send the wire the FFN's kernels take, and Attention
    must round FP8 scales as vLLM does on the FFN (DeepGEMM in E8M0 mode
    misreads scales that are not powers of two).
    """
    infos = _model_infos(payload_format=payload_format, fp8_use_ue8m0=fp8_use_ue8m0)

    agreed = validate_model_infos(infos, SMALL_LAYOUT)

    assert agreed == AgreedExperts(
        payload_format=payload_format,
        fp8_use_ue8m0=fp8_use_ue8m0,
        expert_alignment=1,
    )


def test_model_check_adopts_the_ffn_experts_group_alignment():
    """FFN experts that read grouped rows in place ask for DeepGEMM's M
    alignment; every rank adopts it.

    Why: the transport on both roles pads each expert's group to it, and the
    FFN's grouped GEMM reads the receive buffer as that layout.
    """
    infos = _model_infos(alignments=(128, 128))

    agreed = validate_model_infos(infos, SMALL_LAYOUT)

    assert agreed.expert_alignment == 128
    assert agreed.grouped_rows is True


def test_model_check_adopts_packed_grouped_rows():
    """FFN experts that read packed grouped rows (HummingGroupedExperts) keep
    expert_alignment=1 while requesting grouped_rows=True (do_expand=True)."""
    infos = _model_infos(alignments=(1, 1), grouped_rows=True)

    agreed = validate_model_infos(infos, SMALL_LAYOUT)

    assert agreed.expert_alignment == 1
    assert agreed.grouped_rows is True
    with pytest.raises(ValueError, match="grouped_rows=False"):
        ExpertsSpec(expert_ids={1: (0,)}, expert_alignment=128, grouped_rows=False)


def test_model_check_skips_when_no_rank_reports():
    """Ranks that report nothing (the connector harness) skip the check and
    send BF16 token-major."""
    assert validate_model_infos([None, None, None], SMALL_LAYOUT) == AgreedExperts()


@pytest.mark.parametrize(
    ("infos_kwargs", "message"),
    [
        ({"attention_layers": [1]}, "disagree on MoE layers"),
        (
            {"ffn_ranges": (range(0, 4), range(0, 4))},
            r"routes experts \[4, 8\) to it",
        ),
        (
            {"descriptors": (TRITON_EXPERTS, {"experts": "DeepGemmExperts"})},
            "FFN ranks run different experts",
        ),
        ({"alignments": (128, 1)}, "FFN ranks run different experts"),
    ],
    ids=["layers", "placement", "kernels", "alignment"],
)
def test_model_check_rejects_what_would_compute_wrong_rows(infos_kwargs, message):
    """Ranks running different MoE layers, an FFN rank holding experts DeepEP
    does not route to it, or FFN ranks running different kernels fail on
    every rank after loading.

    Why: each of these hangs the collectives or silently corrupts outputs.
    """
    with pytest.raises(RuntimeError, match=message):
        validate_model_infos(_model_infos(**infos_kwargs), SMALL_LAYOUT)


def test_model_check_requires_ffn_experts_once_anyone_reports():
    infos = _model_infos()
    infos[1] = None

    with pytest.raises(RuntimeError, match="FFN world rank 1 reported no local"):
        validate_model_infos(infos, SMALL_LAYOUT)


def test_attention_init_rejects_local_experts_before_communicating():
    """Passing experts on an Attention rank raises before any rendezvous.

    Why: a wiring bug must not leave the peers waiting in a collective.
    """
    connector = _connector("attention", 0, M2NTopology(ffn_size=1, attn_size=1))

    with pytest.raises(ValueError, match="only FFN ranks hold local experts"):
        connector.init_afd_connector(experts_spec=_experts_spec(range(4)))

    assert connector.bootstrap_group is None


@pytest.mark.parametrize(
    ("role", "role_rank", "hosts", "ffn_ranks_per_domain"),
    [
        ("attention", 2, "aaaaaa", 0),
        ("ffn", 1, "aaaaaa", 0),
        # Hosts of F0 F1 A0 A1 A2 A3: 2A1F,2A1F.
        ("ffn", 1, "ababab", 1),
        ("attention", 3, "ababab", 1),
    ],
)
def test_lanes_are_afdep_comm_buffers_with_the_role_counts(
    monkeypatch, role, role_rank, hosts, ffn_ranks_per_domain
):
    """The default transport is afdEP-comm's ``Lanes`` on the transport group,
    one lane per micro-batch, configured with the real expert count, both role
    sizes and the transport's ``ffn_ranks_per_domain``.

    Why: afdEP-comm adds DeepEP's empty Attention expert blocks itself, so it
    takes the real expert count; ``ffn_ranks_per_domain`` tells it where the
    FFN ranks sit; and the stand-in fails on any field the real ``Config``
    would refuse.
    """
    monkeypatch.setattr(afdep_comm_module, "Config", FakeConfig)
    monkeypatch.setattr(afdep_comm_module, "Lanes", FakeLanes)
    topology = M2NTopology(ffn_size=2, attn_size=4)
    connector = _connector(role, role_rank, topology, {"num_lanes": 2})
    connector.transport_group = SimpleNamespace()
    connector.transport = plan_transport_layout(
        [
            RankPlacement(*topology.role(rank), f"host:{host}")
            for rank, host in enumerate(hosts)
        ],
        ffn_size=topology.ffn_size,
    )
    connector.network_plan = SimpleNamespace(hybrid=True, rdma_traffic_class=0)
    connector.capacity_tokens_per_rank = 64

    transport = load_transport(connector.config.transport)
    lanes = transport.build_lanes(connector._lane_build_context())

    assert isinstance(lanes, FakeLanes)
    assert lanes.group is connector.transport_group
    assert len(lanes) == 2
    config = lanes.config.kwargs
    assert config["num_experts"] == connector.layout.num_experts
    assert (config["ffn_ranks"], config["attention_ranks"]) == (2, 4)
    assert config["ffn_ranks_per_domain"] == ffn_ranks_per_domain
    assert config["capacity_tokens_per_rank"] == 64
    # The FFN's experts read groups packed back to back.
    assert config["expert_alignment"] == 1
    # Token-major receive by default.
    assert config["do_expand"] is False
    assert config["payload"] == "bf16"
    assert config["allow_hybrid_mode"] is True


@pytest.mark.parametrize(
    ("expert_alignment", "grouped_rows", "do_expand"),
    [(1, False, False), (1, True, True), (128, True, True)],
    ids=["token-major", "packed-grouped", "aligned-grouped"],
)
def test_agreed_expert_alignment_selects_the_afdep_comm_receive(
    monkeypatch, expert_alignment, grouped_rows, do_expand
):
    """The agreed layout selects the receive: grouped rows (``do_expand``)
    when ``grouped_rows`` is set or alignment is above 1, token rows at 1.

    Why: every rank must pass the same layout to the collective dispatch.
    """
    monkeypatch.setattr(afdep_comm_module, "Config", FakeConfig)
    monkeypatch.setattr(afdep_comm_module, "Lanes", FakeLanes)
    topology = M2NTopology(ffn_size=2, attn_size=2)
    connector = _connector("ffn", 0, topology, {})
    connector.expert_alignment = expert_alignment
    connector._grouped_rows = grouped_rows
    connector.transport_group = SimpleNamespace()
    connector.transport = plan_transport_layout(
        [RankPlacement(*topology.role(rank), "host:a") for rank in range(4)],
        ffn_size=topology.ffn_size,
    )
    connector.network_plan = SimpleNamespace(hybrid=True, rdma_traffic_class=0)
    connector.capacity_tokens_per_rank = 64

    transport = load_transport(connector.config.transport)
    lanes = transport.build_lanes(connector._lane_build_context())

    assert lanes.config.kwargs["do_expand"] is do_expand
    assert lanes.config.kwargs["expert_alignment"] == expert_alignment


@pytest.mark.parametrize(
    ("role", "role_rank", "lane_role", "lane_index", "peer_error", "error_rank"),
    [
        ("ffn", 1, "ffn", 1, False, None),
        ("attention", 1, "attention", 0, False, None),
        ("ffn", 1, "ffn", 0, False, 1),
        ("ffn", 1, "attention", 0, False, 1),
        ("attention", 1, "attention", 0, True, 0),
    ],
)
def test_lane_roles_must_match_the_layout(
    monkeypatch, role, role_rank, lane_role, lane_index, peer_error, error_rank
):
    """A peer mismatch must stop warmup even when this rank agrees. Attention
    indices may differ in per-domain mode and are not compared.
    """
    connector = _connector(role, role_rank, M2NTopology(ffn_size=2, attn_size=2))
    connector.lanes = [SimpleNamespace(role=lane_role, role_rank=lane_index)]
    connector.bootstrap_group = object()

    def gather(errors, local_error, *, group):
        assert group is connector.bootstrap_group
        errors[connector.world_rank] = local_error
        if peer_error:
            errors[0] = "transport 'afdep' placed world rank 0 as attention 0"

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    if error_rank is None:
        connector._check_lane_roles()
    else:
        with pytest.raises(RuntimeError, match=f"placed world rank {error_rank}"):
            connector._check_lane_roles()


def test_attention_ops_take_the_stage_from_the_live_dbo_micro_batch(monkeypatch):
    """Under DBO the dispatch/combine op bodies use the calling micro-batch's
    id, not the ``stage_idx`` argument; outside DBO they use the argument.

    Why: torch.compile froze ``stage_idx=0`` into the graph both DBO
    micro-batch threads share, so micro-batch 1 dispatched "stage 0" again
    and raised, and every rank hung at the DeepEP barrier.
    """
    from afd_plugin.connectors.gpu.deepep_m2n import connector as connector_module

    class _RecordingConnector:
        def __init__(self):
            self.calls = []

        def dispatch_attention(self, hidden_states, topk_ids, topk_weights, stage):
            self.calls.append(("dispatch", stage))

        def combine_attention(self, ref_tensor, stage):
            self.calls.append(("combine", stage))
            return ref_tensor

    recorder = _RecordingConnector()
    connector_id = -1
    monkeypatch.setitem(connector_module._CONNECTORS, connector_id, recorder)
    tensor = torch.zeros(1)
    traced_stage_idx = 0

    monkeypatch.setattr(connector_module, "dbo_enabled", lambda: True)
    monkeypatch.setattr(connector_module, "dbo_current_ubatch_id", lambda: 1)
    connector_module._dispatch_op_impl(
        tensor, tensor, tensor, connector_id, traced_stage_idx
    )
    connector_module._combine_op_impl(tensor, connector_id, traced_stage_idx)

    monkeypatch.setattr(connector_module, "dbo_enabled", lambda: False)
    connector_module._dispatch_op_impl(tensor, tensor, tensor, connector_id, 1)

    assert recorder.calls == [("dispatch", 1), ("combine", 1), ("dispatch", 1)]


# ---------------------------------------------------------------------------
# Attention-side combine zeros: sized for the largest receive
# ---------------------------------------------------------------------------


class _LoggedEvent:
    """CPU stand-in for ``torch.cuda.Event``: logs where it was recorded."""

    _ids = itertools.count()

    def __init__(self, log: list) -> None:
        self._log = log
        self.name = f"ev{next(self._ids)}"

    def record(self, stream) -> None:
        self._log.append(("record", self.name, stream.name))


class _LoggedStream:
    def __init__(self, name: str, log: list) -> None:
        self.name = name
        self._log = log

    def wait_event(self, event) -> None:
        self._log.append(("wait_event", self.name, event.name))

    def wait_stream(self, other) -> None:
        self._log.append(("wait_stream", self.name, other.name))


COMBINE_SMS = 24


class _FFNLane:
    def __init__(self, index: int = 0, logical_domain=(1, 4)) -> None:
        self.comm_stream = f"comm{index}"
        self.logical_domain = logical_domain

    def worker_receive(self, *, bucket, read_host_counts):
        # afdEP-comm allocates the received rows on the caller's stream.
        rows = torch.empty((0, M2N_HIDDEN_SIZE))
        return SimpleNamespace(
            recv_x=rows,
            recv_scale=None,
            recv_topk_idx=torch.zeros((0, M2N_TOP_K), dtype=torch.int64),
            recv_topk_weights=torch.zeros((0, M2N_TOP_K)),
            recv_count_psum=torch.zeros(0, dtype=torch.int32),
            recv_counts_host=[],
            recv_token_count=torch.zeros(1, dtype=torch.int32),
            handle=SimpleNamespace(
                recv_shape=(0, M2N_HIDDEN_SIZE), num_sms=COMBINE_SMS
            ),
        )

    def worker_reply(self, rows, receipt):
        return None


def _logged_ffn_connector(monkeypatch, num_lanes: int, capturing: bool = False):
    """FFN connector whose streams and events log every record and wait, and
    every allocation (with the stream it is made under) and keep-alive."""
    from afd_plugin.connectors.gpu.deepep_m2n import connector as m2n

    log: list = []
    main = _LoggedStream("main", log)
    active: list[str] = []

    @contextlib.contextmanager
    def stream_context(stream):
        active.append(stream.name)
        try:
            yield
        finally:
            active.pop()

    real_empty = torch.empty

    def logged_empty(*args, **kwargs):
        log.append(("alloc", active[-1] if active else "main"))
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: main)
    monkeypatch.setattr(torch.cuda, "Event", lambda *a, **k: _LoggedEvent(log))
    monkeypatch.setattr(torch.cuda, "stream", stream_context)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(torch, "empty", logged_empty)
    monkeypatch.setattr(
        m2n,
        "_keep_alive_on",
        lambda stream, *tensors: log.append(("keep_alive", stream.name)),
    )

    connector = _connector("ffn", 0, M2NTopology(ffn_size=2, attn_size=2))
    connector.device = torch.device("cpu")
    connector._initialized = True
    connector.num_lanes = num_lanes
    connector.lanes = [_FFNLane(i) for i in range(num_lanes)]
    connector.lane_streams = (
        [_LoggedStream(f"lane{i}", log) for i in range(num_lanes)]
        if num_lanes > 1
        else []
    )
    connector.stage_plans = {
        lane: SimpleNamespace(bucket=8, do_cpu_sync=False, num_sms=0)
        for lane in range(num_lanes)
    }

    def experts(rows, out):
        log.append(("experts", "main", None))

    return connector, log, experts


def _ffn_dbo_step(connector, experts, num_layers: int, num_stages: int) -> None:
    """The routed FFN runner's order: deferred sends, then join lanes."""
    pending: dict[int, tuple] = {}
    for _layer in range(num_layers):
        for stage in range(num_stages):
            if stage in pending:
                connector.send_ffn_output(*pending.pop(stage))
            payload = connector.recv_attn_output(stage)
            out = connector.run_experts(payload, experts)
            pending[stage] = (out, payload.context)
    for stage in range(num_stages):
        connector.send_ffn_output(*pending.pop(stage))
    connector.synchronize_lanes()


def test_ffn_lane_combine_waits_only_for_its_own_experts(monkeypatch):
    """Under DBO each lane's combine waits on the event recorded right after
    that lane's experts, and no lane waits on the whole caller stream.

    Why: waiting on the whole stream also waited for the other micro-batch's
    experts, which serialized Attention and FFN compute (no DBO overlap).
    """
    connector, log, experts = _logged_ffn_connector(monkeypatch, num_lanes=2)

    _ffn_dbo_step(connector, experts, num_layers=3, num_stages=2)

    assert not [e for e in log if e[0] == "wait_stream"]
    # The event each experts launch is followed by on the caller stream.
    experts_events = []
    for i, entry in enumerate(log):
        if entry[0] == "experts":
            record = log[i + 1]
            assert record[0] == "record" and record[2] == "main"
            experts_events.append(record[1])
    # Experts run E0(L0) E1(L0) E0(L1) E1(L1) ...; combine C_s(L) waits E_s(L).
    lane_waits = {
        lane: [e[2] for e in log if e[0] == "wait_event" and e[1] == lane]
        for lane in ("lane0", "lane1")
    }
    step_fork = lane_waits["lane0"][0]
    assert lane_waits["lane1"][0] == step_fork
    assert lane_waits["lane0"][1:] == experts_events[0::2]
    assert lane_waits["lane1"][1:] == experts_events[1::2]
    # The step fork is recorded before any experts of the step.
    fork_at = log.index(("record", step_fork, "main"))
    assert fork_at < next(i for i, e in enumerate(log) if e[0] == "experts")


def test_ffn_lanes_join_each_step_once(monkeypatch):
    """Each lane joins the caller stream once per step; synchronize_lanes
    starts a new step (a new fork event).

    Why: the per-step join orders a lane after the previous step and, while
    capturing a CUDA graph, joins the lane to the capture.
    """
    connector, log, experts = _logged_ffn_connector(monkeypatch, num_lanes=2)

    _ffn_dbo_step(connector, experts, num_layers=1, num_stages=2)
    first = len(log)
    _ffn_dbo_step(connector, experts, num_layers=1, num_stages=2)

    def forks(entries):
        return [
            e
            for e in entries
            if e[0] == "wait_event"
            and e[1].startswith("lane")
            and e[2] not in experts_ids
        ]

    experts_ids = {log[i + 1][1] for i, e in enumerate(log) if e[0] == "experts"}
    first_forks, second_forks = forks(log[:first]), forks(log[first:])
    assert [e[1] for e in first_forks] == ["lane0", "lane1"]
    assert [e[1] for e in second_forks] == ["lane0", "lane1"]
    assert first_forks[0][2] != second_forks[0][2]


def test_ffn_rows_and_expert_output_stay_in_the_lane_pool(monkeypatch):
    """Under DBO every FFN allocation of a stage (its dispatch inputs and the
    expert output) is made on that stage's lane, and nothing is kept alive on
    the caller stream.

    Why: rows allocated on a lane and recorded on the caller stream (or an
    output allocated on the caller stream and recorded on the lane) cannot be
    reused within one CUDA-graph capture; every MoE layer's rows stayed
    allocated, and Qwen3-235B graph+DBO ran out of FFN memory at startup.
    """
    connector, log, experts = _logged_ffn_connector(monkeypatch, num_lanes=2)

    _ffn_dbo_step(connector, experts, num_layers=3, num_stages=2)

    assert {e[1] for e in log if e[0] == "keep_alive"} <= {"lane0", "lane1"}
    assert {e[1] for e in log if e[0] == "alloc"} == {"lane0", "lane1"}
    # The expert output is the last allocation before each experts launch.
    output_lanes = []
    for i, entry in enumerate(log):
        if entry[0] == "experts":
            output_lanes.append(next(e for e in reversed(log[:i]) if e[0] == "alloc"))
    assert [e[1] for e in output_lanes] == ["lane0", "lane1"] * 3


def test_single_lane_ffn_has_no_cross_stream_waits(monkeypatch):
    """One lane runs on the caller stream: no events, no waits.

    Why: the single-lane path must keep its zero fork/join cost.
    """
    connector, log, experts = _logged_ffn_connector(monkeypatch, num_lanes=1)

    _ffn_dbo_step(connector, experts, num_layers=2, num_stages=1)

    assert not [e for e in log if e[0] == "wait_stream"]
    assert not [e for e in log if e[0] == "wait_event" and e[1] != "main"]
    # One ready event per receive and one done event per send; no experts event.
    assert len([e for e in log if e[0] == "record"]) == 2 + 2


GROUPED_ROWS_ALIGNMENT = 4
GROUPED_ROWS_WEIGHTS = [0.5, 0.25, 7.0, 7.0, 1.0, 0.75, 0.125, 9.0]


class _GroupedRowsLane(_FFNLane):
    """Eight received rows grouped per slot, groups starting at multiples of
    four: slot 0 holds rows 0-1 (2-3 are alignment gap), slot 1 none, slot 2
    rows 4-6, and row 7 is receive-buffer tail."""

    def worker_receive(self, *, bucket, read_host_counts):
        return SimpleNamespace(
            recv_x=torch.randn(8, 4),
            recv_scale=None,
            recv_topk_idx=None,
            recv_topk_weights=torch.tensor(GROUPED_ROWS_WEIGHTS),
            recv_count_psum=torch.tensor([2, 4, 7], dtype=torch.int32),
            recv_counts_host=[],
            recv_token_count=torch.tensor([5], dtype=torch.int32),
            handle=SimpleNamespace(recv_shape=(8, 4)),
        )


def test_ffn_experts_see_aligned_fp8_groups_with_their_ends(monkeypatch):
    """Expert-major: the experts get the rows, scales and weights as received,
    the group ends and alignment, and no slot ids.

    Why: DeepGEMM's grouped GEMM reads this layout in place.
    """
    connector, _, _ = _logged_ffn_connector(monkeypatch, num_lanes=1)
    connector.expert_alignment = GROUPED_ROWS_ALIGNMENT
    connector.lanes = [_GroupedRowsLane()]
    seen = []
    payload = connector.recv_attn_output(0)

    out = connector.run_experts(payload, lambda rows, out: seen.append(rows))

    (rows,) = seen
    assert rows.x is payload.hidden_states
    assert rows.topk_ids is None and rows.top_k == 1
    assert rows.topk_weights.view(-1).tolist() == GROUPED_ROWS_WEIGHTS
    assert rows.expert_ends.tolist() == [2, 4, 7]
    assert rows.expert_input_alignment == GROUPED_ROWS_ALIGNMENT
    # Group ends bound the live rows; no token prefix sum.
    assert rows.psum_recv_per_rank is None
    assert tuple(out.shape) == (8, 4)


class _TokenRowsLane(_FFNLane):
    """Three token-major rows of top-2: token 0 hits slots 1 and 0, token 1
    only slot 2 (its other expert is on another rank), and the last row is
    padding."""

    token_count = torch.tensor([2], dtype=torch.int32)

    def worker_receive(self, *, bucket, read_host_counts):
        return SimpleNamespace(
            recv_x=torch.randn(3, 4),
            recv_scale=None,
            recv_topk_idx=torch.tensor([[1, 0], [-1, 2], [-1, -1]]),
            recv_topk_weights=torch.tensor([[0.5, 0.25], [0.75, 0.125], [7.0, 9.0]]),
            recv_count_psum=torch.zeros(3, dtype=torch.int32),
            recv_counts_host=[],
            recv_token_count=self.token_count,
            handle=SimpleNamespace(recv_shape=(3, 4)),
        )


def test_ffn_experts_see_token_rows_with_the_transport_ids_and_weights(monkeypatch):
    """Token-major: the experts get the rows, local expert ids and weights as
    the transport returned them; one output row per token goes back.

    Why: the ids and weights already are the experts' input; no per-layer
    rebuild.
    """
    connector, _, _ = _logged_ffn_connector(monkeypatch, num_lanes=1)
    lane = _TokenRowsLane()
    connector.lanes = [lane]
    seen = []
    payload = connector.recv_attn_output(0)
    received = lane.worker_receive(bucket=1, read_host_counts=False)

    out = connector.run_experts(payload, lambda rows, out: seen.append(rows))

    (rows,) = seen
    assert rows.x is payload.hidden_states
    assert rows.x_scale is None
    assert rows.topk_ids.tolist() == received.recv_topk_idx.tolist()
    assert rows.topk_weights.tolist() == received.recv_topk_weights.tolist()
    # vLLM's psum_recv_per_rank: its last element bounds the live rows.
    assert rows.psum_recv_per_rank is _TokenRowsLane.token_count
    assert tuple(out.shape) == (3, 4)


def test_ffn_token_major_receive_without_ids_fails(monkeypatch):
    """A token-major receive that returns no expert ids raises.

    Why: without ids the experts cannot tell which rows to run; running them
    as expert-major rows would silently return wrong outputs.
    """
    connector, _, _ = _logged_ffn_connector(monkeypatch, num_lanes=1)
    connector.lanes = [_GroupedRowsLane()]
    payload = connector.recv_attn_output(0)

    with pytest.raises(RuntimeError, match="no expert ids"):
        connector.run_experts(payload, lambda rows, out: None)


@pytest.mark.parametrize(
    ("expert_alignment", "grouped_rows"),
    [(1, False), (1, True), (128, True)],
    ids=["token", "packed-expert", "aligned-expert"],
)
def test_ffn_reports_the_largest_receive(expert_alignment, grouped_rows):
    """The receive bound: token-major, one row per token with top_k routes;
    expert-major, up to min(top_k, experts per rank) rows per token plus each
    group's padding, rounded up to the alignment.

    Why: the experts reserve their workspaces once for this bound.
    """
    topology = M2NTopology(ffn_size=2, attn_size=3)
    connector = _connector("ffn", 0, topology, {})
    connector._initialized = True
    connector.capacity_tokens_per_rank = 64
    connector.expert_alignment = expert_alignment
    connector._grouped_rows = grouped_rows
    experts_per_rank = M2N_NUM_EXPERTS // topology.ffn_size

    rows, top_k = connector.max_received_rows

    if not grouped_rows:
        assert (rows, top_k) == (3 * 64, M2N_TOP_K)
        return
    live = 3 * 64 * min(M2N_TOP_K, experts_per_rank)
    assert top_k == 1 and rows % expert_alignment == 0
    assert (
        live + (expert_alignment - 1) * experts_per_rank
        <= rows
        < live + expert_alignment * (experts_per_rank + 1)
    )


def test_ffn_takes_top_k_from_vllm_whatever_the_config_field():
    """The routes per token come from vLLM's model config, also when the HF
    config has no ``num_experts_per_tok``.

    Why: HF configs name the field differently (Gemma 4: ``top_k_experts``),
    and vLLM resolves every spelling.
    """
    topology = M2NTopology(ffn_size=2, attn_size=3)
    vllm_config = m2n_vllm_config(topology, "ffn", 0, {}, port=12345)
    del vllm_config.model_config.hf_text_config.num_experts_per_tok
    afd_config = afd_config_from_mapping(vllm_config.additional_config["afd"])
    connector = AFDConnectorFactory.create_connector(0, 0, vllm_config, afd_config)
    connector._initialized = True
    connector.capacity_tokens_per_rank = 64
    connector.expert_alignment = 1

    assert connector.max_received_rows == (3 * 64, M2N_TOP_K)


@pytest.mark.parametrize(
    ("configured", "num_lanes", "domain", "enabled"),
    [
        (True, 2, (1, 4), True),
        (False, 2, (1, 4), False),
        (True, 1, (1, 4), False),
        (True, 2, (2, 5), False),
    ],
    ids=["dbo-one-domain", "not-configured", "one-lane", "two-domains"],
)
def test_combine_sm_handoff_turns_on_only_for_dbo_in_one_nvlink_domain(
    monkeypatch, configured, num_lanes, domain, enabled
):
    """The option takes effect only with two lanes in one NVLink domain.

    Why: with one lane there is no other lane's expert pass to hand SMs to, and
    across NVLink domains afdEP-comm's FFN combine is not one kernel, so an edge
    from the last kernel would not mean the combine holds its SMs.
    """
    connector, _, _ = _logged_ffn_connector(monkeypatch, num_lanes=num_lanes)
    connector.config = DeepEPM2NConfig(combine_sm_handoff=configured)
    connector.num_lanes = num_lanes
    connector.lanes = [_FFNLane(i, domain) for i in range(num_lanes)]

    connector._init_combine_sm_handoff()

    assert connector.combine_sm_handoff is enabled


class _CountingFFNLane(_FFNLane):
    """FFN lane that records the token counts it is given."""

    def __init__(self, index: int = 0) -> None:
        super().__init__(index)
        self.counts: list[tuple[int, ...]] = []

    def use_token_counts(self, tokens_per_attention_rank):
        self.counts.append(tokens_per_attention_rank)


def test_connector_hands_token_counts_only_for_eager_stages(monkeypatch):
    """Purpose: the connector should give the lane per-rank token counts for
    eager stages, and none for CUDA-graph stages."""
    connector, _, _ = _logged_ffn_connector(monkeypatch, num_lanes=1)
    lane = _CountingFFNLane()
    connector.lanes = [lane]

    for graph_mode in (False, True):
        connector.stage_plans = {
            0: StagePlan(
                tokens_per_attn_rank=(3, 5),
                bucket=8,
                do_cpu_sync=False,
                graph_mode=graph_mode,
            )
        }
        connector.recv_attn_output(0)

    assert lane.counts == [(3, 5)]


class _FFNLaneWithoutCombineStream(_FFNLane):
    """A transport lane that does not expose its combine stream."""

    def __init__(self, index: int = 0, logical_domain=(1, 4)) -> None:
        self.logical_domain = logical_domain


def test_combine_sm_handoff_stays_off_for_a_transport_without_a_combine_stream(
    monkeypatch,
):
    """A transport whose lanes do not expose the combine's stream keeps the
    option off.

    Why: the handoff reads the combine kernel from that stream's capture tail;
    the transport protocol leaves it optional (``CombineStreamLane``), so only
    afdEP-comm-like lanes can support it.
    """
    connector, _, _ = _logged_ffn_connector(monkeypatch, num_lanes=2)
    connector.config = DeepEPM2NConfig(combine_sm_handoff=True)
    connector.lanes = [_FFNLaneWithoutCombineStream(i) for i in range(2)]

    connector._init_combine_sm_handoff()

    assert connector.combine_sm_handoff is False


def _handoff_ffn_connector(monkeypatch, *, capturing: bool, kernel_found: bool):
    """A two-lane FFN connector with the handoff on, whose capture-edge calls
    (device work) are logged; the combine kernel node is named after its
    lane's communication stream."""
    from afd_plugin.connectors.gpu.deepep_m2n import connector as m2n

    connector, log, experts = _logged_ffn_connector(monkeypatch, 2, capturing=capturing)
    connector.config = DeepEPM2NConfig(combine_sm_handoff=True)
    connector._init_combine_sm_handoff()

    def launched_kernel(stream, grid_x):
        assert grid_x == COMBINE_SMS
        return f"node-{stream}" if kernel_found else None

    monkeypatch.setattr(m2n.capture_edges, "launched_kernel", launched_kernel)
    monkeypatch.setattr(
        m2n.capture_edges,
        "gate_on_launch_started",
        lambda stream, node, gate: log.append(("edge", stream.name, node)),
    )
    return connector, log, experts


def _handoff_step(connector, experts, num_layers: int) -> None:
    """The routed runner's captured handoff order: D, E, C per lane."""
    for _layer in range(num_layers):
        for stage in range(2):
            payload = connector.recv_attn_output(stage)
            out = connector.run_experts(payload, experts)
            connector.send_ffn_output(out, payload.context)
    connector.synchronize_lanes()


def _edges_before_experts(log: list) -> list:
    """For each expert pass, the edge just before it (``None`` if none)."""
    edges = []
    for i, entry in enumerate(log):
        if entry[0] == "experts":
            before = [e for e in log[:i] if e[0] in ("edge", "experts")]
            edges.append(before[-1][2] if before and before[-1][0] == "edge" else None)
    return edges


def test_handoff_gates_each_expert_pass_on_the_other_lanes_combine(monkeypatch):
    """While capturing, every expert pass after the step's first starts after a
    launch-started edge from the other lane's preceding combine, on the
    caller's stream, after it has joined the pass's own rows.

    Why: the combine needs free SMs; without the edge the next expert pass
    fills every SM first and the combine waits for all of it.
    """
    connector, log, experts = _handoff_ffn_connector(
        monkeypatch, capturing=True, kernel_found=True
    )

    _handoff_step(connector, experts, num_layers=2)

    assert _edges_before_experts(log) == [
        None,
        "node-comm0",
        "node-comm1",
        "node-comm0",
    ]
    edges = [i for i, e in enumerate(log) if e[0] == "edge"]
    assert {log[i][1] for i in edges} == {"main"}
    assert all(log[i - 1][:2] == ("wait_event", "main") for i in edges)


@pytest.mark.parametrize(
    ("capturing", "kernel_found"),
    [(False, True), (True, False)],
    ids=["eager", "combine-not-one-kernel"],
)
def test_handoff_adds_no_edge_outside_capture_or_without_one_combine_kernel(
    monkeypatch, capturing, kernel_found
):
    """Eager steps, and a combine that is not one ``num_sms``-block kernel,
    leave the expert passes ungated.

    Why: eager steps have no graph to add an edge to, and an edge from another
    kernel would not mean the combine holds its SMs.
    """
    connector, log, experts = _handoff_ffn_connector(
        monkeypatch, capturing=capturing, kernel_found=kernel_found
    )

    _handoff_step(connector, experts, num_layers=2)

    assert not [e for e in log if e[0] == "edge"]


def test_handoff_does_not_carry_a_combine_into_the_next_step(monkeypatch):
    """The first expert pass of a step is never gated on the previous step's
    last combine.

    Why: each step is its own graph (or an eager step); a node of another
    capture cannot be a dependency.
    """
    connector, log, experts = _handoff_ffn_connector(
        monkeypatch, capturing=True, kernel_found=True
    )

    _handoff_step(connector, experts, num_layers=1)
    first = len(log)
    _handoff_step(connector, experts, num_layers=1)

    assert _edges_before_experts(log[first:]) == [None, "node-comm0"]


def test_keep_alive_records_stream_uses_while_capturing(monkeypatch):
    """Cross-stream uses are recorded also during CUDA graph capture.

    Why: skipping them let the allocator reuse a freed graph-pool block on the
    freeing stream while a DeepEP lane still read it on replay (a micro-batch's
    hidden states under its dispatch); Qwen3-235B graph+DBO died with an
    illegal instruction on the first concurrent requests.
    """
    from afd_plugin.connectors.gpu.deepep_m2n import connector as m2n

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    recorded = []

    class _Tensor:
        def record_stream(self, stream):
            recorded.append(stream)

    m2n._keep_alive_on("lane0", _Tensor(), None, _Tensor())

    assert recorded == ["lane0", "lane0"]


@pytest.mark.parametrize(
    "tokens,tp_size,capacity,ladder,graph,sync_min,bucket,sync",
    [
        ((17,), 2, 9, (9,), False, 0, 9, True),
        ((17, 4), 1, 64, (8, 16, 32, 64), True, 0, 32, False),
        ((16, 16), 1, 64, (8, 16, 32, 64), True, 0, 16, False),
        ((0, 0), 1, 64, (8, 16, 32, 64), True, 0, 8, False),
        ((17,), 1, 64, (8, 16), False, 0, 64, True),
        ((40,), 1, 64, (8, 16), False, 0, 64, True),
        ((64,), 1, 64, (8, 16), False, 0, 64, True),
        ((5,), 1, 64, (8, 16), False, 0, 8, True),
        ((20,), 1, 1024, (32, 128, 255), False, 256, 32, False),
        ((300,), 1, 1024, (32, 128, 255), False, 256, 1024, True),
    ],
)
def test_stage_plan_preserves_tp_slices_buckets_and_sync_policy(
    tokens, tp_size, capacity, ladder, graph, sync_min, bucket, sync
):
    plan = plan_stage(
        _dp(*tokens),
        attn_size=len(tokens) * tp_size,
        attn_tp_size=tp_size,
        capacity_tokens_per_rank=capacity,
        bucket_granularity=1,
        graph_mode=graph,
        bucket_ladder=ladder,
        cpu_sync_min_tokens=sync_min,
    )
    assert plan.bucket == bucket
    assert plan.do_cpu_sync is sync
    if tp_size == 2:
        assert plan.tokens_per_attn_rank == (9, 9)
    else:
        assert plan.tokens_per_attn_rank == tokens


def test_resolve_expert_hidden_size_prefers_moe_latent_size():
    """Latent-MoE models exchange moe_latent_size on the DeepEP M2N wire while
    standard MoE models keep hidden_size.

    Why: Mistral 5 projects 3072/5632 hidden states to 768/1536 latent vectors
    before routed experts, so sizing wire buffers to hidden_size would reject
    every latent dispatch tensor.
    """
    assert resolve_expert_hidden_size(SimpleNamespace(hidden_size=3072)) == 3072
    assert (
        resolve_expert_hidden_size(
            SimpleNamespace(hidden_size=3072, moe_latent_size=None)
        )
        == 3072
    )
    assert (
        resolve_expert_hidden_size(
            SimpleNamespace(hidden_size=3072, moe_latent_size=768)
        )
        == 768
    )


@pytest.mark.parametrize("lane_dtype", [torch.bfloat16, torch.float32])
def test_single_lane_attention_forks_and_joins_its_lane_stream(monkeypatch, lane_dtype):
    """Single-lane Attention dispatches on its dedicated lane stream and joins
    before copying the combined output onto the caller stream.

    Why: models that overlap remote routed experts with local Attention or
    shared compute without DBO (such as Mistral 5 Shortcut MoE) need dispatch
    and combine off the compute stream while still rejoining before each layer
    finishes for CUDA graph capture. The nccl transport collects fp32, which
    must reach the model in its own dtype.
    """
    log: list = []
    main = _LoggedStream("main", log)
    lane_stream = _LoggedStream("lane0", log)
    active: list[str] = []

    @contextlib.contextmanager
    def stream_context(stream):
        active.append(stream.name)
        try:
            yield
        finally:
            active.pop()

    class _AttnLane:
        topk_idx_dtype = torch.int64

        def source_dispatch(self, x, ids, weights, scale, *, bucket, read_host_counts):
            del ids, weights, scale, bucket, read_host_counts
            log.append(("dispatch", active[-1] if active else "main", tuple(x.shape)))

        def source_collect(self):
            log.append(("collect", active[-1] if active else "main"))
            return torch.ones((2, 4), dtype=lane_dtype)

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: main)
    monkeypatch.setattr(torch.cuda, "stream", stream_context)
    monkeypatch.setattr(
        connector_module,
        "_keep_alive_on",
        lambda stream, *tensors: log.append(("keep_alive", stream.name)),
    )

    connector = _connector("attention", 0, M2NTopology(ffn_size=2, attn_size=2))
    connector.device = torch.device("cpu")
    connector._initialized = True
    connector.num_lanes = 1
    connector.lanes = [_AttnLane()]
    connector.lane_streams = [lane_stream]
    connector.stage_plans = {0: SimpleNamespace(bucket=2, do_cpu_sync=False, num_sms=0)}

    assert connector.topk_idx_dtype is torch.int64

    x = torch.zeros((2, 4), dtype=torch.bfloat16)
    ids = torch.zeros((2, 2), dtype=torch.int64)
    weights = torch.ones((2, 2), dtype=torch.float32)
    ref = torch.zeros((2, 4), dtype=torch.bfloat16)

    connector.dispatch_attention(x, ids, weights, stage_idx=0)
    combined = connector.combine_attention(ref, stage_idx=0)

    assert log == [
        ("wait_stream", "lane0", "main"),
        ("dispatch", "lane0", (2, 4)),
        ("keep_alive", "lane0"),
        ("wait_stream", "lane0", "main"),
        ("collect", "lane0"),
        ("wait_stream", "main", "lane0"),
        ("keep_alive", "main"),
    ]
    assert torch.equal(combined, torch.ones((2, 4), dtype=torch.bfloat16))
    # Returned directly without copying into the caller's reference tensor.
    assert torch.equal(ref, torch.zeros((2, 4), dtype=torch.bfloat16))


def test_attention_dispatch_sm_handoff_gates_caller_during_capture(monkeypatch):
    """During capture, Attention gates subsequent caller compute on the
    cooperative dispatch kernel's launch-started port in both single-domain
    (0 hops) and multi-domain (1 hop back across the 1-block completion
    epilogue) deployments, while never gating on a 1-block epilogue.
    """
    from afd_plugin.connectors.gpu.deepep_m2n import connector as m2n

    log: list = []
    main = _LoggedStream("main", log)
    lane_stream = _LoggedStream("lane0", log)
    active: list[str] = []

    @contextlib.contextmanager
    def stream_context(stream):
        active.append(stream.name)
        try:
            yield
        finally:
            active.pop()

    class _AttnCommLane:
        topk_idx_dtype = torch.int64
        comm_stream = "comm0"

        def __init__(self, logical_domain=(1, 3)) -> None:
            self.logical_domain = logical_domain

        def source_dispatch(self, x, ids, weights, scale, *, bucket, read_host_counts):
            del ids, weights, scale, bucket, read_host_counts
            log.append(("dispatch", active[-1] if active else "main", tuple(x.shape)))

        def source_collect(self):
            log.append(("collect", active[-1] if active else "main"))
            return torch.ones((2, 4), dtype=torch.bfloat16)

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: main)
    monkeypatch.setattr(torch.cuda, "stream", stream_context)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(
        m2n,
        "_keep_alive_on",
        lambda stream, *tensors: log.append(("keep_alive", stream.name)),
    )
    monkeypatch.setattr(
        m2n.capture_edges,
        "launched_kernel",
        lambda stream, grid_x=None, *, min_grid_x=1, max_predecessor_hops=0: (
            f"node-{stream}-{grid_x}-min{min_grid_x}-hops{max_predecessor_hops}"
        ),
    )
    monkeypatch.setattr(
        m2n.capture_edges,
        "gate_on_launch_started",
        lambda stream, node, gate: log.append(("dispatch_edge", stream.name, node)),
    )

    connector = _connector("attention", 0, M2NTopology(ffn_size=2, attn_size=1))
    connector.device = torch.device("cpu")
    connector._initialized = True
    connector.num_lanes = 1
    connector.lanes = [_AttnCommLane(logical_domain=(1, 3))]
    connector.lane_streams = [lane_stream]
    connector.stage_plans = {0: SimpleNamespace(bucket=2, do_cpu_sync=False, num_sms=0)}
    connector.network_plan = SimpleNamespace(num_domains=1)
    connector._init_dispatch_sm_handoff()
    assert connector.dispatch_sm_handoff is True

    x = torch.zeros((2, 4), dtype=torch.bfloat16)
    ids = torch.zeros((2, 2), dtype=torch.int32)
    weights = torch.ones((2, 2), dtype=torch.float32)
    ref = torch.zeros((2, 4), dtype=torch.bfloat16)

    connector.dispatch_attention(x, ids, weights, stage_idx=0)
    combined = connector.combine_attention(ref, stage_idx=0)

    # Multi-domain (including hybrid=off where logical_domain is (1, world_size)):
    # walks 1 predecessor hop to skip afdEP-comm's 1-block completion kernel.
    connector.network_plan = SimpleNamespace(num_domains=2)
    connector.dispatch_attention(x, ids, weights, stage_idx=0)

    assert log == [
        ("wait_stream", "lane0", "main"),
        ("dispatch", "lane0", (2, 4)),
        ("keep_alive", "lane0"),
        ("dispatch_edge", "main", "node-comm0-None-min2-hops0"),
        ("wait_stream", "lane0", "main"),
        ("collect", "lane0"),
        ("wait_stream", "main", "lane0"),
        ("keep_alive", "main"),
        ("wait_stream", "lane0", "main"),
        ("dispatch", "lane0", (2, 4)),
        ("keep_alive", "lane0"),
        ("dispatch_edge", "main", "node-comm0-None-min2-hops1"),
    ]
    assert torch.equal(combined, torch.ones((2, 4), dtype=torch.bfloat16))


def test_capture_edges_launched_kernel_walks_past_single_block_completion(monkeypatch):
    """Multi-domain dispatch appends a 1-block completion kernel after the
    cooperative dispatch kernel; ``launched_kernel(..., min_grid_x=2,
    max_predecessor_hops=1)`` walks back to the cooperative kernel and rejects
    a lone 1-block tail when ``max_predecessor_hops=0``.
    """
    from afd_plugin.connectors.gpu.deepep_m2n import capture_edges

    grid_by_node = {"dispatch": 14, "completion": 1, "prep": 14}
    deps_by_node = {"completion": ["dispatch"], "dispatch": ["prep"]}
    monkeypatch.setattr(capture_edges, "capture_tail", lambda stream: ["completion"])
    monkeypatch.setattr(
        capture_edges, "kernel_grid_x", lambda node: grid_by_node.get(node)
    )
    monkeypatch.setattr(
        capture_edges, "node_dependencies", lambda node: deps_by_node.get(node, [])
    )

    assert (
        capture_edges.launched_kernel("comm0", min_grid_x=2, max_predecessor_hops=0)
        is None
    )
    assert (
        capture_edges.launched_kernel("comm0", min_grid_x=2, max_predecessor_hops=1)
        == "dispatch"
    )
    assert (
        capture_edges.launched_kernel(
            "comm0", grid_x=14, min_grid_x=2, max_predecessor_hops=1
        )
        == "dispatch"
    )
    assert (
        capture_edges.launched_kernel(
            "comm0", grid_x=16, min_grid_x=2, max_predecessor_hops=1
        )
        is None
    )


def test_num_sms_by_bucket_parsing_round_trip_and_resolution():
    """``num_sms_by_bucket`` normalizes string/int threshold keys, round-trips
    through ``to_mapping``, rejects invalid inputs and ``nixl_afd``, and picks
    the largest threshold ``<= bucket``.
    """
    cfg = DeepEPM2NConfig.from_mapping(
        {"num_sms": 14, "num_sms_by_bucket": {"48": 6, "12": 8}}
    )
    assert cfg.num_sms_by_bucket == ((12, 8), (48, 6))
    assert cfg.to_mapping()["num_sms_by_bucket"] == {"12": 8, "48": 6}
    assert DeepEPM2NConfig.from_mapping(cfg.to_mapping()) == cfg

    assert resolve_bucket_num_sms(6, cfg.num_sms, cfg.num_sms_by_bucket) == 14
    assert resolve_bucket_num_sms(12, cfg.num_sms, cfg.num_sms_by_bucket) == 8
    assert resolve_bucket_num_sms(32, cfg.num_sms, cfg.num_sms_by_bucket) == 8
    assert resolve_bucket_num_sms(48, cfg.num_sms, cfg.num_sms_by_bucket) == 6
    assert resolve_bucket_num_sms(128, cfg.num_sms, cfg.num_sms_by_bucket) == 6

    plan = plan_stage(
        AFDDPMetadata([48, 48]),
        attn_size=2,
        attn_tp_size=1,
        capacity_tokens_per_rank=128,
        bucket_granularity=1,
        graph_mode=True,
        bucket_ladder=(8, 16, 48, 64),
        default_num_sms=cfg.num_sms,
        num_sms_by_bucket=cfg.num_sms_by_bucket,
    )
    assert plan.bucket == 48
    assert plan.num_sms == 6

    for bad in (
        {"0": 6},
        {"-4": 6},
        {"16": -1},
        {"16": True},
        {"abc": 6},
    ):
        with pytest.raises(ValueError, match="num_sms_by_bucket"):
            DeepEPM2NConfig.from_mapping({"num_sms_by_bucket": bad})

    for traits in (NcclTransport.traits, NIXL_AFD_TRANSPORT_TRAITS):
        assert "num_sms_by_bucket" in ignored_options(cfg, traits)


def test_afdep_lane_routes_each_bucket_tier_to_its_own_buffer(monkeypatch):
    """When ``num_sms_by_bucket`` is configured, ``AfdepCommTransport`` builds
    one dedicated ``afdep.Lanes`` per reachable SM tier sized to that tier's
    max bucket, sets per-buffer comm streams, and routes dispatch/collect and
    ``comm_stream`` to the selected tier's buffer.
    """
    built_configs: list[dict[str, object]] = []
    seen_calls: list[tuple[int, int, str]] = []
    closed_sms: list[int] = []

    class _FakeBuffer:
        role = "attention"
        role_rank = 0
        topk_idx_dtype = torch.int64
        logical_domain = (2, 4)

        def __init__(self, sms: int) -> None:
            self.sms = sms
            self.comm_stream = f"comm-sms{sms}"

        def source_dispatch(self, x, ids, w, x_scale=None, *, bucket, read_host_counts):
            del x, ids, w, x_scale, read_host_counts
            seen_calls.append((bucket, self.sms, "dispatch"))

        def source_collect(self):
            seen_calls.append((0, self.sms, "collect"))
            return torch.zeros((1, 4), dtype=torch.bfloat16)

    class _TieredFakeLanes:
        def __init__(self, *, group, config, lanes):
            self.group = group
            self.config = config
            built_configs.append(dict(config.kwargs))
            self._sms = config.kwargs["num_sms"]
            self._items = [_FakeBuffer(self._sms) for _ in range(lanes)]

        def __len__(self):
            return len(self._items)

        def __getitem__(self, idx):
            return self._items[idx]

        def __iter__(self):
            return iter(self._items)

        def close(self):
            closed_sms.append(self._sms)

    monkeypatch.setattr(afdep_comm_module, "Config", FakeConfig)
    monkeypatch.setattr(afdep_comm_module, "Lanes", _TieredFakeLanes)
    topology = M2NTopology(ffn_size=2, attn_size=2)
    connector = _connector("attention", 0, topology, {"num_sms_by_bucket": {"16": 6}})
    connector.transport_group = SimpleNamespace()
    connector.transport = plan_transport_layout(
        [RankPlacement(*topology.role(rank), "host:a") for rank in range(4)],
        ffn_size=topology.ffn_size,
    )
    connector.network_plan = SimpleNamespace(hybrid=True, rdma_traffic_class=0)
    connector.capacity_tokens_per_rank = 64

    lanes = load_transport("afdep").build_lanes(connector._lane_build_context())
    assert [(c["num_sms"], c["capacity_tokens_per_rank"]) for c in built_configs] == [
        (0, 15),
        (6, 64),
    ]
    lane = lanes[0]
    x = torch.zeros((1, 4), dtype=torch.bfloat16)
    ids = torch.zeros((1, 2), dtype=torch.int64)
    w = torch.ones((1, 2), dtype=torch.float32)

    connector._select_lane_num_sms(lane, 0)
    assert lane.comm_stream == "comm-sms0"
    lane.source_dispatch(x, ids, w, None, bucket=8, read_host_counts=False)
    lane.source_collect()

    connector._select_lane_num_sms(lane, 6)
    assert lane.comm_stream == "comm-sms6"
    lane.source_dispatch(x, ids, w, None, bucket=32, read_host_counts=False)
    lane.source_collect()

    connector._select_lane_num_sms(lane, 0)
    assert lane.comm_stream == "comm-sms0"
    lane.source_dispatch(x, ids, w, None, bucket=8, read_host_counts=False)
    lane.source_collect()

    lanes.close()
    assert seen_calls == [
        (8, 0, "dispatch"),
        (0, 0, "collect"),
        (32, 6, "dispatch"),
        (0, 6, "collect"),
        (8, 0, "dispatch"),
        (0, 0, "collect"),
    ]
    assert closed_sms == [6, 0]
