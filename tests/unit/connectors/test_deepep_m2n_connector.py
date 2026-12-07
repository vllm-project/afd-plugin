# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU-only tests for ``DeepEPM2NAFDConnector``: config, layout, plans, handshake."""

from __future__ import annotations

import contextlib
import itertools
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from vllm.model_executor.layers.fused_moe.activation import (  # noqa: E402
    ApplyMoEActivationConfig,
)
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
    DeepEPM2NConfig,
    bucket_ladder,
    expert_weight_format,
    local_handshake_info,
    local_model_info,
    plan_stage,
    precompile_buckets,
    resolve_capacity_tokens_per_rank,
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
from afd_plugin.connectors.gpu.deepep_m2n.experts import (  # noqa: E402
    expert_row_ranges,
)
from afd_plugin.connectors.gpu.deepep_m2n.fp8_quant import (  # noqa: E402
    dequantize_fp8_block128,
)
from afd_plugin.connectors.gpu.deepep_m2n.layout import (  # noqa: E402
    DeepEPM2NLayout,
    RankPlacement,
    plan_transport_layout,
)
from afd_plugin.connectors.gpu.deepep_m2n.mxfp4_experts import (  # noqa: E402
    Mxfp4MarlinExpertWeights,
    marlin_mxfp4_expected_tensors,
)
from afd_plugin.connectors.gpu.deepep_m2n.network import (  # noqa: E402
    NetworkConfig,
    RankTopology,
)
from afd_plugin.connectors.gpu.deepep_m2n.transport import (  # noqa: E402
    load_transport,
)
from afd_plugin.connectors.metadata import (  # noqa: E402
    FFNLocalExperts,
    LocalExpertWeights,
)
from tests.unit.fakes.platform import cuda_like_platform  # noqa: E402
from tests.unit.fakes.vllm_config import (  # noqa: E402
    M2N_HIDDEN_SIZE,
    M2NTopology,
    m2n_vllm_config,
)
from tests.unit.fakes.weights import quantize_fp8_block128  # noqa: E402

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


def _ffn_deployment(layout: DeepEPM2NLayout, weight_format: str = "bf16") -> dict:
    """A valid FFN deployment: linear EP over the FFN ranks, idle all2all."""
    return {
        "expert_parallel": True,
        "ep_size": layout.ffn_size,
        "tensor_parallel_size": 1,
        "expert_placement_strategy": "linear",
        "eplb": False,
        "all2all_backend": "allgather_reducescatter",
        "weight_format": weight_format,
    }


def _handshake(
    layout: DeepEPM2NLayout,
    overrides: dict | None = None,
    hosts: str | None = None,
    attn_tp_size: int = 1,
    config: DeepEPM2NConfig | None = None,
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
            hidden_size=M2N_HIDDEN_SIZE,
            dtype=torch.bfloat16,
            num_experts=layout.num_experts,
            top_k=8,
            num_lanes=1,
            capacity_tokens_per_rank=None if is_ffn else 256,
            bucket_ladder=None if is_ffn else (8, 16, 64),
            attn_tp_size=None if is_ffn else attn_tp_size,
            compute_gate_on_attention=True,
            expert_alignment=128 if is_ffn else None,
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
    """An empty config gives DeepGEMM experts and a BF16 payload, and the config
    survives to_mapping/from_mapping unchanged.

    Why: defaults are what deployments get, and the handshake compares
    serialized configs.
    """
    config = DeepEPM2NConfig.from_mapping(None)

    assert config.transport == "afdep"
    assert config.expert_backend == "deepgemm"
    assert config.payload_format == "bf16"
    assert config.combine_sm_handoff is False
    assert DeepEPM2NConfig.from_mapping(config.to_mapping()) == config


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"bogus": 1}, "unknown DeepEPM2NAFDConnector options"),
        ({"transport": "nccl"}, "transport must be one of"),
        ({"expert_backend": "cutlass"}, "expert_backend"),
        ({"payload_format": "fp4"}, "payload_format"),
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


def test_config_accepts_fp8_payload_and_sync_threshold():
    """The FP8 payload format and ``cpu_sync_min_tokens`` parse as given.

    Why: the Phase 2 options must reach the connector intact.
    """
    config = DeepEPM2NConfig.from_mapping(
        {"payload_format": "fp8_block128_fp32", "cpu_sync_min_tokens": 512}
    )

    assert config.payload_format == "fp8_block128_fp32"
    assert config.cpu_sync_min_tokens == 512


def test_expert_num_sms_sizes_the_deepgemm_grid(monkeypatch):
    """``expert_num_sms`` defaults to all SMs and, when set, sizes DeepGEMM's
    persistent grid once, at expert construction; above the device's SM count
    it is rejected.

    Why: under DBO a grid that needs every SM straggles behind the other
    lane's waiting transport kernel.
    """
    from afd_plugin.connectors.gpu.deepep_m2n import experts as experts_module

    calls: list[int] = []
    monkeypatch.setattr(
        experts_module.deepgemm, "set_contiguous_m_alignment", lambda a: None
    )
    monkeypatch.setattr(experts_module.deepgemm, "set_num_sms", calls.append)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(multi_processor_count=132),
    )

    assert DeepEPM2NConfig.from_mapping({}).expert_num_sms == 0
    experts_module.DeepEPM2NExperts("deepgemm", 128)
    assert calls == []
    experts_module.DeepEPM2NExperts("deepgemm", 128, 130)
    assert calls == [130]
    with pytest.raises(ValueError, match="exceeds the device"):
        experts_module.DeepEPM2NExperts("deepgemm", 128, 134)


def _experts_on(monkeypatch, capability: int):
    """A DeepGEMM executor on a fake device of compute capability ``capability``.x,
    with requant and scale packing recorded instead of run."""
    from afd_plugin.connectors.gpu.deepep_m2n import experts as experts_module

    calls: list[str] = []
    monkeypatch.setattr(
        experts_module.deepgemm, "set_contiguous_m_alignment", lambda a: None
    )
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device=None: (capability, 0)
    )
    monkeypatch.setattr(
        experts_module,
        "requant_weight_ue8m0_inplace",
        lambda w, s, block: calls.append(f"requant{tuple(w.shape)}"),
    )

    def pack_weight_scales(scale, n, k):
        calls.append(f"pack{(n, k)}")
        return scale.int()

    monkeypatch.setattr(
        experts_module.deepgemm, "pack_weight_scales", pack_weight_scales
    )
    return experts_module.DeepEPM2NExperts("deepgemm", 128), calls


def _fp8_weights():
    from afd_plugin.connectors.metadata import FP8_DTYPE, LocalExpertWeights

    return LocalExpertWeights(
        w13=torch.zeros(2, 256, 128, dtype=FP8_DTYPE),
        w2=torch.zeros(2, 128, 128, dtype=FP8_DTYPE),
        w13_scale=torch.ones(2, 2, 1),
        w2_scale=torch.ones(2, 1, 1),
    )


def test_sm100_fp8_weights_are_requantized_and_packed_once(monkeypatch):
    """On SM100+ DeepGEMM, FP8 expert weights get power-of-two scales, packed once.

    Why: DeepGEMM's SM100 FP8 kernels read packed UE8M0 scales; vLLM's fp32
    block scales made them assert on the first FFN step.
    """
    executor, calls = _experts_on(monkeypatch, 10)
    weights = _fp8_weights()

    executor.prepare_weights(weights)
    executor.prepare_weights(weights)

    assert executor.use_ue8m0
    assert calls == [
        "requant(2, 256, 128)",
        "requant(2, 128, 128)",
        "pack(256, 128)",
        "pack(128, 128)",
    ]


def test_sm90_and_bf16_weights_are_left_as_loaded(monkeypatch):
    """SM90 keeps the validated fp32-scale path; BF16 weights need nothing.

    Why: requantizing to power-of-two scales costs FP8 precision.
    """
    from afd_plugin.connectors.metadata import LocalExpertWeights

    executor, calls = _experts_on(monkeypatch, 9)
    executor.prepare_weights(_fp8_weights())
    assert not executor.use_ue8m0

    executor, calls = _experts_on(monkeypatch, 10)
    executor.prepare_weights(
        LocalExpertWeights(w13=torch.zeros(2, 256, 128), w2=torch.zeros(2, 128, 128))
    )
    assert calls == []


def test_sm100_fp8_weights_are_not_prepared_during_capture(monkeypatch):
    """Preparing (an in-place requant) inside a CUDA-graph capture is refused.

    Why: the connector prepares at init; a first use inside a capture means the
    weights bypassed it.
    """
    executor, calls = _experts_on(monkeypatch, 10)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    with pytest.raises(RuntimeError, match="before CUDA-graph capture"):
        executor.prepare_weights(_fp8_weights())
    assert calls == []


UPSTREAM_DG = "deep_gemm"
VLLM_DG = "vllm.third_party.deep_gemm"


@pytest.mark.parametrize(
    ("missing_name", "expected"),
    [
        # An upstream deep_gemm is importable too; the bundled copy still wins.
        (None, VLLM_DG),
        # vLLM builds without DeepGEMM have no vllm.third_party package at all.
        ("vllm.third_party", "bundled with vLLM"),
        # The bundled copy is present but cannot load its own dependency.
        ("deep_gemm_cpp", "deep_gemm_cpp"),
    ],
    ids=["vllm-copy-over-upstream", "not-bundled", "broken-bundled-copy"],
)
def test_deepgemm_uses_only_the_copy_bundled_with_vllm(
    monkeypatch, missing_name, expected
):
    """The connector loads ``vllm.third_party.deep_gemm`` and never an upstream
    ``deep_gemm``. Without the bundled copy the error points to the
    ``fused_experts`` backend; any other import failure surfaces unchanged.

    Why: the experts must run the DeepGEMM the pinned vLLM ships, whatever else
    is installed, and a broken install must not be reported as a missing one.
    """
    from afd_plugin.connectors.gpu.deepep_m2n import deepgemm as deepgemm_module

    natives = {
        package: SimpleNamespace(source=package) for package in (UPSTREAM_DG, VLLM_DG)
    }

    def import_module(name: str):
        if missing_name is not None:
            raise ModuleNotFoundError(
                f"No module named {missing_name!r}", name=missing_name
            )
        return natives[name.removesuffix("._C")]

    monkeypatch.setattr(
        deepgemm_module, "importlib", SimpleNamespace(import_module=import_module)
    )
    deepgemm_module.load_deepgemm.cache_clear()
    try:
        if missing_name is None:
            assert deepgemm_module.load_deepgemm().source == expected
        else:
            with pytest.raises(ModuleNotFoundError, match=expected) as raised:
                deepgemm_module.load_deepgemm()
            assert ("fused_experts" in str(raised.value)) == (
                missing_name == "vllm.third_party"
            )
    finally:
        deepgemm_module.load_deepgemm.cache_clear()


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


def test_fp8_block128_dequantization_recovers_weights():
    """Production dequantization recovers block-FP8 test weights within 5%."""
    w = torch.randn(2, 256, 384)

    w_q, scale = quantize_fp8_block128(w)

    assert w_q.dtype == torch.float8_e4m3fn
    assert scale.shape == (2, 2, 3)
    error = (dequantize_fp8_block128(w_q, scale) - w).norm() / w.norm()
    assert error < 5e-2


def test_expert_weights_require_matching_fp8_scales():
    """FP8 weights with scales are FP8, BF16 weights without scales are not,
    and FP8 weights without scales are rejected.

    Why: a half-configured FP8 layer must fail loudly, not compute garbage.
    """
    w13, w2 = torch.zeros(1, 256, 128), torch.zeros(1, 128, 128)
    w13_q, w13_s = quantize_fp8_block128(w13)
    w2_q, w2_s = quantize_fp8_block128(w2)

    assert LocalExpertWeights(w13_q, w2_q, w13_s, w2_s).is_fp8
    assert not LocalExpertWeights(w13, w2).is_fp8
    with pytest.raises(ValueError, match="block scales"):
        LocalExpertWeights(w13_q, w2_q)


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
        connector.expert_alignment = DEEPGEMM_ALIGNMENT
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
        _handshake(layout, attn_tp_size=tp_size), layout, NetworkConfig()
    )

    assert (
        result.attn_tp_size,
        result.capacity_tokens_per_rank,
        result.bucket_ladder,
    ) == (tp_size, 256, (8, 16, 64))

    assert result.expert_alignment == 128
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
        validate_handshake(_handshake(layout, overrides), layout, NetworkConfig())


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({(3, "hidden_size"): 4096}, "disagree on hidden_size"),
        ({(2, "transport"): "other"}, "disagree on transport"),
        ({(0, "payload_format"): "fp8"}, "disagree on payload_format"),
        ({(1, "expert_alignment"): 64}, "expert_alignment"),
        ({(0, "role"): "attention"}, "expected 'ffn'"),
        ({(2, "sm"): [8, 0]}, "SM90 or newer"),
        # Protocol 1 ranks may still build a gloo control group.
        ({(1, "protocol"): "deepep_m2n/1"}, "disagree on protocol"),
    ],
)
def test_handshake_rejects_mismatches(overrides, message):
    """One rank's record differs (hidden size, transport, payload format,
    expert alignment, role order, a pre-Hopper GPU, or the handshake
    protocol): the handshake raises.

    Why: disagreeing ranks would corrupt data or hang; fail before buffers.
    """
    layout = DeepEPM2NLayout(ffn_size=2, attn_size=2, num_experts=128)

    with pytest.raises(RuntimeError, match=message):
        validate_handshake(_handshake(layout, overrides), layout, NetworkConfig())


def test_handshake_plans_gin_across_nvlink_domains():
    """Ranks on hosts ``aabb`` (role-split pods) give a plan of 2 domains of 2
    ranks with GIN, and keep the role world as the transport order.

    Why: the handshake must hand the network plan the right domains, and the
    role-split layouts that run today must take the unchanged transport.
    """
    layout = DeepEPM2NLayout(ffn_size=2, attn_size=2, num_experts=128)

    result = validate_handshake(
        _handshake(layout, hosts="aabb"), layout, NetworkConfig()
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
        _handshake(layout, hosts="abab"), layout, NetworkConfig()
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
        validate_handshake(_handshake(layout, hosts=hosts), layout, NetworkConfig())


def test_handshake_rejects_mismatched_network_config():
    """One rank with a different ``network`` config fails the handshake.

    Why: every rank must derive the same network plan (GIN and hybrid mode).
    """
    layout = DeepEPM2NLayout(ffn_size=1, attn_size=1, num_experts=128)
    infos = _handshake(layout)
    infos[1]["network"] = "something else"

    with pytest.raises(RuntimeError, match="disagree on network"):
        validate_handshake(infos, layout, NetworkConfig())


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


def test_expert_row_ranges_follow_alignment():
    """Per-expert row ranges from the prefix sum: contiguous with alignment 1,
    each group starting on a multiple of 128 with alignment 128.

    Why: every receive check reads DeepEP's padded per-expert layout.
    """
    psum = torch.tensor([3, 128 + 5, 256])

    assert expert_row_ranges(psum, 1) == [(0, 3), (3, 133), (133, 256)]
    assert expert_row_ranges(psum, 128) == [(0, 3), (128, 133), (256, 256)]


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


def test_close_cancels_the_control_receive_but_not_the_lanes_group(monkeypatch):
    """``close()`` aborts the control group once, never the bootstrap group
    the lanes use, and later receives raise the cancellation error.

    Why: the FFN worker joins its metadata-receive thread before the native
    worker shutdown; a receive nobody can cancel blocks that shutdown. The
    GPU test ``test_close_cancels_a_blocked_control_receive`` checks the real
    groups.
    """
    aborted = []

    def abort(group):
        if group in aborted:
            raise ValueError("group already unregistered")
        aborted.append(group)

    monkeypatch.setattr(connector_module, "_abort_process_group", abort)
    connector = _connector("ffn", 0, M2NTopology(ffn_size=1, attn_size=1))
    control, bootstrap = SimpleNamespace(), SimpleNamespace()
    connector.group, connector.bootstrap_group = control, bootstrap

    connector.control_plane.close()
    connector.close()
    connector.close()

    assert aborted == [control]
    with pytest.raises(AFDControlPlaneClosedError):
        connector.control_plane.recv_dp_metadata_list()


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
        connector_module, "_abort_process_group", lambda group: events.append("control")
    )
    monkeypatch.setattr(
        connector_module.dist,
        "destroy_process_group",
        lambda group: events.append("transport"),
    )
    connector = _connector("ffn", 0, M2NTopology(ffn_size=2, attn_size=2))
    connector.group = SimpleNamespace()
    connector.bootstrap_group = SimpleNamespace()
    connector.transport_group = SimpleNamespace()
    connector.lanes = OpenLanes()

    connector.close()
    connector.close()

    assert events == ["control", "lanes", "transport"]


@pytest.mark.parametrize(
    ("closes_first", "error", "expected"),
    [
        (True, ValueError("group is not initialized"), AFDControlPlaneClosedError),
        (True, RuntimeError("NCCL communicator aborted"), AFDControlPlaneClosedError),
        (False, RuntimeError("NCCL transport failure"), RuntimeError),
    ],
)
def test_receive_failure_is_a_cancellation_only_after_a_local_close(
    monkeypatch, closes_first, error, expected
):
    """A receive that fails because this rank closed its control plane
    raises the cancellation error; any other failure propagates unchanged.

    Why: the FFN worker stops quietly only on a cancellation it requested;
    the abort surfaces as an error that depends on where the receive was.
    """
    monkeypatch.setattr(connector_module, "_abort_process_group", lambda group: None)
    connector = _connector("ffn", 0, M2NTopology(ffn_size=1, attn_size=1))
    connector.group = SimpleNamespace()

    def failing_receive(**kwargs):
        if closes_first:
            connector.control_plane.close()
        raise error

    monkeypatch.setattr(connector_module, "recv_control_payload", failing_receive)

    with pytest.raises(expected) as caught:
        connector.control_plane.recv_dp_metadata_list()

    if closes_first:
        assert caught.value.__cause__ is error
    else:
        assert caught.value is error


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


def test_expert_weight_format_names_what_vllm_loads():
    """BF16 checkpoints, block-128 FP8 checkpoints, and anything else.

    Why: the handshake compares this with the payload format before loading.
    """
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config

    block_fp8 = Fp8Config(
        is_checkpoint_fp8_serialized=True, weight_block_size=[FP8_BLOCK, FP8_BLOCK]
    )
    per_tensor_fp8 = Fp8Config(is_checkpoint_fp8_serialized=True)

    assert expert_weight_format(None) == "bf16"
    assert expert_weight_format(block_fp8) == "fp8_block128"
    assert expert_weight_format(per_tensor_fp8) == "unsupported (fp8)"


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("expert_parallel", False),
        ("ep_size", 4),
        ("tensor_parallel_size", 2),
        ("expert_placement_strategy", "round_robin"),
        ("eplb", True),
        ("all2all_backend", "deepep_low_latency"),
        ("weight_format", "fp8_block128"),
    ],
)
def test_handshake_rejects_ffn_deployments_that_misplace_experts(key, value):
    """An FFN rank whose vLLM deployment would hold other experts, run
    vLLM's own all-to-all, or load weights in another format fails the
    handshake on every rank.

    Why: rows would reach the wrong experts with no error later.
    """
    layout = DeepEPM2NLayout(ffn_size=2, attn_size=2, num_experts=128)
    infos = _handshake(layout)
    infos[1]["ffn_deployment"] = {**infos[1]["ffn_deployment"], key: value}

    with pytest.raises(
        RuntimeError, match=f"FFN world rank 1 is deployed with .*{key}"
    ):
        validate_handshake(infos, layout, NetworkConfig())


def test_handshake_accepts_fp8_block_weights_for_fp8_payload():
    layout = DeepEPM2NLayout(ffn_size=2, attn_size=2, num_experts=128)
    infos = _handshake(
        layout,
        {(rank, "payload_format"): "fp8_block128_fp32" for rank in range(4)},
    )
    for rank in range(layout.ffn_size):
        infos[rank]["ffn_deployment"] = _ffn_deployment(layout, "fp8_block128")

    validate_handshake(infos, layout, NetworkConfig())


@pytest.mark.parametrize(
    "payload_format, weight_formats, error",
    [
        ("bf16", ("mxfp4_marlin_w4a16", "mxfp4_marlin_w4a16"), None),
        (
            "fp8_block128_fp32",
            ("mxfp4_marlin_w4a16", "mxfp4_marlin_w4a16"),
            "is deployed with .*weight_format",
        ),
        ("bf16", ("mxfp4_marlin_w4a16", "bf16"), "disagree on the expert weight"),
    ],
    ids=["bf16-payload", "fp8-payload", "mixed-formats"],
)
def test_handshake_feeds_mxfp4_marlin_experts_only_bf16_rows(
    payload_format, weight_formats, error
):
    """MXFP4 experts (W4A16 Marlin) take BF16 rows; an FP8 payload or FFN
    ranks loading different formats fail the handshake on every rank.

    Why: Marlin W4A16 has no FP8 row input, and a mixed F would compute some
    tokens with other numerics.
    """
    layout = DeepEPM2NLayout(ffn_size=2, attn_size=2, num_experts=128)
    infos = _handshake(
        layout, {(rank, "payload_format"): payload_format for rank in range(4)}
    )
    for rank, weight_format in enumerate(weight_formats):
        infos[rank]["ffn_deployment"] = _ffn_deployment(layout, weight_format)

    if error is None:
        validate_handshake(infos, layout, NetworkConfig())
        return
    with pytest.raises(RuntimeError, match=error):
        validate_handshake(infos, layout, NetworkConfig())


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
        validate_handshake(mixed, layout, NetworkConfig())
    with pytest.raises(RuntimeError, match="compute_gate_on_attention=true"):
        validate_handshake(neither, layout, NetworkConfig())


def _local_experts(
    expert_ids: range, *, fp8: bool = False, w2_scale_blocks: int | None = None
) -> FFNLocalExperts:
    num_experts = len(expert_ids)
    w13_shape = (num_experts, 2 * SMALL_INTERMEDIATE, SMALL_HIDDEN)
    w2_shape = (num_experts, SMALL_HIDDEN, SMALL_INTERMEDIATE)
    if fp8:
        weights = LocalExpertWeights(
            w13=torch.zeros(w13_shape, dtype=torch.float8_e4m3fn),
            w2=torch.zeros(w2_shape, dtype=torch.float8_e4m3fn),
            w13_scale=torch.ones(
                num_experts,
                2 * SMALL_INTERMEDIATE // FP8_BLOCK,
                SMALL_HIDDEN // FP8_BLOCK,
            ),
            w2_scale=torch.ones(
                num_experts,
                SMALL_HIDDEN // FP8_BLOCK,
                w2_scale_blocks or SMALL_INTERMEDIATE // FP8_BLOCK,
            ),
        )
    else:
        weights = LocalExpertWeights(
            w13=torch.zeros(w13_shape, dtype=torch.bfloat16),
            w2=torch.zeros(w2_shape, dtype=torch.bfloat16),
        )
    return FFNLocalExperts(expert_ids=tuple(expert_ids), weights=weights)


def _model_infos(
    *,
    ffn_ranges: tuple[range, range] = (range(0, 4), range(4, 8)),
    attention_layers: list[int] = MOE_LAYERS,
    fp8: bool = False,
    w2_scale_blocks: int | None = None,
) -> list:
    infos = [
        local_model_info(
            MOE_LAYERS,
            {
                layer: _local_experts(experts, fp8=fp8, w2_scale_blocks=w2_scale_blocks)
                for layer in MOE_LAYERS
            },
        )
        for experts in ffn_ranges
    ]
    infos.append(local_model_info(attention_layers, None))
    return infos


def test_model_check_accepts_matching_layers_and_expert_placement():
    """Two FFN ranks hold experts [0, 4) and [4, 8) of layers 1 and 3, and
    Attention dispatches the same layers: the check passes, BF16 and FP8.

    Why: this is the deployment DeepEP M2N routes for.
    """
    validate_model_infos(
        _model_infos(), SMALL_LAYOUT, hidden_size=SMALL_HIDDEN, payload_format="bf16"
    )
    validate_model_infos(
        _model_infos(fp8=True),
        SMALL_LAYOUT,
        hidden_size=SMALL_HIDDEN,
        payload_format="fp8_block128_fp32",
    )


def test_model_check_skips_when_no_rank_reports():
    """Ranks that report nothing (the connector harness) skip the check."""
    validate_model_infos(
        [None, None, None],
        SMALL_LAYOUT,
        hidden_size=SMALL_HIDDEN,
        payload_format="bf16",
    )


@pytest.mark.parametrize(
    ("infos_kwargs", "payload_format", "message"),
    [
        ({"attention_layers": [1]}, "bf16", "disagree on MoE layers"),
        (
            {"ffn_ranges": (range(0, 4), range(0, 4))},
            "bf16",
            r"routes experts \[4, 8\) to it",
        ),
        ({}, "fp8_block128_fp32", "do not match payload_format"),
        ({"fp8": True, "w2_scale_blocks": 2}, "fp8_block128_fp32", "w2_scale"),
    ],
    ids=["layers", "placement", "format", "scale-shape"],
)
def test_model_check_rejects_what_would_compute_wrong_rows(
    infos_kwargs, payload_format, message
):
    """Ranks running different MoE layers, an FFN rank holding experts DeepEP
    does not route to it, weights in another format, or scales of the wrong
    shape fail on every rank after loading.

    Why: each of these hangs the collectives or silently corrupts outputs.
    """
    with pytest.raises(RuntimeError, match=message):
        validate_model_infos(
            _model_infos(**infos_kwargs),
            SMALL_LAYOUT,
            hidden_size=SMALL_HIDDEN,
            payload_format=payload_format,
        )


def _mxfp4_local_experts(
    expert_ids: range, *, w2_scale_shape: list[int] | None = None
) -> FFNLocalExperts:
    """MXFP4 experts with the shapes vLLM's Marlin repack leaves (no data)."""
    expected = marlin_mxfp4_expected_tensors(
        len(expert_ids), SMALL_HIDDEN, SMALL_INTERMEDIATE
    )
    shapes = {name: spec[1] for name, spec in expected.items()}
    if w2_scale_shape is not None:
        shapes["w2_scale"] = w2_scale_shape

    def e8m0(shape):
        return torch.zeros(shape, dtype=torch.uint8).view(torch.float8_e8m0fnu)

    weights = Mxfp4MarlinExpertWeights(
        w13=torch.zeros(shapes["w13"], dtype=torch.int32),
        w2=torch.zeros(shapes["w2"], dtype=torch.int32),
        w13_scale=e8m0(shapes["w13_scale"]),
        w2_scale=e8m0(shapes["w2_scale"]),
        quant_type_id=0,
        activation_config=ApplyMoEActivationConfig(clamp_limit=10.0),
    )
    return FFNLocalExperts(expert_ids=tuple(expert_ids), weights=weights)


def _mxfp4_model_infos(**kwargs) -> list:
    infos = [
        local_model_info(
            MOE_LAYERS,
            {layer: _mxfp4_local_experts(experts, **kwargs) for layer in MOE_LAYERS},
        )
        for experts in (range(0, 4), range(4, 8))
    ]
    infos.append(local_model_info(MOE_LAYERS, None))
    return infos


@pytest.mark.parametrize(
    "infos_kwargs, payload_format, message",
    [
        ({}, "bf16", None),
        ({}, "fp8_block128_fp32", "do not match payload_format"),
        ({"w2_scale_shape": [4, 2, SMALL_HIDDEN]}, "bf16", "w2_scale"),
    ],
    ids=["accepted", "fp8-payload", "scale-shape"],
)
def test_model_check_reads_mxfp4_marlin_expert_shapes(
    infos_kwargs, payload_format, message
):
    """MXFP4 experts are checked against the Marlin repack's shapes and fed
    only BF16 rows; a wrong scale shape fails after loading.

    Why: Marlin-packed tensors keep their expert dimension but not the
    FusedMoE shapes, so the BF16/FP8 rules would reject a valid deployment
    and miss a wrong one.
    """
    infos = _mxfp4_model_infos(**infos_kwargs)
    if message is None:
        validate_model_infos(
            infos, SMALL_LAYOUT, hidden_size=SMALL_HIDDEN, payload_format=payload_format
        )
        return
    with pytest.raises(RuntimeError, match=message):
        validate_model_infos(
            infos, SMALL_LAYOUT, hidden_size=SMALL_HIDDEN, payload_format=payload_format
        )


def test_model_check_requires_ffn_experts_once_anyone_reports():
    infos = _model_infos()
    infos[1] = None

    with pytest.raises(RuntimeError, match="FFN world rank 1 reported no local"):
        validate_model_infos(
            infos, SMALL_LAYOUT, hidden_size=SMALL_HIDDEN, payload_format="bf16"
        )


def test_attention_init_rejects_local_experts_before_communicating():
    """Passing experts on an Attention rank raises before any rendezvous.

    Why: a wiring bug must not leave the peers waiting in a collective.
    """
    connector = _connector("attention", 0, M2NTopology(ffn_size=1, attn_size=1))

    with pytest.raises(ValueError, match="only FFN ranks hold local experts"):
        connector.init_afd_connector(local_experts={})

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
    connector.expert_alignment = DEEPGEMM_ALIGNMENT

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
    assert config["expert_alignment"] == DEEPGEMM_ALIGNMENT
    assert config["payload"] == "bf16"
    assert config["allow_hybrid_mode"] is True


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

        def combine_attention(self, out, stage):
            self.calls.append(("combine", stage))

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

DEEPGEMM_ALIGNMENT = 128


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
            recv_topk_weights=torch.zeros(0),
            recv_count_psum=torch.zeros(0, dtype=torch.int32),
            recv_counts_host=[],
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
        lane: SimpleNamespace(bucket=8, do_cpu_sync=False) for lane in range(num_lanes)
    }

    def experts(x, scale, weights, psum, local, out=None):
        log.append(("experts", "main", None))
        return out

    connector.experts = experts
    return connector, log


def _ffn_dbo_step(connector, num_layers: int, num_stages: int) -> None:
    """The routed FFN runner's order: deferred sends, then join lanes."""
    pending: dict[int, tuple] = {}
    for _layer in range(num_layers):
        for stage in range(num_stages):
            if stage in pending:
                connector.send_ffn_output(*pending.pop(stage))
            payload = connector.recv_attn_output(stage)
            out = connector.run_experts(payload, None)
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
    connector, log = _logged_ffn_connector(monkeypatch, num_lanes=2)

    _ffn_dbo_step(connector, num_layers=3, num_stages=2)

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
    connector, log = _logged_ffn_connector(monkeypatch, num_lanes=2)

    _ffn_dbo_step(connector, num_layers=1, num_stages=2)
    first = len(log)
    _ffn_dbo_step(connector, num_layers=1, num_stages=2)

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
    connector, log = _logged_ffn_connector(monkeypatch, num_lanes=2)

    _ffn_dbo_step(connector, num_layers=3, num_stages=2)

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
    connector, log = _logged_ffn_connector(monkeypatch, num_lanes=1)

    _ffn_dbo_step(connector, num_layers=2, num_stages=1)

    assert not [e for e in log if e[0] == "wait_stream"]
    assert not [e for e in log if e[0] == "wait_event" and e[1] != "main"]
    # One ready event per receive and one done event per send; no experts event.
    assert len([e for e in log if e[0] == "record"]) == 2 + 2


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
    connector, _ = _logged_ffn_connector(monkeypatch, num_lanes=num_lanes)
    connector.config = DeepEPM2NConfig(combine_sm_handoff=configured)
    connector.num_lanes = num_lanes
    connector.lanes = [_FFNLane(i, domain) for i in range(num_lanes)]

    connector._init_combine_sm_handoff()

    assert connector.combine_sm_handoff is enabled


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
    connector, _ = _logged_ffn_connector(monkeypatch, num_lanes=2)
    connector.config = DeepEPM2NConfig(combine_sm_handoff=True)
    connector.lanes = [_FFNLaneWithoutCombineStream(i) for i in range(2)]

    connector._init_combine_sm_handoff()

    assert connector.combine_sm_handoff is False


def _handoff_ffn_connector(monkeypatch, *, capturing: bool, kernel_found: bool):
    """A two-lane FFN connector with the handoff on, whose capture-edge calls
    (device work) are logged; the combine kernel node is named after its
    lane's communication stream."""
    from afd_plugin.connectors.gpu.deepep_m2n import connector as m2n

    connector, log = _logged_ffn_connector(monkeypatch, 2, capturing=capturing)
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
    return connector, log


def _handoff_step(connector, num_layers: int) -> None:
    """The routed runner's captured handoff order: D, E, C per lane."""
    for _layer in range(num_layers):
        for stage in range(2):
            payload = connector.recv_attn_output(stage)
            out = connector.run_experts(payload, None)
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
    connector, log = _handoff_ffn_connector(
        monkeypatch, capturing=True, kernel_found=True
    )

    _handoff_step(connector, num_layers=2)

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
    connector, log = _handoff_ffn_connector(
        monkeypatch, capturing=capturing, kernel_found=kernel_found
    )

    _handoff_step(connector, num_layers=2)

    assert not [e for e in log if e[0] == "edge"]


def test_handoff_does_not_carry_a_combine_into_the_next_step(monkeypatch):
    """The first expert pass of a step is never gated on the previous step's
    last combine.

    Why: each step is its own graph (or an eager step); a node of another
    capture cannot be a dependency.
    """
    connector, log = _handoff_ffn_connector(
        monkeypatch, capturing=True, kernel_found=True
    )

    _handoff_step(connector, num_layers=1)
    first = len(log)
    _handoff_step(connector, num_layers=1)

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
