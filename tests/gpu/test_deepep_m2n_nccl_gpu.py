# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""GPU tests for ``DeepEPM2NAFDConnector`` on the NCCL transport.

The scenarios and checks of ``test_deepep_m2n_gpu.py`` (``deepep_m2n_harness``)
with ``transport: nccl``: FFN ranks check the received rows exactly and the
experts output against fp32 math, Attention ranks the combined output against
a dense MoE reference, in eager mode, with two lanes, under
``torch.compile`` and after CUDA-graph replay. The NCCL transport needs no
DeepEP, so these run on SM80 or newer (FP8 payloads on SM89 or newer, such as
L4) and on any interconnect; one test forces NCCL's shared-memory and socket
paths on the same host.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from afd_plugin.connectors.gpu.deepep_m2n.nccl import (  # noqa: E402
    NCCL_MIN_COMPUTE_CAPABILITY,
)
from tests.gpu.deepep_m2n_harness import (  # noqa: E402
    BF16_PAYLOAD,
    DEEP_GEMM_EXPERTS,
    FP8_PAYLOAD,
    TRITON_EXPERTS,
    Case,
    available_gpus,
    close_cancels_receive_scenario,
    compile_scenario,
    correctness_scenario,
    dbo_pipeline_scenario,
    graph_scenario,
    hot_cases,
    lane_cases,
    run_ranks,
    standard_cases,
)
from tests.unit.fakes.vllm_config import M2NTopology  # noqa: E402

pytestmark = pytest.mark.gpu

NCCL = {"transport": "nccl"}
CAPACITY = 256
BF16 = BF16_PAYLOAD
FP8 = FP8_PAYLOAD
# FP8 e4m3 activations and the block-FP8 Triton experts need Ada or newer.
FP8_MIN_COMPUTE_CAPABILITY = (8, 9)
GRAPH_BUCKETS = [1, 8, 64, CAPACITY]
GRAPH_REPLAYS = 3
GRAPH_LAYERS = 3
# GPU sleep that dwarfs a combine (~5 ms on H100).
DBO_SLEEP_CYCLES = 10_000_000
CLOSE_BLOCK_S = 1.0
CLOSE_JOIN_S = 5.0
# Environments that make NCCL take another path between ranks of one host:
# shared memory through the host, or TCP sockets through the host's NIC, as
# between hosts without NVLink, PCIe peer access or RDMA.
NCCL_PATHS = {
    "shm": {"NCCL_P2P_DISABLE": "1"},
    "socket": {
        "NCCL_P2P_DISABLE": "1",
        "NCCL_SHM_DISABLE": "1",
        "NCCL_IB_DISABLE": "1",
    },
}


def _skip_unless_supported(
    topology: M2NTopology, payload_format: str, experts: str
) -> None:
    if available_gpus() < topology.world_size:
        pytest.skip(f"needs {topology.world_size} GPUs")
    capability = torch.cuda.get_device_capability()
    if capability < NCCL_MIN_COMPUTE_CAPABILITY:
        pytest.skip("the NCCL transport needs SM80+")
    if payload_format == FP8 and capability < FP8_MIN_COMPUTE_CAPABILITY:
        pytest.skip("FP8 payloads need SM89+")
    if experts != TRITON_EXPERTS:
        from vllm.utils.deep_gemm import is_deep_gemm_supported

        if not is_deep_gemm_supported():
            pytest.skip("vLLM's DeepGEMM experts are not supported here")


def _run(
    topology: M2NTopology,
    tmp_path,
    *,
    extra_config: dict[str, Any] | None = None,
    scenario: Callable[..., dict[str, Any]] = correctness_scenario,
    scenario_args: dict[str, Any] | None = None,
    experts: str = TRITON_EXPERTS,
    payload_format: str = BF16,
) -> None:
    """Run ``scenario`` on every rank over NCCL; every rank must pass."""
    _skip_unless_supported(topology, payload_format, experts)
    if scenario_args is None:
        scenario_args = {
            "cases": _cases(standard_cases(topology.attn_dp_size, CAPACITY))
        }
    results = run_ranks(
        topology,
        scenario,
        scenario_args,
        {"capacity_tokens_per_rank": CAPACITY, **NCCL, **(extra_config or {})},
        tmp_path,
        experts=experts,
        payload_format=payload_format,
    )
    failures = [
        f"rank {r.world_rank} ({r.role}):\n{r.error}" for r in results if not r.ok
    ]
    assert not failures, "\n".join(failures)
    for result in results:
        print(f"rank {result.world_rank} {result.role}: {result.metrics}")


def _cases(cases: list[Case]) -> list[dict[str, Any]]:
    return [asdict(case) for case in cases]


@pytest.mark.parametrize(
    ("ffn_size", "attn_size", "payload_format", "experts"),
    [
        (1, 1, BF16, TRITON_EXPERTS),
        (2, 2, BF16, TRITON_EXPERTS),
        (2, 2, FP8, TRITON_EXPERTS),
        (1, 3, FP8, TRITON_EXPERTS),
        (2, 2, FP8, DEEP_GEMM_EXPERTS),
    ],
    ids=[
        "1F1A-bf16",
        "2F2A-bf16",
        "2F2A-fp8",
        "1F3A-fp8",
        "2F2A-fp8-deepgemm-token-major",
    ],
)
def test_transport_and_vllm_experts(
    ffn_size, attn_size, payload_format, experts, tmp_path
):
    """Standard cases (even, uneven, decode, empty, mixed; eager stages sized
    by their tokens, graph-mode stages by the bucket) through dispatch, vLLM's
    experts and combine. DeepGEMM experts, which would read rows grouped per
    expert, get token rows over NCCL and permute them themselves.

    Why: the core claim, on the smallest deployment a 2-GPU host runs and on
    the shapes the DeepEP tests use; and the transport must not hand
    DeepGEMM a grouped layout it cannot deliver.
    """
    _run(
        M2NTopology(ffn_size, attn_size),
        tmp_path,
        experts=experts,
        payload_format=payload_format,
    )


@pytest.mark.parametrize("path", sorted(NCCL_PATHS))
def test_transport_over_shared_memory_and_sockets(path, monkeypatch, tmp_path):
    """The standard 2F2A cases with NCCL forced onto shared memory, then onto
    TCP sockets.

    Why: the transport exists for deployments without NVLink or RDMA between
    the roles; one host can exercise those paths only with them forced.
    """
    for name, value in NCCL_PATHS[path].items():
        monkeypatch.setenv(name, value)
    _run(M2NTopology(2, 2), tmp_path)


def test_attention_tp_peers_dispatch_disjoint_slices(tmp_path):
    """Attention TP2 (one DP rank of two TP peers) with 2 FFN ranks and two
    lanes: each TP peer sends its padded slice, and every token's routes reach
    the FFN once.

    Why: TP peers hold the same tokens; the eager token counts are per TP
    slice, and a doubled or lost slice would corrupt the output silently.
    """
    topology = M2NTopology(2, 2, attn_tp_size=2)
    cases = standard_cases(topology.attn_dp_size, CAPACITY) + lane_cases(
        topology.attn_dp_size, CAPACITY
    )
    _run(
        topology,
        tmp_path,
        extra_config={"num_lanes": 2},
        scenario_args={"cases": _cases(cases)},
        payload_format=FP8,
    )


def test_hot_ffn_rank_routing(tmp_path):
    """Every top-k choice on FFN rank 0's experts: rank 1 receives every
    token with only ``-1`` ids and must reply zeros.

    Why: Attention adds every FFN rank's reply; a rank with no route for a
    token must not add anything to it.
    """
    _run(
        M2NTopology(2, 2),
        tmp_path,
        scenario_args={"cases": _cases(hot_cases(2, CAPACITY))},
    )


@pytest.mark.parametrize("payload_format", [BF16, FP8], ids=["bf16", "fp8"])
def test_two_lanes_dbo_order(payload_format, tmp_path):
    """Two lanes with different token counts (including an empty lane);
    Attention dispatches both lanes, then combines both.

    Why: each lane has its own communicator; the lanes' transfers must not
    match each other's messages.
    """
    _run(
        M2NTopology(2, 2),
        tmp_path,
        extra_config={"num_lanes": 2},
        scenario_args={"cases": _cases(lane_cases(2, CAPACITY))},
        payload_format=payload_format,
    )


def test_dbo_pipeline_eager_lanes_do_not_wait_for_each_other(tmp_path):
    """Four MoE layers in vLLM's DBO order with the FFN's deferred sends and
    every E0 stretched by a GPU sleep; C1(L-1) must finish before E0(L).

    Why: DBO overlaps nothing if one lane's NCCL transfers wait for the other
    lane's experts.
    """
    _run(
        M2NTopology(2, 2),
        tmp_path,
        extra_config={"num_lanes": 2},
        scenario=dbo_pipeline_scenario,
        scenario_args={
            "num_layers": 4,
            "tokens": 64,
            "steps": 2,
            "sleep_cycles": DBO_SLEEP_CYCLES,
        },
    )


def test_dbo_graph_capture_reuses_sent_rows(tmp_path):
    """vLLM's DBO order captured in one graph per side and replayed with
    fresh inputs, then steps of 2 and 8 layers whose FFN drops each layer's
    rows once sent: every replay is checked, and the FFN capture's memory
    must not grow with the layer count.

    Why: the NCCL transfers of both lanes are captured; a buffer the
    allocator reused too early, or one kept per layer, shows up only here.
    """
    _run(
        M2NTopology(2, 2),
        tmp_path,
        extra_config={"num_lanes": 2},
        scenario=dbo_pipeline_scenario,
        scenario_args={
            "num_layers": 2,
            "tokens": 64,
            "graph": True,
            "replays": 2,
            "growth_layers": (2, 8),
            "stretch_cycles": DBO_SLEEP_CYCLES // 10,
        },
    )


@pytest.mark.parametrize(
    ("num_lanes", "payload_format", "hot"),
    [(1, BF16, False), (2, FP8, False), (1, FP8, True)],
    ids=["1lane-bf16", "2lanes-fp8", "1lane-fp8-hot"],
)
def test_cuda_graph_capture_and_replay(num_lanes, payload_format, hot, tmp_path):
    """One graph per bucket (1, 8, 64, 256) of several MoE layers, replayed
    3 times with fresh inputs; every layer checked after each replay.

    Why: decode runs from replays; NCCL transfer sizes and buffer addresses
    are fixed at capture, so a bucket-sized block that changed with the
    tokens, or a buffer reused across layers, shows up only here.
    """
    _run(
        M2NTopology(2, 2),
        tmp_path,
        extra_config={"num_lanes": num_lanes},
        scenario=graph_scenario,
        scenario_args={
            "buckets": GRAPH_BUCKETS,
            "replays": GRAPH_REPLAYS,
            "num_layers": GRAPH_LAYERS,
            "hot_ffn_rank": hot,
        },
        payload_format=payload_format,
    )


def test_torch_compile_attention_side(tmp_path):
    """Attention's send and receive inside ``torch.compile(fullgraph=True)``
    for 64, 1 and 17/22 tokens per rank.

    Why: vLLM compiles the Attention model; the custom ops must keep the
    NCCL lane calls intact.
    """
    cases = [
        Case("even64", (64, 64)),
        Case("decode1", (1, 1)),
        Case("mixed", (17, 22)),
    ]
    _run(
        M2NTopology(2, 2),
        tmp_path,
        scenario=compile_scenario,
        scenario_args={"cases": _cases(cases)},
    )


def test_close_cancels_a_blocked_control_receive(tmp_path):
    """Closing the control plane stops an FFN receive blocked on the idle
    control group and leaves the bootstrap group usable; the NCCL lanes then
    close cleanly.

    Why: the FFN worker's shutdown joins its receive thread for 5 s, and the
    lanes' NCCL ids travelled over the bootstrap group: the abort must reach
    only the control group.
    """
    topology = M2NTopology(2, 2)
    _skip_unless_supported(topology, BF16, TRITON_EXPERTS)
    results = run_ranks(
        topology,
        close_cancels_receive_scenario,
        {"tokens": 8, "block_s": CLOSE_BLOCK_S, "join_s": CLOSE_JOIN_S},
        {"capacity_tokens_per_rank": CAPACITY, **NCCL},
        tmp_path,
    )

    for result in results:
        assert result.ok, f"rank {result.world_rank}: {result.error}"
    for ffn in (r.metrics for r in results if r.role == "ffn"):
        assert ffn["receive"] == "cancelled", ffn
        assert not ffn["alive"], ffn
        assert ffn["stopped_s"] < CLOSE_JOIN_S, ffn
