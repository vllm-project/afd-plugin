# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""GPU tests for ``DeepEPM2NAFDConnector``: N->M transport and expert compute.

Each test spawns one process per AFD rank on one node (FFN ranks first). FFN
ranks check the received rows exactly (per-expert counts, then every row and
top-k weight matched bit-exactly) and the MoE FFN output (vLLM's Triton or
DeepGEMM experts kernel, run through ``FFNRoutedExperts``) against an fp32
reference; Attention ranks check the combined output against a dense MoE
reference. The receive layout follows the experts kernel: expert-major for
DeepGEMM's grouped GEMM, token-major otherwise. The same checks run in eager mode, with
two lanes (DBO order), under ``torch.compile`` and after CUDA-graph replay.

Each case is one step: one control payload, then several MoE layers under the
plan it sets, as the runtime does.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from tests.gpu.deepep_m2n_harness import (  # noqa: E402
    BF16_PAYLOAD,
    CLOSE_FAILED,
    DEEP_GEMM_EXPERTS,
    DEEP_GEMM_TOKEN_EXPERTS,
    FP8_PAYLOAD,
    NO_RESULT,
    TRITON_EXPERTS,
    Case,
    RankResult,
    available_gpus,
    close_cancels_receive_scenario,
    compile_scenario,
    correctness_scenario,
    dbo_pipeline_scenario,
    graph_scenario,
    hot_cases,
    lane_cases,
    peer_exit_scenario,
    rel_err,
    run_ranks,
    standard_cases,
    update_worst_error,
)
from tests.unit.fakes.vllm_config import M2NTopology  # noqa: E402

pytestmark = pytest.mark.gpu

CAPACITY = 256
BF16 = BF16_PAYLOAD
FP8 = FP8_PAYLOAD
PAYLOADS = [BF16, FP8]
GRAPH_BUCKETS = [1, 8, 64, CAPACITY]
GRAPH_REPLAYS = 3
# Layers per captured graph: several dispatch/combine pairs per graph, as in
# a decode graph that holds a whole step.
GRAPH_LAYERS = 3
# DeepEP timeouts for the peer-exit test, and the wall-clock budget for the
# whole run (spawn, init, the failing layer, teardown).
PEER_EXIT_TIMEOUT_S = 10
PEER_EXIT_BUDGET_S = 300
# How long the FFN receive waits before close(), and the time close() has to
# stop it: the FFN worker's shutdown joins its receive thread for 5 s.
CLOSE_BLOCK_S = 1.0
CLOSE_JOIN_S = 5.0


def _skip_without_gpus(topology: M2NTopology, experts: str = TRITON_EXPERTS) -> None:
    if available_gpus() < topology.world_size:
        pytest.skip(f"needs {topology.world_size} GPUs")
    if torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("DeepEP M2N needs SM90+")
    if experts != TRITON_EXPERTS:
        from vllm.utils.deep_gemm import is_deep_gemm_supported

        if not is_deep_gemm_supported():
            pytest.skip("vLLM's DeepGEMM experts are not supported here")


def _run(
    topology: M2NTopology,
    extra_config: dict,
    tmp_path,
    scenario: Callable[..., dict[str, Any]] = correctness_scenario,
    scenario_args: dict[str, Any] | None = None,
    experts: str = TRITON_EXPERTS,
    payload_format: str = BF16,
) -> None:
    """``payload_format`` picks the experts' weights; the wire follows."""
    _skip_without_gpus(topology, experts)
    if scenario_args is None:
        scenario_args = {
            "cases": _cases(standard_cases(topology.attn_dp_size, CAPACITY))
        }
    results = run_ranks(
        topology,
        scenario,
        scenario_args,
        {"capacity_tokens_per_rank": CAPACITY, **extra_config},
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


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")], ids=["nan", "inf"])
def test_non_finite_output_fails_the_numerical_checks(bad_value):
    """An all-NaN or infinite output fails, even after a finite worst error.

    Why: ``max`` ignores NaN, so without this check a broken expert or
    combine output would keep the previous worst error and pass the suite.
    """
    expected = torch.ones(2, 4)
    worst = update_worst_error(0.0, "combine_rel_err", 1e-3)

    with pytest.raises(AssertionError, match="combine_rel_err=.* is not finite"):
        update_worst_error(
            worst,
            "combine_rel_err",
            rel_err(torch.full_like(expected, bad_value), expected),
        )


@pytest.mark.parametrize(
    ("ffn_size", "attn_size", "payload_format", "experts"),
    [
        (2, 2, BF16, TRITON_EXPERTS),
        (2, 2, FP8, TRITON_EXPERTS),
        (1, 3, FP8, TRITON_EXPERTS),
        (2, 2, FP8, DEEP_GEMM_EXPERTS),
        (2, 2, FP8, DEEP_GEMM_TOKEN_EXPERTS),
    ],
    ids=[
        "2F2A-bf16",
        "2F2A-fp8",
        "1F3A-fp8",
        "2F2A-fp8-deepgemm-expert-major",
        "2F2A-fp8-deepgemm-token-major",
    ],
)
def test_transport_and_vllm_experts(
    ffn_size, attn_size, payload_format, experts, tmp_path
):
    """Standard cases (even, uneven, decode, empty, mixed; with and without
    host sync) through dispatch, vLLM's experts and combine.

    Why: the core claim. Pairwise coverage: both formats on 2F2A, FP8 on 1F3A,
    and DeepGEMM on 2F2A FP8 in both receive layouts; each new topology or
    format costs a cold DeepEP JIT compile.
    """
    _run(
        M2NTopology(ffn_size, attn_size),
        {},
        tmp_path,
        experts=experts,
        payload_format=payload_format,
    )


def test_attention_tp_peers_dispatch_disjoint_slices(tmp_path):
    """With Attention TP2 (2F, one DP rank of two TP peers), each TP peer
    dispatches its padded slice of the DP rank's tokens (padding rows with
    expert id -1): the FFN receives every token's routes exactly once and
    each slice combines to the dense MoE reference. Covers single-lane and
    two-lane steps, including decode batches smaller than the TP size.

    Why: TP peers hold the same tokens; dispatching all of them from every
    peer would run each token's experts TP times, and a lost or doubled slice
    would silently corrupt the output. The per-DP-rank split over TP peers
    (several DP ranks, empty DP ranks) is CPU logic covered by
    ``test_tokens_per_attention_rank_splits_each_dp_rank_over_its_tp_peers``.
    """
    topology = M2NTopology(2, 2, attn_tp_size=2)
    cases = standard_cases(topology.attn_dp_size, CAPACITY) + lane_cases(
        topology.attn_dp_size, CAPACITY
    )
    _run(
        topology,
        {"num_lanes": 2},
        tmp_path,
        scenario_args={"cases": _cases(cases)},
        payload_format=FP8,
    )


@pytest.mark.parametrize("payload_format", PAYLOADS, ids=["bf16", "fp8"])
def test_hot_ffn_rank_routing(payload_format, tmp_path):
    """Standard cases with every top-k choice on FFN rank 0's experts: rank 0
    receives every token ``top_k`` times, rank 1 receives nothing.

    Why: real routing is skewed; this is the worst-case receive size the
    buffers and the no-sync path must handle.
    """
    _run(
        M2NTopology(2, 2),
        {},
        tmp_path,
        scenario_args={"cases": _cases(hot_cases(2, CAPACITY))},
        payload_format=payload_format,
    )


@pytest.mark.parametrize(
    ("ffn_size", "attn_size", "payload_format"),
    [(2, 2, BF16), (2, 2, FP8), (1, 3, FP8)],
    ids=["2F2A-bf16", "2F2A-fp8", "1F3A-fp8"],
)
def test_two_lanes_dbo_order(ffn_size, attn_size, payload_format, tmp_path):
    """Two lanes with different token counts per lane (including an empty
    lane); Attention dispatches both lanes, then combines both.

    Why: DBO keeps two micro-batches in flight; they must not corrupt each other.
    """
    topology = M2NTopology(ffn_size, attn_size)
    _run(
        topology,
        {"num_lanes": 2},
        tmp_path,
        scenario_args={"cases": _cases(lane_cases(attn_size, CAPACITY))},
        payload_format=payload_format,
    )


# GPU sleep long enough (~5 ms on H100) to dwarf a combine.
DBO_SLEEP_CYCLES = 10_000_000


@pytest.mark.parametrize("payload_format", PAYLOADS, ids=["bf16", "fp8"])
def test_dbo_pipeline_eager_lanes_do_not_wait_for_each_other(payload_format, tmp_path):
    """Four MoE layers in vLLM's DBO order with the FFN's deferred sends; every
    E0 on the FFN is stretched by a GPU sleep, and C1(L-1) must still finish
    before the stretched E0(L).

    Why: a lane's combine that waited for the other lane's experts serialized
    Attention and FFN compute, so DBO overlapped nothing.
    """
    _run(
        M2NTopology(2, 2),
        {"num_lanes": 2},
        tmp_path,
        scenario=dbo_pipeline_scenario,
        scenario_args={
            "num_layers": 4,
            "tokens": 64,
            "steps": 2,
            "sleep_cycles": DBO_SLEEP_CYCLES,
        },
        payload_format=payload_format,
    )


@pytest.mark.parametrize("handoff", [False, True], ids=["dbo-order", "handoff"])
@pytest.mark.parametrize("payload_format", PAYLOADS, ids=["bf16", "fp8"])
def test_dbo_graph_capture_reuses_sent_rows(payload_format, handoff, tmp_path):
    """vLLM's DBO order captured in one graph per side and replayed with
    fresh inputs, every layer checked on both sides after each replay; then
    steps of 2 and 8 MoE layers captured with an FFN that drops each layer's
    rows once sent (as the routed runner does), every experts launch
    stretched: Attention's outputs are checked after each replay, and the
    memory the FFN's capture reserves must not grow with the layer count.

    Why: the per-lane waits become graph edges; a lane that never joined the
    capture or a missing edge would corrupt rows only in replays. And rows
    kept alive across streams during capture were never reused within it, so
    every layer's rows stayed allocated and Qwen3-235B graph+DBO (94 MoE
    layers) ran out of FFN memory at startup. Reusing them early must still
    not let a lane overwrite rows the experts read.

    ``handoff``: the same with ``combine_sm_handoff``, whose FFN captures each
    lane's combine right after its experts and gates every later expert pass
    on the other lane's combine kernel with a launch-started edge; an edge
    that broke ordering or the graph would show up in these replays.
    """
    if handoff and os.environ.get("AFD_DEEPEP_M2N_TRANSPORT") == "nixl_afd":
        pytest.skip(
            "combine_sm_handoff stays off with nixl_afd: "
            "https://github.com/vllm-project/afd-plugin/issues/735"
        )
    _run(
        M2NTopology(2, 2),
        {"num_lanes": 2, "combine_sm_handoff": handoff},
        tmp_path,
        scenario=dbo_pipeline_scenario,
        scenario_args={
            "num_layers": 2,
            "tokens": 64,
            "graph": True,
            "replays": 2,
            "growth_layers": (2, 8),
            "stretch_cycles": DBO_SLEEP_CYCLES // 10,
        },
        payload_format=payload_format,
    )


@pytest.mark.parametrize(
    ("num_lanes", "payload_format", "hot", "experts"),
    [
        (1, BF16, False, TRITON_EXPERTS),
        (1, FP8, False, TRITON_EXPERTS),
        (2, FP8, False, TRITON_EXPERTS),
        (1, FP8, True, TRITON_EXPERTS),
        (1, FP8, False, DEEP_GEMM_EXPERTS),
        (1, FP8, True, DEEP_GEMM_EXPERTS),
        (1, FP8, False, DEEP_GEMM_TOKEN_EXPERTS),
    ],
    ids=[
        "1lane-bf16",
        "1lane-fp8",
        "2lanes-fp8",
        "1lane-fp8-hot",
        "1lane-fp8-deepgemm-expert-major",
        "1lane-fp8-deepgemm-expert-major-hot",
        "1lane-fp8-deepgemm-token-major",
    ],
)
def test_cuda_graph_capture_and_replay(
    num_lanes, payload_format, hot, experts, tmp_path
):
    """Capture one graph per bucket (1, 8, 64, 256), each holding several MoE
    layers, then replay them 3 times interleaved with fresh inputs; check all
    layers after every replay. ``hot`` routes everything to FFN rank 0.

    Why: decode runs from replays of whole-step graphs; stale pointers, values
    baked in at capture, or buffer reuse across layers would show up only here,
    in either receive layout (DeepGEMM's grouped GEMM reads the group ends
    and its process-wide M alignment at replay).
    """
    _run(
        M2NTopology(2, 2),
        {"num_lanes": num_lanes},
        tmp_path,
        scenario=graph_scenario,
        scenario_args={
            "buckets": GRAPH_BUCKETS,
            "replays": GRAPH_REPLAYS,
            "num_layers": GRAPH_LAYERS,
            "hot_ffn_rank": hot,
        },
        experts=experts,
        payload_format=payload_format,
    )


def test_torch_compile_attention_side(tmp_path):
    """Attention's send and receive inside ``torch.compile(fullgraph=True)``
    for 64, 1 and 17/22 tokens per rank.

    Why: vLLM compiles the Attention model; the custom ops must not break it.
    """
    topology = M2NTopology(2, 2)
    cases = [
        Case("even64", (64,) * topology.attn_size),
        Case("decode1", (1,) * topology.attn_size),
        Case("mixed", (17, 22)),
    ]
    _run(
        topology,
        {},
        tmp_path,
        scenario=compile_scenario,
        scenario_args={"cases": _cases(cases)},
        payload_format=FP8,
    )


def test_failed_init_reports_and_closes(tmp_path):
    """FFN rank 0 sets another bucket granularity than the other ranks: every
    rank's init must fail on the handshake, and ``close()`` must then succeed.

    Why: a misconfigured deployment must fail cleanly on all ranks, and
    teardown after a partial init must not raise or hang.
    """
    topology = M2NTopology(2, 2)
    _skip_without_gpus(topology)
    results = run_ranks(
        topology,
        correctness_scenario,
        {"cases": []},
        {"capacity_tokens_per_rank": CAPACITY},
        tmp_path,
        rank_extra_config={0: {"bucket_granularity": 2}},
    )

    for result in results:
        assert not result.ok, f"rank {result.world_rank} initialized"
        assert "disagree on bucket_granularity" in result.error, result.error
        assert CLOSE_FAILED not in result.error, result.error


def test_peer_exit_fails_within_timeout(tmp_path):
    """FFN rank 1 exits abruptly after the step's control payload; the other
    ranks then run the layer with DeepEP timeouts of 10 s. Every survivor must
    stop (error or abort) well within the budget instead of waiting forever:
    ``run_ranks`` kills ranks still alive at the budget and reports them hung,
    including a rank that wrote its result and then hung in teardown.

    Why: a crashed peer must not hang the rest of the deployment.
    """
    topology = M2NTopology(2, 2)
    _skip_without_gpus(topology)
    results = run_ranks(
        topology,
        peer_exit_scenario,
        {"tokens": 64, "exit_world_rank": 1},
        {
            "capacity_tokens_per_rank": CAPACITY,
            "cpu_timeout_s": PEER_EXIT_TIMEOUT_S,
            "gpu_timeout_s": PEER_EXIT_TIMEOUT_S,
        },
        tmp_path,
        timeout_s=PEER_EXIT_BUDGET_S,
    )
    for result in results:
        print(f"rank {result.world_rank}: ok={result.ok} {result.error[-300:]}")
    assert results[1].error.startswith(NO_RESULT), "the exiting rank reported"
    survivors: list[RankResult] = [r for r in results if r.world_rank != 1]
    assert all(not r.ok for r in survivors), "a layer completed without its peer"
    assert all("hung=True" not in r.error for r in survivors), "a survivor hung"


def test_close_cancels_a_blocked_control_receive(tmp_path):
    """Closing the control plane stops an FFN receive waiting on the idle
    control group with the cancellation error, and leaves the bootstrap group
    the DeepEP lanes hold usable.

    Why: vLLM 0.32's FFN worker closes the control plane, then joins its
    receive thread for 5 s and skips the native shutdown if the thread is
    still alive. The abort must reach only the control group, never the
    bootstrap group every lane holds.
    """
    # 2F2A like most cases, so the run reuses their compiled DeepEP kernels.
    topology = M2NTopology(2, 2)
    _skip_without_gpus(topology)
    results = run_ranks(
        topology,
        close_cancels_receive_scenario,
        {"tokens": 8, "block_s": CLOSE_BLOCK_S, "join_s": CLOSE_JOIN_S},
        {"capacity_tokens_per_rank": CAPACITY},
        tmp_path,
    )

    for result in results:
        assert result.ok, f"rank {result.world_rank}: {result.error}"
    for ffn in (r.metrics for r in results if r.role == "ffn"):
        assert ffn["receive"] == "cancelled", ffn
        assert not ffn["alive"], ffn
        assert ffn["stopped_s"] < CLOSE_JOIN_S, ffn
