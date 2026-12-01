# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU tests for ``GPUFFNRoutedExpertsModelRunner`` with a fake connector."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from afd_plugin.v1.worker import (  # noqa: E402
    ffn_routed_experts_model_runner as runner_module,
)
from afd_plugin.v1.worker.ffn_model_runner import GPUFFNModelRunner  # noqa: E402
from afd_plugin.v1.worker.ffn_routed_experts_model_runner import (  # noqa: E402
    GPUFFNRoutedExpertsModelRunner,
    local_experts_from_vllm,
    select_routed_moe_backend,
    token_experts_from_vllm,
)
from tests.unit.fakes.connector import (  # noqa: E402
    FakeRoutedConnector,
)

MOE_LAYERS = (1, 3)
NUM_LOCAL_EXPERTS = 2
HIDDEN = 256
INTERMEDIATE = 128
FP8_BLOCK = 128


def _runner(connector=None):
    runner = object.__new__(GPUFFNRoutedExpertsModelRunner)
    runner.connector = connector or FakeRoutedConnector()
    runner.moe_layer_indices = MOE_LAYERS
    runner.local_experts = {
        layer: SimpleNamespace(weights=f"w{layer}") for layer in MOE_LAYERS
    }
    runner.use_cuda_graph = False
    runner._cuda_graphs = {}
    runner.prof = None
    return runner


def _dp(*tokens):
    return SimpleNamespace(num_tokens_across_dp_cpu=torch.tensor(tokens))


def _recv_and_run(stage, layer):
    return [("recv", stage), ("run", f"rows{stage}", f"w{layer}")]


def _send(stage):
    return [("send", f"out(rows{stage})", stage)]


def test_forward_follows_attention_dbo_order_then_joins_lanes():
    """For layers (1, 3) and stages (0, 1) the FFN issues Attention's DBO
    micro-batch order: both stages dispatch layer 1, then each stage sends
    its layer-1 result just before dispatching layer 3, and the last results
    go back at the end. Each recv runs that layer's experts; the lanes rejoin
    once at the end.

    Why: Attention's micro-batch threads issue D0 D1 C0 D0' C1 D1' and
    dispatch/combine can block the host, so sending stage 0 right after its
    experts (D0 C0 D1) hung every rank in the graph+DBO warmup. A CUDA-graph
    capture also fails if forked lane streams are not joined.
    """
    runner = _runner()

    output = runner._ffn_forward(dp_metadata_list={1: _dp(3), 0: _dp(5)})

    first, last = MOE_LAYERS
    expected = [
        *_recv_and_run(0, first),
        *_recv_and_run(1, first),
        *_send(0),
        *_recv_and_run(0, last),
        *_send(1),
        *_recv_and_run(1, last),
        *_send(0),
        *_send(1),
        ("sync",),
    ]
    assert runner.connector.events == expected
    assert output == "out(rows1)"
    assert len(runner.connector.control_updates) == 1


def test_forward_with_one_stage_sends_each_layer_before_the_next_recv():
    """With one stage the order is recv, run, send per MoE layer.

    Why: without DBO, Attention combines a layer before it dispatches the next.
    """
    runner = _runner()

    runner._ffn_forward(dp_metadata_list={0: _dp(5)})

    first, last = MOE_LAYERS
    assert runner.connector.events == [
        *_recv_and_run(0, first),
        *_send(0),
        *_recv_and_run(0, last),
        *_send(0),
        ("sync",),
    ]


def test_forward_skips_control_update_inside_capture():
    runner = _runner()

    runner._ffn_forward(dp_metadata_list={0: _dp(1)}, update_connector_state=False)

    assert runner.connector.control_updates == []
    assert runner.connector.events[-1] == ("sync",)


def test_eager_fallback_keeps_attention_replay_flag():
    """A step Attention replays but the FFN has no graph for runs eagerly
    with ``is_graph_replaying`` still set in the control payload.

    Why: the connector then plans the step like Attention (no host sync).
    """
    runner = _runner()
    runner.use_cuda_graph = True

    runner.execute_model(
        dp_metadata_list={0: _dp(4)},
        is_graph_replaying=True,
    )

    (payload,) = runner.connector.control_updates
    assert payload.is_graph_replaying is True
    assert payload.is_graph_capturing is False


def test_constructor_rejects_connectors_without_routed_rows(monkeypatch):
    def base_init(self, vllm_config, device, *, afd_cudagraph_policy):
        self.connector = SimpleNamespace(close=lambda: None)

    monkeypatch.setattr(GPUFFNModelRunner, "__init__", base_init)

    with pytest.raises(TypeError, match="is not an AFDRoutedExpertsConnector"):
        GPUFFNRoutedExpertsModelRunner(
            SimpleNamespace(), torch.device("cpu"), afd_cudagraph_policy=None
        )


def _routed_experts(*, fp8: bool, use_ep: bool = True, backend: str = "TRITON"):
    num_experts = 2
    dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    selected = SimpleNamespace(name=backend)
    experts = SimpleNamespace(
        quant_method=(
            SimpleNamespace(fp8_backend=selected)
            if fp8
            else SimpleNamespace(unquantized_backend=selected)
        ),
        w13_weight=torch.nn.Parameter(
            torch.zeros(num_experts, 2 * INTERMEDIATE, HIDDEN, dtype=dtype),
            requires_grad=False,
        ),
        w2_weight=torch.nn.Parameter(
            torch.zeros(num_experts, HIDDEN, INTERMEDIATE, dtype=dtype),
            requires_grad=False,
        ),
        expert_map_manager=SimpleNamespace(
            expert_map=torch.tensor([-1, -1, -1, -1, 0, 1]) if use_ep else None,
            global_num_experts=6 if use_ep else num_experts,
        ),
    )
    if fp8:
        experts.w13_weight_scale_inv = torch.nn.Parameter(
            torch.ones(num_experts, 2 * INTERMEDIATE // FP8_BLOCK, HIDDEN // FP8_BLOCK),
            requires_grad=False,
        )
        experts.w2_weight_scale_inv = torch.nn.Parameter(
            torch.ones(num_experts, HIDDEN // FP8_BLOCK, INTERMEDIATE // FP8_BLOCK),
            requires_grad=False,
        )
    return experts


@pytest.mark.parametrize("fp8", [False, True], ids=["bf16", "fp8"])
def test_local_experts_are_views_of_vllm_parameters(fp8):
    """The executor's weights share storage with vLLM's parameters, take the
    block scales only for FP8, and carry vLLM's local expert ids.

    Why: no second copy of the experts, and the ids feed the placement check.
    """
    experts = _routed_experts(fp8=fp8)

    local = local_experts_from_vllm(experts)

    assert local.expert_ids == (4, 5)
    assert local.weights.w13.data_ptr() == experts.w13_weight.data_ptr()
    assert local.weights.w2.data_ptr() == experts.w2_weight.data_ptr()
    assert local.weights.is_fp8 is fp8
    if fp8:
        assert (
            local.weights.w13_scale.data_ptr()
            == experts.w13_weight_scale_inv.data_ptr()
        )
    else:
        assert local.weights.w13_scale is None


def test_local_experts_preserve_all_global_ids_without_ep():
    local = local_experts_from_vllm(_routed_experts(fp8=False, use_ep=False))

    assert local.expert_ids == (0, 1)


@pytest.mark.parametrize("fp8", [False, True], ids=["bf16", "fp8"])
@pytest.mark.parametrize(
    "backend", ["FLASHINFER_CUTLASS", "FLASHINFER_TRTLLM", "MARLIN"]
)
def test_local_experts_reject_backends_that_reorder_weights(fp8, backend):
    """Experts processed for a backend that reorders them in place are refused.

    Why: FlashInfer swaps w13 to [up; gate] (TRT-LLM and Marlin also shuffle)
    without changing dtype or shape; the executor would read [gate; up] and
    every MoE layer would compute silu(up) * gate, with no error.
    """
    with pytest.raises(RuntimeError, match="moe-backend triton"):
        local_experts_from_vllm(_routed_experts(fp8=fp8, backend=backend))


def _kernel_config(moe_backend: str) -> SimpleNamespace:
    return SimpleNamespace(kernel_config=SimpleNamespace(moe_backend=moe_backend))


def test_routed_ffn_pins_auto_moe_backend_to_triton():
    """``auto`` becomes ``triton``; an explicit ``triton`` stays.

    Why: auto picks FlashInfer CUTLASS on Hopper with EP > 1 for block FP8,
    which reorders the experts; the FFN never runs vLLM's MoE forward, so the
    backend only decides the weight layout.
    """
    for configured in ("auto", "triton"):
        vllm_config = _kernel_config(configured)
        select_routed_moe_backend(vllm_config, token_rows=False)
        assert vllm_config.kernel_config.moe_backend == "triton"


def test_routed_ffn_keeps_an_explicit_moe_backend_only_for_token_rows():
    """An explicit backend stays with token rows and is rejected without them.

    Why: with token rows the FFN runs that backend's kernel; the connector's
    executor would read reordered weights, and failing here costs no weight
    load.
    """
    vllm_config = _kernel_config("marlin")
    select_routed_moe_backend(vllm_config, token_rows=True)
    assert vllm_config.kernel_config.moe_backend == "marlin"
    with pytest.raises(RuntimeError, match="--moe-backend triton"):
        select_routed_moe_backend(vllm_config, token_rows=False)


def test_token_experts_reject_a_kernel_that_needs_vllm_prepare_finalize():
    """A kernel that is not a modular one reducing over top-k itself is refused.

    Why: the FFN skips vLLM's prepare/finalize, so such a kernel would return
    rows in another order or unreduced, with no error.
    """
    experts = _routed_experts(fp8=True)
    experts.quant_method.moe_kernel = SimpleNamespace(fused_experts=SimpleNamespace())

    with pytest.raises(RuntimeError, match="moe-backend marlin"):
        token_experts_from_vllm(experts)


class _RecordingKernel:
    """Stands in for vLLM's modular experts kernel and records ``apply``."""

    quant_dtype = None
    a2_scale = "a2-scale"

    def __init__(self):
        self.applied = []
        self.workspace_args = None

    def finalize_weight_and_reduce_impl(self):
        return runner_module.TopKWeightAndReduceNoOP()

    @staticmethod
    def activation_format():
        return runner_module.FusedMoEActivationFormat.Standard

    def moe_problem_size(self, rows, w13, w2, ids):
        return w13.shape[0], rows.shape[0], INTERMEDIATE, HIDDEN, ids.shape[1]

    def workspace_shapes(self, *args):
        self.workspace_args = args
        return (args[0], 3), (args[0], 5), None

    def workspace_dtype(self, dtype):
        return dtype

    def apply(self, **kwargs):
        self.applied.append(kwargs)


def _token_experts(monkeypatch):
    kernel = _RecordingKernel()
    monkeypatch.setattr(runner_module, "FusedMoEExpertsModular", _RecordingKernel)
    experts = _routed_experts(fp8=True)
    experts.quant_method.moe_kernel = SimpleNamespace(fused_experts=kernel)
    experts.activation = "silu"
    return kernel, experts, token_experts_from_vllm(experts)


def test_token_experts_accept_a_kernel_that_skips_padding_rows(monkeypatch):
    """A ``PaddedStandard`` kernel is accepted like a ``Standard`` one.

    Why: vLLM 0.34's Triton experts declare ``PaddedStandard``; an equality
    check against ``Standard`` rejected the default BF16 backend at startup.
    """
    monkeypatch.setattr(
        _RecordingKernel,
        "activation_format",
        staticmethod(lambda: runner_module.FusedMoEActivationFormat.PaddedStandard),
    )

    _, _, local = _token_experts(monkeypatch)

    assert local.expert_ids == (4, 5)


def test_token_experts_send_rows_of_other_ranks_to_an_unmapped_expert(monkeypatch):
    """``-1`` ids become one extra expert id that the kernel's map sends to -1.

    Why: the kernel indexes by expert id, so a raw -1 would read another
    expert's weights; an id mapped to -1 is skipped.
    """
    kernel, experts, local = _token_experts(monkeypatch)
    rows = torch.zeros(3, HIDDEN)
    ids = torch.tensor([[0, -1], [1, 0], [-1, -1]])
    weights = torch.ones(3, 2)
    out = torch.zeros(3, HIDDEN)

    local.weights.run(rows, ids, weights, out)

    assert local.expert_ids == (4, 5)
    (call,) = kernel.applied
    assert call["topk_ids"].tolist() == [[0, 2], [1, 0], [2, 2]]
    assert call["expert_map"].tolist() == [0, 1, -1]
    assert call["global_num_experts"] == NUM_LOCAL_EXPERTS + 1
    assert kernel.workspace_args[4:6] == (NUM_LOCAL_EXPERTS + 1, NUM_LOCAL_EXPERTS)
    assert call["output"] is out
    assert call["hidden_states"] is rows
    assert call["w1"] is experts.w13_weight
    assert call["w2"] is experts.w2_weight
    assert call["a2_scale"] == "a2-scale"
    assert call["workspace13"].shape == (3, 3)
    assert call["workspace2"].shape == (3, 5)


def test_token_experts_skip_the_kernel_without_rows(monkeypatch):
    """A rank that received no rows does not call the kernel.

    Why: Marlin rejects a GEMM with zero rows.
    """
    kernel, _, local = _token_experts(monkeypatch)

    local.weights.run(
        torch.zeros(0, HIDDEN),
        torch.zeros(0, 2, dtype=torch.long),
        torch.zeros(0, 2),
        torch.zeros(0, HIDDEN),
    )

    assert kernel.applied == []
