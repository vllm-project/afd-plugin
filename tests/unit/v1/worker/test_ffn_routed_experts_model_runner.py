# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU tests for ``GPUFFNRoutedExpertsModelRunner`` with a fake connector."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E402, E501
    CompressedTensorsConfig,
)

from afd_plugin.v1.worker.ffn_model_runner import GPUFFNModelRunner  # noqa: E402
from afd_plugin.v1.worker.ffn_routed_experts_model_runner import (  # noqa: E402
    GPUFFNRoutedExpertsModelRunner,
    local_experts_from_vllm,
    select_routed_moe_backend,
)
from tests.unit.fakes.connector import (  # noqa: E402
    FakeRoutedConnector,
)
from tests.unit.fakes.glm_moe_dsa import (  # noqa: E402
    GLM53_MXFP4XFP8_QUANTIZATION_CONFIG,
    glm53_fp8_experts_quantization_config,
    glm53_hf_config,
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


@pytest.mark.parametrize(
    ("handoff", "capturing", "handoff_order"),
    [(True, True, True), (True, False, False), (False, True, False)],
    ids=["handoff-captured", "handoff-eager", "captured-without-handoff"],
)
def test_forward_sends_each_stage_after_its_experts_only_in_a_handoff_capture(
    monkeypatch, handoff, capturing, handoff_order
):
    """With ``combine_sm_handoff`` a captured step sends each stage's result
    right after its experts (D0 E0 C0 D1 E1 C1 per layer); eager steps and
    captures without the option keep Attention's DBO order.

    Why: the other stage's expert pass can only wait on the GPU for a combine
    issued before it, while eager dispatch and combine can block the host, so
    the handoff order is safe only inside a graph.
    """
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    connector = FakeRoutedConnector()
    connector.combine_sm_handoff = handoff
    runner = _runner(connector)

    runner._ffn_forward(dp_metadata_list={0: _dp(5), 1: _dp(3)})

    first, last = MOE_LAYERS
    if handoff_order:
        expected = [
            *[
                event
                for layer in (first, last)
                for stage in (0, 1)
                for event in (*_recv_and_run(stage, layer), *_send(stage))
            ],
            ("sync",),
        ]
    else:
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
    assert connector.events == expected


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


def _kernel_config(moe_backend: str, quant_config=None) -> SimpleNamespace:
    return SimpleNamespace(
        kernel_config=SimpleNamespace(moe_backend=moe_backend),
        quant_config=quant_config,
    )


def _deepseek_v4_quant_config(expert_dtype: str) -> SimpleNamespace:
    """vLLM's DeepSeek-V4/V4.1 quantization config, reduced to what the pin reads."""
    return SimpleNamespace(
        get_name=lambda: "deepseek_v4_fp8", expert_dtype=expert_dtype
    )


def test_routed_ffn_pins_auto_moe_backend_to_triton():
    """``auto`` becomes ``triton``; an explicit ``triton`` stays.

    Why: auto picks FlashInfer CUTLASS on Hopper with EP > 1 for block FP8,
    which reorders the experts; the FFN never runs vLLM's MoE forward, so the
    backend only decides the weight layout.
    """
    for configured in ("auto", "triton"):
        vllm_config = _kernel_config(configured)
        select_routed_moe_backend(vllm_config)
        assert vllm_config.kernel_config.moe_backend == "triton"


@pytest.mark.parametrize("configured", ["flashinfer_cutlass", "deep_gemm", "marlin"])
def test_routed_ffn_rejects_other_explicit_moe_backends(configured):
    """An explicit backend other than triton fails before the weights load.

    Why: the failure must be loud at startup, not wrong tokens at serving.
    """
    with pytest.raises(RuntimeError, match="moe-backend triton"):
        select_routed_moe_backend(_kernel_config(configured))


@pytest.mark.parametrize(
    "expert_dtype, configured, pinned",
    [
        ("fp4", "auto", "marlin"),
        ("fp4", "marlin", "marlin"),
        ("fp8", "auto", "triton"),
    ],
    ids=["mxfp4-auto", "mxfp4-marlin", "fp8-experts-auto"],
)
def test_routed_ffn_pins_marlin_for_mxfp4_experts(expert_dtype, configured, pinned):
    """DeepSeek-V4.1 MXFP4 experts pin Marlin; its FP8-expert variant keeps
    Triton.

    Why: the M2N ``marlin`` executor reads vLLM's Marlin repack, and ``auto``
    may pick Humming on SM90, whose layout it cannot read.
    """
    vllm_config = _kernel_config(configured, _deepseek_v4_quant_config(expert_dtype))

    select_routed_moe_backend(vllm_config)

    assert vllm_config.kernel_config.moe_backend == pinned


def test_routed_ffn_rejects_triton_for_mxfp4_experts():
    with pytest.raises(RuntimeError, match="moe-backend marlin"):
        select_routed_moe_backend(
            _kernel_config("triton", _deepseek_v4_quant_config("fp4"))
        )


@pytest.mark.parametrize(
    "quantization_config, configured, pinned",
    [
        (GLM53_MXFP4XFP8_QUANTIZATION_CONFIG, "auto", "marlin"),
        (GLM53_MXFP4XFP8_QUANTIZATION_CONFIG, "marlin", "marlin"),
        (glm53_fp8_experts_quantization_config(), "auto", "triton"),
    ],
    ids=["mxfp4xfp8-auto", "mxfp4xfp8-marlin", "fp8-experts-auto"],
)
def test_routed_ffn_pins_backend_from_compressed_tensors_expert_scheme(
    quantization_config, configured, pinned
):
    """GLM-5.3 MXFP4xFP8 routed experts pin Marlin; FP8 experts keep Triton.

    Why: vLLM loads compressed-tensors W4A8 MXFP4 experts with an
    ``Mxfp4MoEMethod`` subclass, and the M2N ``marlin`` executor reads only
    vLLM's Marlin repack. The FP8 block group targets attention, shared
    experts and the MTP layer by name, so only the experts' own scheme decides.
    """
    vllm_config = SimpleNamespace(
        kernel_config=SimpleNamespace(moe_backend=configured),
        model_config=SimpleNamespace(hf_text_config=glm53_hf_config()),
        quant_config=CompressedTensorsConfig.from_config(quantization_config),
    )

    select_routed_moe_backend(vllm_config)

    assert vllm_config.kernel_config.moe_backend == pinned
