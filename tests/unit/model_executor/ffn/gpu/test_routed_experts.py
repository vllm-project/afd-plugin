# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU tests for the routed-experts FFN executor on vLLM's modular kernels.

vLLM's GPU kernels are replaced by CPU kernels that implement the same
``FusedMoEExpertsModular`` contract, and DeepGEMM's grouped entry points by
``tests.unit.fakes.deep_gemm``; GPU parity with the real kernels is in
``tests/gpu``.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from vllm.model_executor.custom_op import op_registry_oot  # noqa: E402
from vllm.model_executor.layers.fused_moe.activation import (  # noqa: E402
    MoEActivation,
)
from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import (  # noqa: E402
    DeepGemmExperts,
)
from vllm.model_executor.layers.fused_moe.experts.triton_deep_gemm_moe import (  # noqa: E402
    TritonOrDeepGemmExperts,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import (  # noqa: E402
    FusedMoEActivationFormat,
    FusedMoEExpertsModular,
)
from vllm.model_executor.layers.fused_moe.routed_experts import (  # noqa: E402
    RoutedExperts,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (  # noqa: E402
    TopKWeightAndReduceNoOP,
)
from vllm.utils.deep_gemm import DeepGemmQuantScaleFMT  # noqa: E402

from afd_plugin.connectors.metadata import RoutedRows  # noqa: E402
from afd_plugin.model_executor.ffn.gpu import routed_experts  # noqa: E402
from afd_plugin.model_executor.ffn.gpu.routed_experts import (  # noqa: E402
    DecomposedRoutedExperts,
    FFNRoutedExperts,
    decomposed_routed_experts,
)
from tests.unit.fakes.deep_gemm import (  # noqa: E402
    DEEP_GEMM_M_ALIGNMENT,
    CPUDeepGemm,
    group_row_ranges,
)
from tests.unit.fakes.weights import (  # noqa: E402
    dequantize_fp8_block128,
    dequantize_fp8_rows,
    quantize_fp8_block128,
)

HIDDEN = 8
INTERMEDIATE = 4
NUM_LOCAL_EXPERTS = 3
# This rank holds global experts 3, 4, 5 of 6.
EXPERT_MAP = torch.tensor([-1, -1, -1, 0, 1, 2], dtype=torch.int32)
MOE_LAYER = 1
FP8 = torch.float8_e4m3fn
FP8_BLOCK = 128
FP8_HIDDEN = 128
FP8_INTERMEDIATE = 128


class CPUExperts(FusedMoEExpertsModular):
    """A CPU kernel with the modular contract: weights and reduces into output."""

    @staticmethod
    def activation_format() -> FusedMoEActivationFormat:
        return FusedMoEActivationFormat.PaddedStandard

    # vLLM's backend oracle asks these; the executor never does.
    @staticmethod
    def _supports_current_device() -> bool:
        return True

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(weight_key, activation_key) -> bool:
        return True

    @staticmethod
    def _supports_activation(activation) -> bool:
        return True

    @staticmethod
    def _supports_parallel_config(moe_parallel_config) -> bool:
        return True

    def finalize_weight_and_reduce_impl(self):
        return TopKWeightAndReduceNoOP()

    def workspace_shapes(self, m, n, k, topk, global_e, local_e, meta, activation):
        return (m, topk, n), (m, topk, n), (m, k)

    def apply(
        self,
        output,
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        activation,
        global_num_experts,
        expert_map,
        a1q_scale,
        a2_scale,
        workspace13,
        workspace2,
        expert_tokens_meta,
        apply_router_weight_on_input,
    ):
        output.zero_()
        for row in range(hidden_states.shape[0]):
            for k in range(topk_ids.shape[1]):
                expert = int(expert_map[topk_ids[row, k]])
                if expert >= 0:
                    output[row] += topk_weights[row, k] * _expert(
                        hidden_states[row], w1[expert], w2[expert]
                    )


def _expert(x, w13, w2):
    gate, up = (x @ w13.T).chunk(2)
    return (torch.nn.functional.silu(gate) * up) @ w2.T


def _cpu_experts():
    kernel = object.__new__(CPUExperts)
    kernel.quant_config = SimpleNamespace(
        quant_dtype=None,
        weight_quant_dtype=None,
        block_shape=None,
        per_act_token_quant=False,
        a1_scale=None,
        a2_scale=None,
        use_nvfp4_w4a4=False,
        is_scale_swizzled=False,
        is_scale_transposed=False,
        mx_alignment=0,
    )
    return kernel


def _routed_experts(fused_experts, *, monolithic=False, hidden=HIDDEN):
    generator = torch.Generator().manual_seed(0)
    return SimpleNamespace(
        quant_method=SimpleNamespace(
            moe_kernel=SimpleNamespace(
                is_monolithic=monolithic, fused_experts=fused_experts
            )
        ),
        apply_router_weight_on_input=False,
        moe_config=SimpleNamespace(hidden_dim=hidden, hidden_dim_unpadded=None),
        local_num_experts=NUM_LOCAL_EXPERTS,
        global_num_experts=len(EXPERT_MAP),
        expert_map_manager=SimpleNamespace(expert_map=EXPERT_MAP),
        activation=MoEActivation.SILU,
        w13_weight=torch.randn(
            NUM_LOCAL_EXPERTS, 2 * INTERMEDIATE, hidden, generator=generator
        ),
        w2_weight=torch.randn(
            NUM_LOCAL_EXPERTS, hidden, INTERMEDIATE, generator=generator
        ),
    )


def _model(layer):
    return SimpleNamespace(
        get_experts_layer_indices=lambda: (MOE_LAYER,),
        get_routed_experts=lambda layer_idx: layer,
    )


@pytest.fixture
def cpu_experts():
    layer = _routed_experts(_cpu_experts())
    experts = FFNRoutedExperts(_model(layer))
    experts.reserve(max_rows=8, top_k=2)
    return experts, layer


def _reference(rows, layer):
    weights = rows.topk_weights
    if weights is None:
        weights = torch.ones(rows.topk_ids.shape)
    out = torch.zeros(rows.num_rows, HIDDEN)
    for row in range(rows.num_rows):
        for k in range(rows.top_k):
            slot = int(rows.topk_ids[row, k])
            if slot >= 0:
                out[row] += weights[row, k] * _expert(
                    rows.x[row], layer.w13_weight[slot], layer.w2_weight[slot]
                )
    return out


@pytest.mark.parametrize(
    ("topk_ids", "weighted"),
    [
        # Grouped (token, expert) rows: one route per row, a tail row inactive.
        ([[0], [0], [2], [-1]], True),
        # The same rows unweighted: the caller weights them later.
        ([[0], [0], [2], [-1]], False),
        # Token rows: top-2 routes per row, some on other ranks.
        ([[0, 2], [-1, 1], [1, -1], [-1, -1]], True),
    ],
    ids=["grouped", "grouped-unweighted", "token-top2"],
)
def test_layer_experts_return_the_weighted_sum_of_active_local_experts(
    cpu_experts, topk_ids, weighted
):
    """``experts(rows, out)`` writes each row's routing-weighted sum over its
    active local experts; ``-1`` routes add nothing.

    Why: this is what combine sends back to Attention.
    """
    experts, layer = cpu_experts
    ids = torch.tensor(topk_ids, dtype=torch.int32)
    rows = RoutedRows(
        x=torch.randn(ids.shape[0], HIDDEN),
        x_scale=None,
        topk_ids=ids,
        topk_weights=torch.rand(ids.shape) if weighted else None,
    )
    out = torch.full((ids.shape[0], HIDDEN), float("nan"))

    experts.layer(MOE_LAYER)(rows, out)

    active = (ids >= 0).any(dim=1)
    torch.testing.assert_close(out[active], _reference(rows, layer)[active])


def test_aligned_grouped_rows_fall_back_to_apply_on_kernels_without_a_grouped_path(
    cpu_experts,
):
    """Aligned grouped rows (ends only) on a kernel without a grouped path run
    through ``apply`` with the implied slot ids; gaps and tail rows stay
    inactive.

    Why: ``RoutedRows`` must run on every modular kernel.
    """
    experts, layer = cpu_experts
    x = torch.randn(8, HIDDEN)
    weights = torch.rand(8, 1)
    grouped = RoutedRows(
        x=x,
        x_scale=None,
        topk_ids=None,
        topk_weights=weights,
        expert_ends=torch.tensor([2, 4, 6], dtype=torch.int32),
        expert_alignment=4,
    )
    ids = torch.tensor([[0], [0], [-1], [-1], [2], [2], [-1], [-1]], dtype=torch.int32)
    explicit = RoutedRows(x=x, x_scale=None, topk_ids=ids, topk_weights=weights)
    out = torch.full((8, HIDDEN), float("nan"))

    experts.layer(MOE_LAYER)(grouped, out)

    active = (ids >= 0).view(-1)
    torch.testing.assert_close(out[active], _reference(explicit, layer)[active])


class RecordingFP8Experts(CPUExperts):
    """An FP8 block-128 input kernel that records the input it is handed."""

    def apply(
        self,
        output,
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        activation,
        global_num_experts,
        expert_map,
        a1q_scale,
        a2_scale,
        workspace13,
        workspace2,
        expert_tokens_meta,
        apply_router_weight_on_input,
    ):
        self.inputs.append((hidden_states, a1q_scale))
        output.zero_()


def _fp8_input_config(**overrides):
    return SimpleNamespace(
        **{
            "quant_dtype": FP8,
            "weight_quant_dtype": FP8,
            "block_shape": [FP8_BLOCK, FP8_BLOCK],
            "per_act_token_quant": False,
            "a1_scale": None,
            "a2_scale": None,
            "w1_scale": None,
            "w2_scale": None,
            "gemm1_clamp_limit": None,
            "gemm1_alpha": None,
            "gemm1_beta": None,
            **overrides,
        }
    )


def test_fp8_rows_reach_the_kernel_with_row_major_scales():
    """FP8 rows with MN-major scales (as DeepEP returns them) reach the kernel
    with row-major scales.

    Why: vLLM's DeepGEMM permute reads each row's scales as contiguous; MN-
    major scales gave GSM8K 0.0 on Qwen3-30B-A3B-FP8.
    """
    kernel = object.__new__(RecordingFP8Experts)
    kernel.quant_config = _fp8_input_config()
    kernel.inputs = []
    experts = FFNRoutedExperts(_model(_routed_experts(kernel, hidden=FP8_HIDDEN)))
    experts.reserve(max_rows=8, top_k=1)
    num_rows, groups = 4, FP8_HIDDEN // FP8_BLOCK
    mn_major_scale = torch.rand(groups, num_rows).t()
    rows = RoutedRows(
        x=torch.zeros(num_rows, FP8_HIDDEN).to(FP8),
        x_scale=mn_major_scale,
        topk_ids=torch.tensor([[0], [1], [2], [-1]], dtype=torch.int32),
        topk_weights=None,
    )

    experts.layer(MOE_LAYER)(rows, torch.empty(num_rows, FP8_HIDDEN))

    ((hidden_states, scale),) = kernel.inputs
    assert hidden_states.is_contiguous()
    assert scale.is_contiguous()
    torch.testing.assert_close(scale, mn_major_scale)


def test_layer_experts_reject_rows_beyond_the_reservation(cpu_experts):
    """Why: a graph replay must never allocate a kernel workspace."""
    experts, _ = cpu_experts
    rows = RoutedRows(
        x=torch.randn(9, HIDDEN),
        x_scale=None,
        topk_ids=torch.zeros(9, 1, dtype=torch.int32),
        topk_weights=None,
    )

    with pytest.raises(RuntimeError, match="reserve"):
        experts.layer(MOE_LAYER)(rows, torch.empty(9, HIDDEN))


def test_spec_reports_local_expert_ids_and_bf16_input(cpu_experts):
    """Why: the connector's handshake checks the placement against DeepEP's
    routing and the wire format against what the kernels accept."""
    experts, _ = cpu_experts

    assert experts.spec.expert_ids == {MOE_LAYER: (3, 4, 5)}
    assert experts.spec.payload_formats == frozenset({"bf16"})
    assert experts.spec.fp8_scale_pow2 is False
    # No in-place grouped path: the connector delivers token-major rows.
    assert experts.spec.expert_alignment == 1
    descriptor = experts.spec.descriptor[str(MOE_LAYER)]
    assert descriptor["experts"].endswith("CPUExperts")
    assert descriptor["reads_grouped_rows"] is False


@pytest.mark.parametrize("moe_kernel", ["monolithic", "none"])
def test_binding_rejects_a_layer_without_a_modular_kernel(moe_kernel):
    """A monolithic kernel or none fails at startup, naming --moe-backend.

    Why: a monolithic kernel would route the already-routed rows again.
    """
    layer = _routed_experts(_cpu_experts(), monolithic=moe_kernel == "monolithic")
    if moe_kernel == "none":
        layer.quant_method.moe_kernel = None

    with pytest.raises(RuntimeError, match="moe-backend"):
        FFNRoutedExperts(_model(layer))


# -- The decomposed RoutedExperts hook (every model) -------------------------


@pytest.fixture
def recorded_routed_experts(monkeypatch):
    """vLLM's RoutedExperts constructor, recording the class built and the
    flag the MoE oracle reads when the constructor picks the kernel."""
    built = []

    def record(self, layer_name, params_dtype, moe_config, *args, **kwargs):
        built.append((type(self), moe_config.require_decomposed_backend))

    monkeypatch.setattr(RoutedExperts, "__init__", record)
    return built


def _build_routed_experts():
    config = SimpleNamespace(require_decomposed_backend=False)
    RoutedExperts("model.layers.0.mlp.experts", torch.bfloat16, config, None, None)


def test_every_routed_experts_built_meanwhile_asks_for_a_modular_kernel(
    recorded_routed_experts,
):
    """Inside ``decomposed_routed_experts``, constructing ``RoutedExperts``
    builds ``DecomposedRoutedExperts`` with ``require_decomposed_backend`` set
    before the kernel is picked; outside it, vLLM's own class.

    Why: covers every model without a per-model hook.
    """
    with decomposed_routed_experts():
        _build_routed_experts()
    _build_routed_experts()

    assert recorded_routed_experts == [
        (DecomposedRoutedExperts, True),
        (RoutedExperts, False),
    ]


def test_decomposed_routed_experts_refuses_to_override_another_replacement(
    monkeypatch,
):
    """Why: another plugin's RoutedExperts replacement would silently drop
    either its own behavior or the modular-kernel guarantee."""

    class OtherRoutedExperts(RoutedExperts):
        pass

    monkeypatch.setitem(op_registry_oot, RoutedExperts.__name__, OtherRoutedExperts)

    with (
        pytest.raises(RuntimeError, match="already replaced"),
        decomposed_routed_experts(),
    ):
        pass
    assert op_registry_oot[RoutedExperts.__name__] is OtherRoutedExperts


# -- The grouped DeepGEMM path (T1, T2) --------------------------------------


class CPUDeepGemmExperts(DeepGemmExperts):
    """vLLM's DeepGEMM experts class on block-128 FP8 weights, with a CPU
    ``apply`` over the dequantized FP8 rows that records that it ran."""

    def finalize_weight_and_reduce_impl(self):
        return TopKWeightAndReduceNoOP()

    def workspace_shapes(self, m, n, k, topk, global_e, local_e, meta, activation):
        return (m, topk, n), (m, topk, n), (m, k)

    def apply(
        self,
        output,
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        activation,
        global_num_experts,
        expert_map,
        a1q_scale,
        a2_scale,
        workspace13,
        workspace2,
        expert_tokens_meta,
        apply_router_weight_on_input,
    ):
        self.calls.append("apply")
        x = dequantize_fp8_rows(hidden_states, a1q_scale)
        w13 = dequantize_fp8_block128(w1, self.w1_scale)
        w2 = dequantize_fp8_block128(w2, self.w2_scale)
        output.zero_()
        for row in range(x.shape[0]):
            for k in range(topk_ids.shape[1]):
                expert = int(expert_map[topk_ids[row, k]])
                if expert >= 0:
                    output[row] += topk_weights[row, k] * _expert(
                        x[row], w13[expert], w2[expert]
                    )


def _fp8_weights(generator, n, k, *, quantized=True):
    w = torch.randn(NUM_LOCAL_EXPERTS, n, k, generator=generator) / k**0.5
    if not quantized:
        return w.to(torch.bfloat16), None
    if n % FP8_BLOCK or k % FP8_BLOCK:
        scale_shape = (NUM_LOCAL_EXPERTS, -(-n // FP8_BLOCK), -(-k // FP8_BLOCK))
        return w.to(FP8), torch.ones(scale_shape)
    return quantize_fp8_block128(w)


def _fp8_layer(
    *,
    kernel_cls=CPUDeepGemmExperts,
    hidden=FP8_HIDDEN,
    intermediate=FP8_INTERMEDIATE,
    activation=MoEActivation.SILU,
    quantized=True,
    **quant_overrides,
):
    """A block-FP8 MoE layer bound to ``kernel_cls``, as vLLM builds it."""
    generator = torch.Generator().manual_seed(0)
    w13, w13_scale = _fp8_weights(
        generator, 2 * intermediate, hidden, quantized=quantized
    )
    w2, w2_scale = _fp8_weights(generator, hidden, intermediate, quantized=quantized)
    kernel = object.__new__(kernel_cls)
    kernel.quant_config = _fp8_input_config(
        w1_scale=w13_scale, w2_scale=w2_scale, **quant_overrides
    )
    kernel.calls = kernel.inputs = []
    layer = _routed_experts(kernel, hidden=hidden)
    layer.activation = activation
    layer.w13_weight, layer.w2_weight = w13, w2
    return layer


def _grouped_reference(layer, x, weights, ranges):
    """fp32 output of each live row: its routing weight times its expert."""
    fused = layer.quant_method.moe_kernel.fused_experts
    w13 = dequantize_fp8_block128(layer.w13_weight, fused.w1_scale)
    w2 = dequantize_fp8_block128(layer.w2_weight, fused.w2_scale)
    out = torch.zeros(x.shape[0], x.shape[1])
    for expert, rows in enumerate(ranges):
        for row in rows:
            out[row] = weights[row, 0] * _expert(x[row], w13[expert], w2[expert])
    return out


def _live_mask(num_rows, ranges):
    live = torch.zeros(num_rows, dtype=torch.bool)
    for rows in ranges:
        live[rows.start : rows.stop] = True
    return live


# Groups starting at multiples of 128 rows (DeepGEMM's M alignment).
GROUP_LAYOUTS = {
    # Slot 0 empty, slot 1 rows 0-4, slot 2 empty: its aligned start (128)
    # is past its end (5).
    "empty-first-and-last": ([0, 5, 5], 128),
    # Slot 0 rows 0-2, slot 1 empty, slot 2 rows 128-132; the rest is gap
    # and receive-buffer tail.
    "empty-middle": ([3, 3, 133], 256),
}


def _grouped_rows(ends, num_rows, *, wire, garbage):
    """Grouped rows on the given wire, with garbage in gap and tail rows."""
    generator = torch.Generator().manual_seed(1)
    ranges = group_row_ranges(torch.tensor(ends), DEEP_GEMM_M_ALIGNMENT)
    live = _live_mask(num_rows, ranges)
    x = torch.randn(num_rows, FP8_HIDDEN, generator=generator)
    x[~live] = garbage
    weights = torch.rand(num_rows, 1, generator=generator)
    if wire == "bf16":
        x_wire, x_scale, x_value = x.to(torch.bfloat16), None, x.to(torch.bfloat16)
    else:
        x_wire = x.clamp(-400, 400).to(FP8)
        x_scale = torch.ones(FP8_HIDDEN // FP8_BLOCK, num_rows).t()
        x_value = x_wire
    rows = RoutedRows(
        x=x_wire,
        x_scale=x_scale,
        topk_ids=None,
        topk_weights=weights,
        expert_ends=torch.tensor(ends, dtype=torch.int32),
        expert_alignment=DEEP_GEMM_M_ALIGNMENT,
    )
    return rows, x_value.float(), ranges


@pytest.fixture
def deep_gemm(monkeypatch):
    fake = CPUDeepGemm()
    fake.install(monkeypatch, routed_experts)
    return fake


def _grouped_experts(layer, max_rows=256):
    experts = FFNRoutedExperts(_model(layer))
    experts.reserve(max_rows=max_rows, top_k=1)
    return experts


@pytest.mark.parametrize("layout", GROUP_LAYOUTS, ids=list(GROUP_LAYOUTS))
@pytest.mark.parametrize(
    ("wire", "device"),
    [
        ("fp8", {}),
        ("bf16", {}),
        ("bf16", {"ue8m0": True}),
        ("fp8", {"capability_family": 100}),
        ("bf16", {"capability_family": 100}),
    ],
    ids=[
        "fp8-wire",
        "bf16-wire",
        "bf16-wire-ue8m0",
        "fp8-wire-sm100",
        "bf16-wire-sm100",
    ],
)
def test_grouped_rows_run_in_place_with_the_routing_weight_folded(
    monkeypatch, layout, wire, device
):
    """Rows grouped per expert (128-row aligned, empty groups at the start,
    middle and end) run through DeepGEMM's grouped GEMMs in place: each live
    row is its routing weight times its expert's output. BF16 rows are
    quantized as vLLM's prepare step would (MN-major fp32 scales on SM90,
    contiguous row-major fp32 that DeepGEMM packs to UE8M0 on SM100), and the
    routing weight lands on the BF16 rows after the second GEMM on SM100,
    where packed scales cannot carry it.

    Why: the FP8 decode path; a wrong weight placement, group start or
    quantization changes the output silently.
    """
    packed = device.get("capability_family") == 100
    if packed:
        device = {
            **device,
            "ue8m0": True,
            "scale_format": DeepGemmQuantScaleFMT.UE8M0,
        }
    deep_gemm = CPUDeepGemm(**device)
    deep_gemm.install(monkeypatch, routed_experts)
    layer = _fp8_layer()
    experts = _grouped_experts(layer)
    ends, num_rows = GROUP_LAYOUTS[layout]
    rows, x, ranges = _grouped_rows(ends, num_rows, wire=wire, garbage=1e4)
    out = torch.full((num_rows, FP8_HIDDEN), float("nan"), dtype=torch.bfloat16)

    experts.layer(MOE_LAYER)(rows, out)

    assert experts.spec.expert_alignment == DEEP_GEMM_M_ALIGNMENT
    expected_calls = {
        ("fp8", False): ["grouped_gemm", "silu_mul", "grouped_gemm"],
        ("bf16", False): ["grouped_gemm", "silu_mul", "grouped_gemm"],
        ("fp8", True): ["grouped_gemm", "silu_mul_packed", "grouped_gemm"],
        ("bf16", True): ["grouped_gemm", "silu_mul_packed", "grouped_gemm"],
    }[(wire, packed)]
    assert deep_gemm.calls == expected_calls
    live = _live_mask(num_rows, ranges)
    expected = _grouped_reference(layer, x, rows.topk_weights, ranges)
    torch.testing.assert_close(out[live].float(), expected[live], rtol=2e-2, atol=2e-2)
    if wire == "bf16":
        assert deep_gemm.quantize_kwargs == (
            [{"use_ue8m0": True}]
            if packed
            else [
                {
                    "column_major_scales": True,
                    "use_ue8m0": device.get("ue8m0", False),
                }
            ]
        )


def test_sm100_fp8_wire_scales_are_contiguous_for_the_grouped_gemm(monkeypatch):
    """The transport may return MN-major (strided) fp32 scales; DeepGEMM's
    SM100 psum packer requires a contiguous row-major matrix.

    Why: afdep hands the FFN a strided scale view, and the real packer
    asserts ``num_sf_batches == 1 and batched_sf.is_contiguous()``.
    """
    deep_gemm = CPUDeepGemm(
        ue8m0=True,
        scale_format=DeepGemmQuantScaleFMT.UE8M0,
        capability_family=100,
    )
    deep_gemm.install(monkeypatch, routed_experts)
    layer = _fp8_layer()
    experts = _grouped_experts(layer)
    ends, num_rows = GROUP_LAYOUTS["empty-middle"]
    rows, x, ranges = _grouped_rows(ends, num_rows, wire="fp8", garbage=1e4)
    padded = torch.ones(num_rows, 2 * (FP8_HIDDEN // FP8_BLOCK))
    strided = padded[:, ::2]
    assert not strided.is_contiguous()
    rows = replace(rows, x_scale=strided)
    out = torch.full((num_rows, FP8_HIDDEN), float("nan"), dtype=torch.bfloat16)

    experts.layer(MOE_LAYER)(rows, out)

    live = _live_mask(num_rows, ranges)
    expected = _grouped_reference(layer, x, rows.topk_weights, ranges)
    torch.testing.assert_close(out[live].float(), expected[live], rtol=2e-2, atol=2e-2)


def test_sm100_packed_ue8m0_accepts_the_fp8_wire(monkeypatch):
    """SM100's grouped path accepts the wire's power-of-two fp32 scales and
    DeepGEMM packs them, so the FFN advertises the FP8 payload and asks
    Attention to round its scales.

    Why: without this, SM100 deployments silently fall back to BF16 rows.
    """
    CPUDeepGemm(
        ue8m0=True,
        scale_format=DeepGemmQuantScaleFMT.UE8M0,
        capability_family=100,
    ).install(monkeypatch, routed_experts)

    experts = FFNRoutedExperts(_model(_fp8_layer()))

    assert experts.spec.payload_formats == frozenset({"bf16", "fp8_block128_fp32"})
    assert experts.spec.fp8_scale_pow2 is True
    assert experts.spec.expert_alignment == DEEP_GEMM_M_ALIGNMENT
    descriptor = experts.spec.descriptor[str(MOE_LAYER)]
    assert descriptor["reads_grouped_rows"] is True
    assert descriptor["deep_gemm_scale_format"] == "UE8M0"


@pytest.mark.parametrize(
    ("capability_family", "layer_overrides", "takes_fp8"),
    [
        (100, {"intermediate": 64}, True),
        (100, {"activation": MoEActivation.GELU}, False),
        (120, {}, False),
    ],
    ids=["sm100-silu", "sm100-not-silu", "sm120"],
)
def test_ue8m0_token_major_takes_the_fp8_wire_only_on_the_psum_layout(
    monkeypatch, capability_family, layer_overrides, takes_fp8
):
    """A UE8M0 layer on the token-major receive advertises the FP8 payload
    (with power-of-two scales) only where vLLM's ``DeepGemmExperts.apply``
    permutes fp32 scales into the psum layout DeepGEMM packs: SM100 with
    SiLU. Other activations and SM120 advertise BF16 only.

    Why: the handshake offers FP8 where vLLM's own FP8 dispatch feeds the
    same kernel, and must not promise a payload the kernel would misread.
    """
    CPUDeepGemm(
        ue8m0=True,
        scale_format=DeepGemmQuantScaleFMT.UE8M0,
        capability_family=capability_family,
    ).install(monkeypatch, routed_experts)

    experts = FFNRoutedExperts(_model(_fp8_layer(**layer_overrides)))

    formats = {"bf16", "fp8_block128_fp32"} if takes_fp8 else {"bf16"}
    assert experts.spec.payload_formats == frozenset(formats)
    assert experts.spec.fp8_scale_pow2 is takes_fp8
    assert experts.spec.expert_alignment == 1


def test_sm100_fp8_rows_require_the_grouped_path(monkeypatch):
    """SM100 FP8 rows take the expert-major grouped path; a token-major
    caller fails loudly instead of taking an unvalidated route.

    Why: only grouped rows carry the routing weights and alignment the SM100
    contract is validated for.
    """
    CPUDeepGemm(
        ue8m0=True,
        scale_format=DeepGemmQuantScaleFMT.UE8M0,
        capability_family=100,
    ).install(monkeypatch, routed_experts)
    experts = _grouped_experts(_fp8_layer(), max_rows=4)
    rows = RoutedRows(
        x=torch.zeros(4, FP8_HIDDEN).to(FP8),
        x_scale=torch.ones(4, FP8_HIDDEN // FP8_BLOCK),
        topk_ids=torch.zeros(4, 1, dtype=torch.int32),
        topk_weights=None,
    )

    with pytest.raises(RuntimeError, match="expert-major grouped path"):
        experts.layer(MOE_LAYER)(rows, torch.empty(4, FP8_HIDDEN, dtype=torch.bfloat16))


def test_grouped_rows_use_the_agreed_alignment_whatever_deepgemm_was_left_at(
    deep_gemm,
):
    """The grouped GEMMs run with DeepGEMM's M alignment set to the agreed one,
    and the previous value is restored.

    Why: a mismatch with the transport's padding reads the wrong expert.
    """
    layer = _fp8_layer()
    experts = _grouped_experts(layer)
    rows, x, ranges = _grouped_rows([3, 3, 133], 256, wire="fp8", garbage=0.0)
    out = torch.full((256, FP8_HIDDEN), float("nan"), dtype=torch.bfloat16)
    deep_gemm.alignment = 64

    experts.layer(MOE_LAYER)(rows, out)

    live = _live_mask(256, ranges)
    expected = _grouped_reference(layer, x, rows.topk_weights, ranges)
    torch.testing.assert_close(out[live].float(), expected[live], rtol=2e-2, atol=2e-2)
    assert deep_gemm.alignment == 64


@pytest.mark.parametrize(
    ("ends", "num_rows", "alignment", "weighted"),
    [
        ([3, 3, 133], 192, 128, True),
        ([3, 3, 67], 128, 64, True),
        ([3, 3, 133], 256, 128, False),
    ],
    ids=["rows-not-whole-blocks", "other-alignment", "unweighted"],
)
def test_grouped_rows_fall_back_to_apply_when_the_grouped_gemm_cannot_take_them(
    deep_gemm, ends, num_rows, alignment, weighted
):
    """Grouped rows the in-place path cannot take (rows not a multiple of 128,
    another alignment, no weights) run through ``apply``.

    Why: they must still give the right output.
    """
    layer = _fp8_layer()
    experts = _grouped_experts(layer)
    ranges = group_row_ranges(torch.tensor(ends), alignment)
    x = torch.randn(num_rows, FP8_HIDDEN).to(FP8)
    weights = torch.rand(num_rows, 1)
    rows = RoutedRows(
        x=x,
        x_scale=torch.ones(num_rows, FP8_HIDDEN // FP8_BLOCK),
        topk_ids=None,
        topk_weights=weights if weighted else None,
        expert_ends=torch.tensor(ends, dtype=torch.int32),
        expert_alignment=alignment,
    )
    out = torch.full((num_rows, FP8_HIDDEN), float("nan"), dtype=torch.bfloat16)

    experts.layer(MOE_LAYER)(rows, out)

    assert deep_gemm.calls == []
    assert layer.quant_method.moe_kernel.fused_experts.calls == ["apply"]
    live = _live_mask(num_rows, ranges)
    reference_weights = weights if weighted else torch.ones(num_rows, 1)
    expected = _grouped_reference(layer, x.float(), reference_weights, ranges)
    torch.testing.assert_close(out[live].float(), expected[live], rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize(
    ("layer_overrides", "device", "reads_grouped"),
    [
        ({}, {}, True),
        ({}, {"scale_format": "UE8M0"}, False),
        ({}, {"capability_family": 100}, False),
        (
            {},
            {"capability_family": 100, "ue8m0": True, "scale_format": "UE8M0"},
            True,
        ),
        ({"gemm1_clamp_limit": 7.0}, {}, False),
        ({"activation": MoEActivation.GELU}, {}, False),
        ({"intermediate": 64}, {}, False),
        ({"hidden": 192}, {}, False),
        ({"kernel_cls": RecordingFP8Experts}, {}, False),
        ({"quantized": False}, {}, False),
    ],
    ids=[
        "deepgemm-sm90",
        "ue8m0-packed-scales",
        "sm100",
        "sm100-ue8m0",
        "clamped-gate",
        "not-silu",
        "intermediate-not-aligned",
        "hidden-not-aligned",
        "not-deepgemm",
        "bf16-weights",
    ],
)
def test_layers_ask_for_aligned_groups_only_where_the_grouped_gemm_applies(
    monkeypatch, layer_overrides, device, reads_grouped
):
    """The experts ask for DeepGEMM's M alignment (expert-major receive) only
    for DeepGEMM on block-128 FP8 weights, plain SiLU, scales the grouped
    GEMM reads on this device (MN-major fp32 on SM90, contiguous fp32 that
    DeepGEMM packs to UE8M0 on SM100) and aligned weight dimensions;
    otherwise 1 (token-major).

    Why: on any other kernel, scales or shape the grouped path computes garbage
    or faults.
    """
    if "scale_format" in device:
        device = {
            **device,
            "scale_format": DeepGemmQuantScaleFMT[device["scale_format"]],
        }
    CPUDeepGemm(**device).install(monkeypatch, routed_experts)

    experts = FFNRoutedExperts(_model(_fp8_layer(**layer_overrides)))

    expected = DEEP_GEMM_M_ALIGNMENT if reads_grouped else 1
    assert experts.spec.expert_alignment == expected


class CPUTritonOrDeepGemmExperts(TritonOrDeepGemmExperts):
    """vLLM's DeepGEMM-or-Triton experts class, bound without its sub-kernels."""

    def finalize_weight_and_reduce_impl(self):
        return TopKWeightAndReduceNoOP()

    def workspace_shapes(self, m, n, k, topk, global_e, local_e, meta, activation):
        return (m, topk, n), (m, topk, n), (m, k)


@pytest.mark.parametrize(
    ("intermediate", "ue8m0", "reads_grouped"),
    [(128, False, False), (512, False, False), (640, False, True), (128, True, True)],
    ids=["n128-triton", "n512-triton", "n640-deepgemm", "n128-e8m0-deepgemm"],
)
def test_triton_or_deepgemm_reads_groups_only_where_vllm_runs_deepgemm(
    monkeypatch, intermediate, ue8m0, reads_grouped
):
    """``TritonOrDeepGemmExperts`` asks for grouped rows only for an expert
    intermediate size above 512, or with E8M0 scales.

    Why: vLLM runs Triton for N <= 512 (faster on small GEMMs); the grouped
    path must not switch those layers to DeepGEMM behind vLLM's back.
    """
    CPUDeepGemm(ue8m0=ue8m0).install(monkeypatch, routed_experts)

    layer = _fp8_layer(kernel_cls=CPUTritonOrDeepGemmExperts, intermediate=intermediate)
    experts = FFNRoutedExperts(_model(layer))

    expected = DEEP_GEMM_M_ALIGNMENT if reads_grouped else 1
    assert experts.spec.expert_alignment == expected


def test_reserve_rejects_layers_with_different_workspace_dtypes(monkeypatch):
    """Why: all MoE layers share one set of workspaces; a layer whose kernel
    wants another dtype would read its workspace reinterpreted."""
    first, second = _cpu_experts(), _cpu_experts()
    monkeypatch.setattr(
        second, "workspace_dtype", lambda act_dtype: torch.float32, raising=False
    )
    layers = {0: _routed_experts(first), 1: _routed_experts(second)}
    experts = FFNRoutedExperts(
        SimpleNamespace(
            get_experts_layer_indices=lambda: tuple(layers),
            get_routed_experts=layers.__getitem__,
        )
    )

    with pytest.raises(RuntimeError, match="different workspace dtypes"):
        experts.reserve(max_rows=8, top_k=1)
