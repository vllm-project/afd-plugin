# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU tests for the routed-experts FFN executor on vLLM's modular kernels.

vLLM's GPU kernels are replaced by CPU kernels that implement the same
``FusedMoEExpertsModular`` contract, and DeepGEMM's grouped entry points by
``tests.unit.fakes.deep_gemm``; GPU parity with the real kernels is in
``tests/gpu``.
"""

from __future__ import annotations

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
        self.calls.append(
            {
                "topk_ids": topk_ids.clone(),
                "global_num_experts": global_num_experts,
                "expert_map": None if expert_map is None else expert_map.clone(),
                "expert_tokens_meta": expert_tokens_meta,
            }
        )
        output.zero_()
        for row in range(hidden_states.shape[0]):
            for k in range(topk_ids.shape[1]):
                expert = _local_slot(expert_map, topk_ids[row, k])
                if expert >= 0:
                    output[row] += topk_weights[row, k] * _expert(
                        hidden_states[row], w1[expert], w2[expert]
                    )


class CPUStandardExperts(CPUExperts):
    """A kernel in vLLM's ``Standard`` format: every id must be a valid
    expert; the expert map marks the ones held elsewhere."""

    @staticmethod
    def activation_format() -> FusedMoEActivationFormat:
        return FusedMoEActivationFormat.Standard

    def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids, **kwargs):
        assert bool((topk_ids >= 0).all()), "Standard kernels take no -1 ids"
        super().apply(output, hidden_states, w1, w2, topk_weights, topk_ids, **kwargs)


@pytest.fixture
def standard_experts_allowed(monkeypatch):
    """Put the CPU ``Standard`` kernel on the FFN's Standard allow-list."""
    name = f"{CPUStandardExperts.__module__}.{CPUStandardExperts.__qualname__}"
    monkeypatch.setattr(
        routed_experts,
        "_STANDARD_EXPERTS",
        routed_experts._STANDARD_EXPERTS | {name},
    )


def _local_slot(expert_map, expert_id):
    """The local slot of a global id, as vLLM's kernels skip routes: negative
    ids and ids the map sends to -1 run nowhere."""
    expert_id = int(expert_id)
    if expert_id < 0:
        return -1
    return expert_id if expert_map is None else int(expert_map[expert_id])


def _expert(x, w13, w2):
    gate, up = (x @ w13.T).chunk(2)
    return (torch.nn.functional.silu(gate) * up) @ w2.T


def _cpu_experts(kernel_cls=CPUExperts):
    kernel = object.__new__(kernel_cls)
    kernel.calls = []
    kernel.quant_config = SimpleNamespace(
        act_scale_is_tensor_wide=lambda scale: False,
        a1_gscale=None,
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


def _routed_experts(
    fused_experts, *, monolithic=False, hidden=HIDDEN, expert_map=EXPERT_MAP
):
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
        global_num_experts=NUM_LOCAL_EXPERTS if expert_map is None else len(expert_map),
        expert_map_manager=SimpleNamespace(expert_map=expert_map),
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
        expert_input_alignment=4,
    )
    ids = torch.tensor([[0], [0], [-1], [-1], [2], [2], [-1], [-1]], dtype=torch.int32)
    explicit = RoutedRows(x=x, x_scale=None, topk_ids=ids, topk_weights=weights)
    out = torch.full((8, HIDDEN), float("nan"))

    experts.layer(MOE_LAYER)(grouped, out)

    active = (ids >= 0).view(-1)
    torch.testing.assert_close(out[active], _reference(explicit, layer)[active])


# Four token rows of top-2 local slots; row 3 is past the received count, so
# its slots are padding whatever they say.
TOKEN_ROW_SLOTS = [[0, 2], [-1, 1], [1, -1], [2, 0]]
LIVE_TOKEN_ROWS = 3


def _token_rows():
    ids = torch.tensor(TOKEN_ROW_SLOTS, dtype=torch.int64)
    return RoutedRows(
        x=torch.randn(ids.shape[0], HIDDEN),
        x_scale=None,
        topk_ids=ids,
        topk_weights=torch.rand(ids.shape),
        psum_recv_per_rank=torch.tensor([LIVE_TOKEN_ROWS], dtype=torch.int32),
    )


def _live_reference(rows, layer):
    live_ids = rows.topk_ids.clone()
    live_ids[LIVE_TOKEN_ROWS:] = -1
    live = RoutedRows(
        x=rows.x, x_scale=None, topk_ids=live_ids, topk_weights=rows.topk_weights
    )
    return _reference(live, layer)[:LIVE_TOKEN_ROWS]


def test_padded_kernels_get_global_ids_the_layer_map_and_the_received_prefix_sum(
    cpu_experts,
):
    """A ``PaddedStandard`` kernel gets what vLLM's DeepEP V2 receive hands
    it: global ids (local slot + the rank's first expert), ``-1`` for routes
    elsewhere and for rows past the received count, the layer's own expert map
    and expert count, and the prefix sum in ``ExpertTokensMetadata``.

    Why: vLLM's kernels then run on M2N rows exactly as under native DP+EP;
    padding rows with stale ids would otherwise run as real tokens.
    """
    experts, layer = cpu_experts
    rows = _token_rows()
    out = torch.full((4, HIDDEN), float("nan"))

    experts.layer(MOE_LAYER)(rows, out)

    (call,) = layer.quant_method.moe_kernel.fused_experts.calls
    assert call["topk_ids"].tolist() == [[3, 5], [-1, 4], [4, -1], [-1, -1]]
    assert call["global_num_experts"] == len(EXPERT_MAP)
    assert call["expert_map"].tolist() == EXPERT_MAP.tolist()
    meta = call["expert_tokens_meta"]
    assert meta.psum_recv_per_rank is rows.psum_recv_per_rank
    assert meta.expert_num_tokens is None
    torch.testing.assert_close(out[:LIVE_TOKEN_ROWS], _live_reference(rows, layer))


def test_standard_kernels_get_a_sentinel_expert_instead_of_minus_one(
    standard_experts_allowed,
):
    """A ``Standard`` kernel (Marlin, CUTLASS) gets vLLM's ``Standard``
    contract: every id a valid expert, the map marking the ones held
    elsewhere. Inactive routes and padding rows become expert ``E``, which one
    extra map entry sends to ``-1``.

    Why: these kernels are not specified for ``-1`` ids; correctness must not
    rest on how they happen to treat them.
    """
    layer = _routed_experts(_cpu_experts(CPUStandardExperts))
    experts = FFNRoutedExperts(_model(layer))
    experts.reserve(max_rows=8, top_k=2)
    rows = _token_rows()
    out = torch.full((4, HIDDEN), float("nan"))

    experts.layer(MOE_LAYER)(rows, out)

    (call,) = layer.quant_method.moe_kernel.fused_experts.calls
    sentinel = len(EXPERT_MAP)
    assert call["topk_ids"].tolist() == [
        [3, 5],
        [sentinel, 4],
        [4, sentinel],
        [sentinel, sentinel],
    ]
    assert call["global_num_experts"] == sentinel + 1
    assert call["expert_map"].tolist() == [*EXPERT_MAP.tolist(), -1]
    torch.testing.assert_close(out[:LIVE_TOKEN_ROWS], _live_reference(rows, layer))


@pytest.mark.parametrize(
    ("kernel_cls", "expected_ids", "expected_map"),
    [
        (CPUExperts, [[0, 2], [-1, 1], [1, -1], [-1, -1]], None),
        (CPUStandardExperts, [[0, 2], [3, 1], [1, 3], [3, 3]], [0, 1, 2, -1]),
    ],
    ids=["padded", "standard"],
)
def test_a_single_ffn_rank_runs_without_an_expert_map(
    standard_experts_allowed, kernel_cls, expected_ids, expected_map
):
    """One FFN rank holds every expert and vLLM builds no expert map: global
    ids equal the slots; a ``Standard`` kernel still gets its sentinel map.

    Why: 2A1F deployments have no EP on the FFN.
    """
    layer = _routed_experts(_cpu_experts(kernel_cls), expert_map=None)
    experts = FFNRoutedExperts(_model(layer))
    experts.reserve(max_rows=8, top_k=2)
    rows = _token_rows()
    out = torch.full((4, HIDDEN), float("nan"))

    experts.layer(MOE_LAYER)(rows, out)

    (call,) = layer.quant_method.moe_kernel.fused_experts.calls
    assert call["topk_ids"].tolist() == expected_ids
    expert_map = call["expert_map"]
    assert (None if expert_map is None else expert_map.tolist()) == expected_map
    assert experts.spec.expert_ids == {MOE_LAYER: (0, 1, 2)}
    torch.testing.assert_close(out[:LIVE_TOKEN_ROWS], _live_reference(rows, layer))


class CPUBatchedExperts(CPUExperts):
    @staticmethod
    def activation_format() -> FusedMoEActivationFormat:
        return FusedMoEActivationFormat.BatchedExperts


class CPUOtherStandardExperts(CPUStandardExperts):
    """A Standard kernel off the allow-list (a subclass of an allowed one)."""


@pytest.mark.parametrize(
    ("kernel_cls", "binds"),
    [
        (CPUExperts, True),
        (CPUStandardExperts, True),
        (CPUOtherStandardExperts, False),
        (CPUBatchedExperts, False),
    ],
    ids=["padded", "allowed-standard", "other-standard", "batched"],
)
def test_layers_bind_padded_kernels_and_only_the_listed_standard_ones(
    standard_experts_allowed, kernel_cls, binds
):
    """Kernels that take padded rows bind, as vLLM's DeepEP V2 pairs them;
    a ``Standard`` kernel binds only from the allow-list (Marlin, CUTLASS,
    FlashInfer CUTLASS), by exact class; batched kernels never.

    Why: received rows are padded; only those kernels are known to run on
    them correctly.
    """
    layer = _routed_experts(_cpu_experts(kernel_cls))

    if binds:
        FFNRoutedExperts(_model(layer))
    else:
        with pytest.raises(RuntimeError, match="PaddedStandard"):
            FFNRoutedExperts(_model(layer))


def test_the_standard_allow_list_names_vllm_kernel_classes():
    """Why: a renamed or moved vLLM class would silently drop off the list."""
    import importlib

    for name in routed_experts._STANDARD_EXPERTS:
        module, cls_name = name.rsplit(".", 1)
        try:
            kernel_cls = getattr(importlib.import_module(module), cls_name)
        except ImportError as error:
            pytest.skip(f"{module} needs an optional package: {error}")
        assert kernel_cls.activation_format() == FusedMoEActivationFormat.Standard, name


@pytest.mark.parametrize("received", [True, False], ids=["padded", "exact"])
def test_a_tensor_wide_input_scale_reduces_over_the_received_rows_only(
    monkeypatch, received
):
    """BF16 rows for a per-tensor dynamic FP8 kernel are quantized with a
    scale over the received rows only when the buffer has padding rows, as
    vLLM's DeepEP V2 receive does (``masked_amax_scale``).

    Why: padding rows hold unspecified values; one huge stale value would
    flush every real row's FP8 input to zero.
    """
    kernel = _cpu_experts()
    kernel.quant_config.quant_dtype = FP8
    kernel.quant_config.act_scale_is_tensor_wide = lambda scale: scale is None
    masked_scale = torch.tensor([0.5])
    seen = {}

    def fake_masked_amax_scale(x, quant_dtype, *, num_valid):
        seen["num_valid"] = num_valid
        return masked_scale

    def fake_quantize(x, scale, **kwargs):
        seen["scale"] = scale
        return x, scale

    monkeypatch.setattr(routed_experts, "masked_amax_scale", fake_masked_amax_scale)
    monkeypatch.setattr(routed_experts, "moe_kernel_quantize_input", fake_quantize)
    experts = FFNRoutedExperts(_model(_routed_experts(kernel)))
    experts.reserve(max_rows=8, top_k=2)
    rows = _token_rows()
    if not received:
        rows = RoutedRows(
            x=rows.x[:LIVE_TOKEN_ROWS],
            x_scale=None,
            topk_ids=rows.topk_ids[:LIVE_TOKEN_ROWS],
            topk_weights=rows.topk_weights[:LIVE_TOKEN_ROWS],
        )

    experts.layer(MOE_LAYER)(rows, torch.empty(rows.num_rows, HIDDEN))

    if received:
        assert seen["num_valid"].tolist() == [LIVE_TOKEN_ROWS]
        assert seen["scale"] is masked_scale
    else:
        assert "num_valid" not in seen
        assert seen["scale"] is None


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
            "act_scale_is_tensor_wide": lambda scale: False,
            "a1_gscale": None,
            "use_nvfp4_w4a4": False,
            "is_scale_swizzled": False,
            "is_scale_transposed": False,
            "mx_alignment": 0,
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
    assert experts.spec.fp8_use_ue8m0 is False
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
                expert = _local_slot(expert_map, topk_ids[row, k])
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
        expert_input_alignment=DEEP_GEMM_M_ALIGNMENT,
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
    ("wire", "ue8m0"),
    [("fp8", False), ("bf16", False), ("bf16", True)],
    ids=["fp8-wire", "bf16-wire", "bf16-wire-ue8m0"],
)
def test_grouped_rows_run_in_place_with_the_routing_weight_folded(
    monkeypatch, layout, wire, ue8m0
):
    """Rows grouped per expert (128-row aligned, empty groups at the start,
    middle and end) run through DeepGEMM's grouped GEMMs in place: each live
    row is its routing weight times its expert's output. BF16 rows are
    quantized as vLLM's prepare step would (MN-major scales, UE8M0 when
    DeepGEMM uses it).

    Why: the FP8 decode path; a wrong weight fold, group start or quantization
    changes the output silently.
    """
    deep_gemm = CPUDeepGemm(ue8m0=ue8m0)
    deep_gemm.install(monkeypatch, routed_experts)
    layer = _fp8_layer()
    experts = _grouped_experts(layer)
    ends, num_rows = GROUP_LAYOUTS[layout]
    rows, x, ranges = _grouped_rows(ends, num_rows, wire=wire, garbage=1e4)
    out = torch.full((num_rows, FP8_HIDDEN), float("nan"), dtype=torch.bfloat16)

    experts.layer(MOE_LAYER)(rows, out)

    assert experts.spec.expert_alignment == DEEP_GEMM_M_ALIGNMENT
    assert deep_gemm.calls == ["grouped_gemm", "silu_mul", "grouped_gemm"]
    live = _live_mask(num_rows, ranges)
    expected = _grouped_reference(layer, x, rows.topk_weights, ranges)
    torch.testing.assert_close(out[live].float(), expected[live], rtol=2e-2, atol=2e-2)
    if wire == "bf16":
        assert deep_gemm.quantize_kwargs == [
            {"column_major_scales": True, "use_ue8m0": ue8m0}
        ]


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
        expert_input_alignment=alignment,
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
    for DeepGEMM on block-128 FP8 weights, plain SiLU, fp32 scales on SM90 and
    aligned weight dimensions; otherwise 1 (token-major).

    Why: on any other kernel, scales or shape the grouped path computes garbage
    or faults.
    """
    if "scale_format" in device:
        device = {"scale_format": DeepGemmQuantScaleFMT[device["scale_format"]]}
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


@pytest.mark.parametrize(
    ("kernel_cls", "device", "fp8_wire", "ue8m0"),
    [
        (CPUDeepGemmExperts, {"ue8m0": False}, True, False),
        (CPUDeepGemmExperts, {"ue8m0": True}, True, True),
        (RecordingFP8Experts, {"ue8m0": True}, True, True),
        (CPUDeepGemmExperts, {"ue8m0": True, "scale_format": "UE8M0"}, False, False),
    ],
    ids=["deepgemm-fp32", "deepgemm-e8m0", "triton-e8m0", "deepgemm-packed-ue8m0"],
)
def test_spec_reports_the_fp8_wire_with_vllms_scale_rounding(
    monkeypatch, kernel_cls, device, fp8_wire, ue8m0
):
    """Block-FP8 kernels accept the FP8 wire, with scales rounded as vLLM's
    quantization rounds them on this rank (``is_deep_gemm_e8m0_used``), for
    every block-FP8 kernel alike; packed UE8M0 scales (SM100 DeepGEMM) cannot
    take the wire's fp32 scales.

    Why: ``auto`` sends FP8 exactly when vLLM would quantize before
    dispatch, and Attention must quantize as vLLM does on the FFN.
    """
    if "scale_format" in device:
        device = {**device, "scale_format": DeepGemmQuantScaleFMT.UE8M0}
    CPUDeepGemm(**device).install(monkeypatch, routed_experts)

    experts = FFNRoutedExperts(_model(_fp8_layer(kernel_cls=kernel_cls)))

    assert ("fp8_block128_fp32" in experts.spec.payload_formats) == fp8_wire
    assert "bf16" in experts.spec.payload_formats
    assert experts.spec.fp8_use_ue8m0 is ue8m0
