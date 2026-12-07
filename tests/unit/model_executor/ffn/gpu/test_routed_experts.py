# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU tests for the routed-experts FFN executor on vLLM's modular kernels.

vLLM's GPU kernels are replaced by a CPU kernel that implements the same
``FusedMoEExpertsModular`` contract; GPU parity with the real kernels is in
``tests/gpu``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from vllm.model_executor.layers.fused_moe.activation import (  # noqa: E402
    MoEActivation,
)
from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (  # noqa: E402
    HummingExpertsBase,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import (  # noqa: E402
    FusedMoEActivationFormat,
    FusedMoEExpertsModular,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (  # noqa: E402
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8Config  # noqa: E402

from afd_plugin.connectors.metadata import RoutedRows  # noqa: E402
from afd_plugin.model_executor.ffn.gpu import routed_experts  # noqa: E402
from afd_plugin.model_executor.ffn.gpu.routed_experts import (  # noqa: E402
    FFNRoutedExperts,
    select_ffn_moe_backend,
)

HIDDEN = 8
INTERMEDIATE = 4
NUM_LOCAL_EXPERTS = 3
# This rank holds global experts 3, 4, 5 of 6.
EXPERT_MAP = torch.tensor([-1, -1, -1, 0, 1, 2], dtype=torch.int32)
NUM_EXPERTS = len(EXPERT_MAP)
MOE_LAYER = 1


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


def _routed_experts(
    fused_experts, *, monolithic=False, hidden=HIDDEN, num_experts=NUM_EXPERTS
):
    generator = torch.Generator().manual_seed(0)
    return SimpleNamespace(
        quant_method=SimpleNamespace(
            moe_kernel=SimpleNamespace(
                is_monolithic=monolithic, fused_experts=fused_experts
            )
        ),
        apply_router_weight_on_input=False,
        moe_config=SimpleNamespace(
            hidden_dim=hidden, hidden_dim_unpadded=None, num_experts=num_experts
        ),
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
def cpu_experts(monkeypatch):
    monkeypatch.setattr(routed_experts, "VALIDATED_EXPERTS", {"triton": (CPUExperts,)})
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
    active local experts; ``-1`` routes contribute nothing.

    Why: this is the result the connector's combine sends back to Attention;
    a wrong slot remap or a lost weight changes every token's MoE output.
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
    """Rows grouped per slot with 4-row aligned groups (ends only, no slot
    ids) on a kernel that cannot read them in place run through ``apply`` with
    the slot ids the groups imply; alignment gaps and tail rows stay inactive.

    Why: expert-major receive must keep working on every validated kernel,
    not only DeepGEMM on SM90.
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


FP8_HIDDEN = 256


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


def test_fp8_rows_reach_the_kernel_with_row_major_scales(monkeypatch):
    """FP8 rows whose scales arrive MN-major (as DeepEP returns them) reach
    the kernel with the same scales laid out row-major.

    Why: vLLM's DeepGEMM permute reads each row's scales as contiguous; fed
    the transport's MN-major scales it mixed up the groups and every FP8
    token came out garbage (GSM8K 0.0 on Qwen3-30B-A3B-FP8 over DeepEP M2N).
    """
    monkeypatch.setattr(
        routed_experts, "VALIDATED_EXPERTS", {"deep_gemm": (RecordingFP8Experts,)}
    )
    kernel = object.__new__(RecordingFP8Experts)
    kernel.quant_config = SimpleNamespace(
        quant_dtype=torch.float8_e4m3fn,
        weight_quant_dtype=torch.float8_e4m3fn,
        block_shape=[128, 128],
        per_act_token_quant=False,
        a1_scale=None,
        a2_scale=None,
    )
    kernel.inputs = []
    experts = FFNRoutedExperts(_model(_routed_experts(kernel, hidden=FP8_HIDDEN)))
    experts.reserve(max_rows=8, top_k=1)
    num_rows, groups = 4, FP8_HIDDEN // 128
    mn_major_scale = torch.rand(groups, num_rows).t()
    rows = RoutedRows(
        x=torch.zeros(num_rows, FP8_HIDDEN).to(torch.float8_e4m3fn),
        x_scale=mn_major_scale,
        topk_ids=torch.tensor([[0], [1], [2], [-1]], dtype=torch.int32),
        topk_weights=None,
    )

    experts.layer(MOE_LAYER)(rows, torch.empty(num_rows, FP8_HIDDEN))

    ((hidden_states, scale),) = kernel.inputs
    assert hidden_states.is_contiguous()
    assert scale.is_contiguous()
    torch.testing.assert_close(scale, mn_major_scale)


class RecordingHummingExperts(RecordingFP8Experts, HummingExpertsBase):
    """A Humming kernel set to FP8 block-128 input that records its routes."""

    expects_unquantized_inputs = False
    # Humming derives the problem size from kernel metadata built on a GPU.
    moe_problem_size = FusedMoEExpertsModular.moe_problem_size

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
        self.inputs.append((global_num_experts, expert_map, topk_ids.tolist()))
        output.zero_()


@pytest.mark.parametrize(
    "num_experts",
    [NUM_EXPERTS, NUM_LOCAL_EXPERTS],
    ids=["experts-on-other-ranks", "every-expert-local"],
)
def test_humming_takes_fp8_rows_with_inactive_ids_and_no_expert_map(
    monkeypatch, num_experts
):
    """A Humming kernel gets FP8 rows with -1 for inactive routes, no expert
    map, and the model's expert count.

    Why: Humming's FP8 permute asserts on any other count (Qwen3-30B-A3B-FP8,
    2 FFN ranks, failed on the first FP8 row), and vLLM's permute places
    negative ids after the local experts without a map.
    """
    monkeypatch.setattr(
        routed_experts, "VALIDATED_EXPERTS", {"humming": (RecordingHummingExperts,)}
    )
    kernel = object.__new__(RecordingHummingExperts)
    kernel.quant_config = SimpleNamespace(
        quant_dtype=torch.float8_e4m3fn,
        weight_quant_dtype=torch.float8_e4m3fn,
        block_shape=[128, 128],
        per_act_token_quant=False,
        a1_scale=None,
        a2_scale=None,
    )
    kernel.inputs = []
    layer = _routed_experts(kernel, hidden=FP8_HIDDEN, num_experts=num_experts)
    experts = FFNRoutedExperts(_model(layer))

    assert "fp8_block128_fp32" in experts.spec.payload_formats
    experts.reserve(max_rows=8, top_k=1)
    rows = RoutedRows(
        x=torch.zeros(3, FP8_HIDDEN).to(torch.float8_e4m3fn),
        x_scale=torch.rand(3, FP8_HIDDEN // 128),
        topk_ids=torch.tensor([[0], [2], [-1]], dtype=torch.int32),
        topk_weights=None,
    )

    experts.layer(MOE_LAYER)(rows, torch.empty(3, FP8_HIDDEN))

    assert kernel.inputs == [(num_experts, None, [[0], [2], [-1]])]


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
    # No in-place grouped path: expert-major groups are packed back to back.
    assert experts.spec.expert_alignment == 1
    descriptor = experts.spec.descriptor[str(MOE_LAYER)]
    assert descriptor["experts"].endswith("CPUExperts")
    assert descriptor["reads_grouped_rows"] is False


@pytest.mark.parametrize("monolithic", [False, True])
def test_binding_rejects_kernels_that_are_not_validated(monkeypatch, monolithic):
    """An unvalidated or monolithic kernel fails at startup, naming the
    validated --moe-backend values.

    Why: an unvalidated kernel may read the received rows wrongly and serve
    wrong tokens without an error.
    """
    monkeypatch.setattr(
        routed_experts,
        "VALIDATED_EXPERTS",
        {"triton": () if not monolithic else (CPUExperts,)},
    )
    layer = _routed_experts(_cpu_experts(), monolithic=monolithic)

    with pytest.raises(RuntimeError, match="moe-backend"):
        FFNRoutedExperts(_model(layer))


def _vllm_config(moe_backend, quant_config=None):
    return SimpleNamespace(
        kernel_config=SimpleNamespace(moe_backend=moe_backend),
        quant_config=quant_config,
    )


def _block_fp8():
    return Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])


@pytest.mark.parametrize(
    ("quant_config", "deep_gemm", "expected"),
    [
        (None, True, "triton"),
        (_block_fp8, True, "deep_gemm"),
        (_block_fp8, False, "triton"),
    ],
    ids=["bf16", "block-fp8", "block-fp8-without-deepgemm"],
)
def test_auto_moe_backend_resolves_to_a_validated_backend(
    monkeypatch, quant_config, deep_gemm, expected
):
    """Why: vLLM's own ``auto`` can pick a monolithic FlashInfer kernel the
    FFN rejects only after a full weight load."""
    monkeypatch.setattr(routed_experts, "is_deep_gemm_supported", lambda: deep_gemm)
    vllm_config = _vllm_config(
        "auto", quant_config() if quant_config is not None else None
    )

    assert select_ffn_moe_backend(vllm_config) == expected
    assert vllm_config.kernel_config.moe_backend == expected


def test_explicit_unvalidated_moe_backend_fails_before_load():
    with pytest.raises(RuntimeError, match="not validated"):
        select_ffn_moe_backend(_vllm_config("flashinfer_cutlass"))


@pytest.mark.parametrize(
    ("configured", "legacy", "expected"),
    [
        ("auto", "fused_experts", "triton"),
        ("auto", "deepgemm", "deep_gemm"),
        ("triton", "deepgemm", "triton"),
    ],
)
def test_deprecated_expert_backend_maps_only_while_moe_backend_is_auto(
    monkeypatch, configured, legacy, expected
):
    """Why: existing recipes set ``expert_backend``; an explicit
    ``--moe-backend`` is the newer, engine-wide choice and wins."""
    monkeypatch.setattr(routed_experts, "is_deep_gemm_supported", lambda: True)
    vllm_config = _vllm_config(configured)

    selected = select_ffn_moe_backend(vllm_config, {"expert_backend": legacy})

    assert selected == expected
