# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU tests for the routed-experts FFN executor on vLLM's modular kernels.

vLLM's GPU kernels are replaced by CPU kernels that implement the same
``FusedMoEExpertsModular`` contract, and DeepGEMM's grouped entry points by
``tests.unit.fakes.deep_gemm``; each layer runs as vLLM's own
``FusedMoEKernel`` of the wire's prepare/finalize. GPU parity with the real
kernels is in ``tests/gpu``.
"""

from __future__ import annotations

import importlib
import inspect
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from vllm.model_executor.custom_op import op_registry_oot  # noqa: E402
from vllm.model_executor.layers.fused_moe.activation import (  # noqa: E402
    MoEActivation,
)
from vllm.model_executor.layers.fused_moe.config import (  # noqa: E402
    FusedMoEConfig,
)
from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import (  # noqa: E402
    DeepGemmExperts,
)
from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (  # noqa: E402
    HummingExpertsBase,
)
from vllm.model_executor.layers.fused_moe.experts.triton_deep_gemm_moe import (  # noqa: E402
    TritonOrDeepGemmExperts,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import (  # noqa: E402
    FusedMoEActivationFormat,
    FusedMoEExpertsModular,
    FusedMoEKernelModularImpl,
)
from vllm.model_executor.layers.fused_moe.routed_experts import (  # noqa: E402
    RoutedExperts,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (  # noqa: E402
    TopKWeightAndReduceNoOP,
)
from vllm.platforms import current_platform  # noqa: E402
from vllm.utils.deep_gemm import DeepGemmQuantScaleFMT  # noqa: E402
from vllm.v1.worker.workspace import (  # noqa: E402
    current_workspace_manager,
    init_workspace_manager,
    is_workspace_manager_initialized,
    reset_workspace_manager,
)

from afd_plugin.connectors.metadata import RoutedRows  # noqa: E402
from afd_plugin.model_executor.ffn.gpu import routed_experts  # noqa: E402
from afd_plugin.model_executor.ffn.gpu.routed_experts import (  # noqa: E402
    DecomposedRoutedExperts,
    FFNRoutedExperts,
    decomposed_routed_experts,
)
from afd_plugin.model_executor.ffn.gpu.wires import (  # noqa: E402
    DeepEPV2WorkerPrepareAndFinalize,
    deep_v2,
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
NUM_EXPERTS = len(EXPERT_MAP)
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

    @staticmethod
    def check_ids(topk_ids):
        """What this kernel format accepts as ids (padded rows: any)."""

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
        self.check_ids(topk_ids)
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
    """A kernel in vLLM's ``Standard`` format (Marlin, CUTLASS): every id must
    be a valid expert; the expert map marks the ones held elsewhere."""

    @staticmethod
    def activation_format() -> FusedMoEActivationFormat:
        return FusedMoEActivationFormat.Standard

    @staticmethod
    def check_ids(topk_ids):
        assert bool((topk_ids >= 0).all()), "Standard kernels take no -1 ids"


class CPUOtherStandardExperts(CPUStandardExperts):
    """A Standard kernel off the allow-list (a subclass of an allowed one)."""


@pytest.fixture
def standard_experts_allowed(monkeypatch):
    """Put the CPU ``Standard`` kernel on the FFN's Standard allow-list."""
    name = f"{CPUStandardExperts.__module__}.{CPUStandardExperts.__qualname__}"
    monkeypatch.setattr(
        routed_experts,
        "_STANDARD_EXPERTS",
        routed_experts._STANDARD_EXPERTS | {name},
    )


@pytest.fixture(autouse=True)
def workspace_manager():
    """vLLM's workspace manager on the CPU, as the FFN worker initializes it
    on its device; vLLM's CPU platform allocates workspaces directly."""
    if current_platform.is_cpu() or is_workspace_manager_initialized():
        yield
        return
    init_workspace_manager(torch.device("cpu"))
    try:
        yield
    finally:
        reset_workspace_manager()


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


def _new_kernel(kernel_cls, quant_config):
    """A kernel object as vLLM's oracle builds it, without its GPU setup."""
    kernel = object.__new__(kernel_cls)
    kernel.calls = []
    kernel.quant_config = quant_config
    # FusedMoEKernel reads the parallel config (None: no DP+EP on the FFN).
    kernel.moe_config = SimpleNamespace(moe_parallel_config=None)
    return kernel


def _cpu_experts(kernel_cls=CPUExperts):
    return _new_kernel(
        kernel_cls,
        SimpleNamespace(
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
        ),
    )


def _routed_experts(
    fused_experts,
    *,
    monolithic=False,
    hidden=HIDDEN,
    expert_map=EXPERT_MAP,
    in_dtype=torch.float32,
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
            hidden_dim=hidden, hidden_dim_unpadded=None, in_dtype=in_dtype
        ),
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


@pytest.mark.parametrize(
    ("kernel_cls", "expert_map", "expected_ids", "expected_map"),
    [
        (
            CPUExperts,
            EXPERT_MAP,
            [[3, 5], [-1, 4], [4, -1], [-1, -1]],
            EXPERT_MAP.tolist(),
        ),
        (
            CPUStandardExperts,
            EXPERT_MAP,
            [[3, 5], [6, 4], [4, 6], [6, 6]],
            [*EXPERT_MAP.tolist(), -1],
        ),
        (CPUExperts, None, [[0, 2], [-1, 1], [1, -1], [-1, -1]], None),
        (CPUStandardExperts, None, [[0, 2], [3, 1], [1, 3], [3, 3]], [0, 1, 2, -1]),
    ],
    ids=["padded", "standard", "padded-one-rank", "standard-one-rank"],
)
def test_kernels_get_the_ids_map_and_prefix_sum_of_their_vllm_contract(
    standard_experts_allowed, kernel_cls, expert_map, expected_ids, expected_map
):
    """Each layer runs as vLLM's ``FusedMoEKernel`` of its own kernel on the
    wire of the kernel's format, and gets the received prefix sum in
    ``ExpertTokensMetadata``:

    - ``PaddedStandard`` (vLLM's DeepEP V2 receive): global ids (local slot +
      the rank's first expert), ``-1`` for routes elsewhere and rows past the
      received count, the layer's own expert map and expert count.
    - ``Standard`` (Marlin, CUTLASS): every id a valid expert; inactive routes
      and padding rows go to a sentinel expert ``E``, which one extra map entry
      sends to ``-1``.
    - One FFN rank (2A1F, no EP): vLLM builds no map; global ids equal the
      slots, and a ``Standard`` kernel still gets its sentinel map.

    Why: vLLM's kernels then run on M2N rows exactly as under native DP+EP;
    padding rows with stale ids would otherwise run as real tokens, and
    ``Standard`` kernels are not specified for ``-1`` ids.
    """
    layer = _routed_experts(_cpu_experts(kernel_cls), expert_map=expert_map)
    experts = FFNRoutedExperts(_model(layer))
    experts.reserve(max_rows=8, top_k=2)
    rows = _token_rows()
    out = torch.full((4, HIDDEN), float("nan"))

    experts.layer(MOE_LAYER)(rows, out)

    # The layer's own kernel (vLLM's forward path) is the one that ran.
    (call,) = layer.quant_method.moe_kernel.fused_experts.calls
    assert call["topk_ids"].tolist() == expected_ids
    if expected_map is None:
        assert call["expert_map"] is None
        assert call["global_num_experts"] == NUM_LOCAL_EXPERTS
    else:
        assert call["expert_map"].tolist() == expected_map
        assert call["global_num_experts"] == len(expected_map)
    meta = call["expert_tokens_meta"]
    assert meta.psum_recv_per_rank is rows.psum_recv_per_rank
    assert meta.expert_num_tokens is None
    first = 0 if expert_map is None else 3
    assert experts.spec.expert_ids == {MOE_LAYER: (first, first + 1, first + 2)}
    wire = "standard" if kernel_cls is CPUStandardExperts else "deepep_v2"
    assert experts.spec.wires == frozenset({wire})
    torch.testing.assert_close(out[:LIVE_TOKEN_ROWS], _live_reference(rows, layer))


class CPUBatchedExperts(CPUExperts):
    @staticmethod
    def activation_format() -> FusedMoEActivationFormat:
        return FusedMoEActivationFormat.BatchedExperts


@pytest.mark.parametrize(
    ("kernel", "message"),
    [
        ("other-standard", "PaddedStandard rows .*--moe-backend"),
        ("batched", "PaddedStandard rows .*--moe-backend"),
        ("monolithic", "moe-backend"),
        ("none", "moe-backend"),
    ],
)
def test_layers_without_a_kernel_for_received_rows_fail_naming_the_backend(
    standard_experts_allowed, kernel, message
):
    """A ``Standard`` kernel off the allow-list (matched by exact class), a
    batched kernel, a monolithic kernel or none fails at startup, naming
    ``--moe-backend``.

    Why: received rows are padded, and only the kernels that take padded
    rows or are listed are known to run on them correctly; a monolithic
    kernel would route the already-routed rows again.
    """
    kernel_cls = {
        "other-standard": CPUOtherStandardExperts,
        "batched": CPUBatchedExperts,
    }.get(kernel, CPUExperts)
    layer = _routed_experts(_cpu_experts(kernel_cls), monolithic=kernel == "monolithic")
    if kernel == "none":
        layer.quant_method.moe_kernel = None

    with pytest.raises(RuntimeError, match=message):
        FFNRoutedExperts(_model(layer))


def test_the_standard_allow_list_names_vllm_kernel_classes():
    """Why: a renamed or moved vLLM class would silently drop off the list."""
    for name in routed_experts._STANDARD_EXPERTS:
        module, cls_name = name.rsplit(".", 1)
        try:
            kernel_cls = getattr(importlib.import_module(module), cls_name)
        except ImportError as error:
            pytest.skip(f"{module} needs an optional package: {error}")
        assert kernel_cls.activation_format() == FusedMoEActivationFormat.Standard, name


def test_prepare_reads_only_the_rows_it_is_bound_to():
    """Why: a prepare step outside ``receiving`` would read another layer's or
    micro-batch's rows."""
    prepare_finalize = DeepEPV2WorkerPrepareAndFinalize(
        rank_expert_offset=0,
        num_local_experts=NUM_LOCAL_EXPERTS,
        num_experts=NUM_LOCAL_EXPERTS,
        buffers=deep_v2.ReceiveBuffers(),
    )
    rows = _token_rows()

    with pytest.raises(RuntimeError, match="only inside receiving"):
        prepare_finalize.bound_rows()
    with prepare_finalize.receiving(rows):
        assert prepare_finalize.bound_rows() is rows
        with (
            pytest.raises(RuntimeError, match="already bound"),
            prepare_finalize.receiving(rows),
        ):
            pass
    with pytest.raises(RuntimeError, match="only inside receiving"):
        prepare_finalize.bound_rows()


# The private steps of FusedMoEKernel.apply the FFN calls one by one, with
# the parameters it passes (vLLM v0.34.0 and main).
IMPL_STEP_PARAMETERS = {
    "_prepare": [
        "hidden_states",
        "topk_weights",
        "topk_ids",
        "global_num_experts",
        "expert_map",
        "apply_router_weight_on_input",
    ],
    "_fused_experts": [
        "in_dtype",
        "a1q",
        "a1q_scale",
        "w1",
        "w2",
        "topk_weights",
        "topk_ids",
        "activation",
        "global_num_experts",
        "local_num_experts",
        "expert_map",
        "apply_router_weight_on_input",
        "expert_tokens_meta",
        "output_alias",
    ],
    "_finalize": [
        "output",
        "fused_out",
        "hidden_states",
        "topk_weights",
        "topk_ids",
        "apply_router_weight_on_input",
        "shared_experts",
        "shared_experts_input",
    ],
}


@pytest.mark.parametrize("step", IMPL_STEP_PARAMETERS)
def test_the_kernel_steps_the_ffn_calls_keep_their_vllm_signature(step):
    """Why: they are vLLM's private API; a vLLM upgrade that changes them must
    fail here, not pass arguments to the wrong parameters on the GPU."""
    parameters = list(
        inspect.signature(getattr(FusedMoEKernelModularImpl, step)).parameters
    )

    assert parameters == ["self", *IMPL_STEP_PARAMETERS[step]]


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
    # vLLM's masked_amax_scale is a Triton kernel (GPU tensors only), so the
    # CPU test checks the rows it is handed; tests/gpu checks the outcome.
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

    monkeypatch.setattr(deep_v2, "masked_amax_scale", fake_masked_amax_scale)
    monkeypatch.setattr(deep_v2, "moe_kernel_quantize_input", fake_quantize)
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
    kernel = _new_kernel(RecordingFP8Experts, _fp8_input_config())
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


class RecordingHummingExperts(RecordingFP8Experts, HummingExpertsBase):
    """A Humming kernel that records the routes it is handed. FP8 block-128
    input by default; BF16 input defers the quantization to the kernel."""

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
        self.inputs.append(
            (
                global_num_experts,
                None if expert_map is None else expert_map.tolist(),
                topk_ids.tolist(),
            )
        )
        output.zero_()


def _humming_rows(kind: str) -> RoutedRows:
    """Four rows for local slots 0, 2, 2 and one inactive route."""
    if kind == "fp8-token-major":
        return RoutedRows(
            x=torch.zeros(4, FP8_HIDDEN).to(FP8),
            x_scale=torch.rand(4, FP8_HIDDEN // FP8_BLOCK),
            topk_ids=torch.tensor([[0], [2], [2], [-1]], dtype=torch.int32),
            topk_weights=None,
        )
    if kind == "bf16-token-major":
        return RoutedRows(
            x=torch.zeros(4, FP8_HIDDEN, dtype=torch.bfloat16),
            x_scale=None,
            topk_ids=torch.tensor([[0], [2], [2], [-1]], dtype=torch.int32),
            topk_weights=None,
        )
    # Rows grouped per slot: slot 0 holds row 0, slot 1 none, slot 2 rows 1-2;
    # row 3 is past the last group.
    return RoutedRows(
        x=torch.zeros(4, FP8_HIDDEN, dtype=torch.bfloat16),
        x_scale=None,
        topk_ids=None,
        topk_weights=None,
        expert_ends=torch.tensor([1, 1, 3], dtype=torch.int32),
    )


@pytest.mark.parametrize(
    ("expert_map", "expected"),
    [
        (EXPERT_MAP, (NUM_EXPERTS, EXPERT_MAP.tolist(), [[3], [5], [5], [-1]])),
        (None, (NUM_LOCAL_EXPERTS, None, [[0], [2], [2], [-1]])),
    ],
    ids=["experts-on-other-ranks", "every-expert-local"],
)
@pytest.mark.parametrize(
    "rows_kind", ["fp8-token-major", "bf16-token-major", "bf16-grouped"]
)
def test_humming_gets_the_deepep_v2_ids_map_and_expert_count(
    expert_map, expected, rows_kind
):
    """A Humming kernel reads the ``deepep_v2`` wire and gets what vLLM's
    DeepEP V2 receive hands it: global ids, ``-1`` for inactive routes, the
    layer's expert map and the model's expert count, for FP8 and BF16 rows,
    token-major or grouped, and also when this rank holds every expert.

    Why: Humming's permute scratch has the model's expert count, so its FP8
    permute asserts on a smaller count (Qwen3-30B-A3B-FP8, 2 FFN ranks,
    failed on the first FP8 row when the FFN passed ``E_local + 1``).
    """
    fp8 = rows_kind.startswith("fp8")
    kernel = _new_kernel(
        RecordingHummingExperts, _fp8_input_config(quant_dtype=FP8 if fp8 else None)
    )
    # Without VLLM_HUMMING_INPUT_QUANT_CONFIG Humming quantizes (or not)
    # inside apply.
    kernel.expects_unquantized_inputs = not fp8
    kernel.inputs = []
    layer = _routed_experts(kernel, hidden=FP8_HIDDEN, expert_map=expert_map)
    experts = FFNRoutedExperts(_model(layer))
    experts.reserve(max_rows=8, top_k=1)

    experts.layer(MOE_LAYER)(_humming_rows(rows_kind), torch.empty(4, FP8_HIDDEN))

    assert experts.spec.wires == frozenset({"deepep_v2"})
    assert kernel.inputs == [expected]


@pytest.mark.parametrize(
    ("fp8_input", "formats"),
    [(True, {"bf16", "fp8_block128_fp32"}), (False, {"bf16"})],
    ids=["fp8-input-config", "bf16-activations"],
)
def test_humming_offers_the_fp8_payload_only_with_fp8_input(fp8_input, formats):
    """Humming offers the FP8 payload only when it takes block-128 FP8 input.

    Why: Humming keeps BF16 activations unless the FFN sets
    VLLM_HUMMING_INPUT_QUANT_CONFIG; then the FP8 payload must fail the
    handshake instead of reaching a kernel that cannot read it.
    """
    kernel = _new_kernel(
        RecordingHummingExperts,
        _fp8_input_config(quant_dtype=FP8 if fp8_input else None),
    )
    kernel.expects_unquantized_inputs = not fp8_input
    kernel.inputs = []

    experts = FFNRoutedExperts(_model(_routed_experts(kernel, hidden=FP8_HIDDEN)))

    assert experts.spec.payload_formats == frozenset(formats)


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


def test_spec_reports_the_payload_wire_and_kernels_of_bf16_experts(cpu_experts):
    """Why: the connector's handshake checks the payload format against what
    the kernels accept, and the wires and weight placement against what it
    delivers, so an FFN reading the rows another way fails the handshake
    instead of computing garbage."""
    experts, _ = cpu_experts

    spec = experts.spec
    assert spec.payload_formats == frozenset({"bf16"})
    assert spec.fp8_use_ue8m0 is False
    # No in-place grouped path: the connector delivers token-major rows.
    assert spec.expert_alignment == 1
    assert spec.weight_application == "finalize"
    descriptor = spec.descriptor[str(MOE_LAYER)]
    assert descriptor["experts"].endswith("CPUExperts")
    assert descriptor["wire"] == "deepep_v2"
    assert descriptor["reads_grouped_rows"] is False
    mapping = spec.to_mapping()
    assert mapping["wires"] == ["deepep_v2"]
    assert mapping["weight_application"] == "finalize"


# -- The decomposed RoutedExperts hook (every model) -------------------------


@pytest.fixture
def recorded_routed_experts(monkeypatch):
    """vLLM's RoutedExperts constructor, recording the class built and the
    flag the MoE oracle reads when the constructor picks the kernel."""
    built = []

    def record(self, layer_name, params_dtype, moe_config, *args, **kwargs):
        built.append(
            (
                type(self),
                moe_config.require_decomposed_backend,
                moe_config.activation_format,
            )
        )

    monkeypatch.setattr(RoutedExperts, "__init__", record)
    return built


def _moe_config(
    *, deepep_v2=False, batched=False, moe_backend="auto", cls=FusedMoEConfig
):
    """vLLM's FusedMoEConfig with only what its activation format reads."""
    config = object.__new__(cls)
    config.require_decomposed_backend = False
    config.moe_backend = moe_backend
    config.moe_parallel_config = SimpleNamespace(
        use_deepep_ll_kernels=batched,
        use_nixl_ep_kernels=False,
        use_deepep_v2_kernels=deepep_v2,
    )
    return config


def _build_routed_experts(config=None):
    config = config or _moe_config()
    RoutedExperts("model.layers.0.mlp.experts", torch.bfloat16, config, None, None)
    return config


def test_every_routed_experts_built_meanwhile_asks_for_a_modular_kernel(
    recorded_routed_experts,
):
    """Inside ``decomposed_routed_experts``, constructing ``RoutedExperts``
    builds ``DecomposedRoutedExperts`` with ``require_decomposed_backend`` set
    and the ``PaddedStandard`` activation format before the kernel is picked;
    outside it, vLLM's own class and format.

    Why: covers every model without a per-model hook; vLLM's oracle then picks
    the kernel it would pick for native DeepEP V2 (``auto`` picks DeepGEMM,
    not FlashInfer CUTLASS).
    """
    with decomposed_routed_experts():
        _build_routed_experts()
    _build_routed_experts()

    assert recorded_routed_experts == [
        (DecomposedRoutedExperts, True, FusedMoEActivationFormat.PaddedStandard),
        (RoutedExperts, False, FusedMoEActivationFormat.Standard),
    ]


@pytest.mark.parametrize(
    ("config_kwargs", "expected"),
    [
        ({}, FusedMoEActivationFormat.PaddedStandard),
        ({"deepep_v2": True}, FusedMoEActivationFormat.PaddedStandard),
        ({"batched": True}, FusedMoEActivationFormat.BatchedExperts),
        ({"moe_backend": "marlin"}, FusedMoEActivationFormat.Standard),
    ],
    ids=["standard", "deepep-v2", "batched", "explicit-backend"],
)
def test_received_rows_turn_only_the_standard_format_into_padded_rows(
    recorded_routed_experts, config_kwargs, expected
):
    """``auto`` gets the padded rows native DeepEP V2 has; an explicit backend
    keeps ``Standard`` so it may name a ``Standard`` kernel.

    Why: the override must only add the padding contract native DeepEP V2
    has; a batched format stays batched (it fails at binding, by name)."""
    with decomposed_routed_experts():
        config = _build_routed_experts(_moe_config(**config_kwargs))

    assert config.activation_format == expected
    assert isinstance(config, FusedMoEConfig)


def test_decomposed_routed_experts_rejects_another_moe_config_class(
    recorded_routed_experts,
):
    """Why: a subclass of vLLM's FusedMoEConfig may compute the format its own
    way; silently replacing its class would drop that."""

    class OtherMoEConfig(FusedMoEConfig):
        pass

    with (
        pytest.raises(RuntimeError, match="OtherMoEConfig"),
        decomposed_routed_experts(),
    ):
        _build_routed_experts(_moe_config(cls=OtherMoEConfig))
    assert recorded_routed_experts == []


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
    kernel = _new_kernel(
        kernel_cls,
        _fp8_input_config(w1_scale=w13_scale, w2_scale=w2_scale, **quant_overrides),
    )
    kernel.inputs = kernel.calls
    layer = _routed_experts(kernel, hidden=hidden, in_dtype=torch.bfloat16)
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


@pytest.mark.parametrize("grouped", [False, True], ids=["kernel", "grouped"])
def test_reserve_grows_vllms_workspaces_so_a_locked_run_fits(monkeypatch, grouped):
    """After ``reserve``, the most rows the connector delivers run with vLLM's
    workspace manager locked, on the kernel and the grouped path alike.

    Why: CUDA graph capture must not grow the workspace.
    """
    if current_platform.is_cpu():
        pytest.skip("vLLM's CPU platform takes no workspaces from the manager")
    if grouped:
        CPUDeepGemm().install(monkeypatch, routed_experts)
        layer = _fp8_layer()
        rows, _, _ = _grouped_rows([3, 3, 133], 256, wire="fp8", garbage=0.0)
        out = torch.empty((256, FP8_HIDDEN), dtype=torch.bfloat16)
    else:
        layer = _routed_experts(_cpu_experts())
        rows = _token_rows()
        out = torch.empty((rows.num_rows, HIDDEN))
    experts = FFNRoutedExperts(_model(layer))
    experts.reserve(max_rows=rows.num_rows, top_k=rows.top_k)
    manager = current_workspace_manager()
    manager.lock()
    try:
        experts.layer(MOE_LAYER)(rows, out)
    finally:
        manager.unlock()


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
