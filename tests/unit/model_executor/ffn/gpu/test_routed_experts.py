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
    HummingGroupedExperts,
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
from tests.unit.fakes.expert_ids import (  # noqa: E402
    globalize_topk_ids as fake_globalize_topk_ids,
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
    """A kernel in vLLM's ``Standard`` format (Marlin): every id must be a
    valid expert; the expert map marks the ones held elsewhere."""

    @staticmethod
    def activation_format() -> FusedMoEActivationFormat:
        return FusedMoEActivationFormat.Standard

    @staticmethod
    def check_ids(topk_ids):
        assert bool((topk_ids >= 0).all()), "Standard kernels take no -1 ids"


class CPUOtherStandardExperts(CPUStandardExperts):
    """A Standard kernel off the allow-list (a subclass of an allowed one)."""


class CPUUnmaskedExperts(CPUExperts):
    """A PaddedStandard kernel on the block-list (vLLM's TritonWNA16Experts:
    a subclass of an accepted kernel that sums the routes it skipped)."""


class CPUHummingExperts(CPUExperts, HummingExpertsBase):
    """vLLM's Humming kernel class with the CPU kernel's contract."""

    expects_unquantized_inputs = False
    # Humming derives the problem size from kernel metadata built on a GPU.
    moe_problem_size = FusedMoEExpertsModular.moe_problem_size


@pytest.fixture
def standard_experts_allowed(monkeypatch):
    """Put the CPU ``Standard`` kernel on the FFN's Standard allow-list."""
    name = f"{CPUStandardExperts.__module__}.{CPUStandardExperts.__qualname__}"
    monkeypatch.setattr(
        routed_experts,
        "STANDARD_EXPERTS",
        routed_experts.STANDARD_EXPERTS | {name},
    )


@pytest.fixture
def unmasked_experts_blocked(monkeypatch):
    """Put the CPU unmasked kernel on the FFN's PaddedStandard block-list."""
    name = f"{CPUUnmaskedExperts.__module__}.{CPUUnmaskedExperts.__qualname__}"
    monkeypatch.setattr(
        routed_experts,
        "UNMASKED_PADDED_EXPERTS",
        routed_experts.UNMASKED_PADDED_EXPERTS | {name},
    )


@pytest.fixture(autouse=True)
def cpu_expert_ids(monkeypatch):
    """The wire's global ids on CPU tensors: the Triton kernel's rule in
    torch ops (the kernel itself is checked in ``tests/gpu``)."""
    monkeypatch.setattr(deep_v2, "globalize_topk_ids", fake_globalize_topk_ids)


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
    "topk_ids",
    [
        # Grouped (token, expert) rows: one route per row, a tail row inactive.
        [[0], [0], [2], [-1]],
        # Token rows: top-2 routes per row, some on other ranks.
        [[0, 2], [-1, 1], [1, -1], [-1, -1]],
    ],
    ids=["grouped", "token-top2"],
)
def test_layer_experts_return_the_weighted_sum_of_active_local_experts(
    cpu_experts, topk_ids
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
        topk_weights=torch.rand(ids.shape),
    )
    out = torch.full((ids.shape[0], HIDDEN), float("nan"))

    experts.layer(MOE_LAYER)(rows, out)

    active = (ids >= 0).any(dim=1)
    torch.testing.assert_close(out[active], _reference(rows, layer)[active])


def test_aligned_grouped_rows_fall_back_to_apply_on_kernels_without_a_grouped_path(
    cpu_experts,
):
    """Aligned grouped rows (ends only) on a kernel without a grouped path run
    through ``apply`` with the implied slot ids and per-expert counts; gaps
    and tail rows stay inactive.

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
    # As vLLM's expanded DeepEP V2 receive, every kernel gets the counts.
    (call,) = layer.quant_method.moe_kernel.fused_experts.calls
    assert call["expert_tokens_meta"].expert_num_tokens.tolist() == [2, 0, 2]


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
        (
            CPUHummingExperts,
            EXPERT_MAP,
            [[3, 5], [-1, 4], [4, -1], [-1, -1]],
            EXPERT_MAP.tolist(),
        ),
    ],
    ids=["padded", "standard", "padded-one-rank", "standard-one-rank", "humming"],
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
    - ``Standard`` (Marlin): every id a valid expert; inactive routes
      and padding rows go to a sentinel expert ``E``, which one extra map entry
      sends to ``-1``.
    - One FFN rank (2A1F, no EP): vLLM builds no map; global ids equal the
      slots, and a ``Standard`` kernel still gets its sentinel map.

    Why: vLLM's kernels then run on M2N rows exactly as under native DP+EP;
    padding rows with stale ids would otherwise run as real tokens, and
    ``Standard`` kernels are not specified for ``-1`` ids. Humming sizes its
    permute scratch by the model's expert count (its FP8 permute asserted
    when the FFN passed ``E_local + 1``).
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
    assert experts.spec.descriptor[str(MOE_LAYER)]["wire"] == wire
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
        ("unmasked", "vllm-project/vllm#54083.*--moe-backend"),
        ("monolithic", "moe-backend"),
        ("none", "moe-backend"),
    ],
)
def test_layers_without_a_kernel_for_received_rows_fail_naming_the_backend(
    standard_experts_allowed, unmasked_experts_blocked, kernel, message
):
    """A ``Standard`` kernel off the allow-list (matched by exact class), a
    batched kernel, a blocked PaddedStandard kernel (its vLLM bug cited), a
    monolithic kernel or none fails at startup, naming ``--moe-backend``.

    Why: received rows are padded, and only the kernels that take padded
    rows or are listed are known to run on them correctly; a kernel that sums
    the routes it skipped adds stale rows with no error; a monolithic kernel
    would route the already-routed rows again.
    """
    kernel_cls = {
        "other-standard": CPUOtherStandardExperts,
        "batched": CPUBatchedExperts,
        "unmasked": CPUUnmaskedExperts,
    }.get(kernel, CPUExperts)
    layer = _routed_experts(_cpu_experts(kernel_cls), monolithic=kernel == "monolithic")
    if kernel == "none":
        layer.quant_method.moe_kernel = None

    with pytest.raises(RuntimeError, match=message):
        FFNRoutedExperts(_model(layer))


def test_the_standard_allow_list_names_vllm_kernel_classes():
    """Why: a renamed or moved vLLM class would silently drop off the list."""
    for name in routed_experts.STANDARD_EXPERTS:
        module, cls_name = name.rsplit(".", 1)
        kernel_cls = getattr(importlib.import_module(module), cls_name)
        assert kernel_cls.activation_format() == FusedMoEActivationFormat.Standard, name


def test_the_unmasked_block_list_names_vllm_padded_kernel_classes():
    """Why: a renamed or moved vLLM class would silently drop off the list
    and run again on the deepep_v2 wire."""
    for name in routed_experts.UNMASKED_PADDED_EXPERTS:
        module, cls_name = name.rsplit(".", 1)
        kernel_cls = getattr(importlib.import_module(module), cls_name)
        assert kernel_cls.activation_format().is_superset(
            FusedMoEActivationFormat.PaddedStandard
        ), name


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
        topk_weights=torch.ones(num_rows, 1),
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
        topk_weights=torch.ones(9, 1),
    )

    with pytest.raises(RuntimeError, match="reserve"):
        experts.layer(MOE_LAYER)(rows, torch.empty(9, HIDDEN))


def test_spec_reports_the_bf16_wire_and_token_major_rows_of_bf16_experts(
    cpu_experts,
):
    """Why: every rank adopts the wire format and receive layout the FFN's
    experts report, and the handshake compares the kernel descriptor across
    FFN ranks."""
    experts, _ = cpu_experts

    spec = experts.spec
    assert (spec.payload_format, spec.fp8_use_ue8m0, spec.expert_alignment) == (
        "bf16",
        False,
        1,
    )
    descriptor = spec.descriptor[str(MOE_LAYER)]
    assert descriptor["experts"].endswith("CPUExperts")
    assert descriptor["reads_grouped_rows"] is False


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


def _moe_config(*, deepep_v2=False, batched=False, moe_backend="auto"):
    """vLLM's FusedMoEConfig with only what its activation format reads."""
    config = object.__new__(FusedMoEConfig)
    config.require_decomposed_backend = False
    config.moe_backend = moe_backend
    config.moe_parallel_config = SimpleNamespace(
        use_deepep_ll_kernels=batched,
        use_nixl_ep_kernels=False,
        use_mooncake_ep_kernels=False,
        use_alltoall_batched_kernels=False,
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
        ({"deepep_v2": True}, FusedMoEActivationFormat.PaddedStandard),
        ({"batched": True}, FusedMoEActivationFormat.BatchedExperts),
        ({"moe_backend": "marlin"}, FusedMoEActivationFormat.Standard),
    ],
    ids=["deepep-v2", "batched", "explicit-backend"],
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
    ("ends", "num_rows", "alignment"),
    [([3, 3, 133], 192, 128), ([3, 3, 67], 128, 64)],
    ids=["rows-not-whole-blocks", "other-alignment"],
)
def test_grouped_rows_fall_back_to_apply_when_the_grouped_gemm_cannot_take_them(
    deep_gemm, ends, num_rows, alignment
):
    """Grouped rows the in-place path cannot take (rows not a multiple of 128,
    another alignment) run through ``apply``.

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
        topk_weights=weights,
        expert_ends=torch.tensor(ends, dtype=torch.int32),
        expert_input_alignment=alignment,
    )
    out = torch.full((num_rows, FP8_HIDDEN), float("nan"), dtype=torch.bfloat16)

    experts.layer(MOE_LAYER)(rows, out)

    assert deep_gemm.calls == []
    assert layer.quant_method.moe_kernel.fused_experts.calls == ["apply"]
    live = _live_mask(num_rows, ranges)
    expected = _grouped_reference(layer, x.float(), weights, ranges)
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


class QuantizingInApplyExperts(RecordingFP8Experts):
    """A block-FP8 kernel that quantizes its BF16 input itself."""

    expects_unquantized_inputs = True


@pytest.mark.parametrize(
    ("kernel_cls", "device", "fp8_wire", "ue8m0"),
    [
        (CPUDeepGemmExperts, {"ue8m0": False}, True, False),
        (CPUDeepGemmExperts, {"ue8m0": True}, True, True),
        (RecordingFP8Experts, {"ue8m0": True}, True, True),
        (CPUDeepGemmExperts, {"ue8m0": True, "scale_format": "UE8M0"}, False, False),
        (QuantizingInApplyExperts, {"ue8m0": False}, False, False),
    ],
    ids=[
        "deepgemm-fp32",
        "deepgemm-e8m0",
        "triton-e8m0",
        "deepgemm-packed-ue8m0",
        "quantizes-in-apply",
    ],
)
def test_spec_reports_the_fp8_wire_with_vllms_scale_rounding(
    monkeypatch, kernel_cls, device, fp8_wire, ue8m0
):
    """Block-FP8 kernels take the FP8 wire, with scales rounded as vLLM's
    quantization rounds them on this rank (``is_deep_gemm_e8m0_used``), for
    every block-FP8 kernel alike. Packed UE8M0 scales (SM100 DeepGEMM) cannot
    take the wire's fp32 scales, and a kernel that quantizes inside ``apply``
    (Humming without VLLM_HUMMING_INPUT_QUANT_CONFIG) takes BF16.

    Why: the wire is FP8 exactly when vLLM's DeepEP V2 would quantize before
    dispatch, and Attention must quantize as vLLM does on the FFN.
    """
    if "scale_format" in device:
        device = {**device, "scale_format": DeepGemmQuantScaleFMT.UE8M0}
    CPUDeepGemm(**device).install(monkeypatch, routed_experts)

    experts = FFNRoutedExperts(_model(_fp8_layer(kernel_cls=kernel_cls)))

    assert experts.spec.payload_format == ("fp8_block128_fp32" if fp8_wire else "bf16")
    assert experts.spec.fp8_use_ue8m0 is ue8m0


# -- The packed grouped Humming path -----------------------------------------


class CPUHummingGroupedExperts(HummingGroupedExperts):
    """vLLM's ``HummingGroupedExperts`` class with CPU ``process_input`` and
    ``humming_forward`` executing packed contiguous expert slices."""

    expects_unquantized_inputs = False
    moe_problem_size = FusedMoEExpertsModular.moe_problem_size

    def finalize_weight_and_reduce_impl(self):
        return TopKWeightAndReduceNoOP()

    def workspace_shapes(self, m, n, k, topk, global_e, local_e, meta, activation):
        rows = m * topk
        return (
            (rows * 2 * INTERMEDIATE,),
            (rows * max(HIDDEN, INTERMEDIATE),),
            (m, k),
        )

    def prepare_buffers(self, workspace1, workspace2, m, topk, activation):
        del activation
        rows = m * topk
        return {
            "quanted_gate_up_input": workspace2[: rows * HIDDEN].view(rows, HIDDEN),
            "gate_up_output": workspace1[: rows * 2 * INTERMEDIATE].view(
                rows, 2 * INTERMEDIATE
            ),
            "quanted_down_input": workspace2[: rows * INTERMEDIATE].view(
                rows, INTERMEDIATE
            ),
        }

    def process_input(
        self,
        sublayer_name,
        inputs,
        quanted_input,
        input_scale=None,
        expert_tokens=None,
        activation=None,
        scatter_idx=None,
        num_valid_tokens=None,
    ):
        del expert_tokens, scatter_idx
        self.calls.append(
            (
                "process_input",
                sublayer_name,
                input_scale is not None,
                None if input_scale is None else input_scale.is_contiguous(),
                None if num_valid_tokens is None else int(num_valid_tokens.item()),
            )
        )
        if input_scale is not None:
            return inputs, input_scale, None
        if sublayer_name == "w2":
            gate, up = inputs.chunk(2, dim=-1)
            live = (
                inputs.shape[0]
                if num_valid_tokens is None
                else int(num_valid_tokens.item())
            )
            quanted_input[:live] = torch.nn.functional.silu(gate[:live]) * up[:live]
            return quanted_input, None, None
        return inputs, None, None

    def humming_forward(
        self,
        sublayer_name,
        inputs,
        weight,
        input_scale,
        outputs,
        input_scale_2=None,
        *,
        valid_shape_m,
        expert_layout,
        compute_config,
        tuning_config,
    ):
        del input_scale, input_scale_2, valid_shape_m, compute_config, tuning_config
        self.calls.append(("forward", sublayer_name, expert_layout.tolist()))
        for expert in range(weight.shape[0]):
            start = int(expert_layout[expert])
            end = int(expert_layout[expert + 1])
            if end > start:
                outputs[start:end] = inputs[start:end] @ weight[expert].T
        return outputs


def _humming_grouped_layer(*, fp8_wire: bool = False):
    quant_config = _fp8_input_config(
        quant_dtype=FP8 if fp8_wire else None,
        block_shape=[FP8_BLOCK, FP8_BLOCK] if fp8_wire else None,
        w1_hadamard_block_size=None,
    )
    kernel = _new_kernel(CPUHummingGroupedExperts, quant_config)
    kernel.humming_configs = {
        "w13": SimpleNamespace(input_quant_mode=SimpleNamespace(should_quantize=False)),
        "w2": SimpleNamespace(input_quant_mode=SimpleNamespace(should_quantize=False)),
    }
    kernel.compute_config_str = "{}"
    kernel.w13_tuning_config_str = "{}"
    kernel.w2_tuning_config_str = "{}"
    layer = _routed_experts(kernel, hidden=HIDDEN, in_dtype=torch.bfloat16)
    layer.w13_weight = layer.w13_weight.to(torch.bfloat16)
    layer.w2_weight = layer.w2_weight.to(torch.bfloat16)
    return layer


@pytest.mark.parametrize(
    ("ends", "num_rows"),
    [([0, 3, 3], 6), ([2, 2, 5], 8), ([0, 0, 0], 4)],
    ids=["empty-first-and-last", "empty-middle", "all-empty"],
)
@pytest.mark.parametrize("fp8_wire", [False, True], ids=["bf16-wire", "fp8-wire"])
def test_humming_grouped_rows_run_packed_in_place_without_permute(
    ends, num_rows, fp8_wire
):
    """``HummingGroupedExperts`` requests packed grouped rows
    (``expert_alignment=1, grouped_rows=True``), executes directly on
    ``expert_offsets = [0, *expert_ends]`` with row-major FP8 scales, scales
    only live rows ``[0, expert_ends[-1])`` in fp32, and skips tail rows.
    """
    layer = _humming_grouped_layer(fp8_wire=fp8_wire)
    experts = FFNRoutedExperts(_model(layer))
    experts.reserve(max_rows=num_rows, top_k=1)

    assert experts.spec.expert_alignment == 1
    assert experts.spec.is_grouped is True
    assert experts.spec.descriptor[str(MOE_LAYER)]["reads_grouped_rows"] is True

    generator = torch.Generator().manual_seed(7)
    x = torch.randn(num_rows, HIDDEN, generator=generator, dtype=torch.bfloat16)
    live = ends[-1]
    x[live:] = float("nan")
    weights = torch.rand(num_rows, 1, generator=generator, dtype=torch.float32)
    x_scale = torch.ones(2, num_rows).t() if fp8_wire else None
    rows = RoutedRows(
        x=x,
        x_scale=x_scale,
        topk_ids=None,
        topk_weights=weights,
        expert_ends=torch.tensor(ends, dtype=torch.int32),
        expert_input_alignment=1,
    )
    out = torch.full((num_rows, HIDDEN), float("nan"), dtype=torch.bfloat16)

    experts.layer(MOE_LAYER)(rows, out)

    kernel = layer.quant_method.moe_kernel.fused_experts
    assert kernel.calls == [
        ("process_input", "w13", fp8_wire, True if fp8_wire else None, None),
        ("forward", "w13", [0, *ends]),
        ("process_input", "w2", False, None, live),
        ("forward", "w2", [0, *ends]),
    ]
    starts = [0, *ends[:-1]]
    for expert, (start, end) in enumerate(zip(starts, ends, strict=True)):
        for row in range(start, end):
            expected = (
                weights[row, 0]
                * _expert(
                    x[row].float(),
                    layer.w13_weight[expert].float(),
                    layer.w2_weight[expert].float(),
                )
            ).to(torch.bfloat16)
            torch.testing.assert_close(out[row], expected, rtol=2e-2, atol=2e-2)
    # Tail rows past expert_ends[-1] are untouched.
    assert torch.isnan(out[live:]).all()
