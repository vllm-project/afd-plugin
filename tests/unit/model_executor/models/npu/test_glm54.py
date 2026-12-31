# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Host construction of the GLM-5.4 deduplicated FFN role shell."""

from __future__ import annotations

import gc
import weakref
from types import SimpleNamespace
from typing import Protocol

import pytest

torch = pytest.importorskip("torch")

from torch import Tensor, nn  # noqa: E402

from afd_plugin.config import CAMP2P_CONNECTOR, MEGA_CONNECTOR  # noqa: E402
from afd_plugin.connectors.npu.async_mega import mega_weights  # noqa: E402
from afd_plugin.model_executor.ffn.execution import FfnExecutionCall  # noqa: E402
from afd_plugin.model_executor.models.npu import glm54, glm54_mega  # noqa: E402
from afd_plugin.model_executor.models.npu.glm54 import (  # noqa: E402
    AFDGlm54SyncFFN,
    Glm54FfnShell,
)
from afd_plugin.model_executor.models.npu.glm54_mega import (  # noqa: E402
    AFDGlm54MegaFFN,
)
from afd_plugin.model_executor.models.npu.glm54_weights import (  # noqa: E402
    Glm54ExecutionPlan,
    Glm54FfnCall,
)
from tests.unit.fakes.glm54 import Glm54TestLayout  # noqa: E402


@pytest.fixture
def mega_model_config():
    text_config = SimpleNamespace(
        model_type="glm_loop_text",
        hidden_size=6144,
        moe_intermediate_size=2048,
        n_routed_experts=256,
        num_experts_per_tok=8,
        hidden_act="silu",
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="glm_loop"),
            hf_text_config=text_config,
        ),
        additional_config={},
        kernel_config=SimpleNamespace(moe_backend=None),
    )


def test_glm54_mega_model_spec_accepts_w8a8_geometry(mega_model_config):
    spec = glm54_mega.glm54_mega_model_spec(mega_model_config)

    assert (spec.hidden_size, spec.intermediate_size, spec.num_experts, spec.top_k) == (
        6144,
        2048,
        256,
        8,
    )
    assert spec.activation_parameters == (
        3.4028234663852886e38,
        1.702,
        1.0,
    )


def test_mega_model_spec_dispatches_glm54(mega_model_config):
    from afd_plugin.model_executor.models.npu.deepseek_v4_mega import (
        get_mega_model_spec,
    )

    mega_model_config.model_config.hf_config.architectures = ["AFDGlm54MegaFFN"]
    spec = get_mega_model_spec(mega_model_config)

    assert spec.hidden_size == 6144
    assert spec.num_experts == 256


def test_mega_model_spec_preserves_deepseek_with_none_architectures():
    from afd_plugin.model_executor.models.npu.deepseek_v4_mega import (
        get_mega_model_spec,
    )

    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                model_type="deepseek_v4",
                architectures=None,
                hidden_size=4096,
                moe_intermediate_size=2048,
                n_routed_experts=256,
                num_experts_per_tok=6,
                expert_dtype="fp4",
                swiglu_limit=10.0,
            )
        ),
        additional_config={},
        kernel_config=SimpleNamespace(moe_backend="auto"),
    )

    spec = get_mega_model_spec(config)

    assert (spec.hidden_size, spec.num_experts) == (4096, 256)


def _plan() -> Glm54ExecutionPlan:
    return Glm54ExecutionPlan(
        calls=(
            Glm54FfnCall(0, 26, 26, 26, 0, 0),
            Glm54FfnCall(1, 54, 26, 26, 0, 0),
            Glm54FfnCall(2, 82, 54, 82, 1, 1),
        ),
        physical_banks=(26, 54),
        canonical_modules=(26, 82),
    )


def _shell() -> tuple[Glm54FfnShell, list[str]]:
    built: list[str] = []

    def build_moe(descriptor):
        built.append(descriptor.module_prefix)
        return torch.nn.Linear(1, 1, bias=False)

    return Glm54FfnShell(plan=_plan(), build_moe=build_moe), built


def test_shell_builds_only_canonical_moe_modules_and_preserves_prefixes():
    shell, built = _shell()

    assert built == [
        "model.layers.26.mlp",
        "model.layers.82.mlp",
    ]
    assert shell.get_experts_layer_indices() == (26, 82)
    parameter_names = set(dict(shell.named_parameters()))
    assert parameter_names == {
        "model.layers.26.mlp.weight",
        "model.layers.82.mlp.weight",
    }


def test_shell_maps_logical_calls_to_the_same_canonical_module():
    shell, _ = _shell()
    parameters = dict(shell.named_parameters())
    parameters["model.layers.26.mlp.weight"].data.fill_(2.0)
    parameters["model.layers.82.mlp.weight"].data.fill_(3.0)
    hidden = torch.tensor([[1.0]])

    loop1 = shell.compute_ffn_output(hidden, layer_idx=26)
    loop2 = shell.compute_ffn_output(hidden, layer_idx=54)
    coda = shell.compute_ffn_output(hidden, layer_idx=82)

    torch.testing.assert_close(loop1, loop2)
    torch.testing.assert_close(coda, torch.tensor([[3.0]]))
    assert shell.get_ffn_execution_plan() == (
        FfnExecutionCall(26, 26),
        FfnExecutionCall(54, 26),
        FfnExecutionCall(82, 82),
    )


def test_shell_rejects_dense_or_unknown_logical_slots():
    shell, _ = _shell()
    with pytest.raises(ValueError, match="not a remote FFN call"):
        shell.compute_ffn_output(torch.tensor([[1.0]]), layer_idx=0)


class _QuantConfig(Protocol):
    exclude_modules: list[str]
    packed_modules_mapping: dict[str, list[str]]


class _BuiltMoE(Protocol):
    config: SimpleNamespace
    prefix: str
    routed_scale_mode: str
    quant_config: _QuantConfig


def _fake_native(
    built: list[_BuiltMoE],
    *,
    released: list[weakref.ReferenceType] | None = None,
    loaded: list[tuple[str, Tensor]] | None = None,
) -> SimpleNamespace:
    class _Layout:
        @staticmethod
        def from_config(_config):
            return Glm54TestLayout(
                start=26, loop_layers=28, cycles=2, physical_layers=78
            )

    class _MoE(nn.Module):
        def __init__(
            self,
            *,
            config,
            parallel_config,
            quant_config,
            prefix,
            routed_scale_mode,
        ):
            super().__init__()
            self.prefix = prefix
            self.routed_scale_mode = routed_scale_mode
            self.quant_config = quant_config
            self.config = config
            if released is not None:
                self.gate = nn.Linear(1, 1, bias=False)
                self.gate.e_score_correction_bias = nn.Parameter(torch.zeros(1))
                self.experts = nn.Module()
                self.experts.gate = self.gate
                self.experts._gate = self.gate
                self.experts.router = nn.Linear(1, 1, bias=False)
                self.experts.routed_experts = nn.Linear(1, 1, bias=False)
                self.experts.routed_experts.router = self.experts.router
                self.experts.routed_experts.e_score_correction_bias = nn.Parameter(
                    torch.zeros(1)
                )
                released.extend(
                    (weakref.ref(self.gate), weakref.ref(self.experts.router))
                )
            built.append(self)

        def forward(self, hidden_states):
            return hidden_states

    class _DeepseekModel:
        @staticmethod
        def load_weights(_model, weights):
            items = list(weights)
            if loaded is not None:
                loaded.extend(items)
            return {name for name, _ in items}

    deepseek_v2 = SimpleNamespace(
        DeepseekV2MoE=_MoE,
        DeepseekV2Model=_DeepseekModel,
        RoutedScaleMode=SimpleNamespace(
            ROUTER="router",
            OUTPUT="output",
            OUTPUT_FP16_GUARD="output_fp16_guard",
        ),
        rocm_aiter_ops=SimpleNamespace(is_fused_moe_enabled=lambda: False),
    )
    return SimpleNamespace(
        layout=SimpleNamespace(
            Glm54Layout=_Layout,
            remap_glm54_weight_name=lambda name, _layout: name,
        ),
        deepseek_v2=deepseek_v2,
    )


def _sync_ffn_config(*, role: str = "ffn", connector: str = CAMP2P_CONNECTOR):
    text_config = SimpleNamespace(
        model_type="glm_loop_text",
        first_k_dense_replace=3,
        moe_layer_freq=1,
        qk_nope_head_dim=64,
        qk_rope_head_dim=64,
    )
    return SimpleNamespace(
        additional_config={"afd": {"role": role, "connector": connector}},
        model_config=SimpleNamespace(hf_text_config=text_config),
        parallel_config=SimpleNamespace(
            eplb_config=SimpleNamespace(num_redundant_experts=0),
            use_sequence_parallel_moe=False,
        ),
        quant_config=None,
    )


def _mega_ffn_config():
    config = _sync_ffn_config(connector=MEGA_CONNECTOR)
    config.additional_config["afd"]["compute_gate_on_attention"] = True
    config.model_config.hf_text_config.hidden_act = "silu"
    config.parallel_config.pipeline_parallel_size = 1
    config.parallel_config.enable_dbo = False
    return config


def test_mega_ffn_builds_routed_only_native_modules(monkeypatch):
    built: list[_BuiltMoE] = []
    released: list[weakref.ReferenceType] = []
    monkeypatch.setattr(
        glm54,
        "_load_glm54_native",
        lambda: _fake_native(built, released=released),
    )

    model = AFDGlm54MegaFFN(vllm_config=_mega_ffn_config())

    assert len(built) == 75
    assert all(module.config.n_shared_experts is None for module in built)
    parameters = set(dict(model.named_parameters()))
    assert parameters == {
        f"model.layers.{slot}.mlp.experts.routed_experts.weight"
        for slot in model.get_experts_layer_indices()
    }
    assert not any("gate" in name or "router" in name for name in parameters)
    gc.collect()
    assert all(reference() is None for reference in released)


def test_mega_ffn_load_weights_filters_to_routed_experts(monkeypatch):
    loaded: list[tuple[str, Tensor]] = []
    monkeypatch.setattr(
        glm54,
        "_load_glm54_native",
        lambda: _fake_native([], loaded=loaded),
    )
    model = AFDGlm54MegaFFN(vllm_config=_mega_ffn_config())
    weights = [
        ("model.layers.3.mlp.gate.weight", torch.zeros(1)),
        ("model.layers.3.mlp.shared_experts.gate_proj.weight", torch.zeros(1)),
        ("model.layers.3.mlp.experts.0.gate_proj.weight", torch.zeros(1)),
    ]

    loaded_names = model.load_weights(weights)

    assert loaded_names == {"model.layers.3.mlp.experts.0.gate_proj.weight"}
    assert [name for name, _ in loaded] == [
        "model.layers.3.mlp.experts.0.gate_proj.weight"
    ]


def _w8a8_owner():
    owner = SimpleNamespace(
        moe_config=SimpleNamespace(
            moe_parallel_config=SimpleNamespace(enable_eplb=False, ep_rank=0)
        ),
        w13_weight=nn.Parameter(
            torch.zeros(1, 128, 128, dtype=torch.float8_e4m3fn),
            requires_grad=False,
        ),
        w2_weight=nn.Parameter(
            torch.zeros(1, 64, 128, dtype=torch.float8_e4m3fn),
            requires_grad=False,
        ),
        w13_weight_scale=nn.Parameter(
            torch.zeros(1, 2, 128, 2, dtype=torch.uint8),
            requires_grad=False,
        ),
        w2_weight_scale=nn.Parameter(
            torch.zeros(1, 1, 128, 2, dtype=torch.uint8),
            requires_grad=False,
        ),
    )
    owner._mxfp8_moe_buffers = {
        "w13_weight": owner.w13_weight,
        "w2_weight": owner.w2_weight,
    }
    owner._mxfp8_moe_parameters = {"w13_weight": owner.w13_weight}
    return owner


def _w4a8_owner():
    owner = SimpleNamespace(
        moe_config=SimpleNamespace(
            moe_parallel_config=SimpleNamespace(enable_eplb=False, ep_rank=0)
        ),
        w13_weight=nn.Parameter(
            torch.arange(1, 1 + 64 * 128, dtype=torch.uint8).reshape(1, 64, 128),
            requires_grad=False,
        ),
        w2_weight=nn.Parameter(
            torch.arange(1, 1 + 32 * 128, dtype=torch.uint8).reshape(1, 32, 128),
            requires_grad=False,
        ),
        w13_weight_scale=nn.Parameter(
            torch.arange(1, 1 + 2 * 128 * 2, dtype=torch.uint8)
            .reshape(1, 128, 2, 2)
            .transpose(1, 2),
            requires_grad=False,
        ),
        w2_weight_scale=nn.Parameter(
            torch.arange(1, 1 + 1 * 128 * 2, dtype=torch.uint8)
            .reshape(1, 128, 1, 2)
            .transpose(1, 2),
            requires_grad=False,
        ),
    )
    return owner


def _install_fake_quant_type(monkeypatch, quant_type, w4a8_quant_type=None):
    import sys
    import types

    package = types.ModuleType("vllm_ascend")
    package.__path__ = []
    quantization = types.ModuleType("vllm_ascend.quantization")
    quantization.__path__ = []
    module = types.ModuleType("vllm_ascend.quantization.quant_type")
    module.__dict__["QuantType"] = SimpleNamespace(
        W8A8MXFP=quant_type,
        W4A8MXFP=w4a8_quant_type if w4a8_quant_type is not None else object(),
    )
    monkeypatch.setitem(sys.modules, "vllm_ascend", package)
    monkeypatch.setitem(sys.modules, "vllm_ascend.quantization", quantization)
    monkeypatch.setitem(sys.modules, "vllm_ascend.quantization.quant_type", module)
    return quant_type


def test_mega_ffn_extracts_physical_banks_without_duplicate_storage(monkeypatch):
    quant_type = _install_fake_quant_type(monkeypatch, object())
    owners = {slot: _w8a8_owner() for slot in (26, 82)}
    layers: list[SimpleNamespace | None] = [None] * 83
    for slot, owner in owners.items():
        layers[slot] = SimpleNamespace(
            mlp=SimpleNamespace(
                experts=SimpleNamespace(
                    quant_type=quant_type,
                    routed_experts=owner,
                ),
                n_local_physical_experts=1,
            )
        )

    weights = glm54_mega.extract_glm54_mega_expert_weights(
        layers,
        _plan(),
        rank=0,
        hidden=128,
        intermediate=64,
    )

    assert set(weights) == {26, 54}
    for slot, bank in ((26, 26), (82, 54)):
        owner = owners[slot]
        assert weights[bank][0][0].data_ptr() == owner.w13_weight.data_ptr()
        assert weights[bank][1][0].data_ptr() == owner.w2_weight.data_ptr()
        assert owner._mxfp8_moe_buffers == {}
        assert owner._mxfp8_moe_parameters == {}
    repeated = glm54_mega.extract_glm54_mega_expert_weights(
        layers,
        _plan(),
        rank=0,
        hidden=128,
        intermediate=64,
    )
    assert repeated[26][0][0].data_ptr() == weights[26][0][0].data_ptr()
    assert repeated[54][1][0].data_ptr() == weights[54][1][0].data_ptr()


def test_mega_ffn_extracts_w4a8_packing_axes_without_duplicate_storage(monkeypatch):
    quant_type = object()
    _install_fake_quant_type(monkeypatch, object(), w4a8_quant_type=quant_type)
    owner = _w4a8_owner()
    layers: list[SimpleNamespace | None] = [None] * 83
    layers[26] = SimpleNamespace(
        mlp=SimpleNamespace(
            experts=SimpleNamespace(quant_type=quant_type, routed_experts=owner),
            n_local_physical_experts=1,
        )
    )
    plan = Glm54ExecutionPlan(
        calls=(Glm54FfnCall(0, 26, 26, 26, 0, 0),),
        physical_banks=(26,),
        canonical_modules=(26,),
    )
    original_weight1 = owner.w13_weight.detach().clone()
    original_weight2 = owner.w2_weight.detach().clone()
    original_scale1 = owner.w13_weight_scale.detach().clone()
    original_scale2 = owner.w2_weight_scale.detach().clone()

    def packed_weight(weight, shape):
        assert weight.dtype == torch.uint8
        assert tuple(weight.shape) == shape
        return weight

    monkeypatch.setattr(mega_weights, "_packed_weight", packed_weight)
    weights = glm54_mega.extract_glm54_mega_expert_weights(
        layers,
        plan,
        rank=0,
        hidden=128,
        intermediate=64,
    )

    assert set(weights) == {26}
    assert torch.equal(weights[26][0][0], original_weight1.transpose(1, 2))
    assert torch.equal(weights[26][1][0], original_weight2.transpose(1, 2))
    assert torch.equal(weights[26][2][0], original_scale1.transpose(1, 2))
    assert torch.equal(weights[26][3][0], original_scale2.transpose(1, 2))
    assert weights[26][2][0].is_contiguous()
    assert weights[26][3][0].is_contiguous()
    assert torch.equal(owner.w13_weight, original_weight1)
    assert torch.equal(owner.w2_weight, original_weight2)
    assert weights[26][0][0].data_ptr() == owner.w13_weight.data_ptr()
    assert weights[26][1][0].data_ptr() == owner.w2_weight.data_ptr()
    assert weights[26][0][0].untyped_storage().data_ptr() == (
        owner.w13_weight.untyped_storage().data_ptr()
    )
    assert weights[26][1][0].untyped_storage().data_ptr() == (
        owner.w2_weight.untyped_storage().data_ptr()
    )

    repeated = glm54_mega.extract_glm54_mega_expert_weights(
        layers,
        plan,
        rank=0,
        hidden=128,
        intermediate=64,
    )
    assert repeated[26] is weights[26]
    assert repeated[26][0][0].data_ptr() == weights[26][0][0].data_ptr()
    assert repeated[26][2][0].data_ptr() == weights[26][2][0].data_ptr()


def test_mega_ffn_rejects_non_native_w4a8_scale_layout(monkeypatch):
    quant_type = object()
    _install_fake_quant_type(monkeypatch, object(), w4a8_quant_type=quant_type)
    owner = _w4a8_owner()
    owner.w13_weight_scale = nn.Parameter(
        torch.zeros(1, 2, 128, 2, dtype=torch.uint8),
        requires_grad=False,
    )
    layers: list[SimpleNamespace | None] = [None] * 83
    layers[26] = SimpleNamespace(
        mlp=SimpleNamespace(
            experts=SimpleNamespace(quant_type=quant_type, routed_experts=owner),
            n_local_physical_experts=1,
        )
    )
    plan = Glm54ExecutionPlan(
        calls=(Glm54FfnCall(0, 26, 26, 26, 0, 0),),
        physical_banks=(26,),
        canonical_modules=(26,),
    )

    with pytest.raises(ValueError, match="contiguous output-major expert scales"):
        glm54_mega.extract_glm54_mega_expert_weights(
            layers,
            plan,
            rank=0,
            hidden=128,
            intermediate=64,
        )

    assert not hasattr(owner, "_afd_mega_w4a8_owned_weights")


def test_mega_ffn_rejects_mixed_routed_expert_quant_formats(monkeypatch):
    w8a8 = object()
    w4a8 = object()
    _install_fake_quant_type(monkeypatch, w8a8, w4a8_quant_type=w4a8)
    w4a8_owner = _w4a8_owner()
    w8a8_owner = _w8a8_owner()
    layers: list[SimpleNamespace | None] = [None] * 83
    for slot, quant_type, owner in (
        (26, w4a8, w4a8_owner),
        (82, w8a8, w8a8_owner),
    ):
        layers[slot] = SimpleNamespace(
            mlp=SimpleNamespace(
                experts=SimpleNamespace(quant_type=quant_type, routed_experts=owner),
                n_local_physical_experts=1,
            )
        )

    with pytest.raises(ValueError, match="same routed-expert quantization format"):
        glm54_mega.extract_glm54_mega_expert_weights(
            layers,
            _plan(),
            rank=0,
            hidden=128,
            intermediate=64,
        )

    assert not hasattr(w4a8_owner, "_afd_mega_w4a8_owned_weights")
    assert not hasattr(w8a8_owner, "_afd_mega_w8a8_owned_weights")
    assert w8a8_owner._mxfp8_moe_buffers != {}


def test_sync_ffn_builds_only_canonical_native_moe_modules(monkeypatch):
    built: list[_BuiltMoE] = []
    monkeypatch.setattr(glm54, "_load_glm54_native", lambda: _fake_native(built))

    model = AFDGlm54SyncFFN(vllm_config=_sync_ffn_config())

    assert len(built) == 75
    assert built[0].prefix == "model.layers.3.mlp"
    assert built[-1].prefix == "model.layers.105.mlp"
    assert {module.prefix for module in built} == {
        f"model.layers.{slot}.mlp" for slot in model.get_experts_layer_indices()
    }
    assert all(module.routed_scale_mode == "output_fp16_guard" for module in built)
    assert len(model.get_ffn_execution_plan()) == 103
    hidden = torch.tensor([[1.0]])
    assert model.compute_ffn_output(hidden, layer_idx=54) is hidden


def test_sync_ffn_rejects_quantization_only_after_effective_resolution(monkeypatch):
    monkeypatch.setattr(glm54, "_load_glm54_native", lambda: _fake_native([]))
    config = _sync_ffn_config()
    config.quant_config = SimpleNamespace(get_name=lambda: "unsupported")

    with pytest.raises(ValueError, match="FP8/MXFP8 or Ascend"):
        AFDGlm54SyncFFN(vllm_config=config)


def test_sync_ffn_exposes_native_fused_projection_mapping():
    assert AFDGlm54SyncFFN.packed_modules_mapping == {
        "gate_up_proj": ["gate_proj", "up_proj"],
    }


def test_sync_ffn_projects_quant_exclusions_to_flat_module_prefixes(monkeypatch):
    built: list[_BuiltMoE] = []
    monkeypatch.setattr(glm54, "_load_glm54_native", lambda: _fake_native(built))
    config = _sync_ffn_config()
    quant_config = SimpleNamespace(
        get_name=lambda: "modelopt_mxfp8",
        exclude_modules=[
            "language_model.model.layers.3.mlp.experts",
            "language_model.model.layers.3.mlp.shared_experts.gate_proj",
            "language_model.model.layers.3.mlp.shared_experts.up_proj",
            "language_model.model.layers.104.self_attn.kv_b_proj",
            "language_model.lm_head.weight",
        ],
    )
    config.quant_config = quant_config

    AFDGlm54SyncFFN(vllm_config=config)

    assert all(
        module.quant_config.exclude_modules
        == [
            "model.layers.3.mlp.experts",
            "model.layers.3.mlp.shared_experts.gate_proj",
            "model.layers.3.mlp.shared_experts.up_proj",
            "model.layers.104.self_attn.kv_b_proj",
            "lm_head.weight",
        ]
        for module in built
    )
    assert all(
        module.quant_config.packed_modules_mapping
        == AFDGlm54SyncFFN.packed_modules_mapping
        for module in built
    )
    assert config.quant_config is quant_config
    assert not hasattr(quant_config, "packed_modules_mapping")
    assert quant_config.exclude_modules == [
        "language_model.model.layers.3.mlp.experts",
        "language_model.model.layers.3.mlp.shared_experts.gate_proj",
        "language_model.model.layers.3.mlp.shared_experts.up_proj",
        "language_model.model.layers.104.self_attn.kv_b_proj",
        "language_model.lm_head.weight",
    ]


@pytest.mark.parametrize(
    ("rocm_aiter_enabled", "use_mha", "expected"),
    [
        (False, False, "output_fp16_guard"),
        (False, True, "output"),
        (True, False, "router"),
        (True, True, "router"),
    ],
)
def test_sync_ffn_matches_036_moe_routed_scale_mode(
    monkeypatch,
    rocm_aiter_enabled,
    use_mha,
    expected,
):
    built: list[_BuiltMoE] = []
    native = _fake_native(built)
    native.deepseek_v2.rocm_aiter_ops = SimpleNamespace(
        is_fused_moe_enabled=lambda: rocm_aiter_enabled
    )
    monkeypatch.setattr(glm54, "_load_glm54_native", lambda: native)
    config = _sync_ffn_config()
    if use_mha:
        config.model_config.hf_text_config.model_type = "deepseek"

    AFDGlm54SyncFFN(vllm_config=config)
    assert built
    assert all(module.routed_scale_mode == expected for module in built)


def test_sync_ffn_filters_checkpoint_to_ffn_owned_tensors(monkeypatch):
    monkeypatch.setattr(glm54, "_load_glm54_native", lambda: _fake_native([]))
    model = AFDGlm54SyncFFN(vllm_config=_sync_ffn_config())
    placeholder = torch.tensor(0.0)
    weights = [
        ("model.layers.3.self_attn.q_proj.weight", placeholder),
        ("model.layers.3.mlp.gate.weight", placeholder),
        ("model.layers.3.mlp.shared_experts.down_proj.weight", placeholder),
        ("model.layers.3.mlp.experts.0.w13_weight", placeholder),
        ("model.visual.blocks.0.weight", placeholder),
    ]

    loaded = model.load_weights(iter(weights))

    assert loaded == {
        "model.layers.3.mlp.gate.weight",
        "model.layers.3.mlp.shared_experts.down_proj.weight",
        "model.layers.3.mlp.experts.0.w13_weight",
    }


def test_sync_ffn_rejects_other_roles_and_connectors(monkeypatch):
    monkeypatch.setattr(glm54, "_load_glm54_native", lambda: _fake_native([]))
    with pytest.raises(ValueError, match="requires the FFN role"):
        AFDGlm54SyncFFN(vllm_config=_sync_ffn_config(role="attention"))
    with pytest.raises(ValueError, match="requires CAMP2pAFDConnector"):
        AFDGlm54SyncFFN(
            vllm_config=_sync_ffn_config(connector="CAMAsyncMegaAFDConnector")
        )


def test_sync_ffn_rejects_unsupported_common_topologies():
    config = _sync_ffn_config()
    config.model_config.hf_text_config.moe_layer_freq = 2
    with pytest.raises(ValueError, match="moe_layer_freq=1"):
        AFDGlm54SyncFFN(vllm_config=config)

    config = _sync_ffn_config()
    config.parallel_config.use_sequence_parallel_moe = True
    with pytest.raises(ValueError, match="sequence-parallel MoE"):
        AFDGlm54SyncFFN(vllm_config=config)


def test_sync_ffn_rejects_partial_routed_expert_exclusion(monkeypatch):
    built: list[_BuiltMoE] = []
    monkeypatch.setattr(glm54, "_load_glm54_native", lambda: _fake_native(built))
    config = _sync_ffn_config()
    config.quant_config = SimpleNamespace(
        get_name=lambda: "modelopt_mxfp8",
        exclude_modules=["model.layers.3.mlp.experts.0.w2_weight"],
    )

    with pytest.raises(
        ValueError,
        match=r"partial routed-expert.*experts\.0\.w2_weight",
    ):
        AFDGlm54SyncFFN(vllm_config=config)

    assert built == []


@pytest.mark.parametrize(
    "exclude_modules",
    [
        [],
        ["model.layers.3.mlp.experts"],
    ],
)
def test_sync_ffn_allows_whole_bank_or_no_expert_exclusions(
    monkeypatch,
    exclude_modules,
):
    built: list[_BuiltMoE] = []
    monkeypatch.setattr(glm54, "_load_glm54_native", lambda: _fake_native(built))
    config = _sync_ffn_config()
    config.quant_config = SimpleNamespace(
        get_name=lambda: "modelopt_mxfp8",
        exclude_modules=list(exclude_modules),
    )

    AFDGlm54SyncFFN(vllm_config=config)

    assert len(built) == 75


def _load_glm54_a_weights(monkeypatch, weights, *, connector=CAMP2P_CONNECTOR):
    pytest.importorskip("vllm")
    pytest.importorskip("vllm_ascend")
    from afd_plugin.model_executor.models.npu import glm54_a

    seen: list[tuple[str, Tensor]] = []

    def fake_load_weights(_self, stream):
        seen.extend(stream)
        return {name for name, _ in seen}

    monkeypatch.setattr(
        glm54_a.native_glm,
        "remap_glm54_weight_name",
        lambda name, _layout: name,
    )
    monkeypatch.setattr(
        glm54_a.native_glm.AscendGlmMoeDsaForCausalLM,
        "load_weights",
        fake_load_weights,
    )
    fake_self = SimpleNamespace(
        model=SimpleNamespace(loop_layout=object()),
        quant_config=None,
        _loaded_cycle_gates=None,
        afd_config=SimpleNamespace(connector=connector),
    )
    loaded = glm54_a.AFDGlm54ForCausalLM.load_weights(fake_self, weights)
    return seen, loaded


@pytest.mark.parametrize(
    ("weight_dtype", "scale_name"),
    [
        (torch.float8_e4m3fn, "weight_scale"),  # channelwise FP8
        (torch.float8_e4m3fn, "weight_scale_inv"),  # group-32 MXFP8
        (torch.bfloat16, None),  # dense BF16
    ],
)
def test_glm54_a_load_weights_preserves_kv_b_proj_quant_tensors(
    monkeypatch, weight_dtype, scale_name
):
    """The adapter leaves quant interpretation and validation to native loaders."""
    weight = torch.ones(2, 64, dtype=weight_dtype)
    weights = [("model.layers.0.self_attn.kv_b_proj.weight", weight)]
    if scale_name is not None:
        scale = torch.tensor([[127, 128], [127, 127]], dtype=torch.uint8)
        weights.append(("model.layers.0.self_attn.kv_b_proj." + scale_name, scale))

    seen, _ = _load_glm54_a_weights(monkeypatch, weights)

    assert [name for name, _ in seen] == [name for name, _ in weights]
    assert seen[0][1] is weight
    if scale_name is not None:
        assert seen[1][1] is weights[1][1]


@pytest.mark.parametrize(
    ("kind", "match"),
    [
        ("missing", r"weight_scale is missing"),
        ("both", r"multiple scale layouts"),
        ("dense_scale", r"must not carry a scale"),
        ("scale_only", r"Unpaired GLM-5\.4 kv_b_proj scale"),
    ],
)
def test_glm54_a_load_weights_rejects_invalid_kv_b_proj_scales(
    monkeypatch, kind, match
):
    base = "model.layers.0.self_attn.kv_b_proj."
    weight = torch.ones(2, 64, dtype=torch.float8_e4m3fn)
    dense = torch.ones(2, 64, dtype=torch.bfloat16)
    scale = torch.ones(2, 2, dtype=torch.uint8)
    cases = {
        "missing": [(base + "weight", weight)],
        "both": [
            (base + "weight", weight),
            (base + "weight_scale", scale),
            (base + "weight_scale_inv", scale),
        ],
        "dense_scale": [(base + "weight", dense), (base + "weight_scale", scale)],
        "scale_only": [(base + "weight_scale", scale)],
    }

    with pytest.raises(ValueError, match=match):
        _load_glm54_a_weights(monkeypatch, cases[kind])


def test_glm54_a_mega_load_weights_keeps_gate_and_shared(monkeypatch):
    weights = [
        ("model.layers.3.mlp.gate.weight", torch.zeros(1)),
        ("model.layers.3.mlp.shared_experts.down_proj.weight", torch.zeros(1)),
        ("model.layers.3.mlp.experts.0.w13_weight", torch.zeros(1)),
    ]

    seen, _ = _load_glm54_a_weights(monkeypatch, weights, connector=MEGA_CONNECTOR)

    assert {name for name, _ in seen} == {
        "model.layers.3.mlp.gate.weight",
        "model.layers.3.mlp.shared_experts.down_proj.weight",
    }


def test_glm54_a_mega_inventory_uses_physical_banks():
    pytest.importorskip("vllm")
    pytest.importorskip("vllm_ascend")
    from afd_plugin.model_executor.models.npu import glm54_a

    model = SimpleNamespace(
        afd_config=SimpleNamespace(connector=MEGA_CONNECTOR),
        _afd_plan=_plan(),
    )

    assert glm54_a.AFDGlm54Model.get_experts_layer_indices(model) == (26, 54)


def test_glm54_a_mega_moe_keeps_gate_shared_and_routes_with_one_scale(monkeypatch):
    pytest.importorskip("vllm")
    pytest.importorskip("vllm_ascend")
    from afd_plugin.model_executor.models.npu import glm54_a

    captured: dict[str, object] = {}

    class _Gate(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.prefix = kwargs.get("prefix")
            self.weight = nn.Parameter(torch.zeros(1))

    class _MLP(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.prefix = kwargs.get("prefix")
            self.weight = nn.Parameter(torch.zeros(1))

    class _Remote(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer_idx = None
            self.calls = []

        def forward(self, hidden_states, **kwargs):
            self.calls.append((hidden_states, kwargs))
            return hidden_states

    def fake_build_expert(vllm_config, **kwargs):
        captured["vllm_config"] = vllm_config
        captured.update(kwargs)
        return _Remote()

    monkeypatch.setattr(glm54_a, "ReplicatedLinear", _Gate)
    monkeypatch.setattr(glm54_a.native_v2, "DeepseekV2MLP", _MLP)
    monkeypatch.setattr(glm54_a, "build_expert", fake_build_expert)
    config = SimpleNamespace(
        hidden_size=8,
        moe_intermediate_size=4,
        n_routed_experts=8,
        n_shared_experts=1,
        hidden_act="silu",
        num_experts_per_tok=2,
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
        scoring_func="sigmoid",
        n_group=1,
        topk_group=1,
        topk_method="noaux_tc",
    )
    vllm_config = SimpleNamespace(quant_config=None)

    moe = glm54_a.AFDGlm54MegaMoE(
        config=config,
        layer_idx=26,
        prefix="model.layers.26.mlp",
        vllm_config=vllm_config,
    )

    assert isinstance(moe.gate, _Gate)
    assert isinstance(moe.shared_experts, _MLP)
    assert captured["gate"] is moe.gate
    assert captured["routed_scaling_factor"] == 2.5
    assert captured["routed_scale_mode"] == glm54_a.native_v2.RoutedScaleMode.ROUTER
    assert captured["renormalize"] is True
    assert captured["scoring_func"] == "sigmoid"
    assert moe.experts.layer_idx == 26
    hidden = torch.zeros(2, 8)
    assert moe(hidden) is hidden
    _, kwargs = moe.experts.calls[0]
    assert kwargs["attention_gate"] is moe.gate
    assert kwargs["shared_experts"] is moe.shared_experts
    assert kwargs["router_logits"] is hidden


def test_glm54_a_mega_later_cycle_shares_physical_bank_moe(monkeypatch):
    pytest.importorskip("vllm")
    pytest.importorskip("vllm_ascend")
    from afd_plugin.model_executor.models.npu import glm54_a

    monkeypatch.setattr(
        glm54_a.native_glm,
        "LoopAttention",
        lambda *args, **kwargs: object(),
    )
    source = SimpleNamespace(
        hidden_size=8,
        use_mha=False,
        use_sequence_parallel_moe=False,
        routed_scaling_factor=2.5,
        self_attn=SimpleNamespace(mla_attn=object()),
        mlp=object(),
        input_layernorm=object(),
        post_attention_layernorm=object(),
    )
    vllm_config = SimpleNamespace(
        additional_config={
            "afd": {
                "role": "attention",
                "connector": MEGA_CONNECTOR,
                "compute_gate_on_attention": True,
            }
        }
    )

    layer = glm54_a.AFDGlm54LaterCycleLayer(
        source,
        "model.layers.54",
        0,
        vllm_config,
    )

    assert layer.mlp is source.mlp
