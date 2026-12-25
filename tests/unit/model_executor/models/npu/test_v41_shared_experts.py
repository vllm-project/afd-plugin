# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""V4.1 shared-expert numeric paths without device execution."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")
pytest.importorskip("torch_npu")
pytest.importorskip("vllm_ascend")

from vllm.config import set_current_vllm_config  # noqa: E402
from vllm.model_executor.layers.activation import SituAndMul  # noqa: E402
from vllm_ascend.ops.fused_moe.shared_experts import (  # noqa: E402
    SITU_MX_DST_TYPE_E4M3FN,
    SWIGLU_MX_QUANT_MODE,
    SharedExpertMLPPath,
)
from vllm_ascend.quantization.configs.modelslim_config import (  # noqa: E402
    AscendModelSlimConfig,
)
from vllm_ascend.quantization.methods.w4a8 import w4a8_mxfp4  # noqa: E402
from vllm_ascend.quantization.quant_type import QuantType  # noqa: E402

from afd_plugin.model_executor.ffn.remote import AFDRemoteRoutedExperts  # noqa: E402
from afd_plugin.model_executor.models.npu import (  # noqa: E402
    deepseek_v41,
)
from afd_plugin.model_executor.models.npu import (  # noqa: E402
    v41_shared_experts as shared_module,
)
from afd_plugin.model_executor.models.npu.v41_shared_experts import (  # noqa: E402
    AFDDeepseekV41SharedExperts,
    resolve_v41_routed_quant_type,
    select_v41_shared_expert_path,
)
from tests.unit.fakes.vllm_config import npu_v41_dbo_config  # noqa: E402


def _shared(
    routed_quant_type,
    *,
    gate_up_proj,
    down_proj,
    act_fn=None,
    swiglu_limit=0.0,
):
    module = AFDDeepseekV41SharedExperts.__new__(AFDDeepseekV41SharedExperts)
    torch.nn.Module.__init__(module)
    module.routed_quant_type = routed_quant_type
    module.gate_up_proj = gate_up_proj
    module.down_proj = down_proj
    module.act_fn = act_fn
    module.swiglu_limit = swiglu_limit
    return module


def _routed_layer():
    layer = AFDRemoteRoutedExperts.__new__(AFDRemoteRoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.weight_loader = lambda *args, **kwargs: None
    layer.moe_config = SimpleNamespace()
    return layer


@pytest.mark.parametrize(
    "routed_quant_type,has_gate_scale,has_down_scale,expected",
    [
        (
            QuantType.W4A8MXFP,
            True,
            True,
            SharedExpertMLPPath.A8_MXFP_FUSED,
        ),
        (
            QuantType.W8A8MXFP,
            True,
            True,
            SharedExpertMLPPath.LINEAR_WRAPPER,
        ),
        (
            QuantType.W4A8MXFP,
            False,
            True,
            SharedExpertMLPPath.LINEAR_WRAPPER,
        ),
        (
            QuantType.W4A8MXFP,
            True,
            False,
            SharedExpertMLPPath.LINEAR_WRAPPER,
        ),
        (
            QuantType.NONE,
            True,
            True,
            SharedExpertMLPPath.LINEAR_WRAPPER,
        ),
    ],
)
def test_only_w4a8_mxfp_with_both_shared_scales_selects_fused(
    routed_quant_type,
    has_gate_scale,
    has_down_scale,
    expected,
):
    gate_up_proj = SimpleNamespace()
    down_proj = SimpleNamespace()
    if has_gate_scale:
        gate_up_proj.weight_scale = object()
    if has_down_scale:
        down_proj.weight_scale = object()
    layer = SimpleNamespace(
        gate_up_proj=gate_up_proj,
        down_proj=down_proj,
    )

    assert select_v41_shared_expert_path(layer, routed_quant_type) is expected


@pytest.mark.parametrize(
    "method,expected",
    [
        (
            SimpleNamespace(
                quant_method=SimpleNamespace(quant_type=QuantType.W8A8MXFP)
            ),
            QuantType.W8A8MXFP,
        ),
        (None, QuantType.NONE),
        (SimpleNamespace(), QuantType.NONE),
    ],
)
def test_routed_quant_resolution_matches_native_nested_scheme_contract(
    method,
    expected,
):
    routed = object()

    class QuantConfig:
        def get_quant_method(self, layer, prefix):
            assert prefix == "model.layers.0.mlp.experts"
            return method

    assert (
        resolve_v41_routed_quant_type(
            QuantConfig(),
            routed,
            "model.layers.0.mlp.experts",
        )
        is expected
    )


def test_real_modelslim_routed_config_resolves_w4a8_mxfp(monkeypatch):
    quant_config = AscendModelSlimConfig({"model.layers.0.mlp.experts": "W4A8_MXFP"})
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="deepseek_v4")
        ),
        quant_config=quant_config,
        parallel_config=SimpleNamespace(enable_eplb=False),
        use_v2_model_runner=True,
    )
    monkeypatch.setattr(
        w4a8_mxfp4,
        "get_ascend_config",
        lambda: SimpleNamespace(eplb_config=SimpleNamespace(dynamic_eplb=False)),
    )

    routed = _routed_layer()
    loader = routed.weight_loader
    with set_current_vllm_config(vllm_config):
        quant_type = resolve_v41_routed_quant_type(
            quant_config,
            routed,
            "model.layers.0.mlp.experts",
        )

    assert quant_type is QuantType.W4A8MXFP
    assert routed.weight_loader is loader
    assert not list(routed.parameters())
    assert (
        resolve_v41_routed_quant_type(
            quant_config, routed, "model.layers.0.mlp.experts", lora_enabled=True
        )
        is QuantType.NONE
    )


def test_moe_passes_resolved_routed_quant_type_to_shared_experts(  # long-test: wiring
    monkeypatch,
):
    class QuantConfig:
        def get_quant_method(self, layer, prefix):
            assert prefix == "model.layers.0.mlp.experts"
            return SimpleNamespace(
                quant_method=SimpleNamespace(quant_type=QuantType.W4A8MXFP)
            )

    class Gate(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.zeros(4, 8, dtype=torch.bfloat16),
                requires_grad=False,
            )

    class Shared(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.routed_quant_type = kwargs["routed_quant_type"]

    routed = _routed_layer()
    experts = torch.nn.Module()
    experts.routed_experts = routed
    vllm_config = npu_v41_dbo_config()
    vllm_config.lora_config = None
    vllm_config.quant_config = QuantConfig()
    vllm_config.use_v2_model_runner = True
    monkeypatch.setattr(deepseek_v41.native, "GateLinear", Gate)
    monkeypatch.setattr(
        deepseek_v41,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(supports=lambda capability: False),
    )
    monkeypatch.setattr(deepseek_v41, "build_expert", lambda *args, **kwargs: experts)
    monkeypatch.setattr(deepseek_v41, "AFDDeepseekV41SharedExperts", Shared)
    config = SimpleNamespace(
        hidden_size=8,
        n_routed_experts=4,
        vision_n_layers=0,
        num_hash_layers=0,
        vocab_size=16,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        scoring_func="sqrtsoftplus",
        routed_scaling_factor=1.0,
        moe_intermediate_size=4,
        n_shared_experts=1,
        hidden_act="silu",
        swiglu_limit=10.0,
    )

    moe = deepseek_v41.AFDDeepseekV41MoE(
        config=config,
        vllm_config=vllm_config,
        prefix="model.layers.0.mlp",
        layer_idx=0,
    )

    assert moe.shared_experts.routed_quant_type is QuantType.W4A8MXFP


def test_w4a8_mxfp_swiglu_matches_native_mx_pipeline(  # long-test: op contract
    monkeypatch,
):
    hidden = torch.ones((2, 4), dtype=torch.bfloat16)
    quantized_hidden = torch.zeros((2, 4), dtype=torch.float8_e4m3fn)
    hidden_scale = torch.ones((2, 1), dtype=torch.uint8)
    gate_up = torch.ones((2, 4), dtype=torch.bfloat16)
    quantized_act = torch.zeros((2, 2), dtype=torch.float8_e4m3fn)
    act_scale = torch.ones((2, 1), dtype=torch.uint8)
    output = torch.ones((2, 4), dtype=torch.bfloat16)

    def dynamic_mx_quant(value, *, dst_type):
        assert value is hidden
        assert dst_type is torch.float8_e4m3fn
        return quantized_hidden, hidden_scale

    class GateUp:
        weight_scale = object()

        def __call__(self, value):
            assert isinstance(value, tuple)
            assert value[0] is quantized_hidden
            assert value[1] is hidden_scale
            return gate_up, None

    def swiglu_group_quant(
        value,
        *,
        topk_weight,
        group_index,
        dst_type,
        quant_mode,
        clamp_value,
    ):
        assert value is gate_up
        assert topk_weight is None
        assert group_index is None
        assert dst_type is torch.float8_e4m3fn
        assert quant_mode == SWIGLU_MX_QUANT_MODE
        assert clamp_value == 0.25
        return quantized_act, act_scale, None

    class Down:
        weight_scale = object()

        def __call__(self, value):
            assert isinstance(value, tuple)
            assert value[0] is quantized_act
            assert value[1] is act_scale
            return output, None

    monkeypatch.setattr(
        shared_module.torch_npu,
        "npu_dynamic_mx_quant",
        dynamic_mx_quant,
    )
    monkeypatch.setattr(
        torch.ops._C_ascend,
        "npu_swiglu_group_quant",
        swiglu_group_quant,
        raising=False,
    )
    module = _shared(
        QuantType.W4A8MXFP,
        gate_up_proj=GateUp(),
        down_proj=Down(),
        swiglu_limit=0.25,
    )

    assert module(hidden) is output


@pytest.mark.parametrize(
    "linear_beta,expected_linear_beta",
    [(None, 0.0), (2.5, 2.5)],
)
def test_w4a8_mxfp_situ_matches_native_mx_pipeline(  # long-test: op contract
    monkeypatch,
    linear_beta,
    expected_linear_beta,
):
    hidden = torch.ones((2, 4), dtype=torch.bfloat16)
    quantized_hidden = torch.zeros((2, 4), dtype=torch.float8_e4m3fn)
    hidden_scale = torch.ones((2, 1), dtype=torch.uint8)
    gate_up = torch.ones((2, 4), dtype=torch.bfloat16)
    quantized_act = torch.zeros((2, 2), dtype=torch.float8_e4m3fn)
    act_scale = torch.ones((2, 1), dtype=torch.uint8)
    output = torch.ones((2, 4), dtype=torch.bfloat16)
    activation = SituAndMul.__new__(SituAndMul)
    torch.nn.Module.__init__(activation)
    activation.beta = 0.5
    activation.linear_beta = linear_beta

    monkeypatch.setattr(
        shared_module.torch_npu,
        "npu_dynamic_mx_quant",
        lambda value, *, dst_type: (quantized_hidden, hidden_scale),
    )

    class GateUp:
        weight_scale = object()

        def __call__(self, value):
            assert value[0] is quantized_hidden
            assert value[1] is hidden_scale
            return gate_up, None

    def situ_mx_quant(
        *,
        x,
        beta,
        linear_beta,
        activate_left,
        dst_type,
    ):
        assert x is gate_up
        assert beta == 0.5
        assert linear_beta == expected_linear_beta
        assert activate_left is True
        assert dst_type == SITU_MX_DST_TYPE_E4M3FN
        return quantized_act, act_scale

    class Down:
        weight_scale = object()

        def __call__(self, value):
            assert isinstance(value, tuple)
            assert value[0] is quantized_act
            assert value[1] is act_scale
            return output, None

    monkeypatch.setattr(
        torch.ops._C_ascend,
        "situ_mx_quant",
        situ_mx_quant,
        raising=False,
    )
    module = _shared(
        QuantType.W4A8MXFP,
        gate_up_proj=GateUp(),
        down_proj=Down(),
        act_fn=activation,
    )

    assert module(hidden) is output


def test_other_quant_modes_preserve_registered_linear_wrapper(monkeypatch):
    hidden = torch.ones((2, 4), dtype=torch.bfloat16)
    doubled = hidden * 2
    activated = doubled + 1
    output = activated * 3

    class GateUp:
        weight_scale = object()

        def __call__(self, value):
            assert value is hidden
            return doubled, None

    class Activation:
        def __call__(self, value):
            assert value is doubled
            return activated

    class Down:
        weight_scale = object()

        def __call__(self, value):
            assert value is activated
            return output, None

    monkeypatch.setattr(
        shared_module.torch_npu,
        "npu_dynamic_mx_quant",
        lambda *args, **kwargs: pytest.fail("linear wrapper must not use MX fusion"),
    )
    module = _shared(
        QuantType.W8A8MXFP,
        gate_up_proj=GateUp(),
        down_proj=Down(),
        act_fn=Activation(),
    )

    assert torch.equal(module(hidden), output)
