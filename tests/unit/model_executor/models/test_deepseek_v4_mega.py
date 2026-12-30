# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Model-owned admission and native weight extraction for Mega."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")
pytest.importorskip("vllm_ascend")

from afd_plugin.model_executor.models.npu import (  # noqa: E402
    deepseek_v4_mega as adapter,
)


@pytest.fixture
def flash_config():
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                model_type="deepseek_v4",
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


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_type", "other"),
        ("hidden_size", 8192),
        ("expert_dtype", "int4"),
    ],
)
def test_flash_admission_rejects_unvalidated_models(flash_config, field, value):
    setattr(flash_config.model_config.hf_config, field, value)
    with pytest.raises(ValueError, match="DeepSeek-V4-Flash"):
        adapter.flash_mega_model_spec(flash_config)


def test_admission_rejects_other_models_before_reading_flash_dimensions(flash_config):
    flash_config.model_config.hf_config = SimpleNamespace(model_type="other")
    with pytest.raises(ValueError, match="DeepSeek-V4-Flash"):
        adapter.get_mega_model_spec(flash_config)


def test_flash_admission_exports_explicit_geometry_and_activation(flash_config):
    spec = adapter.flash_mega_model_spec(flash_config)
    assert (spec.hidden_size, spec.intermediate_size, spec.num_experts, spec.top_k) == (
        4096,
        2048,
        256,
        6,
    )
    assert spec.activation_parameters == (10.0, 1.702, 1.0)


@pytest.mark.parametrize(
    "fused_mc2,backend",
    [(1, "auto"), (0, "deep_gemm_mega_moe"), (0, "deep_gemm_mega_moe_opt")],
)
def test_flash_admission_rejects_native_fused_weight_layout(
    flash_config, fused_mc2, backend
):
    flash_config.additional_config["enable_fused_mc2"] = fused_mc2
    flash_config.kernel_config.moe_backend = backend
    with pytest.raises(ValueError, match="enable_fused_mc2=0"):
        adapter.flash_mega_model_spec(flash_config)


@pytest.fixture
def native_fp4_layer():
    from vllm_ascend.quantization.quant_type import QuantType

    original = torch.arange(24, dtype=torch.uint8).reshape(1, 4, 6)
    owner = SimpleNamespace(
        moe_config=SimpleNamespace(
            moe_parallel_config=SimpleNamespace(enable_eplb=False)
        ),
        w13_weight=torch.nn.Parameter(original.clone(), requires_grad=False),
        w2_weight=torch.nn.Parameter(original.clone(), requires_grad=False),
        w13_weight_scale=torch.zeros(1, 2, 6, dtype=torch.uint8),
        w2_weight_scale=torch.zeros(1, 2, 6, dtype=torch.uint8),
    )
    return SimpleNamespace(
        layer_idx=7,
        mlp=SimpleNamespace(
            ep_rank=1,
            physical_expert_start=1,
            n_local_physical_experts=1,
            experts=SimpleNamespace(
                quant_type=QuantType.W4A8MXFP, routed_experts=owner
            ),
        ),
    )


def test_extraction_rejects_eplb_before_converting_weights(native_fp4_layer):
    owner = native_fp4_layer.mlp.experts.routed_experts
    owner.moe_config.moe_parallel_config.enable_eplb = True
    with pytest.raises(ValueError, match="static W4A8 MXFP weights"):
        adapter.extract_mega_expert_weights([native_fp4_layer], 1, 8, 3)


def test_extraction_preserves_native_axes_and_reuses_converted_storage(
    native_fp4_layer, monkeypatch
):
    owner = native_fp4_layer.mlp.experts.routed_experts
    original = owner.w13_weight.detach().clone()

    # Isolate device format conversion; the adapter still handles native axes
    # and replaces the model's original parameter storage itself.
    def convert(w1, w2, s1, s2, **dimensions):
        return (w1.contiguous() + 1, s1.contiguous()), (
            w2.contiguous() + 2,
            s2.contiguous(),
        )

    monkeypatch.setattr(adapter, "convert_expert_weights", convert)
    weights = adapter.extract_mega_expert_weights([native_fp4_layer], 1, 8, 3)
    assert set(weights) == {7}
    assert torch.equal(weights[7][0][0], original.transpose(1, 2) + 1)
    assert torch.equal(owner.w13_weight, original + 1)
    assert torch.equal(owner.w2_weight, original + 2)
    assert (
        owner.w13_weight.untyped_storage().data_ptr()
        == weights[7][0][0].untyped_storage().data_ptr()
    )
    assert weights[7][0][1].data_ptr() == owner.w13_weight_scale.data_ptr()
