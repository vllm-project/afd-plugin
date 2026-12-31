# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Bundle producer dtype detection on CPU: E8M0 scale carriers and rejects."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from afd_plugin.model_executor.ffn.npu.expert_weights import (  # noqa: E402
    expert_weight_bundle,
    release_routed_expert_weights,
)


def mxfp4_routed(scale_dtype):
    """Packed MXFP4 routed experts: uint8 weights, E8M0 group-32 scales."""
    return SimpleNamespace(
        w13_weight=torch.zeros(2, 64, 16, dtype=torch.uint8),
        w2_weight=torch.zeros(2, 32, 16, dtype=torch.uint8),
        w13_weight_scale=torch.zeros(2, 64, 1, dtype=scale_dtype),
        w2_weight_scale=torch.zeros(2, 32, 1, dtype=scale_dtype),
        hidden_size=32,
        intermediate_size_per_partition=32,
        activation=SimpleNamespace(value="silu"),
        dynamic_eplb=False,
    )


def export(routed):
    return expert_weight_bundle(
        4,
        SimpleNamespace(
            experts=SimpleNamespace(
                routed_experts=routed,
                moe_config=SimpleNamespace(
                    swiglu_limit=10.0,
                    swiglu_alpha=None,
                    swiglu_beta=None,
                    activation_situ_beta=None,
                    activation_situ_linear_beta=None,
                ),
            )
        ),
        routed_scaling_factor=1.5,
    )


@pytest.mark.parametrize("scale_dtype", [torch.uint8, torch.float8_e8m0fnu])
def test_mxfp4_accepts_uint8_and_e8m0_scale_carriers(scale_dtype):
    """Both E8M0 carriers export canonical uint8 scale codes.

    vLLM holds MXFP4 scales as float8_e8m0fnu; MegaKernel packers consume
    the same exponent byte as uint8. The producer reinterprets the storage
    (zero copy) instead of converting any scale value.
    """
    routed = mxfp4_routed(scale_dtype)
    bundle = export(routed)
    assert bundle.quant_format == "MXFP4_E8M0"
    assert bundle.w13_scale.dtype == torch.uint8
    assert bundle.w2_scale.dtype == torch.uint8
    # The view shares storage: no scale data was copied or re-encoded.
    assert bundle.w13_scale.data_ptr() == routed.w13_weight_scale.data_ptr()
    assert bundle.w13_scale.shape == (2, 64, 1)
    assert (bundle.hidden_size, bundle.intermediate_size) == (32, 32)
    assert bundle.num_local_experts == 2


def test_mxfp4_rejects_non_e8m0_scale_dtype():
    """A non-E8M0 quantized scale (for example float8_e4m3fn) stays rejected."""
    routed = mxfp4_routed(torch.uint8)
    routed.w13_weight_scale = torch.zeros(2, 64, 1, dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="unsupported routed-expert format"):
        export(routed)


def test_mxfp4_accepts_load_pipeline_layouts():
    """Bundles survive the vLLM-ascend NZ/transpose load transform.

    process_weights_after_loading may hand over transposed (and NZ
    format-cast) weights with paired-group scales; the producer contract
    fixes the byte dtype and the expert axis, and the MegaKernel packer owns
    the layout. The byte view keeps physical storage untouched.
    """
    from afd_plugin.model_executor.ffn.npu.expert_weights import (
        validate_expert_weight_bundles,
    )

    routed = mxfp4_routed(torch.uint8)
    # A transposed w13 (as after the ND->NZ transform) with 4D paired scales.
    routed.w13_weight = torch.zeros(2, 16, 64, dtype=torch.uint8)
    routed.w2_weight = torch.zeros(2, 16, 32, dtype=torch.uint8)
    routed.w13_weight_scale = torch.zeros(2, 1, 64, 2, dtype=torch.uint8)
    routed.w2_weight_scale = torch.zeros(2, 1, 32, 2, dtype=torch.uint8)
    bundle = export(routed)
    assert validate_expert_weight_bundles({4: bundle})[4] is bundle


def test_release_routed_weights_preflights_the_whole_directory():
    routed = mxfp4_routed(torch.uint8)

    with pytest.raises(ValueError, match="unavailable.*2"):
        release_routed_expert_weights((1, 2), {1: routed})

    assert routed.w13_weight is not None
    assert routed.w2_weight is not None
