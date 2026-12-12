# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

import os

import pytest

pytestmark = [
    pytest.mark.npu,
    pytest.mark.skipif(
        os.environ.get("SOC_VERSION") != "950"
        or os.environ.get("AFD_RUN_ASCEND_OP_RUNTIME") != "1"
        or not os.environ.get("AFD_CANN_MX_SRC"),
        reason="requires Ascend 950 and a wheel and OPP built with AFD_CANN_MX_SRC",
    ),
]

K = 256
N = 256
GROUP_COUNTS = (19, 0, 23, 22)
MX_VARIANTS = ("mxa8w4", "mxfp4", "mxfp8_e4m3", "mxfp8_e5m2")
MX_GROUP_WIDTH = 32
MX_SCALE_EXPONENT_BIAS = 127
FP4_NIBBLE_MASK = 15
FRACTAL_NZ = 29
FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _fp4_unpack(torch, packed):
    magnitudes = torch.tensor(FP4_VALUES + tuple(-v for v in FP4_VALUES))
    bits = packed.view(torch.uint8)
    return torch.stack(
        (magnitudes[(bits & FP4_NIBBLE_MASK).long()], magnitudes[(bits >> 4).long()]),
        dim=-1,
    ).flatten(-2)


def _to_mx(torch, values, dtype):
    if dtype == torch.float4_e2m1fn_x2:
        packed = values[..., ::2] | (values[..., 1::2] << 4)
        cpu = _fp4_unpack(torch, packed)
        return packed.contiguous().npu().view(dtype), cpu
    cpu = values.to(torch.float32).sub(3).to(dtype)
    return cpu.view(torch.uint8).npu().view(dtype), cpu.float()


def _scale(torch, shape, generator):
    exponents = torch.randint(-3, 0, shape, generator=generator, dtype=torch.int32)
    encoded = (exponents + MX_SCALE_EXPONENT_BIAS).to(torch.uint8)
    return encoded.npu().view(torch.float8_e8m0fnu), torch.exp2(exponents.float())


def _mx_inputs(torch, variant, *, k=K, n=N, counts=GROUP_COUNTS):
    import torch_npu

    mx_fp4 = torch.float4_e2m1fn_x2
    dtype = {
        "mxa8w4": torch.float8_e4m3fn,
        "mxfp4": mx_fp4,
        "mxfp8_e4m3": torch.float8_e4m3fn,
        "mxfp8_e5m2": torch.float8_e5m2,
    }[variant]
    mixed = variant == "mxa8w4"
    generator = torch.Generator().manual_seed(383)
    rows, experts = sum(counts), len(counts)
    x, x_cpu = _to_mx(
        torch,
        torch.randint(0, 8, (rows, k), generator=generator, dtype=torch.uint8),
        dtype,
    )
    x_scale, x_scale_cpu = _scale(torch, (rows, k // 64, 2), generator)
    x_cpu *= x_scale_cpu.flatten(-2).repeat_interleave(MX_GROUP_WIDTH, dim=-1)
    weights, scales, expected = [], [], []
    for _ in range(2):
        if mixed:
            torch_npu.npu.config.allow_internal_format = True
            weight, weight_cpu = _to_mx(
                torch,
                torch.randint(
                    0, 8, (experts, n, k), generator=generator, dtype=torch.uint8
                ),
                mx_fp4,
            )
            # Match the A5 model's W4A8 post-load conversion. The activation
            # dtype selects the C0_32 variant for the packed FP4 input.
            weight = torch_npu.npu_format_cast(
                weight.view(torch.uint8),
                FRACTAL_NZ,
                customize_dtype=torch.float8_e4m3fn,
                input_dtype=mx_fp4,
            )
            weight = weight.view(mx_fp4)
            scale, scale_cpu = _scale(torch, (experts, n, k // 64, 2), generator)
            weight_cpu *= scale_cpu.flatten(-2).repeat_interleave(
                MX_GROUP_WIDTH, dim=-1
            )
            weight_cpu = weight_cpu.transpose(-1, -2)
        else:
            weight, weight_cpu = _to_mx(
                torch,
                torch.randint(
                    0, 8, (experts, k, n), generator=generator, dtype=torch.uint8
                ),
                dtype,
            )
            scale, scale_cpu = _scale(torch, (experts, k // 64, n, 2), generator)
            weight_cpu *= (
                scale_cpu.transpose(-2, -1)
                .flatten(1, 2)
                .repeat_interleave(MX_GROUP_WIDTH, dim=1)
            )
        weights.append(weight)
        scales.append(scale)
        expected.append(
            torch.cat(
                [chunk @ weight_cpu[e] for e, chunk in enumerate(x_cpu.split(counts))]
            )
        )
    return x, weights, scales, x_scale, expected


def _native_reference(
    torch, x, weight, scale, x_scale, group_list, group_type, swiglu, variant
):
    import torch_npu

    mixed = variant == "mxa8w4"
    fp4 = torch_npu.float4_e2m1fn_x2
    e8m0 = torch_npu.float8_e8m0fnu
    x_fp4 = x.dtype == torch.float4_e2m1fn_x2
    weight_fp4 = weight.dtype == torch.float4_e2m1fn_x2
    x_arg = x.view(torch.uint8) if x_fp4 else x
    weight_arg = weight.view(torch.uint8) if weight_fp4 else weight
    scale_arg = scale.view(torch.uint8)
    x_scale_arg = x_scale.view(torch.uint8)
    if mixed:
        weight_arg = weight_arg.transpose(-1, -2)
        scale_arg = scale_arg.transpose(-2, -3)
    dtypes = {
        "x_dtype": fp4 if x_fp4 else None,
        "weight_dtype": fp4 if weight_fp4 else None,
    }
    if swiglu:
        return torch_npu.npu_grouped_matmul_swiglu_quant_v2(
            x_arg,
            [weight_arg],
            [scale_arg],
            x_scale_arg,
            group_list,
            dequant_mode=2,
            quant_mode=2,
            dequant_dtype=torch.float32,
            quant_dtype=fp4 if x_fp4 else x.dtype,
            group_list_type=group_type,
            weight_scale_dtype=e8m0,
            x_scale_dtype=e8m0,
            **dtypes,
        )
    scale_args = {"antiquant_scale": [scale_arg]} if mixed else {"scale": [scale_arg]}
    return torch_npu.npu_grouped_matmul(
        [x_arg],
        [weight_arg],
        group_list=group_list,
        group_list_type=group_type,
        split_item=3,
        group_type=0,
        output_dtype=torch.bfloat16,
        per_token_scale=[x_scale_arg],
        scale_dtype=e8m0,
        per_token_scale_dtype=e8m0,
        **scale_args,
        **dtypes,
    )


@pytest.mark.parametrize("variant", MX_VARIANTS)
@pytest.mark.parametrize("swiglu", [False, True], ids=["w2", "w13"])
def test_a5_mx_layer_selection(
    ascend950_ops_runtime, variant, swiglu
):  # long-test: checks both CANN and CPU
    torch = ascend950_ops_runtime
    x, weights, scales, x_scale, expected = _mx_inputs(torch, variant)
    dtype = x.dtype
    counts = torch.tensor(GROUP_COUNTS, dtype=torch.int64, device="npu")
    offsets = counts.cumsum(0)
    layer_index = torch.zeros(1, dtype=torch.int64, device="npu")
    for layer, group_list, group_type in (
        (0, counts, 1),
        (1, offsets, 0),
        (0, offsets, 0),
    ):
        layer_index.fill_(layer)
        reference = _native_reference(
            torch,
            x,
            weights[layer],
            scales[layer],
            x_scale,
            group_list,
            group_type,
            swiglu,
            variant,
        )
        if swiglu:
            y, scale = torch.ops.afd_ascend.gmm_swiglu_quant_v2_layered(
                x,
                weights,
                scales,
                [],
                x_scale,
                group_list,
                layer_index,
                2,
                2,
                group_type,
            )
            torch.testing.assert_close(
                y.view(torch.uint8).cpu(),
                reference[0].view(torch.uint8).cpu(),
                atol=0,
                rtol=0,
            )
            torch.testing.assert_close(
                scale.view(torch.uint8).cpu(),
                reference[1].view(torch.uint8).cpu(),
                atol=0,
                rtol=0,
            )
            assert y.dtype == dtype
            assert scale.dtype == torch.float8_e8m0fnu
            assert scale.shape == (x.size(0), N // 128, 2)
            gate, up = expected[layer].chunk(2, dim=-1)
            golden = torch.nn.functional.silu(gate) * up
            quantized = y.view(torch.uint8).cpu()
            codes = (
                _fp4_unpack(torch, quantized)
                if dtype == torch.float4_e2m1fn_x2
                else quantized.view(dtype).float()
            )
            dscale = torch.exp2(
                scale.view(torch.uint8).cpu().float() - MX_SCALE_EXPONENT_BIAS
            )
            decoded = codes * dscale.flatten(-2).repeat_interleave(
                MX_GROUP_WIDTH, dim=-1
            )
            error = (decoded - golden).norm() / golden.norm()
            bound = {torch.float4_e2m1fn_x2: 0.21, torch.float8_e5m2: 0.075}.get(
                dtype, 0.045
            )
            assert torch.isfinite(decoded).all()
            assert error < bound, (dtype, layer, error.item(), bound)
            print(f"{variant} W13 layer={layer} normalized_l2={error.item():.6g}")
        else:
            (out,) = torch.ops.afd_ascend.grouped_matmul_layered(
                [x], weights, [], scales, layer_index, group_list, x_scale, group_type
            )
            assert out.dtype == torch.bfloat16
            torch.testing.assert_close(out.cpu(), reference[0].cpu(), atol=0, rtol=0)
            torch.testing.assert_close(
                out.cpu(), expected[layer].bfloat16(), atol=0, rtol=0
            )


@pytest.mark.parametrize("variant", MX_VARIANTS)
def test_a5_quantized_layered_graph_replay(ascend950_ops_runtime, variant):
    torch = ascend950_ops_runtime
    x, weight, scales, x_scale, _ = _mx_inputs(torch, variant)
    # Capture cumulative offsets, then update the existing tensors in-place.
    # One group starts empty and another becomes empty during replay.
    first = GROUP_COUNTS
    second = tuple(reversed(GROUP_COUNTS))
    index = torch.zeros(1, dtype=torch.int64, device="npu")
    offsets = torch.tensor(first, dtype=torch.int64, device="npu").cumsum(0)

    def dispatch():
        w2 = torch.ops.afd_ascend.grouped_matmul_layered(
            [x],
            weight,
            [],
            scales,
            index,
            offsets,
            x_scale,
            0,
        )
        w13 = torch.ops.afd_ascend.gmm_swiglu_quant_v2_layered(
            x,
            weight,
            scales,
            [],
            x_scale,
            offsets,
            index,
            2,
            2,
        )
        return w2 + w13

    dispatch()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = dispatch()
    for layer, pattern in ((0, first), (1, second), (0, first)):
        index.fill_(layer)
        offsets.copy_(torch.tensor(pattern, dtype=torch.int64).cumsum(0))
        expected = dispatch()
        graph.replay()
        for actual, golden in zip(output, expected, strict=True):
            # Compare byte representations for FP4 and E8M0, which have no
            # native torch.testing comparison on the host.
            torch.testing.assert_close(
                actual.view(torch.uint8).cpu(),
                golden.view(torch.uint8).cpu(),
                atol=0,
                rtol=0,
            )
