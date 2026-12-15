# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Measure fixed-capacity A5 CAM compute on the same active expert rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gmm_layered_performance import measure, require_runtime
from test_gmm_layered_a5_quant import _mx_inputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capacity", type=int, default=8192)
    parser.add_argument("--rows", type=int, nargs="+", default=(128, 512, 2048))
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--intermediate", type=int, default=256)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not all(0 < rows <= args.capacity and rows % 32 == 0 for rows in args.rows):
        parser.error("row counts must be positive multiples of 32 within capacity")

    torch, torch_npu = require_runtime()
    from vllm_ascend.utils import enable_custom_op

    from afd_plugin.model_executor.ffn.npu.afd_async_mxfp import AfdAsyncMXFPExecutor
    from afd_plugin.model_executor.ffn.npu.cam_v2_preweight import apply_route_weights

    assert enable_custom_op()
    generator = torch.Generator().manual_seed(9031)
    receiver = AfdAsyncMXFPExecutor.__new__(AfdAsyncMXFPExecutor)
    _, receiver._layered_w13, receiver._layered_s13, _, _ = _mx_inputs(
        torch, "mxa8w4", k=args.hidden, n=args.intermediate * 2, counts=(1, 0, 0, 0)
    )
    _, receiver._layered_w2, receiver._layered_s2, _, _ = _mx_inputs(
        torch, "mxa8w4", k=args.intermediate, n=args.hidden, counts=(1, 0, 0, 0)
    )
    receiver._layered_clamp = 0.0

    x = torch.randn((args.capacity, args.hidden), generator=generator).bfloat16().npu()
    layer = torch.ones(1, dtype=torch.int64, device=x.device)
    weights = torch.randn(args.capacity, generator=generator).npu()
    output = torch.empty_like(x)
    quantized, scale = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
    packed = scale.view(torch.uint8).reshape(args.capacity, -1).view(torch.int16)

    rows_report = []
    warmup, samples = 20, 100
    for rows in args.rows:
        groups = torch.tensor(
            [(rows // 64) * 32, 0, rows - (rows // 64) * 32, 0],
            device=x.device,
            dtype=torch.int64,
        )
        for precision in ("bf16", "mxfp8"):
            input_x, input_scale = (
                (x, None) if precision == "bf16" else (quantized, packed)
            )
            cropped = input_x[:rows]
            cropped_scale = None if input_scale is None else input_scale[:rows]
            cropped_out = torch.empty(
                (rows, args.hidden), device=x.device, dtype=x.dtype
            )

            def baseline(
                cropped=cropped,
                groups=groups,
                cropped_out=cropped_out,
                cropped_scale=cropped_scale,
                rows=rows,
            ):
                value = receiver.run_device_selected(
                    cropped, groups, layer, cropped_out, dispatch_scale=cropped_scale
                )
                output[:rows] = (value.float() * weights[:rows, None]).bfloat16()
                return output

            def fixed(input_x=input_x, groups=groups, input_scale=input_scale):
                value = receiver.run_device_selected(
                    input_x, groups, layer, None, dispatch_scale=input_scale
                )
                apply_route_weights(value, weights, groups, output)
                return output

            expected = baseline()[:rows].clone()
            torch.testing.assert_close(fixed()[:rows], expected, atol=0, rtol=0)
            result = {
                "rows": rows,
                "capacity": args.capacity,
                "precision": precision,
                "group_counts": groups.tolist(),
                "warmups": warmup,
                "samples": samples,
            }
            for title, fn in (("cropped", baseline), ("fixed", fixed)):
                result[title] = measure(
                    torch,
                    torch_npu,
                    fn,
                    warmup=warmup,
                    iterations=samples,
                    execution_mode="eager",
                )
            print(json.dumps(result), flush=True)
            rows_report.append(result)
    args.output.write_text(json.dumps(rows_report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
