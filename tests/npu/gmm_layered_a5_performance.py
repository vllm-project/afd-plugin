# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Compare A5 MX layered W2/W13 with the CANN path on the same tensors."""

import argparse
import json
import os
from pathlib import Path

from gmm_layered_performance import measure, require_runtime
from test_gmm_layered_a5_quant import MX_VARIANTS, K, N, _mx_inputs, _native_reference


def compare_case(torch, torch_npu, args, rows, variant, swiglu):
    counts = (
        rows * 19 // 64,
        0,
        rows * 23 // 64,
        rows - rows * 19 // 64 - rows * 23 // 64,
    )
    x, weights, scales, x_scale, _ = _mx_inputs(torch, variant, counts=counts)
    index = torch.zeros(1, dtype=torch.int64, device=x.device)
    group_list = torch.tensor(counts, dtype=torch.int64, device=x.device).cumsum(0)
    for layer in (0, 1):
        index.fill_(layer)

        def standard(layer: int = layer):
            return _native_reference(
                torch,
                x,
                weights[layer],
                scales[layer],
                x_scale,
                group_list,
                0,
                swiglu,
                variant,
            )

        def layered():
            if swiglu:
                return torch.ops.afd_ascend.gmm_swiglu_quant_v2_layered(
                    x, weights, scales, [], x_scale, group_list, index, 2, 2, 0
                )
            return torch.ops.afd_ascend.grouped_matmul_layered(
                [x], weights, [], scales, index, group_list, x_scale, 0
            )

        for actual, expected in zip(layered(), standard(), strict=True):
            torch.testing.assert_close(
                actual.view(torch.uint8).cpu(),
                expected.view(torch.uint8).cpu(),
                atol=0,
                rtol=0,
            )
        if layer == 0:
            continue
        for mode in args.execution_mode:
            result = {
                "rows": rows,
                "group_counts": counts,
                "k": K,
                "n": N,
                "variant": variant,
                "operator": "W13" if swiglu else "W2",
                "execution_mode": mode,
                "layer": layer,
            }
            for arm, fn in (("cann", standard), ("device_layered", layered)):
                result[arm] = measure(
                    torch,
                    torch_npu,
                    fn,
                    warmup=args.warmup,
                    iterations=args.samples,
                    execution_mode=mode,
                )
            yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[64, 512])
    parser.add_argument(
        "--variant", nargs="+", choices=MX_VARIANTS, default=MX_VARIANTS
    )
    parser.add_argument(
        "--execution-mode",
        nargs="+",
        choices=("eager", "aclgraph"),
        default=("eager", "aclgraph"),
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.warmup < 1 or args.samples < 1 or min(args.rows) < 4:
        parser.error(
            "warmup, samples and each row count must be positive (at least four rows)"
        )
    if os.environ.get("SOC_VERSION") != "950" or not os.environ.get("AFD_CANN_MX_SRC"):
        parser.error(
            "set SOC_VERSION=950 and AFD_CANN_MX_SRC for the installed A5 layered OPP"
        )

    torch, torch_npu = require_runtime()
    data = {
        "device": torch.npu.get_device_name(),
        "torch": str(torch.__version__),
        "torch_npu": str(torch_npu.__version__),
        "warmup": args.warmup,
        "samples": args.samples,
        "timing": "Fixed layer 1, same inputs, NPU event and synchronized "
        "host time in ms. "
        "Graph capture and selection input creation are outside the measured interval.",
        "results": [],
    }
    for rows in args.rows:
        for variant in args.variant:
            for swiglu in (False, True):
                for result in compare_case(
                    torch, torch_npu, args, rows, variant, swiglu
                ):
                    print(json.dumps(result), flush=True)
                    data["results"].append(result)
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
