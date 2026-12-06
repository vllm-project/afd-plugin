# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Check layer/expert WeightBank packing independently of any transport.

Requires MegaKernel's examples/models/mega_ffn on PYTHONPATH for its numeric
reference. No CAM, Socket or local-GM windows are constructed.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401
from blockrt.models.mega_ffn.ffn_args import MegaFfnArgs
from blockrt.models.mega_ffn.weight_loader import build_service_weights
from ffn_test_support import mxfp8_reference as reference
from ffn_test_support.fixture import LOCAL_EXPERTS, TOPK

from afd_plugin.model_executor.ffn.npu.expert_weights import expert_weight_bundle

def loaded_model(layer_ids, hidden, intermediate, device):
    """Deterministic BF16 post-load matrices, distinct for every layer/expert."""
    bundles = {}
    for layer in layer_ids:
        w13 = (
            torch.stack(
                [
                    reference.deterministic_weight(
                        layer, e, "gate_up", 2 * intermediate, hidden
                    ).T
                    for e in range(LOCAL_EXPERTS)
                ]
            )
            .contiguous()
            .to(device)
        )
        w2 = (
            torch.stack(
                [
                    reference.deterministic_weight(
                        layer, e, "down", hidden, intermediate
                    ).T
                    for e in range(LOCAL_EXPERTS)
                ]
            )
            .contiguous()
            .to(device)
        )
        moe = SimpleNamespace(
            experts=SimpleNamespace(
                routed_experts=SimpleNamespace(
                    w13_weight=w13,
                    w2_weight=w2,
                    dynamic_eplb=False,
                    activation=SimpleNamespace(value="silu"),
                ),
                _shared_experts=None,
                moe_config=SimpleNamespace(
                    swiglu_limit=0,
                    swiglu_alpha=1,
                    swiglu_beta=0,
                    activation_situ_beta=None,
                    activation_situ_linear_beta=None,
                ),
            )
        )
        bundles[layer] = expert_weight_bundle(layer, moe, routed_scaling_factor=2.5)
    return SimpleNamespace(
        get_experts_layer_indices=lambda: layer_ids,
        get_expert_weight_bundles=lambda: bundles,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layers", type=int, choices=(1, 3), required=True)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    device = torch.device("npu", args.device)
    layer_ids = tuple(range(args.layers))
    hidden, intermediate = 512, 256
    model = loaded_model(layer_ids, hidden, intermediate, device)
    bundles = model.get_expert_weight_bundles()
    pack_args = MegaFfnArgs(hidden_size=hidden, moe_intermediate_size=intermediate,
                           n_routed_experts=LOCAL_EXPERTS, num_experts_per_tok=TOPK,
                           routed_scaling_factor=1.0)
    bank = build_service_weights(pack_args, {i: (b.w13, b.w2) for i, b in bundles.items()})
    errors = []
    for slot, layer in enumerate(layer_ids):
        routed = bundles[layer]
        for expert in range(LOCAL_EXPERTS):
            for packed, scales, source in (
                (bank.w13, bank.w13_scale, routed.w13),
                (bank.w2, bank.w2_scale, routed.w2),
            ):
                index = slot * LOCAL_EXPERTS + expert
                decoded = reference.dequantize_mx(reference.unpack_nz(packed[index]), scales[index])
                original = source[expert].cpu().float().T
                relative = float(torch.linalg.vector_norm(decoded - original)
                                 / torch.linalg.vector_norm(original))
                assert relative <= 0.05, (layer, expert, relative)
                errors.append(relative)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(passed=True, layers=layer_ids,
        weight_keys=bank.group_keys, relative_errors=errors), indent=2) + "\n")


if __name__ == "__main__":
    main()
