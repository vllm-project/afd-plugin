# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Compare captured MR869 routes with original E2M1 checkpoint tensors.

Uses an independent eager CANN MX quantizer for activations and CPU FP32
matmuls. Run after the persistent graph exits, on a free test device.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
import torch_npu
from safetensors import safe_open


def quant_dequant(x, device):
    q, s = torch_npu.npu_dynamic_mx_quant(
        x.to(device=device, dtype=torch.bfloat16).contiguous(),
        axis=-1, round_mode="rint", dst_type=torch.float8_e4m3fn,
    )
    scale = s.cpu().contiguous().view(torch.uint8).reshape(x.shape[0], -1)
    return q.cpu().float() * torch.exp2(scale.float() - 127).repeat_interleave(32, -1)


def decode_mxfp4(weight, scale):
    packed = weight.contiguous().view(torch.uint8)
    codes = torch.stack((packed & 15, packed >> 4), -1).flatten(-2).long()
    lut = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
    e8m0 = scale.contiguous().view(torch.uint8).reshape(*codes.shape[:-1], -1)
    if e8m0.shape[-1] * 32 != codes.shape[-1] or (e8m0 == 255).any():
        raise ValueError("Invalid E8M0 block scales")
    return (lut[codes & 7] * torch.where(codes & 8 != 0, -1., 1.)
            * torch.exp2(e8m0.float() - 127).repeat_interleave(32, -1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--routes', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', type=int, required=True)
    parser.add_argument('--first-epoch', type=int, default=4,
                        help='First non-warmup epoch, one prompt epoch per layer')
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.npu.set_device(args.device)
    device = torch.device('npu', args.device)
    shards = json.loads((args.model / 'model.safetensors.index.json').read_text())['weight_map']

    def checkpoint(layer, expert, proj):
        prefix = f'layers.{layer}.ffn.experts.{expert}.{proj}.'
        tensors = []
        for name in (prefix + 'weight', prefix + 'scale'):
            with safe_open(args.model / shards[name], framework='pt', device='cpu') as shard:
                tensors.append(shard.get_tensor(name))
        return decode_mxfp4(*tensors)

    rows = []
    for epoch in range(args.first_epoch, args.first_epoch + 3):
        sample = torch.load(args.routes / f'epoch-{epoch:06d}.pt', map_location='cpu', weights_only=True)
        req = sample['request']
        layer = req['layer']
        groups = defaultdict(list)
        for token, expert_ids in enumerate(req['ids'].tolist()):
            for slot, expert in enumerate(expert_ids):
                groups[expert].append((token, slot))
        reference = torch.empty_like(sample['routes'])
        for expert, slots in groups.items():
            token, slot = zip(*slots)
            x = quant_dequant(req['x'][list(token)], device)
            gate = (x @ checkpoint(layer, expert, 'w1').T).to(torch.bfloat16).float()
            up = (x @ checkpoint(layer, expert, 'w3').T).to(torch.bfloat16).float()
            limit = sample['swiglu_limit']
            if limit:
                gate = gate.clamp(max=limit)
                up = up.clamp(min=-limit, max=limit)
            hidden = quant_dequant((torch.nn.functional.silu(gate) * up).to(torch.bfloat16), device)
            reference[list(token), list(slot)] = (hidden @ checkpoint(layer, expert, 'w2').T).to(torch.bfloat16)
        actual = sample['routes'].float()
        reference = reference.float()
        delta = actual - reference
        norm = torch.linalg.vector_norm(reference)
        relative = float(torch.linalg.vector_norm(delta) / norm)
        rows.append(dict(epoch=epoch, layer=layer, routes=req['ids'].numel(), relative_l2=relative,
                         max_abs=float(delta.abs().max()), passed=bool(torch.isfinite(delta).all())
                         and relative <= .01 and bool(torch.allclose(actual, reference, rtol=.05, atol=.015625))))
    passed = len({row['layer'] for row in rows}) == 3 and all(row['passed'] for row in rows)
    args.output.write_text(json.dumps(dict(passed=passed, rows=rows), indent=2) + '\n')
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
