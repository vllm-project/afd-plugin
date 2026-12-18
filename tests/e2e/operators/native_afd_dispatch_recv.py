# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Verify registered Native DR with preloaded receive records and no peer traffic."""

import argparse
import json
import os
from ctypes import CDLL, byref, c_int32
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HIDDEN = 4096
TOPK = 6
ACTIVE_EXPERTS = 256
CAPACITY = 2048
COMPILED_CAPACITIES = (CAPACITY, 32 * 1024)
ALIGNMENT = 32
SCALE_GROUP = 128
WORKSPACE_BYTES = 10 * 1024 * 1024


def experts_on_ffn(world):
    ffn_ranks = world // 2
    return ACTIVE_EXPERTS // ffn_ranks


@dataclass(frozen=True)
class Prepared:
    buffer: np.ndarray
    rank_prefix: np.ndarray
    expert_prefix: np.ndarray
    counts: np.ndarray
    x: np.ndarray
    sf: np.ndarray | None
    weights: np.ndarray
    metadata: np.ndarray


def align_up(value):
    return (value + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


def token_layout(fp8):
    """Native f5ea304 noncached TokenLayout, including internal alignment."""
    activation_dtype = np.dtype("u1" if fp8 else "<u2")
    activation_bytes = HIDDEN * activation_dtype.itemsize
    sf_packs = HIDDEN // SCALE_GROUP * 2 if fp8 else 0
    sf_bytes = sf_packs * np.dtype("<i2").itemsize
    topk_offset = activation_bytes + align_up(sf_bytes)
    weights_offset = topk_offset + align_up(TOPK * np.dtype("<i8").itemsize)
    source_offset = weights_offset + TOPK * np.dtype("<f4").itemsize
    names = ["x", "topk", "weights", "source_id"]
    formats = [(activation_dtype, (HIDDEN,)), ("<i8", (TOPK,)), ("<f4", (TOPK,)), "<i4"]
    offsets = [0, topk_offset, weights_offset, source_offset]
    if fp8:
        names.append("sf")
        formats.append(("<i2", (sf_packs,)))
        offsets.append(activation_bytes)
    return np.dtype(
        {
            "names": names,
            "formats": formats,
            "offsets": offsets,
            "itemsize": align_up(source_offset + np.dtype("<i4").itemsize),
        }
    )


def source_records(world, rank, geometry):
    sources = world // 2
    experts_per_f = experts_on_ffn(world)
    local = (rank - sources) * experts_per_f
    remote = (rank - sources + 1) % sources * experts_per_f
    if geometry == "tiny":
        return [
            (
                0,
                np.array([1, 0]),
                np.array(
                    [
                        [local, -1, local, local + 1, remote, -1],
                        [local + 1, local, -1, -1, -1, -1],
                    ]
                ),
            ),
            (
                1,
                np.array([5]),
                np.array([[local + 1, local + 1, local + 2, -1, remote, -1]]),
            ),
        ]

    tokens = np.arange(CAPACITY)
    k = np.arange(TOPK)
    target = (tokens[:, None] + (k >= TOPK // 2)) % sources
    expert = (tokens[:, None] // ALIGNMENT + 17 * k) % experts_per_f
    routes = target * experts_per_f + expert
    keep = (target == rank - sources).any(axis=1)
    return [(source, tokens[keep], routes[keep]) for source in range(sources)]


def activation_bits(tokens, source, fp8):
    hidden = np.arange(HIDDEN)
    signature = 5 * tokens[:, None] + 29 * source + 11 * hidden
    if fp8:
        # Finite E4M3FN bit patterns. Distinct positive FP32 scales are packed as int16.
        x = (signature % 0x7E).astype(np.uint8)
        sf = (
            13 * tokens[:, None] + 31 * source + np.arange(HIDDEN // SCALE_GROUP)
        ) % 509 + 1
        return x, (sf.astype("<f4") / 128).view("<i2")

    # These values are exactly representable as BF16 before truncation.
    bf16 = (((signature % 251 - 125).astype("<f4") / 32).view("<u4") >> 16).astype(
        "<u2"
    )
    return bf16, None


def prepare(world, rank, fp8, geometry, source_capacity=CAPACITY):
    layout = token_layout(fp8)
    records = np.zeros((world, source_capacity), dtype=layout)
    blocks = source_records(world, rank, geometry)
    receive_counts = np.zeros(world, dtype=np.int32)
    experts_per_f = experts_on_ffn(world)
    local_experts = (
        np.concatenate([routes for _, _, routes in blocks])
        - (rank - world // 2) * experts_per_f
    )
    record_id, k = np.nonzero((local_experts >= 0) & (local_experts < experts_per_f))
    experts = local_experts[record_id, k]
    counts = np.bincount(experts, minlength=experts_per_f)
    physical_counts = align_up(counts)
    start = np.cumsum(physical_counts) - physical_counts
    end = (start + counts).astype(np.int32)
    rows = int(physical_counts.sum())

    # Stable CPU buckets preserve the receive order and original k per expert.
    order = np.argsort(experts, kind="stable")
    within = np.arange(order.size) - (counts.cumsum() - counts)[experts[order]]
    expanded_rows = np.empty_like(record_id)
    expanded_rows[order] = start[experts[order]] + within
    metadata = np.full((local_experts.shape[0], TOPK + 2), -1, dtype=np.int32)
    metadata[record_id, k] = expanded_rows
    np.maximum.at(metadata[:, -1], record_id, k)

    out_x = np.zeros((rows, HIDDEN), dtype=np.uint8 if fp8 else np.uint16)
    out_sf = (
        np.zeros((rows, HIDDEN // SCALE_GROUP * 2), dtype=np.int16) if fp8 else None
    )
    out_weights = np.zeros(rows, dtype=np.float32)
    base = 0
    for source, tokens, routes in blocks:
        n = tokens.size
        receive_counts[source] = n
        block = records[source, :n]
        source_id = source * source_capacity + tokens
        metadata[base : base + n, -2] = source_id
        block["topk"] = routes
        block["source_id"] = source_id
        block["weights"] = (
            (source * 11 + tokens[:, None] % 31) * TOPK + np.arange(TOPK) + 1
        ) / 64
        # Bound each temporary activation slab in the formal case.
        for begin in range(0, n, 128):
            tile = slice(begin, min(begin + 128, n))
            x, sf = activation_bits(tokens[tile], source, fp8)
            block["x"][tile] = x
            if fp8:
                block["sf"][tile] = sf
            in_tile = (record_id >= base + tile.start) & (record_id < base + tile.stop)
            local_rows = record_id[in_tile] - base - tile.start
            dest = expanded_rows[in_tile]
            out_x[dest] = x[local_rows]
            if fp8:
                out_sf[dest] = sf[local_rows]
            out_weights[dest] = block["weights"][record_id[in_tile] - base, k[in_tile]]
        base += n
    return Prepared(
        records.view(np.uint8).reshape(-1),
        receive_counts.cumsum(dtype=np.int32),
        end,
        counts,
        out_x,
        out_sf,
        out_weights,
        metadata,
    )


def verify_fixture(expected, world, fp8, geometry, source_capacity=CAPACITY):
    layout = token_layout(fp8)
    expected_offsets = (
        {"x": 0, "sf": 4096, "topk": 4224, "weights": 4288, "source_id": 4312}
        if fp8
        else {"x": 0, "topk": 8192, "weights": 8256, "source_id": 8280}
    )
    assert {name: field[1] for name, field in layout.fields.items()} == expected_offsets
    assert layout.itemsize == (4320 if fp8 else 8288)
    assert expected.buffer.size == world * source_capacity * layout.itemsize
    assert int(expected.rank_prefix[-1]) == expected.metadata.shape[0]
    if geometry == "tiny":
        source_ids = [
            int(
                np.frombuffer(
                    expected.buffer,
                    dtype="<i4",
                    count=1,
                    offset=slot * layout.itemsize + expected_offsets["source_id"],
                )[0]
            )
            for slot in (0, 1, source_capacity)
        ]
        assert source_ids == [1, 0, source_capacity + 5]
        np.testing.assert_array_equal(expected.rank_prefix, [2] + [3] * (world - 1))
        np.testing.assert_array_equal(expected.expert_prefix[:4], [3, 36, 65, 96])
        np.testing.assert_array_equal(
            expected.metadata,
            [
                [0, -1, 1, 32, -1, -1, 1, 3],
                [33, 2, -1, -1, -1, -1, 0, 1],
                [34, 35, 64, -1, -1, -1, source_capacity + 5, 2],
            ],
        )
    else:
        assert (
            expected.rank_prefix[-1],
            expected.counts.sum(),
            expected.x.shape[0],
        ) == (4096, 12288, 12288)
        assert np.count_nonzero(expected.counts) == experts_on_ffn(world)
    slots = expected.metadata[:, :TOPK]
    valid = slots[slots >= 0]
    assert np.unique(valid).size == valid.size == expected.counts.sum()
    padding = np.ones(expected.x.shape[0], dtype=bool)
    padding[valid] = False
    assert not expected.x[padding].any() and not expected.weights[padding].any()
    if fp8:
        assert not expected.sf[padding].any()


def verify_device(args, expected, rank, fp8):
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(args.device)
    if expected_device := os.environ.get("AFD_EXPECT_PHYSICAL_DEVICE"):
        acl = CDLL("libascendcl.so")
        user_id, physical = c_int32(), c_int32()
        if acl.aclrtGetDevice(byref(user_id)) or acl.aclrtGetPhyDevIdByUserDevId(
            user_id, byref(physical)
        ):
            raise RuntimeError("Unable to validate the physical NPU")
        if physical.value != int(expected_device):
            raise RuntimeError(
                f"Unexpected NPU {physical.value}, expected {expected_device}"
            )
        print(
            json.dumps(
                {"physical_device": physical.value, "logical_device": user_id.value}
            ),
            flush=True,
        )
    torch.ops.load_library(str(args.load_library.resolve(strict=True)))
    device = torch.device(f"npu:{args.device}")
    buffer = torch.from_numpy(expected.buffer).to(device)
    workspace = torch.zeros(WORKSPACE_BYTES, device=device, dtype=torch.uint8)
    rank_prefix = torch.from_numpy(expected.rank_prefix).to(device)
    expert_prefix = torch.from_numpy(expected.expert_prefix).to(device)
    sources = args.physical_ranks // 2
    expert_capacity = experts_on_ffn(args.physical_ranks)
    row_capacity = sources * args.source_capacity * TOPK + expert_capacity * (
        ALIGNMENT - 1
    )
    physical_rows = int(expected.x.shape[0])

    def launch():
        return torch.ops.afd_ascend.afd_dispatch_recv_v2(
            buffer,
            workspace,
            rank_prefix,
            expert_prefix,
            args.physical_ranks,
            rank,
            row_capacity,
            fp8,
        )

    recv_x, recv_sf, weights, metadata = launch()
    torch.npu.synchronize()
    assert recv_x.dtype == (
        torch.float8_e4m3fn if fp8 else torch.bfloat16
    ) and recv_x.shape == (row_capacity, HIDDEN)
    assert weights.dtype == torch.float32 and weights.shape == (row_capacity,)
    assert (
        metadata.dtype == torch.int32
        and metadata.ndim == 2
        and metadata.shape[1] == TOPK + 2
    )
    x_bytes = (
        recv_x[:physical_rows].view(torch.uint8 if fp8 else torch.int16).cpu().numpy()
    )
    np.testing.assert_array_equal(
        x_bytes if fp8 else x_bytes.view(np.uint16), expected.x
    )
    if fp8:
        sf_packs = HIDDEN // SCALE_GROUP * 2
        assert recv_sf.dtype == torch.int16 and recv_sf.shape == (
            row_capacity,
            sf_packs,
        )
        assert tuple(recv_sf.stride()) == (sf_packs, 1)
        np.testing.assert_array_equal(
            recv_sf[:physical_rows].cpu().numpy(), expected.sf
        )
    else:
        assert recv_sf.dtype == torch.int16 and recv_sf.shape == (1, 1)
    np.testing.assert_array_equal(
        weights[:physical_rows].cpu().numpy().view(np.uint32),
        expected.weights.view(np.uint32),
    )
    np.testing.assert_array_equal(
        metadata[: expected.metadata.shape[0]].cpu().numpy(), expected.metadata
    )

    if args.samples:
        from deep_ep.utils.testing import _device_busy, flush_l2_cache

        for _ in range(args.warmup):
            flush_l2_cache()
            launch()
            torch.npu.synchronize()
        for _ in range(args.samples):
            _device_busy()
            flush_l2_cache()
            launch()
            torch.npu.synchronize()
        print(
            json.dumps(
                {
                    "status": "PROFILE_COMPLETE",
                    "warmup": args.warmup,
                    "samples": args.samples,
                    "cold_l2": True,
                    "unit": "device task duration from msprof",
                }
            ),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical-ranks", type=int, choices=(4, 8), default=4)
    parser.add_argument(
        "--rank", type=int, help="Logical F rank. Defaults to the first F."
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--dtype", choices=("bf16", "fp8", "both"), default="both")
    parser.add_argument("--geometry", choices=("tiny", "formal"), default="tiny")
    parser.add_argument(
        "--source-capacity",
        type=int,
        choices=COMPILED_CAPACITIES,
        default=CAPACITY,
        help="Per-source window capacity of the loaded DR provider.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Validate the NumPy fixture without Torch or NPU.",
    )
    parser.add_argument(
        "--load-library", type=Path, help="Registered Torch binding shared library."
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument(
        "--samples",
        type=int,
        default=0,
        help="Number of isolated device tasks to profile.",
    )
    args = parser.parse_args()
    rank = args.rank if args.rank is not None else args.physical_ranks // 2
    if not args.physical_ranks // 2 <= rank < args.physical_ranks:
        parser.error("--rank must be a logical F rank")
    if not args.verify_only and args.load_library is None:
        parser.error("device verification requires --load-library")
    if args.warmup < 0 or args.samples < 0:
        parser.error("sample and warmup counts must be nonnegative")

    dtypes = ("bf16", "fp8") if args.dtype == "both" else (args.dtype,)
    for dtype in dtypes:
        fp8 = dtype == "fp8"
        expected = prepare(
            args.physical_ranks, rank, fp8, args.geometry, args.source_capacity
        )
        verify_fixture(
            expected, args.physical_ranks, fp8, args.geometry, args.source_capacity
        )
        if not args.verify_only:
            verify_device(args, expected, rank, fp8)
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "mode": "CPU fixture" if args.verify_only else "NPU registered DR",
                    "physical_ranks": args.physical_ranks,
                    "rank": rank,
                    "dtype": dtype,
                    "geometry": args.geometry,
                    "source_capacity": args.source_capacity,
                    "records": int(expected.rank_prefix[-1]),
                    "valid_rows": int(expected.counts.sum()),
                    "physical_rows": expected.x.shape[0],
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
