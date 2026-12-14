# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""A deterministic compact-window fixture with an independent BF16 bit oracle."""

import numpy as np
from native_afd_dispatch_recv import ACTIVE_EXPERTS, ALIGNMENT, HIDDEN, TOPK
from native_afd_pa_comm_rounds import CAPACITY
from stage4_slice_runner import bf16_bits, bf16_value

TOKENS = 4
GENERATION = (1 << 32) + 11
LAYER = 1
QALLOC = 2048


def route_inputs(ranks, source):
    """Use logical expert IDs here. The A5 transport stores them at offset 256."""
    if ranks not in (4, 8) or not 0 <= source < ranks // 2:
        raise ValueError("expected an Attention source in 2A2F or 4A4F")
    n = ranks // 2
    width = ACTIVE_EXPERTS // n
    f = np.array(
        [
            [0, 2, 1, 3, -1, -1],
            [1, 0, 1, -1, 1, 0],
            [0, 0, 0, 0, 0, 0],
            [-1, -1, -1, -1, -1, -1],
        ],
        dtype=np.int64,
    )
    ids = np.where(f < 0, -1, (f % n) * width + np.arange(TOPK))
    weights = np.array(
        [
            [2**25, -(2**25), 1, 0, 37, -19],
            [0.3, -0.5, 1.125, 11, 0.27, 0.125],
            [1, 1 / 256, 1 / 256, 0, 0, 0],
            [1, 2, 3, 4, 5, 6],
        ],
        dtype=np.float32,
    )
    x = np.ones((TOKENS, HIDDEN), dtype=np.float32)
    x[1] = source + 3 + np.arange(HIDDEN) % 7
    return x, ids, weights


def reference(ranks, source):
    """The synthetic raw expert output is x. Weights do not enter GMM2 or CR."""
    x, ids, weights = route_inputs(ranks, source)
    peer = ids // (ACTIVE_EXPERTS // (ranks // 2))
    weighted = bf16_bits(x[:, None] * weights[:, :, None])
    partials = np.zeros((TOKENS, ranks // 2, HIDDEN), dtype=np.uint16)
    expected = np.zeros_like(x)
    for token in range(TOKENS):
        last = {}
        for target in range(ranks // 2):
            acc = np.zeros(HIDDEN, dtype=np.float32)
            for k in np.flatnonzero(peer[token] == target):
                acc += bf16_value(weighted[token, k])
                last[target] = k
            partials[token, target] = bf16_bits(acc)
        for target in sorted(last, key=last.get):
            expected[token] += bf16_value(partials[token, target])
    return weighted, partials, bf16_bits(expected)


def check_cpu():
    for ranks in (4, 8):
        for source in range(ranks // 2):
            x, ids, weights = route_inputs(ranks, source)
            weighted, partials, output = reference(ranks, source)
            assert output[2, 0] == 0x3F81  # intermediate BF16 sums give 0x3f80
            assert not output[3].any()
            if ranks == 8:
                assert output[0, 0] == 0x3F80
                assert sum(bf16_value(partials[0, :, 0])) == 0
            wrong = bf16_bits((x[1] * weights[1, ids[1] >= 0, None]).sum(0))
            assert np.any(wrong != output[1]), "missing early rounding witness"
            double = bf16_bits(bf16_value(weighted[1]) * weights[1, :, None])
            assert np.any(double != weighted[1])


def operands(torch, device, source, ranks):
    x, ids, weights = route_inputs(ranks, source)
    physical = np.where(ids >= 0, ids + ACTIVE_EXPERTS, -1)
    return (
        torch.from_numpy(x).bfloat16().to(device),
        torch.from_numpy(physical).to(device),
        torch.from_numpy(weights).to(device),
    )


def check_dr(rank, ranks, mask, rank_ends, expert_ends, groups, meta, x, weights):
    """Match using source/token/k, never assuming an ordering within an expert."""
    n = ranks // 2
    width = ACTIVE_EXPERTS // n
    wanted = {}
    hist = np.zeros(width, dtype=np.int64)
    records = np.zeros(ranks, dtype=np.int64)
    for source in range(n):
        if not mask & (1 << source):
            continue
        inputs, ids, w = route_inputs(ranks, source)
        for token in range(TOKENS):
            ks = np.flatnonzero(ids[token] // width == rank - n)
            if ks.size:
                records[source] += 1
                wanted[source * CAPACITY + token] = (
                    ks,
                    ids[token],
                    inputs[token],
                    w[token],
                )
                hist[ids[token, ks] % width] += 1
    aligned = (hist + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
    starts = aligned.cumsum() - aligned
    np.testing.assert_array_equal(groups, aligned)
    np.testing.assert_array_equal(rank_ends, records.cumsum())
    np.testing.assert_array_equal(expert_ends, starts + hist)
    assert aligned.sum() <= QALLOC
    unused = np.ones(aligned.sum(), dtype=bool)
    for record in meta[: len(wanted)].copy():
        key = int(record[TOPK])
        ks, ids, inputs, w = wanted.pop(key)
        np.testing.assert_array_equal(np.flatnonzero(record[:TOPK] >= 0), ks)
        assert record[-1] == ks[-1]
        for k in ks:
            e = ids[k] % width
            row = record[k]
            assert starts[e] <= row < starts[e] + hist[e] and unused[row]
            unused[row] = False
            np.testing.assert_array_equal(x[row], inputs)
            np.testing.assert_array_equal(
                weights[row].view(np.uint32), w[k].view(np.uint32)
            )
    assert not wanted
    np.testing.assert_array_equal(x[: unused.size][unused], 0)
    np.testing.assert_array_equal(weights[: unused.size][unused], 0)
    return unused.size
