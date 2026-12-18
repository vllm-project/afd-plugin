# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Exercise registered A5 Native AFD DispatchSend and DispatchRecv between A and F."""

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from ctypes import CDLL, byref, c_int, c_int32, c_size_t, c_void_p
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path

import numpy as np
from native_afd_dispatch_recv import (
    ACTIVE_EXPERTS,
    ALIGNMENT,
    CAPACITY,
    HIDDEN,
    SCALE_GROUP,
    TOPK,
    activation_bits,
    align_up,
    experts_on_ffn,
)

FP8_SCALE_PACKS = HIDDEN // SCALE_GROUP * 2
PARTIAL_GENERATION = 1
ZERO_SOURCE_GENERATION = 0x100000001
REUSE_GENERATION = 0x100000002
PREFIX_SENTINEL = -12345
PROFILE_WARMUP = 20
PROFILE_SAMPLES = 100
NATIVE_TESTING_SHA256 = (
    "8426075a7ca68a74ccba1ef4ba1b07bc83a8ac4793ae9d8a16922d19228a8eea"
)
COMBINE_CHUNK = 64
PAYLOAD_CHUNK = 512
CAPACITY_CLASSES = (CAPACITY, 32 * 1024)
CONTROL_ALIGNMENT_BYTES = 128
MAX_CONTROL_PEERS = 4  # Legacy observation and four return sectors.
MAX_DISPATCH_SOURCES = 16
DISPATCH_CONTROL_EXPERTS = 512
DISPATCH_READY_OFFSET = (
    CONTROL_ALIGNMENT_BYTES + DISPATCH_CONTROL_EXPERTS * np.dtype("<u4").itemsize
)
DISPATCH_CONTROL_STRIDE = DISPATCH_READY_OFFSET + CONTROL_ALIGNMENT_BYTES
ACL_MEMCPY_DEVICE_TO_HOST = 2


@dataclass(frozen=True)
class DispatchRound:
    name: str
    generation: int
    tokens_per_attention: tuple[int, ...]
    expected_sources: int
    activation_salt: int
    native_fixture: bool = False
    roundtrip_fixture: bool = False
    capacity: int = CAPACITY
    source_expert_stride: int = 0


@dataclass(frozen=True)
class ExpectedRecv:
    rank_prefix: np.ndarray
    expert_prefix: np.ndarray
    expert_counts: np.ndarray
    expert_starts: np.ndarray
    record_ids: np.ndarray

    @property
    def physical_rows(self):
        return int(align_up(self.expert_counts).sum())

    @property
    def padding(self):
        row = np.arange(self.physical_rows)
        aligned_end = align_up(self.expert_prefix)
        expert = np.searchsorted(aligned_end, row, side="right")
        return row >= self.expert_prefix[expert]


def rounds_for(ranks, rows, capacity=CAPACITY):
    sources = ranks // 2
    all_attention = (1 << sources) - 1
    return (
        DispatchRound(
            "partial",
            PARTIAL_GENERATION,
            (min(rows, 9),) + (0,) * (sources - 1),
            1,
            0,
            capacity=capacity,
        ),
        DispatchRound(
            "zero_source",
            ZERO_SOURCE_GENERATION,
            (0,) + tuple(min(rows, 7 + 2 * rank) for rank in range(1, sources)),
            all_attention,
            capacity,
            capacity=capacity,
        ),
        DispatchRound(
            "reuse",
            REUSE_GENERATION,
            (rows,) * sources,
            all_attention,
            2 * capacity,
            capacity=capacity,
        ),
    )


def full_round(ranks, capacity):
    return DispatchRound(
        "profile",
        1,
        (capacity,) * (ranks // 2),
        (1 << (ranks // 2)) - 1,
        0,
        True,
        capacity=capacity,
    )


def profile_rounds(ranks, capacity=CAPACITY):
    base = full_round(ranks, capacity)
    yield "preflight", 0, base
    for index in range(PROFILE_WARMUP):
        yield "warmup", index, replace(base, generation=2 + index)
    for index in range(PROFILE_SAMPLES):
        yield "measured", index, replace(base, generation=2 + PROFILE_WARMUP + index)


def expert_routes(tokens, source, ranks, phase):
    k = np.arange(TOPK)
    ffn_ranks = ranks // 2
    local_experts = experts_on_ffn(ranks)
    source_shift = 0 if phase.native_fixture else source
    target = (tokens[:, None] + source_shift + (k >= TOPK // 2)) % ffn_ranks
    if phase.roundtrip_fixture and not phase.native_fixture and ranks == 8:
        sentinel = (tokens[:, None] == 0) & (source == 0)
        # Three F peers with last-k order F1, F2, F0 for the cancellation witness.
        target = np.where(sentinel, np.array([0, 1, 1, 2, 0, 0]), target)
    expert = (
        tokens[:, None] // ALIGNMENT + 17 * k + source * phase.source_expert_stride
    ) % local_experts
    return (target * local_experts + expert).astype(np.int64)


def route_weights(tokens, source, phase):
    if phase.native_fixture:
        return np.broadcast_to(
            (np.arange(TOPK, dtype=np.float32) + 1) / 32, (tokens.size, TOPK)
        ).copy()
    salt = phase.activation_salt // phase.capacity * 13
    return (
        (
            (source[:, None] * 11 + tokens[:, None] % 31 + salt) * TOPK
            + np.arange(TOPK)
            + 1
        )
        / 64
    ).astype(np.float32)


def expected_recv(phase, ranks, ffn_rank):
    experts_per_rank = experts_on_ffn(ranks)
    source_counts = np.zeros(ranks, dtype=np.int32)
    local_counts = np.zeros(experts_per_rank, dtype=np.int32)
    records = []
    for source, count in enumerate(phase.tokens_per_attention):
        if not (phase.expected_sources & (1 << source)):
            continue
        token = np.arange(count)
        local = (
            expert_routes(token, source, ranks, phase)
            - (ffn_rank - ranks // 2) * experts_per_rank
        )
        active = (local >= 0) & (local < experts_per_rank)
        live = token[active.any(axis=1)]
        source_counts[source] = live.size
        records.append(source * phase.capacity + live)
        local_counts += np.bincount(local[active], minlength=experts_per_rank).astype(
            np.int32
        )
    padded_counts = align_up(local_counts)
    starts = padded_counts.cumsum(dtype=np.int32) - padded_counts
    record_ids = np.concatenate(records) if records else np.empty(0, dtype=np.int64)
    return ExpectedRecv(
        source_counts.cumsum(dtype=np.int32),
        starts + local_counts,
        local_counts,
        starts,
        record_ids,
    )


def landed_rows(phase, expected, ranks, rank, metadata):
    """Validate source, route, and bijection before using the device row map."""
    np.testing.assert_array_equal(metadata.shape, (expected.record_ids.size, TOPK + 2))
    ids = metadata[:, -2]
    # The Native rank prefix locates each source slab. The kernel orders its rows.
    for start, end in zip(
        np.r_[0, expected.rank_prefix[:-1]], expected.rank_prefix, strict=False
    ):
        np.testing.assert_array_equal(
            np.sort(ids[start:end]), expected.record_ids[start:end]
        )
    sources, tokens = np.divmod(ids, phase.capacity)
    local_experts = experts_on_ffn(ranks)
    local = (
        expert_routes(tokens, sources[:, None], ranks, phase)
        - (rank - ranks // 2) * local_experts
    )
    valid = (local >= 0) & (local < local_experts)
    slots = metadata[:, :TOPK]
    last_k = np.where(valid, np.arange(TOPK), -1).max(axis=1)
    np.testing.assert_array_equal(metadata[:, -1], last_k)
    np.testing.assert_array_equal(slots[~valid], -1)
    records, routes = np.nonzero(valid)
    rows = slots[valid]
    experts = local[valid]
    if not (
        (rows >= expected.expert_starts[experts])
        & (rows < expected.expert_prefix[experts])
    ).all():
        raise AssertionError("DR emitted a row outside its expert's valid interval")
    if np.unique(rows).size != rows.size or rows.size != int(
        expected.expert_counts.sum()
    ):
        raise AssertionError("DR expanded rows are missing or duplicated")
    np.testing.assert_array_equal(np.sort(rows), np.flatnonzero(~expected.padding))
    values = route_weights(tokens, sources, phase)
    return rows, records, sources, tokens, values[records, routes]


def verify_payload(phase, expected, ranks, rank, metadata, x, sf, weights, fp8):
    rows, records, sources, tokens, top_weights = landed_rows(
        phase, expected, ranks, rank, metadata
    )
    padding = expected.padding
    np.testing.assert_array_equal(x[padding], 0)
    np.testing.assert_array_equal(weights[padding].view(np.uint32), 0)
    if fp8:
        np.testing.assert_array_equal(sf[padding], 0)
    np.testing.assert_array_equal(
        weights[rows].view(np.uint32), top_weights.view(np.uint32)
    )
    for source in range(ranks // 2):
        selected = sources[records] == source
        token = tokens[records[selected]]
        x_expected, sf_expected = activation_bits(
            token + phase.activation_salt, source, fp8
        )
        np.testing.assert_array_equal(x[rows[selected]], x_expected)
        if fp8:
            np.testing.assert_array_equal(sf[rows[selected]], sf_expected)


def verify_cpu(ranks, rows, fp8, capacity=CAPACITY):
    checked = 0
    for phase in rounds_for(ranks, rows, capacity):
        for rank in range(ranks // 2, ranks):
            expected = expected_recv(phase, ranks, rank)
            # Reverse each source slab and fill expert slots from their ends.
            ids = expected.record_ids.copy()
            for start, end in zip(
                np.r_[0, expected.rank_prefix[:-1]], expected.rank_prefix, strict=False
            ):
                ids[start:end] = ids[start:end][::-1]
            metadata = np.full((ids.size, TOPK + 2), -1, dtype=np.int32)
            metadata[:, -2] = ids
            next_row = expected.expert_prefix.copy()
            x = np.zeros(
                (expected.physical_rows, HIDDEN), dtype=np.uint8 if fp8 else np.uint16
            )
            sf = (
                np.zeros((expected.physical_rows, FP8_SCALE_PACKS), dtype=np.int16)
                if fp8
                else None
            )
            weights = np.zeros(expected.physical_rows, dtype=np.float32)
            n_experts = experts_on_ffn(ranks)
            for position, global_id in enumerate(ids):
                source, token = divmod(global_id, phase.capacity)
                offers = expert_routes(np.array([token]), source, ranks, phase)[0]
                value, scale = activation_bits(
                    np.array([token + phase.activation_salt]), source, fp8
                )
                for k, expert in enumerate(offers - (rank - ranks // 2) * n_experts):
                    if 0 <= expert < n_experts:
                        next_row[expert] -= 1
                        row = next_row[expert]
                        metadata[position, k] = row
                        metadata[position, -1] = k
                        x[row] = value[0]
                        if fp8:
                            sf[row] = scale[0]
                        weights[row] = route_weights(
                            np.array([token]), np.array([source]), phase
                        )[0, k]
            verify_payload(phase, expected, ranks, rank, metadata, x, sf, weights, fp8)
            if ids.size:
                row = int(metadata[0, metadata[0, -1]])
                x[row, 0] ^= 1
                try:
                    verify_payload(
                        phase, expected, ranks, rank, metadata, x, sf, weights, fp8
                    )
                except AssertionError:
                    pass
                else:
                    raise AssertionError("CPU oracle accepted corrupted payload")
            checked += 1
    emit(
        "cpu_oracle",
        None,
        physical_ranks=ranks,
        dtype="fp8" if fp8 else "bf16",
        checked=checked,
    )


def verify_profile_geometry(ranks, capacity=CAPACITY):
    cases = list(profile_rounds(ranks, capacity))
    assert len(cases) == 1 + PROFILE_WARMUP + PROFILE_SAMPLES
    assert [phase.generation for _, _, phase in cases] == list(range(1, len(cases) + 1))
    for rank in range(ranks // 2, ranks):
        expected = expected_recv(cases[0][2], ranks, rank)
        per_source = capacity * 2 // (ranks // 2)
        counts = [per_source] * (ranks // 2) + [0] * (ranks // 2)
        np.testing.assert_array_equal(expected.rank_prefix, np.cumsum(counts))
        assert (
            expected.record_ids.size == capacity * 2
            and expected.physical_rows == capacity * TOPK
        )
        assert int(expected.expert_counts.sum()) == capacity * TOPK
    emit(
        "profile_geometry",
        None,
        physical_ranks=ranks,
        capacity=capacity,
        dedup_records=capacity * 2,
        expanded_rows=capacity * TOPK,
        preflight=1,
        warmup=PROFILE_WARMUP,
        samples=PROFILE_SAMPLES,
    )


def bf16_bits(value):
    bits = np.asarray(value, dtype=np.float32).view(np.uint32)
    return ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def bf16_value(bits):
    return (np.asarray(bits, dtype=np.uint32) << 16).view(np.float32)


def preweighted_bits(tokens, sources, experts, routes, weights, ranks, phase):
    hidden = np.arange(HIDDEN)
    if phase.native_fixture:
        local_expert = experts % (experts_on_ffn(ranks))
        raw = (local_expert % 5 + tokens % 3 + sources + 1)[:, None] + hidden % 2
        return bf16_bits(raw.astype(np.float32) * weights[:, None])
    raw = (
        96
        + (
            3 * tokens[:, None]
            + 5 * sources[:, None]
            + 7 * routes[:, None]
            + 11 * experts[:, None]
            + hidden % 19
        )
        % 149
    ).astype(np.float32) / 128
    raw *= np.where((routes + experts)[:, None] % 3 == 0, np.float32(-1), np.float32(1))
    weighted = raw * weights[:, None]
    sentinel = (sources == 0) & (tokens == 0)
    if ranks == 8:
        # These finite BF16 rows expose the Native last-k accumulation order in A.
        weighted[sentinel, 0] = np.array(
            [0, 0, 2**25, -(2**25), 0, 1], dtype=np.float32
        )[routes[sentinel]]
        weighted[sentinel, 1] = np.array(
            [1, 1 / 256, 0, 0, 1 / 256, 0], dtype=np.float32
        )[routes[sentinel]]
    else:
        weighted[sentinel, 1] = np.array(
            [1, 1 / 256, 0, 1 / 256, 0, 0], dtype=np.float32
        )[routes[sentinel]]
    return bf16_bits(weighted)


def reduce_native(rows):
    if not len(rows):
        return np.zeros(HIDDEN, dtype=np.uint16)
    accum = bf16_value(rows[0])
    for bits in rows[1:]:
        accum = np.add(accum, bf16_value(bits), dtype=np.float32)
    return bf16_bits(accum)


def expected_return(phase, source, ranks, start=0, stop=None):
    tokens = np.arange(
        start, phase.tokens_per_attention[source] if stop is None else stop
    )
    count = tokens.size
    experts = expert_routes(tokens, source, ranks, phase)
    peer = experts // (experts_on_ffn(ranks))
    weights = route_weights(tokens, np.full(count, source), phase)
    out = np.empty((count, HIDDEN), dtype=np.uint16)
    original_k = np.arange(TOPK)
    for begin in range(0, count, COMBINE_CHUNK):
        end = min(count, begin + COMBINE_CHUNK)
        tile = slice(begin, end)
        rows = preweighted_bits(
            np.repeat(tokens[tile], TOPK),
            np.full((end - begin) * TOPK, source),
            experts[tile].ravel(),
            np.tile(original_k, end - begin),
            weights[tile].ravel(),
            ranks,
            phase,
        ).reshape(end - begin, TOPK, HIDDEN)
        for local, token in enumerate(range(begin, end)):
            partials = []
            # Scan the last occurrence of each peer in increasing original k.
            for k, destination in enumerate(peer[token]):
                if destination not in peer[token, k + 1 :]:
                    partials.append(
                        reduce_native(rows[local, peer[token] == destination])
                    )
            out[token] = reduce_native(partials)
    return out, weights


def verify_roundtrip_cpu(ranks, tokens):
    rounds = tuple(
        replace(phase, roundtrip_fixture=True) for phase in rounds_for(ranks, tokens)
    )
    checked = 0
    for phase in rounds:
        for source in range(ranks // 2):
            if not (phase.expected_sources & (1 << source)):
                continue
            x, weights = expected_return(phase, source, ranks)
            assert len(x) == len(weights) == phase.tokens_per_attention[source]
            if source == 0 and len(x):
                # Check BF16 ties and cancellation with a closed-form reference.
                assert x[0, 1] == np.uint16(0x3F80)
                if ranks == 8:
                    assert x[0, 0] == np.uint16(0x3F80)
                    cols = np.array([1, 2**25, -(2**25)], np.float32)
                    rank_order = np.float32(np.float32(cols[0] + cols[1]) + cols[2])
                    assert rank_order == 0
            checked += 1
    emit(
        "cpu_roundtrip_oracle",
        None,
        physical_ranks=ranks,
        checked=checked,
        bf16_partial_rounding=True,
        last_k_cancellation=ranks == 8,
    )


def verify_profile_return_geometry(ranks, capacity=CAPACITY):
    phase = full_round(ranks, capacity)
    source = ranks // 2 - 1
    native_weights = (np.arange(TOPK, dtype=np.float32) + 1) / 32
    # Sample the beginning and end of the wide-capacity case without
    # materializing a full host activation tensor.
    starts = (
        range(0, capacity, COMBINE_CHUNK)
        if capacity == CAPACITY
        else (0, capacity - COMBINE_CHUNK)
    )
    for start in starts:
        stop = min(start + COMBINE_CHUNK, capacity)
        x, weights = expected_return(phase, source, ranks, start, stop)
        tokens = np.arange(start, stop)
        expected_weights = np.broadcast_to(native_weights, (tokens.size, TOPK))
        np.testing.assert_array_equal(
            x, native_return_bits(tokens, source, ranks, native_weights)
        )
        np.testing.assert_array_equal(weights, expected_weights)
    emit(
        "cpu_return_profile_oracle",
        None,
        physical_ranks=ranks,
        tokens=capacity,
        preflight=1,
        warmup=PROFILE_WARMUP,
        samples=PROFILE_SAMPLES,
    )


def native_return_bits(tokens, source, ranks, native_weights):
    k = np.arange(TOPK)
    experts = (tokens[:, None] // ALIGNMENT + 17 * k) % (experts_on_ffn(ranks))
    scalar = experts % 5 + tokens[:, None] % 3 + source + 1
    # Stage 0's fixture can also be checked by the known flat baseline formula.
    a = (scalar.astype(np.float32) * native_weights).sum(axis=1, dtype=np.float32)
    b = ((scalar + 1).astype(np.float32) * native_weights).sum(axis=1, dtype=np.float32)
    pair = bf16_bits(np.column_stack([a, b]))
    return np.broadcast_to(pair[:, None, :], (tokens.size, HIDDEN // 2, 2)).reshape(
        tokens.size, HIDDEN
    )


def emit(event, rank, **fields):
    print(json.dumps({"event": event, "rank": rank, **fields}), flush=True)


def actual_device():
    acl = CDLL("libascendcl.so")
    logical, physical = c_int32(), c_int32()
    if acl.aclrtGetDevice(byref(logical)) or acl.aclrtGetPhyDevIdByUserDevId(
        logical, byref(physical)
    ):
        raise RuntimeError("Could not resolve the actual physical NPU")
    return logical.value, physical.value


def import_extension(path):
    spec = importlib.util.spec_from_file_location("_C_ascend", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RoundStore:
    def __init__(self, store, session, timeout):
        self.store = store
        self.prefix = f"{session}/runner"
        self.timeout = timeout

    def key(self, phase, rank, stage):
        return f"{self.prefix}/{phase.generation}/{rank}/{stage}"

    def put(self, phase, rank, stage):
        self.store.set(self.key(phase, rank, stage), b"ok")

    def wait(self, phase, ranks, stage):
        keys = [self.key(phase, rank, stage) for rank in ranks]
        self.store.wait(keys, self.timeout)
        for key in keys:
            if self.store.get(key) != b"ok":
                raise RuntimeError(f"Invalid completion for {key}")


def send_inputs(torch, phase, rank, ranks, device, fp8, sf_layout):
    if phase.native_fixture:
        return profile_attention_inputs(
            torch, phase, rank, ranks, device, fp8, sf_layout
        )
    count = phase.tokens_per_attention[rank]
    tokens = np.arange(max(1, count))
    x = torch.empty(
        (tokens.size, HIDDEN),
        dtype=torch.float8_e4m3fn if fp8 else torch.bfloat16,
        device=device,
    )
    sf = (
        torch.empty((tokens.size, FP8_SCALE_PACKS), dtype=torch.int16, device=device)
        if fp8
        else torch.zeros(
            (1, 1),
            dtype=torch.int16,
            device=device,
        )
    )
    for begin in range(0, tokens.size, PAYLOAD_CHUNK):
        tile = slice(begin, begin + PAYLOAD_CHUNK)
        bits, scales = activation_bits(tokens[tile] + phase.activation_salt, rank, fp8)
        if fp8:
            x.view(torch.uint8)[tile].copy_(torch.from_numpy(bits).to(device))
            sf[tile].copy_(torch.from_numpy(scales).to(device))
        else:
            x.view(torch.int16)[tile].copy_(
                torch.from_numpy(bits.view(np.int16)).to(device)
            )
    if fp8 and sf_layout == "col":
        sf = sf.T.contiguous().T
    routes = torch.from_numpy(expert_routes(tokens, rank, ranks, phase)).to(device)
    weights = torch.from_numpy(
        route_weights(tokens, np.full(tokens.size, rank), phase)
    ).to(device)
    return x, sf, routes, weights


def submit_send(torch, arena, operands, ranks, rank, tokens, generation):
    return torch.ops.afd_ascend.afd_dispatch_send_v2(
        *operands,
        arena["buffer"],
        arena["workspace"],
        arena["device_context"],
        arena["control"],
        ranks,
        rank,
        tokens,
        generation,
    )


def submit_recv(torch, arena, prefixes, ranks, rank, row_capacity, fp8, phase):
    return torch.ops.afd_ascend.afd_dispatch_recv_sync_v2(
        arena["buffer"],
        arena["workspace"],
        *prefixes,
        arena["device_context"],
        arena["control"],
        ranks,
        rank,
        row_capacity,
        fp8,
        phase.expected_sources,
        phase.generation,
    )


def submit_local_recv(torch, arena, prefixes, ranks, rank, row_capacity, fp8):
    return torch.ops.afd_ascend.afd_dispatch_recv_v2(
        arena["buffer"],
        arena["workspace"],
        *prefixes,
        ranks,
        rank,
        row_capacity,
        fp8,
    )


def run_attention(
    torch, owner, arena, control, phases, rank, ranks, device, fp8, sf_layout, scheduled
):
    ffn_ranks = range(ranks // 2, ranks)
    previous = None
    for phase in phases:
        if not (phase.expected_sources & (1 << rank)):
            continue
        if previous is not None:
            control.wait(previous, ffn_ranks, "verified")
        if rank == 0 and phase.generation == ZERO_SOURCE_GENERATION:
            # Keep the old generation visible until F0 has enqueued its receiver.
            control.wait(phase, (ranks // 2,), "recv_enqueued")
        operands = send_inputs(torch, phase, rank, ranks, device, fp8, sf_layout)
        tokens = phase.tokens_per_attention[rank]
        emit(
            "send_start",
            rank,
            phase=phase.name,
            generation=phase.generation,
            tokens=tokens,
            sf_stride=operands[1].stride(),
        )
        send_slots, send_gsge = submit_send(
            torch, arena, operands, ranks, rank, tokens, phase.generation
        )
        torch.npu.current_stream(device).synchronize()
        if owner.last_error() != 0:
            raise RuntimeError(f"Native DS error status {owner.last_error()}")
        for result in (send_slots, send_gsge):
            if result.dtype != torch.int32 or tuple(result.shape) != (
                max(1, tokens),
                TOPK,
            ):
                raise AssertionError("Native DS returned an unexpected handle tensor")
        emit(
            "send_complete",
            rank,
            phase=phase.name,
            generation=phase.generation,
            tokens=tokens,
        )
        if scheduled:
            control.put(phase, rank, "scheduled_send")
        if phase.roundtrip_fixture:
            if phase.name == "single":
                # Prepare the fixture and oracle before the NPU waits for Done.
                control.wait(phase, ffn_ranks, "round_returned")
            run_combine_recv(
                torch, owner, arena, phase, operands[2], ranks, rank, device, scheduled
            )
        previous = phase
    if previous is not None:
        control.wait(previous, ffn_ranks, "verified")


def check_recv(
    torch, result, prefixes, phase, expected, ranks, rank, row_capacity, fp8
):
    rank_prefix, expert_prefix = prefixes
    np.testing.assert_array_equal(rank_prefix.cpu().numpy(), expected.rank_prefix)
    np.testing.assert_array_equal(expert_prefix.cpu().numpy(), expected.expert_prefix)
    x, sf, weights, metadata = result
    dedup_capacity = ranks // 2 * phase.capacity
    x_dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    assert x.dtype == x_dtype and tuple(x.shape) == (row_capacity, HIDDEN)
    assert weights.dtype == torch.float32 and tuple(weights.shape) == (row_capacity,)
    assert metadata.dtype == torch.int32 and tuple(metadata.shape) == (
        dedup_capacity,
        TOPK + 2,
    )
    assert sf.dtype == torch.int16 and tuple(sf.shape) == (
        (row_capacity, FP8_SCALE_PACKS) if fp8 else (1, 1)
    )
    if fp8:
        assert tuple(sf.stride()) == (FP8_SCALE_PACKS, 1)
    host_metadata = metadata[: expected.record_ids.size].cpu().numpy()
    host_weights = weights[: expected.physical_rows].cpu().numpy()
    rows, records, sources, tokens, route_weights = landed_rows(
        phase, expected, ranks, rank, host_metadata
    )
    np.testing.assert_array_equal(
        host_weights[rows].view(np.uint32), route_weights.view(np.uint32)
    )
    padding = np.flatnonzero(expected.padding)
    np.testing.assert_array_equal(host_weights[padding].view(np.uint32), 0)
    x_gather = x.view(torch.uint8) if fp8 else x
    for begin in range(0, padding.size, PAYLOAD_CHUNK):
        piece = torch.from_numpy(padding[begin : begin + PAYLOAD_CHUNK]).to(x.device)
        got_padding = x_gather[piece]
        if not fp8:
            got_padding = got_padding.view(torch.int16)
        np.testing.assert_array_equal(got_padding.cpu().numpy(), 0)
        if fp8:
            np.testing.assert_array_equal(sf[piece].cpu().numpy(), 0)
    if phase.native_fixture:
        from native_afd_baseline import activation, pack_activation

        hidden = torch.arange(HIDDEN, device=x.device)
    for source in range(ranks // 2):
        selected = np.flatnonzero(sources[records] == source)
        for begin in range(0, selected.size, PAYLOAD_CHUNK):
            piece = selected[begin : begin + PAYLOAD_CHUNK]
            token = tokens[records[piece]]
            index = torch.from_numpy(rows[piece].astype(np.int64, copy=False)).to(
                x.device
            )
            got_x = x_gather[index]
            got_x = (
                got_x.cpu().numpy()
                if fp8
                else got_x.view(torch.int16).cpu().numpy().view(np.uint16)
            )
            if phase.native_fixture:
                token_device = torch.from_numpy(token.astype(np.int64, copy=False)).to(
                    x.device
                )
                ref_x = activation(
                    token_device, torch.full_like(token_device, source), hidden
                )
                ref_x, ref_sf = pack_activation(ref_x, True) if fp8 else (ref_x, None)
                want_x = ref_x.view(torch.uint8 if fp8 else torch.int16).cpu().numpy()
                want_sf = None if ref_sf is None else ref_sf.cpu().numpy()
                if not fp8:
                    want_x = want_x.view(np.uint16)
            else:
                want_x, want_sf = activation_bits(
                    token + phase.activation_salt, source, fp8
                )
            np.testing.assert_array_equal(got_x, want_x)
            if fp8:
                np.testing.assert_array_equal(sf[index].cpu().numpy(), want_sf)
    return host_metadata, host_weights


def submit_combine_recv(torch, arena, phase, topk, ranks, rank, *, local_ready=False):
    # The zero mask only bypasses the Done wait. The Native reduce path
    # still derives its peer reads from the original top-k.
    expected_f = 0 if local_ready else (1 << (ranks // 2)) - 1
    return torch.ops.afd_ascend.afd_combine_recv_v2(
        topk,
        arena["buffer"],
        arena["device_context"],
        arena["return_control"],
        ranks,
        rank,
        phase.tokens_per_attention[rank],
        expected_f,
        phase.generation,
    )


def check_combine_recv(torch, result, topk, count, expected):
    x, weights = result
    rows = topk.size(0)
    assert x.dtype == torch.bfloat16 and tuple(x.shape) == (rows, HIDDEN)
    assert weights.dtype == torch.float32 and tuple(weights.shape) == (rows, TOPK)
    for begin in range(0, count, PAYLOAD_CHUNK):
        end = min(count, begin + PAYLOAD_CHUNK)
        x_expected, weights_expected = expected(begin, end)
        np.testing.assert_array_equal(
            x[begin:end].view(torch.int16).cpu().numpy().view(np.uint16), x_expected
        )
        np.testing.assert_array_equal(
            weights[begin:end].cpu().numpy().view(np.uint32),
            weights_expected.view(np.uint32),
        )


def expected_mock_return(phase, rank, ranks, start=0, stop=None):
    tokens = np.arange(
        start, phase.tokens_per_attention[rank] if stop is None else stop
    )
    routes = expert_routes(tokens, rank, ranks, phase)
    counts = (routes >= 0).sum(axis=1, keepdims=True, dtype=np.int32)
    weights = route_weights(tokens, np.full(tokens.size, rank), phase)
    return np.broadcast_to(
        bf16_bits(counts.astype(np.float32)), (tokens.size, HIDDEN)
    ), weights


def return_reference(phase, rank, ranks, mock=False):
    def tile(begin, end):
        if mock:
            return expected_mock_return(phase, rank, ranks, begin, end)
        if not phase.native_fixture:
            return expected_return(phase, rank, ranks, begin, end)
        native_weights = (np.arange(TOPK, dtype=np.float32) + 1) / 32
        expected_weights = np.broadcast_to(native_weights, (end - begin, TOPK))
        return native_return_bits(
            np.arange(begin, end), rank, ranks, native_weights
        ), expected_weights

    return tile


def run_combine_recv(torch, owner, arena, phase, topk, ranks, rank, device, scheduled):
    count = phase.tokens_per_attention[rank]
    expected_f = (1 << (ranks // 2)) - 1
    emit(
        "combine_recv_start",
        rank,
        phase=phase.name,
        generation=phase.generation,
        tokens=count,
        expected_f=expected_f,
    )
    result = submit_combine_recv(torch, arena, phase, topk, ranks, rank)
    torch.npu.current_stream(device).synchronize()
    if owner.last_error() != 0:
        raise RuntimeError(f"Native CR error status {owner.last_error()}")
    check_combine_recv(
        torch, result, topk, count, return_reference(phase, rank, ranks, mock=scheduled)
    )
    emit(
        "combine_recv_verified",
        rank,
        phase=phase.name,
        generation=phase.generation,
        tokens=count,
        expected_f=expected_f,
        exact_bits=True,
    )


def preweighted_expanded(
    torch, phase, expected, metadata, recv_weights, ranks, rank, row_capacity, device
):
    rows, records, sources, tokens, _ = landed_rows(
        phase, expected, ranks, rank, metadata
    )
    routes = np.nonzero(metadata[:, :TOPK] >= 0)[1]
    experts = expert_routes(tokens, sources[:, None], ranks, phase)[records, routes]
    source = sources[records]
    token = tokens[records]
    expert_x = torch.empty((row_capacity, HIDDEN), dtype=torch.bfloat16, device=device)
    if expected.padding.any():
        expert_x[: expected.physical_rows].zero_()
    for begin in range(0, rows.size, PAYLOAD_CHUNK):
        tile = slice(begin, begin + PAYLOAD_CHUNK)
        index = rows[tile]
        bits = preweighted_bits(
            token[tile],
            source[tile],
            experts[tile],
            routes[tile],
            recv_weights[index],
            ranks,
            phase,
        )
        destination = torch.from_numpy(index.astype(np.int64, copy=False)).to(device)
        expert_x[destination] = (
            torch.from_numpy(bits.view(np.int16)).to(device).view(torch.bfloat16)
        )
    return expert_x


def submit_combine_send(torch, arena, phase, prepared, ranks, rank):
    return torch.ops.afd_ascend.afd_combine_send_v2(
        *prepared,
        arena["buffer"],
        arena["workspace"],
        arena["device_context"],
        arena["return_control"],
        ranks,
        rank,
        phase.expected_sources,
        phase.generation,
    )


def check_combine_send(torch, send_buffer, ranks, capacity):
    assert send_buffer.dtype == torch.uint8 and tuple(send_buffer.shape) == (
        ranks // 2 * capacity,
        HIDDEN * 2 + ALIGNMENT,
    )


def run_combine_send(
    torch,
    owner,
    arena,
    phase,
    expected,
    metadata,
    recv_weights,
    result,
    rank_prefix,
    ranks,
    rank,
    row_capacity,
    device,
):
    expert_x = preweighted_expanded(
        torch,
        phase,
        expected,
        metadata,
        recv_weights,
        ranks,
        rank,
        row_capacity,
        device,
    )
    emit(
        "combine_send_start",
        rank,
        phase=phase.name,
        generation=phase.generation,
        expected_sources=phase.expected_sources,
        partials=expected.record_ids.size,
    )
    send_buffer = submit_combine_send(
        torch, arena, phase, (expert_x, result[2], result[3], rank_prefix), ranks, rank
    )
    torch.npu.current_stream(device).synchronize()
    if owner.last_error() != 0:
        raise RuntimeError(f"Native CS error status {owner.last_error()}")
    check_combine_send(torch, send_buffer, ranks, phase.capacity)
    emit(
        "combine_send_complete",
        rank,
        phase=phase.name,
        generation=phase.generation,
        expected_sources=phase.expected_sources,
        partials=expected.record_ids.size,
    )


def run_ffn(torch, owner, arena, control, phases, rank, ranks, device, fp8):
    ffn0 = ranks // 2
    experts = experts_on_ffn(ranks)
    dedup_capacity = ffn0 * phases[0].capacity
    row_capacity = dedup_capacity * TOPK + experts * (ALIGNMENT - 1)
    for phase in phases:
        if rank != ffn0 and phase.name == "partial":
            # These F ranks have live owners. F0 releases them without their own DR.
            control.wait(phase, (ffn0,), "verified")
        rank_prefix = torch.full(
            (ranks,), PREFIX_SENTINEL, device=device, dtype=torch.int32
        )
        expert_prefix = torch.full(
            (experts,), PREFIX_SENTINEL, device=device, dtype=torch.int32
        )
        emit(
            "recv_start",
            rank,
            phase=phase.name,
            generation=phase.generation,
            expected_sources=phase.expected_sources,
            after_first_ffn=rank != ffn0 and phase.name == "partial",
        )
        prefixes = rank_prefix, expert_prefix
        result = submit_recv(
            torch, arena, prefixes, ranks, rank, row_capacity, fp8, phase
        )
        if rank == ffn0 and phase.generation == ZERO_SOURCE_GENERATION:
            control.put(phase, rank, "recv_enqueued")
        torch.npu.current_stream(device).synchronize()
        if owner.last_error() != 0:
            raise RuntimeError(f"Native DR error status {owner.last_error()}")
        expected = expected_recv(phase, ranks, rank)
        metadata, weight_bits = check_recv(
            torch, result, prefixes, phase, expected, ranks, rank, row_capacity, fp8
        )
        emit(
            "recv_verified",
            rank,
            phase=phase.name,
            generation=phase.generation,
            expected_sources=phase.expected_sources,
            physical_rows=expected.physical_rows,
            routed_rows=int(expected.expert_counts.sum()),
            rank_prefix=expected.rank_prefix.tolist(),
            dedup_records=int(expected.rank_prefix[-1]),
        )
        if phase.roundtrip_fixture:
            run_combine_send(
                torch,
                owner,
                arena,
                phase,
                expected,
                metadata,
                weight_bits,
                result,
                rank_prefix,
                ranks,
                rank,
                row_capacity,
                device,
            )
            if phase.name == "single":
                control.put(phase, rank, "round_returned")
        del result
        control.put(phase, rank, "verified")


def run_scheduled_ffn(torch, owner, arena, control, phases, rank, ranks, device, fp8):
    ops = torch.ops.afd_ascend
    ffn0 = ranks // 2
    experts = experts_on_ffn(ranks)
    row_capacity = ffn0 * phases[0].capacity * TOPK + experts * (ALIGNMENT - 1)
    stream = torch.npu.current_stream(device)
    for phase in phases:
        sources = [
            source for source in range(ffn0) if phase.expected_sources & (1 << source)
        ]
        if rank != ffn0 and phase.generation == PARTIAL_GENERATION:
            control.wait(phase, (ffn0,), "verified")

        def pick(observation, expected_sources=phase.expected_sources):
            return ops.afd_ffn_scheduler_v2(
                arena["control"],
                arena["workspace"],
                observation,
                ranks,
                rank,
                expected_sources,
            )

        if rank == ffn0 and phase.generation == ZERO_SOURCE_GENERATION:
            control.wait(phase, sources[1:], "scheduled_send")
            incomplete = ops.afd_ffn_poll_v2(arena["control"], ranks)
            blocked = pick(incomplete).cpu().tolist()
            assert blocked[0] == PARTIAL_GENERATION and blocked[2:] == [3, -2], blocked
            emit(
                "scheduler_wait",
                rank,
                generation=phase.generation,
                observed=incomplete.cpu().tolist(),
                pick=blocked,
            )
            control.put(phase, rank, "recv_enqueued")

        # The store arranges arrival for this deterministic test. The actual
        # F-local choice and both consumers use the frozen device workspace.
        control.wait(phase, sources, "scheduled_send")
        observation = ops.afd_ffn_poll_v2(arena["control"], ranks)
        selected = pick(observation)
        busy = pick(observation)
        prefixes = (
            torch.full((ranks,), PREFIX_SENTINEL, device=device, dtype=torch.int32),
            torch.full((experts,), PREFIX_SENTINEL, device=device, dtype=torch.int32),
        )
        result = ops.afd_dispatch_recv_scheduled_v2(
            arena["buffer"],
            arena["workspace"],
            *prefixes,
            arena["device_context"],
            arena["control"],
            ranks,
            rank,
            row_capacity,
            fp8,
        )
        # Deterministic device FFN substitute. The weights sidecar and the
        # DR-to-CS row mapping are the actual Native outputs.
        expert_x = torch.ones(
            (row_capacity, HIDDEN), dtype=torch.bfloat16, device=device
        )
        send_buffer = ops.afd_combine_send_scheduled_v2(
            expert_x,
            result[2],
            result[3],
            prefixes[0],
            arena["buffer"],
            arena["workspace"],
            arena["device_context"],
            arena["return_control"],
            ranks,
            rank,
        )
        stale = pick(observation)
        stream.synchronize()
        assert owner.last_error() == 0, "Scheduled Native communication device error"
        identity = [phase.generation, phase.expected_sources]
        observed, rejected_busy, rejected_stale = (
            tensor.cpu().tolist() for tensor in (selected, busy, stale)
        )
        assert observed == identity + [1, 1], observed
        assert rejected_busy == identity + [1, -1], rejected_busy
        assert rejected_stale == identity + [3, -2], rejected_stale
        check_combine_send(torch, send_buffer, ranks, phase.capacity)
        expected = expected_recv(phase, ranks, rank)
        check_recv(
            torch, result, prefixes, phase, expected, ranks, rank, row_capacity, fp8
        )
        emit(
            "scheduled_round_verified",
            rank,
            generation=phase.generation,
            mask=phase.expected_sources,
            selected=observed,
            busy=rejected_busy,
            retired=rejected_stale,
            records=expected.record_ids.size,
            physical_rows=expected.physical_rows,
            exact_bits=True,
        )
        control.put(phase, rank, "verified")


def pinned_testing():
    from deep_ep.utils import testing

    testing_file = Path(testing.__file__).resolve(strict=True)
    with testing_file.open("rb") as stream:
        testing_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if testing_sha != NATIVE_TESTING_SHA256:
        raise RuntimeError(
            f"Unexpected Native testing helper {testing_file} sha256={testing_sha}"
        )
    return testing, testing_file, testing_sha


def profile_attention_inputs(torch, phase, rank, ranks, device, fp8, sf_layout):
    from native_afd_baseline import build_dispatch_input

    count = phase.tokens_per_attention[rank]
    cpu_tokens = np.arange(count)
    device_tokens = torch.arange(count, device=device)
    hidden = torch.arange(HIDDEN, device=device)
    packed = build_dispatch_input(
        device_tokens, torch.full_like(device_tokens, rank), hidden, fp8, sf_layout
    )
    x, sf = (
        packed
        if fp8
        else (packed, torch.zeros((1, 1), dtype=torch.int16, device=device))
    )
    topk = torch.from_numpy(expert_routes(cpu_tokens, rank, ranks, phase)).to(device)
    weights = torch.from_numpy(
        route_weights(cpu_tokens, np.full(count, rank), phase)
    ).to(device)
    return x, sf, topk, weights


def profile_ffn_inputs(torch, phase, rank, ranks, device):
    local_experts = experts_on_ffn(ranks)
    row_capacity = ranks // 2 * phase.capacity * TOPK + local_experts * (ALIGNMENT - 1)
    prefixes = (
        torch.empty(ranks, device=device, dtype=torch.int32),
        torch.empty(local_experts, device=device, dtype=torch.int32),
    )
    expected = expected_recv(phase, ranks, rank)
    if (
        expected.record_ids.size != phase.capacity * 2
        or expected.physical_rows != phase.capacity * TOPK
    ):
        raise AssertionError("Native reference geometry changed")
    return row_capacity, prefixes, expected


def control_records(stride):
    # DS publishes a record per source. The return side still uses four
    # cache lines with multiple FFN generation sectors per line.
    return (
        MAX_DISPATCH_SOURCES if stride == DISPATCH_CONTROL_STRIDE else MAX_CONTROL_PEERS
    )


def read_control_generation(raw, stride, offset, peers, generation):
    if (
        raw.shape != (control_records(stride) * stride,)
        or raw.dtype != np.uint8
        or not raw.flags.c_contiguous
    ):
        raise RuntimeError(
            f"Unexpected Native generation control bytes {raw.shape}/{raw.dtype}"
        )
    observed = np.ndarray(
        (peers,), dtype="<u8", buffer=raw, offset=offset, strides=(stride,)
    ).tolist()
    if generation <= 0 or observed != [generation] * peers:
        raise RuntimeError(
            f"Native generation {generation} is not visible from every peer: {observed}"
        )
    return observed


def verify_control_generation(ranks):
    peer_count = ranks // 2
    for stride, offset in (
        (DISPATCH_CONTROL_STRIDE, DISPATCH_READY_OFFSET),
        (CONTROL_ALIGNMENT_BYTES, 0),
    ):
        records = control_records(stride)
        raw = np.zeros(records * stride, dtype=np.uint8)
        flags = np.ndarray(
            (records,),
            dtype="<u8",
            buffer=raw,
            offset=offset,
            strides=(stride,),
        )
        flags[:peer_count] = ZERO_SOURCE_GENERATION
        assert (
            read_control_generation(
                raw, stride, offset, peer_count, ZERO_SOURCE_GENERATION
            )
            == [ZERO_SOURCE_GENERATION] * peer_count
        )
        flags[peer_count - 1] = PARTIAL_GENERATION
        try:
            read_control_generation(
                raw, stride, offset, peer_count, ZERO_SOURCE_GENERATION
            )
        except RuntimeError:
            continue
        raise AssertionError("Accepted a stale generation with the same low 32 bits")
    emit("cpu_profile_flags", None, physical_ranks=ranks, stale_high_bits_rejected=True)


def device_to_host_copy():
    copy = CDLL("libascendcl.so").aclrtMemcpy
    copy.argtypes = (c_void_p, c_size_t, c_void_p, c_size_t, c_int)
    copy.restype = c_int32
    return copy


def trace_input_ready(copy, arena, phase, rank, ranks, *operators, returning=False):
    # The owner exposes the Dispatch/Return protocol structs as raw byte tensors.
    # Read their GM directly with a synchronous ACL copy before flushing L2.
    if returning:
        control_bytes = arena["return_control"]
        stride, offset = CONTROL_ALIGNMENT_BYTES, 0
    else:
        control_bytes = arena["control"]
        stride, offset = DISPATCH_CONTROL_STRIDE, DISPATCH_READY_OFFSET
    raw = np.empty(control_bytes.numel(), dtype=np.uint8)
    status = copy(
        raw.ctypes.data,
        raw.nbytes,
        control_bytes.data_ptr(),
        raw.nbytes,
        ACL_MEMCPY_DEVICE_TO_HOST,
    )
    if status:
        raise RuntimeError(
            f"Native control D2H for generation {phase.generation} returned {status}"
        )
    observed = read_control_generation(
        raw, stride, offset, ranks // 2, phase.generation
    )
    for operator in operators:
        emit(
            "profile_input_ready",
            rank,
            operator=operator,
            generation=phase.generation,
            peer_generations=observed,
        )


def emit_workload(rank, expected):
    emit(
        "profile_workload",
        rank,
        receive_records=np.diff(np.r_[0, expected.rank_prefix]).tolist(),
        physical_rows=expected.physical_rows,
        expert_counts=expected.expert_counts.tolist(),
    )


def emit_profile_contract(
    rank,
    testing_file,
    testing_sha,
    path,
    operators,
    capacity,
    detached_before=None,
    **extra,
):
    emit(
        "profile_contract",
        rank,
        device_task_time="msprof",
        profile_path=path,
        operators=operators,
        detached_before={} if detached_before is None else detached_before,
        preflight=1,
        warmup=PROFILE_WARMUP,
        samples=PROFILE_SAMPLES,
        per_a_tokens=capacity,
        capacity=capacity,
        h=HIDDEN,
        topk=TOPK,
        routed_experts=ACTIVE_EXPERTS,
        alignment=ALIGNMENT,
        native_testing_path=str(testing_file),
        native_testing_sha256=testing_sha,
        cold_l2=True,
        native_fixture=True,
        **extra,
    )


def run_profile_ready(
    torch,
    owner,
    arena,
    control,
    rank,
    ranks,
    device,
    fp8,
    sf_layout,
    capacity,
    *,
    local_ready=False,
):
    testing, testing_file, testing_sha = pinned_testing()

    sources = range(ranks // 2)
    targets = range(ranks // 2, ranks)
    first_phase = full_round(ranks, capacity)
    is_attention = rank < ranks // 2
    copy_control = device_to_host_copy() if local_ready and not is_attention else None
    if is_attention:
        operands = profile_attention_inputs(
            torch, first_phase, rank, ranks, device, fp8, sf_layout
        )
    else:
        row_capacity, prefixes, expected = profile_ffn_inputs(
            torch, first_phase, rank, ranks, device
        )

    stream = torch.npu.current_stream(device)
    operator = "DS" if is_attention else "DR"
    emit_profile_contract(
        rank,
        testing_file,
        testing_sha,
        "local-ready" if local_ready else "ready",
        [operator],
        capacity,
        {"DR": 1} if local_ready and not is_attention else None,
        operator=operator,
        dr_peer_wait="host_only_after_ds_drain",
        dr_device_wait=not local_ready,
    )
    previous = None
    for phase_type, index, phase in profile_rounds(ranks, capacity):
        if is_attention:
            if previous is not None:
                control.wait(previous, targets, "profile_consumed")
        else:
            # DS releases Ready after its local source sends have drained.
            # Host-side gating keeps remote arrival waiting outside this DR task.
            control.wait(phase, sources, "profile_sent")
            if local_ready:
                trace_input_ready(copy_control, arena, phase, rank, ranks, "DR")
                if phase_type == "preflight":
                    # Generate the exact Native rank/expert prefixes from the
                    # real DS counters once. Every profile round has this
                    # same route geometry, and the pure DR reads them in place.
                    probe = submit_recv(
                        torch, arena, prefixes, ranks, rank, row_capacity, fp8, phase
                    )
                    stream.synchronize()
                    if owner.last_error() != 0:
                        raise RuntimeError(
                            f"Native live DR precheck error status {owner.last_error()}"
                        )
                    check_recv(
                        torch,
                        probe,
                        prefixes,
                        phase,
                        expected,
                        ranks,
                        rank,
                        row_capacity,
                        fp8,
                    )
                    del probe
                    emit(
                        "profile_detached",
                        rank,
                        operator="DR",
                        generation=phase.generation,
                        purpose="prefix_precheck",
                    )
                    emit_workload(rank, expected)
        testing.flush_l2_cache()
        if is_attention:
            result = submit_send(
                torch, arena, operands, ranks, rank, capacity, phase.generation
            )
        elif local_ready:
            result = submit_local_recv(
                torch, arena, prefixes, ranks, rank, row_capacity, fp8
            )
        else:
            result = submit_recv(
                torch, arena, prefixes, ranks, rank, row_capacity, fp8, phase
            )
        stream.synchronize()
        if owner.last_error() != 0:
            raise RuntimeError(f"Native {operator} error status {owner.last_error()}")
        correctness = phase_type == "preflight" or (
            phase_type == "measured" and index == PROFILE_SAMPLES - 1
        )
        if correctness and is_attention:
            for handle in result:
                if handle.dtype != torch.int32 or tuple(handle.shape) != (
                    capacity,
                    TOPK,
                ):
                    raise AssertionError(
                        "Native DS returned an unexpected handle tensor"
                    )
        if correctness and not is_attention:
            check_recv(
                torch, result, prefixes, phase, expected, ranks, rank, row_capacity, fp8
            )
            if not local_ready and phase_type == "preflight":
                emit_workload(rank, expected)
        del result
        emit(
            "profile_task",
            rank,
            operator=operator,
            generation=phase.generation,
            sample_type=phase_type,
            sample_index=index,
            oracle_checked=correctness and not is_attention,
        )
        control.put(phase, rank, "profile_sent" if is_attention else "profile_consumed")
        previous = phase
    if is_attention:
        control.wait(previous, targets, "profile_consumed")
    emit("profile_complete", rank, warmup=PROFILE_WARMUP, samples=PROFILE_SAMPLES)


def prepare_return_fixture(
    torch, owner, arena, control, phase, rank, ranks, device, fp8, sf_layout
):
    stream = torch.npu.current_stream(device)
    if rank < ranks // 2:
        operands = profile_attention_inputs(
            torch, phase, rank, ranks, device, fp8, sf_layout
        )
        handles = submit_send(
            torch, arena, operands, ranks, rank, phase.capacity, phase.generation
        )
        stream.synchronize()
        status = owner.last_error()
        if status:
            raise RuntimeError(f"Native return fixture DS error status {status}")
        del handles
        emit(
            "return_fixture_sent",
            rank,
            generation=phase.generation,
            tokens=phase.capacity,
        )
        control.put(phase, rank, "return_fixture_sent")
        return operands[2], return_reference(phase, rank, ranks)

    row_capacity, prefixes, expected = profile_ffn_inputs(
        torch, phase, rank, ranks, device
    )
    control.wait(phase, range(ranks // 2), "return_fixture_sent")
    result = submit_recv(torch, arena, prefixes, ranks, rank, row_capacity, fp8, phase)
    stream.synchronize()
    status = owner.last_error()
    if status:
        raise RuntimeError(f"Native return fixture DR error status {status}")
    metadata, recv_weights = check_recv(
        torch, result, prefixes, phase, expected, ranks, rank, row_capacity, fp8
    )
    x = preweighted_expanded(
        torch,
        phase,
        expected,
        metadata,
        recv_weights,
        ranks,
        rank,
        row_capacity,
        device,
    )
    stream.synchronize()
    emit(
        "return_fixture_verified",
        rank,
        generation=phase.generation,
        dedup_records=expected.record_ids.size,
        local_expanded_rows=expected.physical_rows,
    )
    return x, result[2], result[3], prefixes[0]


def run_profile_return_ready(
    torch,
    owner,
    arena,
    control,
    rank,
    ranks,
    device,
    fp8,
    sf_layout,
    capacity,
    *,
    local_ready=False,
):
    testing, testing_file, testing_sha = pinned_testing()
    first_phase = full_round(ranks, capacity)
    prepared = prepare_return_fixture(
        torch, owner, arena, control, first_phase, rank, ranks, device, fp8, sf_layout
    )
    sources = range(ranks // 2)
    targets = range(ranks // 2, ranks)
    is_attention = rank < ranks // 2
    copy_control = device_to_host_copy() if local_ready and is_attention else None
    operator = "CR" if is_attention else "CS"
    stream = torch.npu.current_stream(device)
    emit_profile_contract(
        rank,
        testing_file,
        testing_sha,
        "local-return-ready" if local_ready else "return-ready",
        [operator],
        capacity,
        operator=operator,
        cr_peer_wait="host_only_after_cs_drain",
        cr_device_wait=not local_ready,
        detached_ds_dr_prechecks=1,
    )
    if not is_attention:
        emit_workload(rank, expected_recv(first_phase, ranks, rank))
    previous = None
    for phase_type, index, phase in profile_rounds(ranks, capacity):
        if is_attention:
            control.wait(phase, targets, "profile_return_sent")
            if local_ready:
                trace_input_ready(
                    copy_control, arena, phase, rank, ranks, "CR", returning=True
                )
        elif previous is not None:
            control.wait(previous, sources, "profile_return_consumed")
        testing.flush_l2_cache()
        if is_attention:
            topk, expected = prepared
            result = submit_combine_recv(
                torch, arena, phase, topk, ranks, rank, local_ready=local_ready
            )
        else:
            result = submit_combine_send(torch, arena, phase, prepared, ranks, rank)
        stream.synchronize()
        status = owner.last_error()
        if status:
            raise RuntimeError(f"Native {operator} error status {status}")
        correctness = phase_type == "preflight" or (
            phase_type == "measured" and index == PROFILE_SAMPLES - 1
        )
        if correctness and is_attention:
            check_combine_recv(torch, result, topk, capacity, expected)
        elif correctness:
            check_combine_send(torch, result, ranks, capacity)
        del result
        emit(
            "profile_task",
            rank,
            operator=operator,
            generation=phase.generation,
            sample_type=phase_type,
            sample_index=index,
            oracle_checked=correctness and is_attention,
        )
        control.put(
            phase,
            rank,
            "profile_return_consumed" if is_attention else "profile_return_sent",
        )
        previous = phase
    if not is_attention:
        control.wait(previous, sources, "profile_return_consumed")
    emit(
        "profile_complete",
        rank,
        operator=operator,
        warmup=PROFILE_WARMUP,
        samples=PROFILE_SAMPLES,
    )


def run_profile_control_ready(
    torch, owner, arena, control, rank, ranks, device, fp8, sf_layout, capacity
):
    testing, testing_file, testing_sha = pinned_testing()
    ops = torch.ops.afd_ascend
    first_phase = full_round(ranks, capacity)
    sources, targets = range(ranks // 2), range(ranks // 2, ranks)
    is_attention = rank in sources
    copy_control = None
    operators = []
    if is_attention:
        operands = profile_attention_inputs(
            torch, first_phase, rank, ranks, device, fp8, sf_layout
        )
        expected = return_reference(first_phase, rank, ranks, mock=True)
    else:
        row_capacity, prefixes, expected = profile_ffn_inputs(
            torch, first_phase, rank, ranks, device
        )
        expert_x = torch.ones(
            (row_capacity, HIDDEN), dtype=torch.bfloat16, device=device
        )
        copy_control = device_to_host_copy()
        operators = ["Poll", "Scheduler"]
    emit_profile_contract(
        rank,
        testing_file,
        testing_sha,
        "control-ready",
        operators,
        capacity,
        control_peer_wait="host_only_after_ds_drain",
        scheduler_observation="poll_same_stream",
    )
    stream = torch.npu.current_stream(device)
    for phase_type, index, phase in profile_rounds(ranks, capacity):
        correctness = phase_type == "preflight" or (
            phase_type == "measured" and index == PROFILE_SAMPLES - 1
        )
        if is_attention:
            handles = submit_send(
                torch, arena, operands, ranks, rank, capacity, phase.generation
            )
            stream.synchronize()
            if owner.last_error() != 0:
                raise RuntimeError(
                    f"Native control fixture DS error status {owner.last_error()}"
                )
            del handles
            control.put(phase, rank, "profile_control_sent")
            control.wait(phase, targets, "profile_control_returned")
            result = submit_combine_recv(torch, arena, phase, operands[2], ranks, rank)
            stream.synchronize()
            if owner.last_error() != 0:
                raise RuntimeError(
                    f"Native control fixture CR error status {owner.last_error()}"
                )
            if correctness:
                check_combine_recv(torch, result, operands[2], capacity, expected)
            del result
            control.put(phase, rank, "profile_control_consumed")
            continue

        control.wait(phase, sources, "profile_control_sent")
        trace_input_ready(copy_control, arena, phase, rank, ranks, *operators)
        testing.flush_l2_cache()
        observation = ops.afd_ffn_poll_v2(arena["control"], ranks)
        selected = ops.afd_ffn_scheduler_v2(
            arena["control"],
            arena["workspace"],
            observation,
            ranks,
            rank,
            phase.expected_sources,
        )
        result = ops.afd_dispatch_recv_scheduled_v2(
            arena["buffer"],
            arena["workspace"],
            *prefixes,
            arena["device_context"],
            arena["control"],
            ranks,
            rank,
            row_capacity,
            fp8,
        )
        send_buffer = ops.afd_combine_send_scheduled_v2(
            expert_x,
            result[2],
            result[3],
            prefixes[0],
            arena["buffer"],
            arena["workspace"],
            arena["device_context"],
            arena["return_control"],
            ranks,
            rank,
        )
        stream.synchronize()
        if owner.last_error() != 0:
            raise RuntimeError(
                f"Native control fixture DR/CS error status {owner.last_error()}"
            )
        actual_observation = observation.cpu().tolist()
        actual_selection = selected.cpu().tolist()
        expected_observation = [phase.generation] * len(sources) + [0] * (
            MAX_CONTROL_PEERS - len(sources)
        )
        expected_selection = [phase.generation, phase.expected_sources, 1, 1]
        if (
            actual_observation != expected_observation
            or actual_selection != expected_selection
        ):
            raise RuntimeError(
                f"Native Ready/freeze mismatch: {actual_observation}/{actual_selection}"
            )
        if correctness:
            check_recv(
                torch, result, prefixes, phase, expected, ranks, rank, row_capacity, fp8
            )
            check_combine_send(torch, send_buffer, ranks, capacity)
        del result, send_buffer
        for operator in operators:
            emit(
                "profile_task",
                rank,
                operator=operator,
                generation=phase.generation,
                sample_type=phase_type,
                sample_index=index,
                oracle_checked=True,
            )
        control.put(phase, rank, "profile_control_returned")
        control.wait(phase, sources, "profile_control_consumed")
    emit(
        "profile_complete",
        rank,
        operators=operators,
        warmup=PROFILE_WARMUP,
        samples=PROFILE_SAMPLES,
    )


def run_rank(args, extension):
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    rank, local, world = (
        int(os.environ[name]) for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE")
    )
    if not 0 <= rank < world or rank != local or world != args.physical_ranks:
        raise ValueError(
            "This runner requires the selected 4/8 ranks on one physical host"
        )
    torch.npu.set_device(local)
    logical, physical = actual_device()
    if physical != args.physical_devices[rank]:
        raise RuntimeError(
            f"Unexpected physical NPU {physical}; expected "
            f"{args.physical_devices[rank]} for rank {rank}"
        )
    with extension.open("rb") as binary:
        extension_sha256 = hashlib.file_digest(binary, "sha256").hexdigest()
    emit(
        "device",
        rank,
        logical_device=logical,
        physical_device=physical,
        extension=str(extension),
        extension_sha256=extension_sha256,
        dtype=args.dtype,
        sf_layout=args.sf_layout,
        physical_ranks=world,
        capacity=args.capacity,
    )
    module = import_extension(extension)
    timeout = timedelta(seconds=args.timeout)
    store = dist.TCPStore(
        args.store_host,
        args.store_port,
        world_size=None,
        is_master=False,
        timeout=timeout,
        wait_for_workers=False,
    )
    control = RoundStore(store, args.session, timeout)
    fp8 = args.dtype == "fp8"
    device = torch.device(f"npu:{local}")
    phases = (
        (replace(full_round(world, args.capacity), name="single"),)
        if args.single_round
        else rounds_for(
            world,
            args.tokens,
            args.capacity,
        )
    )
    if args.roundtrip or args.scheduled:
        phases = tuple(replace(phase, roundtrip_fixture=True) for phase in phases)
    with torch.inference_mode():
        owner = module.CamV2Owner.create(
            store, args.session, rank, world, fp8, args.timeout
        )
        owner.wait_peer_ready(store)
        identity = owner.audit()
        if (
            identity["network_layer"] != 1
            or identity["physical_device"] != physical
            or identity.get("capacity", CAPACITY) != args.capacity
        ):
            raise RuntimeError(
                f"Unexpected owner rank/device/layer/capacity for {args.capacity}: "
                f"{identity}"
            )
        emit("owner_ready", rank, owner=identity)
        arena = owner.tensors()
        if args.profile_ready or args.profile_local_ready:
            run_profile_ready(
                torch,
                owner,
                arena,
                control,
                rank,
                world,
                device,
                fp8,
                args.sf_layout,
                args.capacity,
                local_ready=args.profile_local_ready,
            )
        elif args.profile_return_ready or args.profile_local_return_ready:
            run_profile_return_ready(
                torch,
                owner,
                arena,
                control,
                rank,
                world,
                device,
                fp8,
                args.sf_layout,
                args.capacity,
                local_ready=args.profile_local_return_ready,
            )
        elif args.profile_control_ready:
            run_profile_control_ready(
                torch,
                owner,
                arena,
                control,
                rank,
                world,
                device,
                fp8,
                args.sf_layout,
                args.capacity,
            )
        elif rank < world // 2:
            run_attention(
                torch,
                owner,
                arena,
                control,
                phases,
                rank,
                world,
                device,
                fp8,
                args.sf_layout,
                args.scheduled,
            )
        elif args.scheduled:
            run_scheduled_ffn(
                torch, owner, arena, control, phases, rank, world, device, fp8
            )
        else:
            run_ffn(torch, owner, arena, control, phases, rank, world, device, fp8)
        arena.clear()
        owner.close(store)
    emit("rank_pass", rank, physical_device=physical, dtype=args.dtype)


def launch(args, extension):
    import torch.distributed as dist

    # The launcher's store stays live through peer retirement without a barrier.
    store = dist.TCPStore(
        args.store_host,
        args.store_port,
        world_size=None,
        is_master=True,
        timeout=timedelta(seconds=args.timeout),
        wait_for_workers=False,
    )
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node",
        str(args.physical_ranks),
        str(Path(__file__).resolve()),
        "--load-library",
        str(extension),
        "--session",
        args.session,
        "--physical-ranks",
        str(args.physical_ranks),
        "--physical-devices",
        ",".join(map(str, args.physical_devices)),
        "--dtype",
        args.dtype,
        "--sf-layout",
        args.sf_layout,
        "--tokens",
        str(args.tokens),
        "--capacity",
        str(args.capacity),
        "--store-host",
        args.store_host,
        "--store-port",
        str(store.port),
        "--timeout",
        str(args.timeout),
    ]
    if args.profile_ready:
        command.append("--profile-ready")
    if args.profile_return_ready:
        command.append("--profile-return-ready")
    if args.profile_local_ready:
        command.append("--profile-local-ready")
    if args.profile_local_return_ready:
        command.append("--profile-local-return-ready")
    if args.profile_control_ready:
        command.append("--profile-control-ready")
    if args.roundtrip:
        command.append("--roundtrip")
    if args.single_round:
        command.append("--single-round")
    if args.scheduled:
        command.append("--scheduled")
    emit("launch", None, argv=command)
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical-ranks", type=int, choices=(4, 8), default=4)
    parser.add_argument(
        "--physical-devices",
        type=lambda value: [int(device) for device in value.split(",")],
        help="Physical device IDs in logical rank order.",
    )
    parser.add_argument("--dtype", choices=("bf16", "fp8"), default="bf16")
    parser.add_argument("--sf-layout", choices=("row", "col"), default="row")
    parser.add_argument(
        "--capacity",
        type=int,
        choices=CAPACITY_CLASSES,
        default=CAPACITY,
        help="Compiled per-A token capacity and source-ID stride.",
    )
    parser.add_argument(
        "--tokens",
        type=int,
        help="Per-A tokens for the final reuse round. Defaults to 13.",
    )
    parser.add_argument(
        "--single-round",
        action="store_true",
        help="Run only the full role-matched roundtrip.",
    )
    parser.add_argument(
        "--session", help="Unique ASCII identifier for this device launch."
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="Each peer wait and owner timeout in seconds.",
    )
    parser.add_argument("--store-host", default="127.0.0.1")
    parser.add_argument(
        "--store-port", type=int, default=0, help="0 selects a new port with --launch."
    )
    parser.add_argument(
        "--load-library", type=Path, help="Plugin extension _C_ascend shared library."
    )
    parser.add_argument(
        "--cpu-check",
        action="store_true",
        help="Exercise the verification oracle without Torch or NPU.",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--profile-ready",
        action="store_true",
        help="Run cold-L2 20+100 with a drained Ready input to DR.",
    )
    modes.add_argument(
        "--profile-return-ready",
        action="store_true",
        help="Run cold-L2 CS/CR 20+100 with drained Done.",
    )
    modes.add_argument(
        "--profile-local-ready",
        action="store_true",
        help="Measure DS and local DR after real Ready and validated prefixes.",
    )
    modes.add_argument(
        "--profile-local-return-ready",
        action="store_true",
        help="Measure CS and local CR after real Done, bypassing the CR wait path.",
    )
    modes.add_argument(
        "--profile-control-ready",
        action="store_true",
        help="Measure separate Poll and Scheduler device tasks on Ready generations.",
    )
    modes.add_argument(
        "--roundtrip",
        action="store_true",
        help="Exercise DS, DR, preweighted BF16 rows, CS and CR.",
    )
    modes.add_argument(
        "--scheduled",
        action="store_true",
        help="Use F-local device Poll and Scheduler before DR and CS.",
    )
    parser.add_argument(
        "--launch",
        action="store_true",
        help="Start a local TCPStore and the selected rank workers.",
    )
    args = parser.parse_args()
    local_profile = (
        args.profile_local_ready
        or args.profile_local_return_ready
        or args.profile_control_ready
    )
    profile = args.profile_ready or args.profile_return_ready or local_profile
    if args.single_round and not args.roundtrip:
        parser.error("--single-round requires --roundtrip")
    if args.tokens is None:
        args.tokens = args.capacity if profile or args.single_round else 13
    if (profile or args.single_round) and args.tokens != args.capacity:
        parser.error(
            f"Profile and single-round modes require {args.capacity} tokens "
            "per Attention rank"
        )
    if (
        not 1 <= args.tokens <= args.capacity
        or not 1 <= args.timeout <= 600
        or not 0 <= args.store_port <= 65535
    ):
        parser.error("Supply a supported token count, timeout, and store port")
    if args.cpu_check:
        verify_cpu(
            args.physical_ranks,
            min(args.tokens, 32),
            args.dtype == "fp8",
            args.capacity,
        )
        if profile or args.single_round:
            verify_profile_geometry(args.physical_ranks, args.capacity)
        if local_profile:
            verify_control_generation(args.physical_ranks)
        if (
            args.profile_return_ready
            or args.profile_local_return_ready
            or args.single_round
        ):
            verify_profile_return_geometry(args.physical_ranks, args.capacity)
        if args.roundtrip and not args.single_round:
            verify_roundtrip_cpu(args.physical_ranks, min(args.tokens, 32))
        if args.scheduled:
            assert expected_mock_return(
                rounds_for(args.physical_ranks, 13)[0], 0, args.physical_ranks
            )[0].shape == (9, HIDDEN)
        return
    devices = args.physical_devices or []
    if (
        len(devices) != args.physical_ranks
        or len(set(devices)) != len(devices)
        or min(devices) < 0
    ):
        parser.error(
            "--physical-devices must explicitly name each distinct assigned NPU"
        )
    if (
        args.session is None
        or args.load_library is None
        or (args.store_port == 0 and not args.launch)
    ):
        parser.error(
            "Device runs require --session, --load-library and either --launch "
            "or a store port"
        )
    if os.environ.get("ASCEND_LAUNCH_BLOCKING", "0") not in ("", "0"):
        parser.error("Set ASCEND_LAUNCH_BLOCKING=0 for the late Ready test")
    extension = args.load_library.resolve(strict=True)
    if args.launch:
        launch(args, extension)
    else:
        run_rank(args, extension)


if __name__ == "__main__":
    main()
