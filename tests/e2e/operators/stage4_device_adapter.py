# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Tensor adapters for the full-window PA slice and receipt checks."""

import numpy as np
from native_afd_dispatch_recv import activation_bits, token_layout
from stage4_slice_runner import (
    ALIGNMENT,
    FEATURES,
    GENERATION,
    HIDDEN,
    SOURCE_TOKENS,
    TOP_K,
    check_activation_tiles,
    check_combined_tiles,
    check_materialized,
    peer_partials,
    route_matrix,
    weight_bits,
    write_ffn_tiles,
)

PAYLOAD_CHUNK = 512
RETURN_RECORD_BYTES = HIDDEN * 2 + ALIGNMENT


def make_send_inputs(torch, fixture, source, device, fp8, sf_layout="row"):
    count = fixture.lengths[source]
    tokens = np.arange(max(1, count), dtype=np.int64)
    ids = source * SOURCE_TOKENS + tokens
    x = torch.empty(
        (tokens.size, HIDDEN),
        dtype=torch.float8_e4m3fn if fp8 else torch.bfloat16,
        device=device,
    )
    scale_layout = token_layout(True).fields["sf"][0]
    scales = (
        torch.empty(
            (tokens.size, scale_layout.shape[0]), dtype=torch.int16, device=device
        )
        if fp8
        else (torch.zeros((1, 1), dtype=torch.int16, device=device))
    )
    for begin in range(0, tokens.size, PAYLOAD_CHUNK):
        end = min(begin + PAYLOAD_CHUNK, tokens.size)
        bits, sf = activation_bits(tokens[begin:end], source, fp8)
        if fp8:
            x.view(torch.uint8)[begin:end].copy_(torch.from_numpy(bits).to(device))
            scales[begin:end].copy_(torch.from_numpy(sf).to(device))
        else:
            x.view(torch.int16)[begin:end].copy_(
                torch.from_numpy(bits.view(np.int16)).to(device)
            )
    if fp8 and sf_layout == "col":
        scales = scales.T.contiguous().T
    return (
        x,
        scales,
        torch.from_numpy(route_matrix(fixture.case, ids, fixture.geometry)).to(device),
        torch.from_numpy(weight_bits(ids).view(np.float32)).to(device),
    )


def read_inbox_ids(buffer, counts, fixture, fp8):
    """Capture raw DS record identity from the registered inbox before any DR."""
    layout = token_layout(fp8)
    bytes_per_record = layout.itemsize
    source_id_offset = layout.fields["source_id"][1]
    assert len(counts) == fixture.geometry.sources
    result = []
    for source, count in enumerate(counts):
        if not 0 <= count <= fixture.lengths[source]:
            raise ValueError(f"Invalid compact record count {count} for A{source}")
        source_start = source * SOURCE_TOKENS * bytes_per_record
        records = buffer.narrow(0, source_start, count * bytes_per_record).reshape(
            count, bytes_per_record
        )
        for begin in range(0, count, PAYLOAD_CHUNK):
            raw = records[
                begin : begin + PAYLOAD_CHUNK, source_id_offset : source_id_offset + 4
            ].contiguous()
            result.append(raw.cpu().numpy().reshape(-1).view("<i4"))
    return np.concatenate(result) if result else np.empty(0, dtype=np.int32)


def validate_piece_ticket(fixture, info, index, final):
    """Normalize the actual frozen AfdFfnPiece fields for the receipt."""
    sources = fixture.geometry.sources
    mask = (1 << sources) - 1
    ticket = np.array(
        [
            info["generation"],
            info["expected_sources"],
            info["piece_index"],
            info["final_piece"],
        ],
        dtype=np.uint64,
    )
    np.testing.assert_array_equal(ticket, [GENERATION, mask, index, int(final)])
    assert info["q_alloc"] == fixture.geometry.q_alloc
    starts = np.asarray(info["source_begin"])
    counts = np.asarray(info["source_count"])
    assert starts.shape == counts.shape == (4,)
    np.testing.assert_array_equal(starts[sources:], 0)
    np.testing.assert_array_equal(counts[sources:], 0)
    bounds = np.column_stack((starts[:sources], counts[:sources]))
    return ticket, bounds, np.array([info["valid_rows"], info["physical_rows"]])


def prepare_cs(
    torch, fixture, peer, inbox_ids, piece, capture, index, final, prefixes, dr, fp8
):
    """Validate materialization and write bounded preweighted BF16 results."""
    dr_x, dr_sf, weights, metadata = dr
    device = dr_x.device
    rank_prefix, expert_prefix = prefixes
    assert dr_x.shape == (fixture.geometry.q_alloc, HIDDEN)
    assert dr_x.dtype == (torch.float8_e4m3fn if fp8 else torch.bfloat16)
    if fp8:
        packs = token_layout(True).fields["sf"][0].shape[0]
        assert dr_sf.dtype == torch.int16 and dr_sf.shape == (
            fixture.geometry.q_alloc,
            packs,
        )
        assert tuple(dr_sf.stride()) == (packs, 1)
    assert (
        weights.shape == (fixture.geometry.q_alloc,) and weights.dtype == torch.float32
    )
    ticket, plan_bounds, plan_counts = validate_piece_ticket(
        fixture, capture, index, final
    )
    report = {
        "ticket": ticket,
        "metadata": metadata[: piece.end - piece.start].cpu().numpy(),
        "rank_prefix": rank_prefix.cpu().numpy(),
        "expert_prefix": expert_prefix.cpu().numpy(),
        "row_weights": weights[: piece.physical].cpu().numpy().view(np.uint32),
        "bounds": plan_bounds,
        "counters": plan_counts,
    }
    mapping = check_materialized(fixture, peer, inbox_ids, piece, report)

    def read_rows(index):
        device_idx = torch.from_numpy(np.asarray(index, dtype=np.int64)).to(device)
        if fp8:
            x = dr_x.view(torch.uint8)[device_idx].cpu().numpy()
            return x, dr_sf[device_idx].cpu().numpy()
        x = dr_x[device_idx].view(torch.int16).cpu().numpy().view(np.uint16)
        return x, None

    check_activation_tiles(mapping, read_rows, activation_bits, fp8)
    cs_x = torch.empty(
        (fixture.geometry.q_alloc, HIDDEN), dtype=torch.bfloat16, device=device
    )
    raw_cs = cs_x.view(torch.int16)

    def write_rows(index, bits):
        device_idx = torch.from_numpy(np.asarray(index, dtype=np.int64)).to(device)
        raw_cs[device_idx] = torch.from_numpy(bits.view(np.int16)).to(device)

    write_ffn_tiles(mapping, write_rows)
    return cs_x, report


def read_partial_feature_bits(torch, fixture, peer, source, ids, return_payload):
    """Read the actual BF16 returned rows on one A after this F's partial CS drain."""
    partials, last_k = peer_partials(fixture, ids)
    token_idx = ids - source * SOURCE_TOKENS
    if (
        not ((token_idx >= 0) & (token_idx < fixture.lengths[source])).all()
        or (last_k[:, peer] < 0).any()
    ):
        raise ValueError(
            "Partial read requires this A's records and a valid last-k at this F"
        )
    slot_group = (
        last_k[:, peer]
        if fixture.geometry.ranks >= TOP_K
        else fixture.geometry.sources + peer
    )
    slot_idx = slot_group * SOURCE_TOKENS + token_idx
    count_groups = min(fixture.geometry.ranks, TOP_K)
    rows = return_payload.narrow(
        0,
        0,
        count_groups * SOURCE_TOKENS * RETURN_RECORD_BYTES,
    ).reshape(-1, RETURN_RECORD_BYTES)
    result = []
    for begin in range(0, ids.size, PAYLOAD_CHUNK):
        piece = torch.from_numpy(
            slot_idx[begin : begin + PAYLOAD_CHUNK].astype(np.int64)
        ).to(rows.device)
        raw = rows[:, : FEATURES * 2][piece].cpu().numpy()
        result.append(raw.reshape(-1).view("<u2").reshape(-1, FEATURES))
    actual = (
        np.concatenate(result) if result else np.empty((0, FEATURES), dtype=np.uint16)
    )
    np.testing.assert_array_equal(actual, partials[:, peer])
    return actual


def verify_complete_cr(torch, fixture, source, outputs):
    """Final same-stream validation using every output row and hidden feature."""
    x, weights = outputs
    length = fixture.lengths[source]
    assert x.shape == (max(1, length), HIDDEN) and x.dtype == torch.bfloat16
    assert weights.shape == (max(1, length), TOP_K) and weights.dtype == torch.float32

    def read_result(begin, end):
        bits_x = x[begin:end].view(torch.int16).cpu().numpy().view(np.uint16)
        bits_weights = weights[begin:end].cpu().numpy().view(np.uint32)
        return bits_x, bits_weights

    check_combined_tiles(fixture, source, read_result)
