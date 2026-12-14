# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Exercise PA capacity decisions and verify captured device slice receipts."""

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from native_afd_dispatch_recv import (
    ACTIVE_EXPERTS,
    ALIGNMENT,
    HIDDEN,
)
from native_afd_dispatch_recv import TOPK as TOP_K
from native_afd_pa_comm_rounds import CAPACITY as SOURCE_TOKENS

FEATURES = 8
GENERATION = (2 << 32) + 1
SUPPORTED_CASES = ("balanced", "exact", "hot", "da")


@dataclass(frozen=True)
class Geometry:
    ranks: int
    sources: int
    experts: int
    q_alloc: int


@dataclass(frozen=True)
class Fixture:
    case: str
    geometry: Geometry
    lengths: tuple[int, ...]
    ids: np.ndarray
    routes: np.ndarray


@dataclass(frozen=True)
class Piece:
    start: int
    end: int
    bounds: np.ndarray
    rank_prefix: np.ndarray
    histogram: np.ndarray
    expert_prefix: np.ndarray
    physical: int

    @property
    def valid(self):
        return int(self.histogram.sum())


def align32(value):
    return (value + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


def fixture_row_limit(balanced):
    """Historical full-size test budget only. Exact ceil(1.2 * balanced / alignment)."""
    return align32((balanced * 6 + 4) // 5)


def geometry_for(ranks):
    sources = ranks // 2
    experts = ACTIVE_EXPERTS // sources
    rows_per_expert = sources * SOURCE_TOKENS * TOP_K // ACTIVE_EXPERTS
    balanced = align32(rows_per_expert) * experts
    budget = fixture_row_limit(balanced)
    assert (balanced, budget) == (196608, 235936)
    return Geometry(ranks, sources, experts, budget)


def route_matrix(case, token_ids, geometry):
    k = np.arange(TOP_K)
    tokens = token_ids[:, None]
    experts = geometry.experts
    local = (tokens // ALIGNMENT + 7 * k) % experts
    if case == "balanced":
        peer = (tokens + k) % geometry.sources
    elif case == "exact":
        # Each position of an all-aligned token group adds 32 expert rows.
        full_groups, remainder = divmod(geometry.q_alloc // ALIGNMENT, TOP_K)
        group = tokens // ALIGNMENT
        hot = (group < full_groups) | ((group == full_groups) & (k < remainder))
        other = 1 + np.maximum(0, group - full_groups) % (geometry.sources - 1)
        peer = np.where(hot, 0, other)
    elif case == "hot":
        # Five distinct local experts on the hot F.
        local = np.broadcast_to(np.array([0, 1, 2, 3, 4, 5]), (tokens.size, TOP_K))
        peer = np.broadcast_to(np.array([0, 0, 0, 0, 0, 1]), local.shape)
    elif case == "da":
        peer = (tokens + k) % geometry.sources
        witness = [0, 1, 1, 2, 0, 0] if geometry.sources == 4 else [0, 0, 0, 0, 0, 1]
        peer = np.where(tokens == 0, np.array(witness), peer)
        local = np.where(tokens == 0, np.array([0, 1, 2, 3, 4, 5]), local)
    else:
        raise ValueError(case)
    return (ACTIVE_EXPERTS + peer * experts + local).astype(np.int64)


def fixture_for(ranks, case):
    geometry = geometry_for(ranks)
    lengths = (
        tuple(8 + source for source in range(geometry.sources))
        if case == "da"
        else ((SOURCE_TOKENS,) * geometry.sources)
    )
    ids = np.concatenate(
        [
            source * SOURCE_TOKENS + np.arange(length)
            for source, length in enumerate(lengths)
        ]
    )
    return Fixture(case, geometry, lengths, ids, route_matrix(case, ids, geometry))


def weight_bits(token_ids):
    source, token = np.divmod(token_ids, SOURCE_TOKENS)
    return (
        (((source * 19 + token % 31)[:, None] + np.arange(TOP_K) + 1) / 64)
        .astype(np.float32)
        .view(np.uint32)
    )


def bf16_bits(value):
    bits = np.asarray(value, dtype=np.float32).view(np.uint32)
    return ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def bf16_value(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def preweighted_bits(token_ids, routes, feature_columns=None):
    """Inject BF16 expert outputs after route weighting."""
    if feature_columns is None:
        feature_columns = np.arange(FEATURES)
    col = np.asarray(feature_columns) % FEATURES
    source, token = np.divmod(token_ids, SOURCE_TOKENS)
    signed = (
        token[:, None] % 29 + source[:, None] * 3 + 5 * routes[:, None] + col
    ) % 37 - 18
    values = signed.astype(np.float32) / 16
    rounding = np.array([1.0, 1 / 256, 1 / 256, 0, 0, 0], dtype=np.float32)
    values[:, col == 1] = rounding[routes, None]
    cancellation = np.array([0, 2**25, 0, -(2**25), 0, 1], dtype=np.float32)
    order_probe = col == 2
    values[:, order_probe] = np.where(
        token_ids[:, None] == 0,
        cancellation[routes, None],
        values[:, order_probe],
    )
    return bf16_bits(values)


def peer_partials(fixture, token_ids):
    geo = fixture.geometry
    token_routes = route_matrix(fixture.case, token_ids, geo)
    peers = (token_routes - ACTIVE_EXPERTS) // geo.experts
    tiled_ids = np.repeat(token_ids, TOP_K)
    tiled_k = np.tile(np.arange(TOP_K), token_ids.size)
    rows = bf16_value(preweighted_bits(tiled_ids, tiled_k)).reshape(-1, TOP_K, FEATURES)
    partials = np.zeros((token_ids.size, geo.sources, FEATURES), dtype=np.float32)
    last_k = np.full((token_ids.size, geo.sources), -1)
    for k in range(TOP_K):
        matching_peer = peers[:, k, None] == np.arange(geo.sources)
        partials += np.where(matching_peer[:, :, None], rows[:, k, None], np.float32(0))
        last_k = np.where(matching_peer, k, last_k)
    return bf16_bits(partials), last_k


def return_bits(fixture, token_ids, peer_order="native"):
    """Reduce by original k locally and by last k at A."""
    partial_bits, last_k = peer_partials(fixture, token_ids)
    partials = bf16_value(partial_bits)
    if peer_order == "native":
        order = np.argsort(last_k, axis=1, kind="stable")
        partials = np.take_along_axis(partials, order[:, :, None], axis=1)
    elif peer_order != "rank":
        raise ValueError(peer_order)
    total = np.zeros((token_ids.size, FEATURES), dtype=np.float32)
    for part in partials.transpose(1, 0, 2):
        total += part
    return bf16_bits(total)


def peer_local_routes(fixture, ids, peer):
    geo = fixture.geometry
    local = route_matrix(fixture.case, ids, geo) - ACTIVE_EXPERTS - peer * geo.experts
    return np.where((local >= 0) & (local < geo.experts), local, -1)


def host_ids(fixture, peer, order):
    local = peer_local_routes(fixture, fixture.ids, peer)
    ids = fixture.ids[(local >= 0).any(axis=1)]
    if order == "token":
        return ids
    if order != "reverse":
        raise ValueError(order)
    return np.concatenate(
        [
            ids[ids // SOURCE_TOKENS == source][::-1]
            for source in range(fixture.geometry.sources)
        ]
    )


def check_inbox(fixture, peer, ids):
    np.testing.assert_array_equal(np.sort(ids), host_ids(fixture, peer, "token"))
    source = ids // SOURCE_TOKENS
    assert (np.diff(source) >= 0).all(), (
        "DS compact records left their declared source slabs"
    )


def histogram(local, experts):
    return np.bincount(local[local >= 0], minlength=experts)


def piece_layout(local, ids, start, end, geo):
    counts = histogram(local[start:end], geo.experts)
    padded = align32(counts)
    starts = np.r_[0, padded.cumsum()[:-1]]
    sources = ids // SOURCE_TOKENS
    starts_per_source = np.bincount(sources[:start], minlength=geo.sources)
    rows_per_source = np.bincount(sources[start:end], minlength=geo.sources)
    return Piece(
        start,
        end,
        np.column_stack((starts_per_source, rows_per_source)),
        np.r_[rows_per_source.cumsum(), np.full(geo.sources, end - start)],
        counts,
        starts + counts,
        int(padded.sum()),
    )


def pieces_for(fixture, peer, ids):
    """Binary search using full interval histograms for an independent cut."""
    check_inbox(fixture, peer, ids)
    geo = fixture.geometry
    local = peer_local_routes(fixture, ids, peer)
    if not ids.size:
        return (piece_layout(local, ids, 0, 0, geo),)
    result = []
    start = 0
    while start < ids.size:
        low, high = start, ids.size
        while low < high:
            mid = (low + high + 1) // 2
            physical = int(align32(histogram(local[start:mid], geo.experts)).sum())
            if physical <= geo.q_alloc:
                low = mid
            else:
                high = mid - 1
        if low == start:
            raise RuntimeError(
                f"F{peer} record {start} is larger than Q_alloc on an empty slice"
            )
        result.append(piece_layout(local, ids, start, low, geo))
        start = low
    return tuple(result)


def check_materialized(fixture, peer, ids, piece, data):
    """Verify the compact row map before using it for FFN scatter."""
    metadata = data["metadata"]
    rank_prefix, expert_prefix = data["rank_prefix"], data["expert_prefix"]
    np.testing.assert_array_equal(rank_prefix, piece.rank_prefix)
    np.testing.assert_array_equal(expert_prefix, piece.expert_prefix)
    np.testing.assert_array_equal(data["bounds"], piece.bounds)
    np.testing.assert_array_equal(data["counters"], [piece.valid, piece.physical])
    want_ids = ids[piece.start : piece.end]
    assert metadata.shape == (want_ids.size, TOP_K + 2) and metadata.dtype == np.int32
    np.testing.assert_array_equal(metadata[:, -2], want_ids)
    local = peer_local_routes(fixture, want_ids, peer)
    valid = local >= 0
    np.testing.assert_array_equal(
        metadata[:, -1], np.where(valid, np.arange(TOP_K), -1).max(axis=1)
    )
    slots = metadata[:, :TOP_K]
    np.testing.assert_array_equal(slots[~valid], -1)
    starts = piece.expert_prefix - piece.histogram
    experts = local[valid]
    rows = slots[valid]
    assert ((rows >= starts[experts]) & (rows < piece.expert_prefix[experts])).all(), (
        "row out of expert interval"
    )
    assert np.unique(rows).size == piece.valid, "expert row collision or missing row"
    rec, k = np.nonzero(valid)
    want_weights = weight_bits(want_ids)[rec, k]
    raw_weights = data["row_weights"]
    assert raw_weights.shape == (piece.physical,) and raw_weights.dtype == np.uint32
    np.testing.assert_array_equal(raw_weights[rows], want_weights)
    padding = np.ones(piece.physical, dtype=bool)
    padding[rows] = False
    np.testing.assert_array_equal(raw_weights[padding], 0)
    # Expert/k identity and row bijection have now been checked.
    return rows, want_ids[rec], k, np.flatnonzero(padding)


def check_activation_tiles(mapping, read_rows, make_activation, fp8, chunk_rows=512):
    """Check all physical recv_x and packed SF bits by bounded actual DR reads."""
    rows, ids, _, padding = mapping
    for source in np.unique(ids // SOURCE_TOKENS):
        indexes = np.flatnonzero(ids // SOURCE_TOKENS == source)
        for begin in range(0, indexes.size, chunk_rows):
            tile = indexes[begin : begin + chunk_rows]
            got_x, got_sf = read_rows(rows[tile])
            want_x, want_sf = make_activation(
                ids[tile] % SOURCE_TOKENS, int(source), fp8
            )
            np.testing.assert_array_equal(got_x, want_x)
            if fp8:
                np.testing.assert_array_equal(got_sf, want_sf)
    for begin in range(0, padding.size, chunk_rows):
        got_x, got_sf = read_rows(padding[begin : begin + chunk_rows])
        np.testing.assert_array_equal(got_x, 0)
        if fp8:
            np.testing.assert_array_equal(got_sf, 0)


def write_ffn_tiles(mapping, write_rows, chunk_rows=512):
    """Write preweighted BF16 into the actual expanded layout."""
    rows, ids, k, padding = mapping
    for begin in range(0, rows.size, chunk_rows):
        tile = slice(begin, begin + chunk_rows)
        pattern = preweighted_bits(ids[tile], k[tile])
        write_rows(rows[tile], np.tile(pattern, (1, HIDDEN // FEATURES)))
    for begin in range(0, padding.size, chunk_rows):
        tile = padding[begin : begin + chunk_rows]
        write_rows(tile, np.zeros((tile.size, HIDDEN), dtype=np.uint16))


def check_combined_tiles(fixture, source, read_result, chunk_rows=512):
    """Check all raw BF16 result bits and original FP32 weights in input token order."""
    length = fixture.lengths[source]
    for begin in range(0, length, chunk_rows):
        end = min(begin + chunk_rows, length)
        ids = source * SOURCE_TOKENS + np.arange(begin, end)
        got_x, got_weights = read_result(begin, end)
        want_x = np.tile(return_bits(fixture, ids), (1, HIDDEN // FEATURES))
        np.testing.assert_array_equal(got_x, want_x)
        np.testing.assert_array_equal(got_weights, weight_bits(ids))


def initial_state(fixture, peer, order):
    ids = host_ids(fixture, peer, order)
    return ids, pieces_for(fixture, peer, ids)


def self_check(fixture):
    geo = fixture.geometry
    report = []
    assert sum(fixture.lengths) == fixture.ids.size
    for order in ("token", "reverse"):
        covered = np.zeros(fixture.ids.size, dtype=np.uint8)
        geometry_by_peer = []
        for peer in range(geo.sources):
            ids, pieces = initial_state(fixture, peer, order)
            for piece in pieces:
                selected_ids = ids[piece.start : piece.end]
                tokens = np.searchsorted(fixture.ids, selected_ids)
                local = peer_local_routes(fixture, selected_ids, peer)
                flags = (
                    ((local >= 0) * (1 << np.arange(TOP_K)))
                    .sum(axis=1)
                    .astype(np.uint8)
                )
                assert not (covered[tokens] & flags).any()
                covered[tokens] |= flags
                if piece.end < ids.size:
                    next_local = peer_local_routes(
                        fixture, ids[piece.start : piece.end + 1], peer
                    )
                    assert (
                        align32(histogram(next_local, geo.experts)).sum() > geo.q_alloc
                    )
            geometry_by_peer.append(
                [
                    [piece.end - piece.start, piece.valid, piece.physical]
                    for piece in pieces
                ]
            )
            if fixture.case == "exact" and peer == 0:
                assert len(pieces) == 1 and pieces[0].physical == geo.q_alloc
            elif fixture.case == "balanced":
                assert len(pieces) == 1 and pieces[0].physical == 196608
            elif fixture.case == "hot":
                if peer == 0:
                    want = [47168, 18368] if geo.sources == 2 else [47168, 47168, 36736]
                    assert [piece.end - piece.start for piece in pieces] == want
                    assert (
                        pieces[0].physical == 235840
                        and geo.q_alloc - pieces[0].physical == 96
                    )
                elif peer == 1:
                    assert len(pieces) == 1 and pieces[0].valid == fixture.ids.size
                else:
                    assert len(pieces) == 1 and pieces[0].physical == 0
            elif fixture.case == "da":
                assert len(pieces) == 1
        np.testing.assert_array_equal(covered, (1 << TOP_K) - 1)
        report.append(geometry_by_peer)
    assert report[0] == report[1]
    first = np.array([0], dtype=np.int64)
    if fixture.case == "hot":
        # Premature rounding of two local CS fragments would erase the exact small term.
        assert return_bits(fixture, first)[0, 1] == 0x3F81
        rounded = bf16_value(bf16_bits([1 + 1 / 256, 1 / 256]))
        assert bf16_bits(rounded.sum()) == 0x3F80
    if fixture.case == "da" and geo.sources == 4:
        assert return_bits(fixture, first)[0, 2] == 0x3F80
        assert return_bits(fixture, first, "rank")[0, 2] == 0
    return report[0]


def verify_receipts(fixture, dtype, root, require_credit):
    geo = fixture.geometry
    launch = json.loads((root / "launch.json").read_text(encoding="utf-8"))
    assert (
        launch["ranks"],
        launch["case"],
        launch["dtype"],
        launch["q_alloc"],
        launch["network_layer"],
        launch["generation"],
    ) == (
        geo.ranks,
        fixture.case,
        dtype,
        geo.q_alloc,
        1,
        GENERATION,
    )
    assert len(set(launch["physical_devices"])) == geo.ranks
    assert np.array_equal(launch["rank_exit"], [0] * geo.ranks)
    per_f = []
    for peer in range(geo.sources):
        inbox = np.load(root / f"f{peer}-inbox.npy", allow_pickle=False)
        assert inbox.dtype in (np.dtype(np.int32), np.dtype(np.int64))
        ids, pieces = (
            inbox.astype(np.int64),
            pieces_for(fixture, peer, inbox.astype(np.int64)),
        )
        files = set(root.glob(f"f{peer}-piece*.npz"))
        assert files == {
            root / f"f{peer}-piece{index}.npz" for index in range(len(pieces))
        }
        for index, piece in enumerate(pieces):
            last = index + 1 == len(pieces)
            with np.load(
                root / f"f{peer}-piece{index}.npz", allow_pickle=False
            ) as data:
                check_materialized(fixture, peer, ids, piece, data)
                assert data["ticket"].dtype == np.uint64
                np.testing.assert_array_equal(
                    data["ticket"],
                    [GENERATION, (1 << geo.sources) - 1, index, int(last)],
                )
                want_ids = ids[piece.start : piece.end]
                partials, _ = peer_partials(fixture, want_ids)
                np.testing.assert_array_equal(data["returned_token_ids"], want_ids)
                assert data["partial_feature_bits"].dtype == np.uint16
                np.testing.assert_array_equal(
                    data["partial_feature_bits"], partials[:, peer]
                )
                # Read at A after F confirms device drain.
                # while F is prevented from enqueuing its next slice.
                np.testing.assert_array_equal(
                    data["observed_done"], [GENERATION if last else 0] * geo.sources
                )
                np.testing.assert_array_equal(data["drained"], [True])
                assert data["obs_after_drain"].dtype == np.bool_
                np.testing.assert_array_equal(
                    data["obs_after_drain"], [True] * geo.sources
                )
        per_f.append(len(pieces))
    negotiated_credit = launch["credit_available"]
    assert type(negotiated_credit) is bool
    if require_credit and not negotiated_credit:
        raise RuntimeError(
            "This bundle has no device Credit and cannot satisfy the Credit gate"
        )
    for source, length in enumerate(fixture.lengths):
        with np.load(root / f"a{source}-cr.npz", allow_pickle=False) as data:
            ids = source * SOURCE_TOKENS + np.arange(length)
            np.testing.assert_array_equal(data["token_ids"], ids)
            assert data["output_feature_bits"].dtype == np.uint16
            np.testing.assert_array_equal(
                data["output_feature_bits"], return_bits(fixture, ids)
            )
            assert data["weights"].dtype == np.uint32
            np.testing.assert_array_equal(data["weights"], weight_bits(ids))
            np.testing.assert_array_equal(
                data["final_done_before_cr"], [GENERATION] * geo.sources
            )
            if negotiated_credit:
                np.testing.assert_array_equal(data["credit_before_cr"], [0])
                np.testing.assert_array_equal(
                    data["credit_after_visible_output"], [GENERATION]
                )
                np.testing.assert_array_equal(data["credit_publications"], [1])
    return {
        "pieces": per_f,
        "credit_verified": negotiated_credit,
        "receipt_scope": "route-ledger-and-numeric-witness",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks", type=int, required=True, choices=(4, 8))
    parser.add_argument("--case", required=True, choices=SUPPORTED_CASES)
    parser.add_argument("--dtype", default="bf16", choices=("bf16", "fp8"))
    parser.add_argument("--verify-device-receipts", type=Path)
    parser.add_argument("--require-credit", action="store_true")
    args = parser.parse_args()
    if args.require_credit and not args.verify_device_receipts:
        parser.error("--require-credit needs a device receipt directory")
    fixture = fixture_for(args.ranks, args.case)
    with Path(__file__).open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    report = dict(
        ranks=args.ranks,
        case=args.case,
        dtype=args.dtype,
        q_alloc=fixture.geometry.q_alloc,
        lengths=fixture.lengths,
        source_sha256=digest,
    )
    if args.verify_device_receipts:
        report.update(
            verify_receipts(
                fixture, args.dtype, args.verify_device_receipts, args.require_credit
            )
        )
    else:
        report.update(
            scope="CPU geometry and BF16 combine oracle", per_f=self_check(fixture)
        )
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
