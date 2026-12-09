# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Validate two separate AFD owners and measure cross-queue interference."""

from dataclasses import replace
from hashlib import file_digest, sha256
from pathlib import Path

import native_afd_da_groups as da
import native_afd_dispatch_round as native
import numpy as np

QUEUES = 64
SQ_DEPTH = 32768
SNAPSHOT_WORDS = 21
QUEUE_ID_COLUMNS = (1, 2, 3, 4, 5, 6, 7)


def digest(table):
    return sha256(table.astype("<u8", copy=False).tobytes()).hexdigest()


def snapshot(torch, streams, arenas, index):
    with torch.npu.stream(streams[index]):
        tensor = torch.ops.afd_ascend.afd_native_ffn_queue_audit(
            arenas[index]["device_context"]
        )
        raw = tensor.cpu().numpy().view(np.uint64)
    assert raw.shape == (QUEUES, SNAPSHOT_WORDS)
    assert (
        (raw[:, 10] == 64).all() and (raw[:, 11] > 0).all() and (raw[:, 12] > 0).all()
    )
    return raw.copy()


def verify_disjoint(tables):
    for column in QUEUE_ID_COLUMNS:
        identities = [set(table[:, column].tolist()) for table in tables]
        assert all(len(items) == QUEUES and 0 not in items for items in identities), (
            column
        )
        assert not identities[0].intersection(identities[1]), column
    mutable = [
        {
            int(row[column]) + byte
            for row in table
            for column, width in ((2, 8), (3, 4), (6, 4))
            for byte in range(width)
        }
        for table in tables
    ]
    assert not mutable[0].intersection(mutable[1])
    for address, width, depth in ((1, 10, None), (5, 11, 12)):
        spans = sorted(
            (
                int(row[address]),
                int(row[width]) * (SQ_DEPTH if depth is None else int(row[depth])),
            )
            for table in tables
            for row in table
        )
        assert all(start % 64 == 0 and size > 0 for start, size in spans)
        assert all(
            start + size <= following
            for (start, size), (following, _) in zip(spans, spans[1:], strict=False)
        )


def bound_tx(torch, rank, ranks, device, owner, arena, phase, fp8):
    ops = torch.ops.afd_ascend
    observation = ops.afd_native_ffn_poll(arena["control"], ranks)
    ready = observation.cpu().tolist()[: ranks // 2]
    assert ready == [phase.generation] * (ranks // 2)
    selected = ops.afd_native_ffn_scheduler(
        arena["control"],
        arena["workspace"],
        observation,
        ranks,
        rank,
        phase.expected_sources,
    )
    assert selected.cpu().tolist() == [phase.generation, phase.expected_sources, 1, 1]
    needed = native.expected_recv(phase, ranks, rank)
    # Use the already qualified PA whole-fit entry to reserve the real 1.2x capacity.
    rank_prefix, expert_prefix, plan = ops.afd_native_ffn_piece_plan(
        arena["buffer"],
        arena["workspace"],
        arena["control"],
        arena["return_control"],
        ranks,
        rank,
        da.QALLOC,
    )
    assert plan.cpu().tolist() == [
        1,
        phase.generation,
        0,
        1,
        int(needed.expert_counts.sum()),
        needed.physical_rows,
    ]
    prefixes = rank_prefix, expert_prefix
    assert needed.physical_rows <= da.QALLOC
    output = ops.afd_native_dispatch_recv_piece(
        arena["buffer"],
        arena["workspace"],
        *prefixes,
        arena["device_context"],
        arena["control"],
        ranks,
        rank,
        da.QALLOC,
        fp8,
    )
    native.check_recv(
        torch, output, prefixes, phase, needed, ranks, rank, da.QALLOC, fp8
    )
    assert owner.last_error() == 0
    return prefixes, output, needed.physical_rows


def return_tx(torch, rank, ranks, device, owner, arena, materialized, value):
    prefixes, output, size = materialized
    x = torch.empty((da.QALLOC, native.HIDDEN), device=device, dtype=torch.bfloat16)
    x[:size].fill_(value)
    sent = torch.ops.afd_ascend.afd_native_combine_send_piece(
        x,
        output[2],
        output[3],
        prefixes[0],
        arena["buffer"],
        arena["workspace"],
        arena["device_context"],
        arena["return_control"],
        ranks,
        rank,
    )
    torch.npu.current_stream(device).synchronize()
    assert owner.last_error() == 0
    native.check_combine_send(torch, sent, ranks, da.CAPACITY)


def ffn(torch, rank, ranks, device, owners, arenas, streams, store, phases, fp8):
    order = (0, 1) if (rank - ranks // 2) % 2 == 0 else (1, 0)
    older, newer = order
    for phase in phases:
        store.wait(phase, range(ranks // 2), "tx_sent")
    initial = [snapshot(torch, streams, arenas, index) for index in range(2)]
    verify_disjoint(initial)
    with torch.npu.stream(streams[older]):
        pending = bound_tx(
            torch, rank, ranks, device, owners[older], arenas[older], phases[older], fp8
        )
        torch.npu.current_stream(device).synchronize()
    paused = snapshot(torch, streams, arenas, older)
    np.testing.assert_array_equal(paused, initial[older])
    with torch.npu.stream(streams[newer]):
        second = bound_tx(
            torch, rank, ranks, device, owners[newer], arenas[newer], phases[newer], fp8
        )
        return_tx(
            torch, rank, ranks, device, owners[newer], arenas[newer], second, newer + 1
        )
        del second
    after_new = [snapshot(torch, streams, arenas, index) for index in range(2)]
    np.testing.assert_array_equal(after_new[older], paused)
    assert (after_new[newer][:, 8] != initial[newer][:, 8]).any()
    store.put(phases[newer], rank, "tx_returned")
    with torch.npu.stream(streams[older]):
        return_tx(
            torch, rank, ranks, device, owners[older], arenas[older], pending, older + 1
        )
        del pending
    final = [snapshot(torch, streams, arenas, index) for index in range(2)]
    verify_disjoint(final)
    np.testing.assert_array_equal(after_new[newer], final[newer])
    assert (final[older][:, 8] != paused[:, 8]).any()
    for group in final:
        np.testing.assert_array_equal(group[:, 8] >> np.uint64(32), group[:, 9])
    store.put(phases[older], rank, "tx_returned")
    np.savez(
        f"queue-r{rank}.npz",
        initial=np.stack(initial),
        after_other=np.stack(after_new),
        final=np.stack(final),
    )
    native.emit(
        "tx_ffn_isolation",
        rank,
        execution_order=[older, newer, older],
        physical_groups=2,
        local_queues=QUEUES * 2,
        initial_sha256=[digest(x) for x in initial],
        after_new_sha256=[digest(x) for x in after_new],
        final_sha256=[digest(x) for x in final],
        paused_before_cs=True,
        both_drained=True,
        cross_group_alias_count=0,
        exact_bits=True,
    )


def attention(
    torch, rank, ranks, device, owners, arenas, streams, store, phases, args, fp8
):
    payloads = []
    for owner, arena, stream, phase in zip(
        owners, arenas, streams, phases, strict=False
    ):
        with torch.npu.stream(stream):
            payload = native.send_inputs(
                torch, phase, rank, ranks, device, fp8, args.sf_layout
            )
            native.submit_send(
                torch,
                arena,
                payload,
                ranks,
                rank,
                phase.tokens_per_attention[rank],
                phase.generation,
            )
            stream.synchronize()
            assert owner.last_error() == 0
        payloads.append(payload)
        store.put(phase, rank, "tx_sent")
    for i, (owner, arena, stream, phase, payload) in enumerate(
        zip(owners, arenas, streams, phases, payloads, strict=False)
    ):
        store.wait(phase, range(ranks // 2, ranks), "tx_returned")
        count = phase.tokens_per_attention[rank]

        def reference(begin, end, active_phase=phase, value=native.TOPK * (i + 1)):
            top = native.route_weights(
                np.arange(begin, end), np.full(end - begin, rank), active_phase
            )
            bits = native.bf16_bits(np.full((end - begin, 1), value, dtype=np.float32))
            return np.broadcast_to(bits, (end - begin, native.HIDDEN)), top

        with torch.npu.stream(stream):
            done = da.actual_done(arena, ranks)
            assert done == [phase.generation] * (ranks // 2)
            output = native.submit_combine_recv(
                torch, arena, phase, payload[2], ranks, rank, local_ready=True
            )
            stream.synchronize()
            assert owner.last_error() == 0
            native.check_combine_recv(torch, output, payload[2], count, reference)
        native.emit(
            "tx_attention_return",
            rank,
            group=i,
            generation=phase.generation,
            done=done,
            exact_bits=True,
        )


def run_rank(args, extension):
    import os
    from datetime import timedelta

    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    rank, local, ranks = (
        int(os.environ[name]) for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE")
    )
    assert rank == local and ranks == args.ranks
    torch.npu.set_device(local)
    _, physical = native.actual_device()
    assert physical == args.devices[rank]
    fp8 = args.dtype == "fp8"
    device = torch.device(f"npu:{local}")
    module = native.import_extension(extension)
    timeout = timedelta(seconds=args.timeout)
    kv = dist.TCPStore(
        "127.0.0.1",
        args.store_port,
        world_size=None,
        is_master=False,
        timeout=timeout,
        wait_for_workers=False,
    )
    store = native.RoundStore(kv, args.session, timeout)
    base, _ = da.fixture(ranks, "ready")
    phases = (
        base,
        replace(base, generation=1 + da.HIGH_WORD, activation_salt=da.CAPACITY),
    )
    with extension.open("rb") as path:
        native.emit(
            "device",
            rank,
            physical_device=physical,
            extension_sha256=file_digest(path, "sha256").hexdigest(),
        )
    with torch.inference_mode():
        owners, arenas, streams = [], [], []
        for index in range(2):
            stream = torch.npu.Stream(device=device)
            with torch.npu.stream(stream):
                owner = module.NativeAfdOwner.create(
                    kv,
                    f"{args.session}-q{index}",
                    rank,
                    ranks,
                    fp8,
                    args.timeout,
                    False,
                    1,
                )
                owner.wait_peer_ready(kv)
                audit = owner.audit()
                assert (
                    audit["network_layer"] == 1 and audit["physical_device"] == physical
                )
                native.emit("queue_owner_ready", rank, group=index, owner=audit)
                arenas.append(owner.tensors())
                owners.append(owner)
                streams.append(stream)
        assert arenas[0]["workspace"].data_ptr() != arenas[1]["workspace"].data_ptr()
        assert (
            arenas[0]["device_context"].data_ptr()
            != arenas[1]["device_context"].data_ptr()
        )
        if rank < ranks // 2:
            attention(
                torch,
                rank,
                ranks,
                device,
                owners,
                arenas,
                streams,
                store,
                phases,
                args,
                fp8,
            )
        else:
            ffn(torch, rank, ranks, device, owners, arenas, streams, store, phases, fp8)
        for owner, arena, stream in zip(owners, arenas, streams, strict=False):
            with torch.npu.stream(stream):
                arena.clear()
                owner.close(kv)
    native.emit("rank_pass", rank, physical_device=physical, dtype=args.dtype)


if __name__ == "__main__":
    da.main(run_rank, Path(__file__))
