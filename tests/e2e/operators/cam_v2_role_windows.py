# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Role-window transport acceptance. Run --cpu-check before running torchrun."""

import argparse
import os
from datetime import timedelta
from pathlib import Path
from time import monotonic

from native_afd_dispatch_round import emit, import_extension

HIDDEN = 4096
TOPK = 6
BF16_BYTES = 2
DISPATCH_METADATA_BYTES = 96
DISPATCH_RECORD_BYTES = HIDDEN * BF16_BYTES + DISPATCH_METADATA_BYTES
WORKSPACE_ACTIVE = 9 << 20
PHASE_WORD = WORKSPACE_ACTIVE + 16
TRANSPORT_SLOT_WORD = WORKSPACE_ACTIVE + 48
DA_DUAL_TRANSPORT_SLOT = -2
MIB = 1 << 20
PA_CAPACITY = 32768
DA_CAPACITY = 512
MQ_TIMESTAMP_WORDS = 128


def masks(ranks, mode):
    n = ranks // 2
    all_a = (1 << n) - 1
    if mode == "pa":
        return all_a, 0
    if mode == "da":
        return 0, all_a
    pa = (1 << (n // 2)) - 1
    return pa, pa ^ all_a


def expected_window(ranks, is_a, path, mask, da_windows=2):
    rows = PA_CAPACITY if path == "pa" else DA_CAPACITY
    payload = (ranks // 2) * rows * 8224 if is_a else mask.bit_count() * rows * 8288
    stride = 12 * MIB + ((payload + 2 * MIB - 1) // (2 * MIB)) * 2 * MIB
    return payload, stride, 1 if path == "pa" else da_windows


def cpu_check():
    for ranks in (4, 8):
        for mode in ("mixed", "pa", "da"):
            pa, da = masks(ranks, mode)
            assert not pa & da and (pa | da).bit_count() == ranks // 2
            for path, mask in (("pa", pa), ("da", da)):
                if not mask:
                    continue
                for is_a in (True, False):
                    payload, stride, windows = expected_window(ranks, is_a, path, mask)
                    assert payload + 12 * MIB <= stride
                    assert stride - payload - 12 * MIB < 2 * MIB
                    assert (
                        windows * stride >= (windows - 1) * stride + 12 * MIB + payload
                    )
                    for rank in range(ranks // 2):
                        if mask & (1 << rank) and not is_a:
                            ordinal = (mask & ((1 << rank) - 1)).bit_count()
                            width = (
                                PA_CAPACITY if path == "pa" else DA_CAPACITY
                            ) * 8288
                            assert (ordinal + 1) * width <= payload
    pa, da = masks(8, "mixed")
    assert expected_window(8, False, "pa", pa)[1] == 530 * MIB
    assert expected_window(8, False, "da", da)[1] == 22 * MIB
    assert expected_window(8, True, "da", da)[1] == 30 * MIB
    print(
        "CPU oracle: mixed, PA-only and DA-only byte extents and source ordinals passed"
    )


def source_inputs(torch, device, rank, rows, seed, ranks=None):
    token = torch.arange(rows, dtype=torch.int32, device=device)
    feature = torch.arange(HIDDEN, dtype=torch.int32, device=device)
    x = ((token[:, None] + 3 * rank + 13 * seed) % 31 + 1 + feature % 5).bfloat16()
    topk = (256 + torch.arange(TOPK, dtype=torch.int64, device=device)).repeat(rows, 1)
    if ranks is not None:
        # Cover every return stripe without changing the exact one-F sum.
        topk += (token[:, None] % (ranks // 2)) * (512 // ranks)
    weights = torch.ones((rows, TOPK), dtype=torch.float32, device=device)
    return x, topk, weights


def post(torch, arena, operands, rank, ranks, generation, layer, threshold):
    x, routes, weights = operands
    sf = torch.zeros((1, 1), dtype=torch.int16, device=x.device)
    pa = threshold > 0
    scratch = torch.ops.afd_async_op_lib.afd_async_dispatch_send_arch35_v2(
        x,
        sf,
        routes,
        weights,
        arena["buffer"],
        arena["workspace"],
        arena["device_context"],
        arena["control"],
        arena["slot_credit"] if pa else None,
        ranks,
        rank,
        x.size(0),
        generation,
        layer,
        threshold,
    )
    return sf, scratch


def finish_source(torch, arena, operands, rank, ranks, generation, threshold):
    x, routes, _ = operands
    out, _ = torch.ops.afd_async_op_lib.afd_async_combine_recv_arch35_v2(
        routes,
        arena["buffer"],
        arena["device_context"],
        arena["return_control"],
        arena["slot_credit"] if threshold else None,
        ranks,
        rank,
        x.size(0),
        (1 << (ranks // 2)) - 1,
        generation,
        threshold,
    )
    expected = (x.float() * (routes >= 0).sum(dim=1, keepdim=True)).bfloat16()
    if not torch.equal(out[: x.size(0)], expected):
        raise AssertionError((rank, generation, "incorrect role-window return"))
    emit("role_return_checked", rank, epoch=generation, tokens=x.size(0))


def poll(torch, arena, ranks, rank, eligible, rows, deadline, owner, model_layers=2):
    ops = torch.ops.afd_ascend
    while monotonic() < deadline:
        timestamps = arena.get("poll_timestamps")
        if timestamps is None:
            observation = ops.afd_ffn_poll_v2(arena["control"], ranks)
            result, layer_tensor = ops.afd_ffn_scheduler_layered_v2(
                arena["control"],
                arena["workspace"],
                observation,
                ranks,
                rank,
                eligible,
                rows,
                model_layers,
            )
            gen, mask, _, status = result.tolist()
            layer = int(layer_tensor.item()) if status == 1 else 0
        else:
            c, w = arena["control"], arena["workspace"]
            args = (
                ranks,
                eligible if rows == 0 else 0,
                eligible if rows else 0,
                model_layers,
            )
            snapshot = ops.cam_afd_ffn_poll_timestamp_v2(c, w, c, w, timestamps, *args)
            _, pick = ops.cam_afd_ffn_reference_scheduler_v2(
                w, w, snapshot, *args, rows
            )
            gen, mask, status, layer, da = pick.tolist()
            if status == 1 and da != bool(rows):
                raise AssertionError((rank, "unexpected reference Scheduler role", da))
        if status == 1:
            return gen, mask, layer
        if status != 0 or owner.last_error():
            raise RuntimeError((rank, eligible, status, owner.last_error()))
    raise TimeoutError((rank, eligible, "role scheduling timed out"))


def materialize_and_send(
    torch, arena, ranks, rank, rows, device, pa, trace_ticket=None, zero_route=False
):
    ops = torch.ops.afd_async_op_lib
    rank_prefix = torch.zeros(ranks, dtype=torch.int32, device=device)
    expert_prefix = torch.zeros(512 // ranks, dtype=torch.int32, device=device)
    groups = torch.zeros(512 // ranks, dtype=torch.int64, device=device) if pa else None
    mode = 2 if pa else 3
    x, _, weights, meta = ops.afd_async_dispatch_recv_arch35_v2(
        arena["buffer"],
        arena["workspace"],
        rank_prefix,
        expert_prefix,
        arena["device_context"],
        arena["control"],
        groups,
        ranks,
        rank,
        rows,
        False,
        mode,
    )
    if zero_route and (any(rank_prefix.tolist()) or any(expert_prefix.tolist())):
        raise AssertionError((rank, "zero-route window expanded nonzero rows"))
    if trace_ticket is not None:
        member, generation = trace_ticket
        prefix = rank_prefix.tolist()
        start = prefix[member - 1] if member else 0
        end = prefix[member]
        encoded = meta[start:end, TOPK].tolist()
        source = member % (ranks // 2)
        expected = [
            source * DA_CAPACITY + index
            for index in range(rank - ranks // 2, DA_CAPACITY, ranks // 2)
        ]
        emit(
            "role_da_materialized",
            rank,
            epoch=generation,
            member=member,
            prefix=prefix,
            encoded_bounds=(min(encoded, default=-1), max(encoded, default=-1)),
        )
        if (
            prefix != [0] * member + [len(expected)] * (ranks - member)
            or sorted(encoded) != expected
        ):
            raise AssertionError(
                (rank, generation, member, "DA prefix or encoded token index mismatch")
            )
    # Device copies preserve the route value. Unit weights keep the oracle exact.
    sent = ops.afd_async_combine_send_arch35_v2(
        x,
        weights,
        meta,
        rank_prefix,
        arena["buffer"],
        arena["workspace"],
        arena["device_context"],
        arena["return_control"],
        ranks,
        rank,
        mode,
    )
    torch.npu.synchronize()
    return int(
        arena["workspace"][PHASE_WORD : PHASE_WORD + 8].view(torch.int64).item()
    ), sent


def retire_pa_round(torch, arena, ranks, rank, rows, device, deadline):
    pieces = 0
    while monotonic() < deadline:
        phase, _ = materialize_and_send(torch, arena, ranks, rank, rows, device, True)
        pieces += 1
        if phase == 3:
            return pieces
        if phase != 6:
            raise AssertionError((rank, phase, "expected NextPiece or Retired"))
    raise TimeoutError("PA device pieces did not retire")


def run_pa(torch, owner, arena, ranks, rank, mask, args, device):
    count, threshold, rows = args.pa_tokens, args.pa_round, args.pa_qalloc
    deadline = monotonic() + args.timeout
    # Leave enough generation space for all possible rounds of the first microbatch.
    batches = ((101, count, 1), (101 + PA_CAPACITY, args.pa_reuse_tokens, 2))
    for generation, tokens, seed in batches:
        if tokens == 0:
            continue
        layer = seed % 2
        if rank < ranks // 2:
            operands = source_inputs(torch, device, rank, tokens, seed)
            _scratch = post(
                torch, arena, operands, rank, ranks, generation, layer, threshold
            )
            finish_source(torch, arena, operands, rank, ranks, generation, threshold)
            continue
        for i in range((tokens + threshold - 1) // threshold):
            assert poll(torch, arena, ranks, rank, mask, 0, deadline, owner) == (
                generation + i,
                mask,
                layer,
            )
            pieces = retire_pa_round(torch, arena, ranks, rank, rows, device, deadline)
            emit(
                "role_pa_round_checked",
                rank,
                round=i,
                pieces=pieces,
                epoch=generation + i,
            )
            round_tokens = min(threshold, tokens - i * threshold)
            if rank == ranks // 2 and rows == 512 and round_tokens >= 128:
                assert pieces > 1


def run_independent_pa(torch, owner, arena, ranks, rank, mask, args, device, store):
    sources = [source for source in range(ranks // 2) if mask & (1 << source)]
    early, late = reversed(sources)
    drained = args.session + "-pa-independent-early-drained"
    threshold = args.pa_round
    first_generation = 101
    second_generation = first_generation + PA_CAPACITY
    batches = {
        source: (
            (first_generation, args.pa_tokens - index, index, 1 + index),
            (second_generation, args.pa_reuse_tokens, 1 - index, 3 + index),
        )
        for index, source in enumerate(sources)
    }
    if rank in sources:
        if rank == late:
            assert store.get(drained) == b"done"
        for generation, tokens, layer, seed in batches[rank]:
            operands = source_inputs(torch, device, rank, tokens, seed)
            _buf = post(
                torch, arena, operands, rank, ranks, generation, layer, threshold
            )
            finish_source(torch, arena, operands, rank, ranks, generation, threshold)
            if rank == early and generation == first_generation:
                store.set(drained, "done")
        return

    deadline = monotonic() + args.timeout
    remaining = {
        source: [
            (base + step, 1 << source, layer)
            for base, tokens, layer, _ in plans
            for step in range((tokens + threshold - 1) // threshold)
        ]
        for source, plans in batches.items()
    }
    first = poll(torch, arena, ranks, rank, mask, 0, deadline, owner)
    assert first == remaining[early][0], (rank, first)
    while any(remaining.values()):
        generation, selected, layer = first
        source = selected.bit_length() - 1
        assert selected == 1 << source and source in remaining, (rank, selected)
        assert remaining[source].pop(0) == first, (rank, first)
        pieces = retire_pa_round(
            torch, arena, ranks, rank, args.pa_qalloc, device, deadline
        )
        emit(
            "role_pa_dp2_round_checked",
            rank,
            source=source,
            epoch=generation,
            layer=layer,
            pieces=pieces,
        )
        if any(remaining.values()):
            first = poll(torch, arena, ranks, rank, mask, 0, deadline, owner)


def run_da(torch, owner, arenas, ranks, rank, mask, args, device):
    count = ranks // 2
    if rank < count:
        operands0 = source_inputs(torch, device, rank, DA_CAPACITY, 2, ranks)
        operands1 = source_inputs(torch, device, rank, DA_CAPACITY, 3, ranks)
        epoch0, epoch1, epoch_next = 201 + rank * 7, 202 + rank * 7, 301 + rank * 7
        oversized = source_inputs(torch, device, rank, DA_CAPACITY + 1, 5)
        try:
            post(torch, arenas[0], oversized, rank, ranks, epoch0 - 1, 0, 0)
        except RuntimeError as exc:
            if "512 tokens" not in str(exc):
                raise
        else:
            raise AssertionError("DA 513 was not rejected before dispatch")
        _scratch0 = post(torch, arenas[0], operands0, rank, ranks, epoch0, 1, 0)
        if args.trace_boundary:
            torch.npu.synchronize()
            emit("role_da_dispatch_drained", rank, slot=0, epoch=epoch0)
        _scratch1 = post(torch, arenas[1], operands1, rank, ranks, epoch1, 0, 0)
        if args.trace_boundary:
            torch.npu.synchronize()
            emit("role_da_dispatch_drained", rank, slot=1, epoch=epoch1)
        if args.da_slot0_first:
            finish_source(torch, arenas[0], operands0, rank, ranks, epoch0, 0)
        finish_source(torch, arenas[1], operands1, rank, ranks, epoch1, 0)
        reuse = source_inputs(torch, device, rank, DA_CAPACITY, 4, ranks)
        _scratch2 = post(torch, arenas[1], reuse, rank, ranks, epoch_next, 0, 0)
        finish_source(torch, arenas[1], reuse, rank, ranks, epoch_next, 0)
        if not args.da_slot0_first:
            finish_source(torch, arenas[0], operands0, rank, ranks, epoch0, 0)
        emit(
            "role_da_two_windows_checked",
            rank,
            slot0=epoch0,
            slot1=[epoch1, epoch_next],
        )
        return
    deadline = monotonic() + args.timeout
    sources = tuple(a for a in range(count) if mask & (1 << a))
    sequence = ((1, 202, 0), (1, 301, 0), (0, 201, 1))
    if args.da_slot0_first:
        sequence = (sequence[-1], *sequence[:-1])
    for slot, base, layer in sequence:
        # Select one DA member at a time to force reverse retirement of slot 1.
        for source in sources:
            member = 1 << (slot * count + source)
            picked = poll(torch, arenas[0], ranks, rank, member, 8192, deadline, owner)
            assert picked == (base + source * 7, member, layer), picked
            if args.trace_boundary and not args.reference_scheduler:
                workspace = arenas[0]["workspace"]
                transport = int(
                    workspace[TRANSPORT_SLOT_WORD : TRANSPORT_SLOT_WORD + 8]
                    .view(torch.int64)
                    .item()
                )
                if transport != DA_DUAL_TRANSPORT_SLOT:
                    raise AssertionError(
                        (
                            rank,
                            member,
                            picked[0],
                            "incorrect DA transport slot",
                            transport,
                        )
                    )
                ordinal = (mask & ((1 << source) - 1)).bit_count()
                start = ordinal * DA_CAPACITY * DISPATCH_RECORD_BYTES
                record_indices = (0, 1, DA_CAPACITY // (ranks // 2) - 1)
                keys = []
                for index in record_indices:
                    row = start + index * DISPATCH_RECORD_BYTES
                    meta = arenas[slot]["buffer"][
                        row + HIDDEN * BF16_BYTES : row + DISPATCH_RECORD_BYTES
                    ]
                    raw = bytes(meta.tolist())
                    first_expert = int.from_bytes(raw[:8], "little", signed=True)
                    token_index = int.from_bytes(raw[-8:-4], "little", signed=True)
                    keys.append((first_expert, token_index))
                emit(
                    "role_da_inbox_sample",
                    rank,
                    member=slot * count + source,
                    epoch=picked[0],
                    transport_slot=transport,
                    keys=keys,
                )
            traced = (slot * count + source, picked[0]) if args.trace_boundary else None
            try:
                phase, sent = materialize_and_send(
                    torch, arenas[0], ranks, rank, 8192, device, False, traced
                )
            except RuntimeError:
                emit(
                    "role_da_device_failure",
                    rank,
                    member=slot * count + source,
                    epoch=picked[0],
                    owner_error=int(owner.last_error()),
                )
                raise
            assert phase == 3
        emit("role_da_generation_drained", rank, slot=slot, base_generation=base)


def run_fixed_da(torch, owner, arenas, ranks, rank, mask, args, device, store):
    """Publish all distinct microbatches before letting any receive retire."""
    count = ranks // 2
    sources = tuple(source for source in range(count) if mask & (1 << source))
    markers = [f"{args.session}:da-fixed-posted:{source}" for source in sources]
    slots = range(len(arenas) - 1, -1, -1)
    epoch_base = 601
    if rank < count:
        operands = [
            source_inputs(torch, device, rank, DA_CAPACITY, slot + 2, ranks)
            for slot in range(len(arenas))
        ]
        if args.zero_route:
            operands[0][1].fill_(-1)
        inflight = [
            post(
                torch, arena, data, rank, ranks, epoch_base + slot * 11 + rank, slot, 0
            )
            for slot, (arena, data) in enumerate(zip(arenas, operands, strict=True))
        ]
        torch.npu.synchronize()
        store.set(f"{args.session}:da-fixed-posted:{rank}", str(len(inflight)))
        store.wait(markers, timedelta(seconds=args.timeout))
        for slot in slots:
            generation = epoch_base + slot * 11 + rank
            finish_source(
                torch, arenas[slot], operands[slot], rank, ranks, generation, 0
            )
        emit(
            "role_da_fixed_windows_checked",
            rank,
            windows=len(arenas),
            order=list(slots),
        )
        return

    store.wait(markers, timedelta(seconds=args.timeout))
    deadline = monotonic() + args.timeout
    for slot in slots:
        for source in sources:
            generation = epoch_base + slot * 11 + source
            eligible = 1 << (slot * count + source)
            member = slot * count + source if len(arenas) == 2 else source
            selected = poll(
                torch,
                arenas[0],
                ranks,
                rank,
                eligible,
                8192,
                deadline,
                owner,
                len(arenas),
            )
            assert selected == (generation, 1 << member, slot), selected
            zero_route = args.zero_route and slot == 0
            phase, _ = materialize_and_send(
                torch,
                arenas[0],
                ranks,
                rank,
                8192,
                device,
                False,
                None if zero_route else (member, generation),
                zero_route=zero_route,
            )
            assert phase == 3
            emit(
                "role_da_fixed_window_drained",
                rank,
                source=source,
                slot=slot,
                epoch=generation,
            )


def run(args):
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    rank, local, ranks = (
        int(os.environ[key]) for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE")
    )
    assert ranks == args.ranks and rank == local
    torch.npu.set_device(local)
    device = torch.device(f"npu:{local}")
    module = import_extension(args.extension)
    dist.init_process_group("gloo", timeout=timedelta(seconds=args.timeout))
    store = dist.distributed_c10d._get_default_store()
    is_a = rank < ranks // 2
    role_masks = dict(zip(("pa", "da"), masks(ranks, args.mode), strict=True))
    owners = {}
    for path in ("pa", "da"):
        mask = role_masks[path]
        if not mask or (is_a and not mask & (1 << rank)):
            continue
        pa = path == "pa"
        owner = module.CamV2Owner.create(
            store,
            args.session + f"-{path}",
            rank,
            ranks,
            False,
            args.timeout,
            False,
            1 if pa else args.da_windows,
            1,
            pa,
            mask if pa else 0,
            mask,
            args.independent_pa and pa,
        )
        owner.wait_peer_ready(store)
        audit = owner.audit()
        payload, stride, windows = expected_window(
            ranks, is_a, path, mask, args.da_windows
        )
        peer_payload, peer_stride, _ = expected_window(ranks, not is_a, path, mask)
        assert (
            audit["buffer_bytes"] == payload
            and audit["arena_bytes"] == stride * windows
        )
        assert audit["network_layer"] == 1 and audit["window_count"] == windows
        assert audit["pa_independent_sources"] == (args.independent_pa and pa)
        expected_peers = (
            list(range(ranks // 2, ranks))
            if is_a
            else [source for source in range(ranks // 2) if mask & (1 << source)]
        )
        assert [peer["rank"] for peer in audit["opposite_role_peers"]] == expected_peers
        for peer in audit["opposite_role_peers"]:
            assert peer["buffer_bytes"] == peer_payload
            assert peer["window_stride_bytes"] == peer_stride
            assert peer["arena_bytes"] == peer_stride * windows
        emit("role_owner_ready", rank, path=path, geometry=audit)
        owners[path] = owner
    # The mixed case retains both F registrations while the two A roles submit.
    # The barrier is a fixture start line; ordering and retirements stay on device.
    dist.barrier()
    for path in ("da", "pa"):
        if path not in owners:
            continue
        owner, mask = owners[path], role_masks[path]
        if path == "pa":
            arena = owner.tensors()
            if args.reference_scheduler and not is_a:
                arena["poll_timestamps"] = torch.zeros(
                    MQ_TIMESTAMP_WORDS, dtype=torch.int64, device=device
                )
            if args.independent_pa:
                run_independent_pa(
                    torch, owner, arena, ranks, rank, mask, args, device, store
                )
            else:
                run_pa(torch, owner, arena, ranks, rank, mask, args, device)
            arena.clear()
        else:
            arenas = tuple(owner.tensors(slot) for slot in range(args.da_windows))
            if args.reference_scheduler and not is_a:
                arenas[0]["poll_timestamps"] = torch.zeros(
                    MQ_TIMESTAMP_WORDS, dtype=torch.int64, device=device
                )
            if args.fixed_da or args.da_windows != 2:
                run_fixed_da(
                    torch, owner, arenas, ranks, rank, mask, args, device, store
                )
            else:
                run_da(torch, owner, arenas, ranks, rank, mask, args, device)
            for arena in arenas:
                arena.clear()
        torch.npu.synchronize()
        assert owner.last_error() == 0
        owner.close(store)
    dist.barrier()
    dist.destroy_process_group()
    emit("role_windows_pass", rank, mode=args.mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-check", action="store_true")
    parser.add_argument("--mode", choices=("pa", "da", "mixed"), default="mixed")
    parser.add_argument("--ranks", type=int, choices=(4, 8), default=4)
    parser.add_argument("--session")
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--trace-boundary", action="store_true")
    parser.add_argument("--da-windows", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--reference-scheduler", action="store_true")
    parser.add_argument("--fixed-da", action="store_true")
    parser.add_argument(
        "--zero-route",
        action="store_true",
        help="Publish window 0 with all top-k IDs invalid",
    )
    parser.add_argument(
        "--da-slot0-first", action="store_true", help="diagnostic order control"
    )
    parser.add_argument("--pa-tokens", type=int, default=257)
    parser.add_argument("--pa-reuse-tokens", type=int, default=33)
    parser.add_argument("--pa-round", type=int, default=128)
    parser.add_argument("--pa-qalloc", type=int, default=512)
    parser.add_argument("--independent-pa", action="store_true")
    parser.add_argument("--extension", type=Path)
    args = parser.parse_args()
    if args.cpu_check:
        cpu_check()
        return
    if args.session is None or args.extension is None:
        parser.error("--session and --extension are required with torchrun")
    if args.independent_pa and (
        masks(args.ranks, args.mode)[0].bit_count() != 2
        or args.pa_tokens < 2
        or args.pa_reuse_tokens < 1
    ):
        parser.error(
            "--independent-pa requires two PA sources and two nonempty microbatches"
        )
    run(args)


if __name__ == "__main__":
    main()
