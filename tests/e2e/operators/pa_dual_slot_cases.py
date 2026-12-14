# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Verify two live PA windows and F-local selection across out-of-order generations."""

import numpy as np
from native_afd_dispatch_round import (
    HIDDEN,
    TOPK,
    DispatchRound,
    check_combine_recv,
    check_combine_send,
    check_recv,
    emit,
    expected_recv,
    send_inputs,
)
from native_afd_pa_comm_rounds import (
    CAPACITY,
    GENERATION_STEP,
    PlannedRound,
    check_owner,
    pick,
    return_reference,
)
from stage4_slice_runner import fixture_row_limit


def plan_dual_slot(ranks):
    half = ranks // 2
    sizes = (13, 29, 17)
    planned = []
    for index, base in enumerate(sizes):
        counts = tuple(base + rank for rank in range(half))
        phase = DispatchRound(
            f"dual-{index}",
            1 + index * GENERATION_STEP,
            counts,
            (1 << half) - 1,
            index * CAPACITY,
            capacity=CAPACITY,
        )
        planned.append(
            PlannedRound(index, phase, tuple((0, count) for count in counts))
        )
    return tuple(planned)


def run_dual_a(
    args,
    torch,
    owner,
    arenas,
    control,
    planned,
    rank,
    device,
    fp8,
    credit,
    send,
    recv,
    read_words,
):
    half = args.ranks // 2
    ops = torch.ops.afd_ascend
    stream = torch.npu.current_stream(device)
    destinations = range(half, args.ranks)
    inputs = tuple(
        send_inputs(torch, item.phase, rank, args.ranks, device, fp8, args.sf_layout)
        for item in planned
    )
    physical_slots = (0, 1, 0)

    def publish(index, previous):
        phase = planned[index].phase
        slot = physical_slots[index]
        arena = arenas[slot]
        assert credit(arena) == (previous, previous, previous)
        handle = send(
            ops,
            arena,
            inputs[index],
            args.ranks,
            rank,
            phase.tokens_per_attention[rank],
            phase.generation,
        )
        stream.synchronize()
        check_owner(owner)
        assert credit(arena) == (phase.generation, previous, phase.generation)
        del handle
        control.put(phase, rank, "dual_sent")
        emit(
            "dual_pa_sent",
            rank,
            slot=slot,
            generation=phase.generation,
            actual_credit=previous,
        )

    def collect(index):
        item = planned[index]
        phase = item.phase
        slot = physical_slots[index]
        arena = arenas[slot]
        control.wait(phase, destinations, "dual_done")
        count = phase.tokens_per_attention[rank]
        result = recv(
            ops, arena, inputs[index][2], args.ranks, rank, count, phase.generation
        )
        stream.synchronize()
        check_owner(owner)
        check_combine_recv(
            torch, result, inputs[index][2], count, return_reference(item, rank)
        )
        assert credit(arena) == (phase.generation,) * 3
        emit(
            "dual_pa_retired",
            rank,
            slot=slot,
            generation=phase.generation,
            exact_bits=True,
        )

    older, in_flight, reused = (item.phase for item in planned)
    if rank == 0:
        wrong = dict(arenas[0], slot_credit=arenas[1]["slot_credit"])
        try:
            send(
                ops,
                wrong,
                inputs[0],
                args.ranks,
                rank,
                older.tokens_per_attention[rank],
                older.generation,
            )
        except RuntimeError as error:
            if "same registered PA slot" not in str(error):
                raise
        else:
            raise AssertionError("The A binder admitted a different slot's Credit")
        assert credit(arenas[0]) == credit(arenas[1]) == (0, 0, 0)
        emit("dual_pa_wrong_credit_rejected", rank, clean=True)
    publish(0, 0)
    publish(1, 0)
    collect(0)
    assert credit(arenas[1]) == (in_flight.generation, 0, in_flight.generation)
    publish(2, older.generation)
    collect(2)
    assert credit(arenas[1]) == (in_flight.generation, 0, in_flight.generation)
    raw = read_words(arenas[1]["return_control"])
    done = np.ndarray((half,), dtype="<u8", buffer=raw, strides=(128,)).tolist()
    assert done == [in_flight.generation if peer % 2 else 0 for peer in range(half)]
    emit(
        "dual_pa_other_window_live",
        rank,
        retired_after_reuse=reused.generation,
        live_generation=in_flight.generation,
        live_done=done,
        live_credit=0,
    )
    control.put(reused, rank, "dual_reuse_proved")
    collect(1)


def run_dual_f(args, torch, owner, arenas, control, planned, rank, device, fp8):
    half = args.ranks // 2
    relative = rank - half
    ops = torch.ops.afd_ascend
    stream = torch.npu.current_stream(device)
    qalloc = fixture_row_limit(CAPACITY * TOPK)
    slots = (0, 1, 0)
    order = (1, 0, 2) if relative % 2 else (0, 2, 1)
    for index in order:
        item = planned[index]
        phase = item.phase
        control.wait(phase, range(half), "dual_sent")
        if not relative % 2 and index == 1:
            control.wait(planned[2].phase, range(half), "dual_reuse_proved")
        arena = arenas[slots[index]]
        observation = ops.afd_ffn_poll_v2(arena["control"], args.ranks)
        selection = pick(ops, arena, observation, rank, args.ranks, phase)
        if relative == 0 and index == 0:
            wrong = arenas[1]
            bad = ops.afd_ffn_piece_plan_v2(
                wrong["buffer"],
                arena["workspace"],
                wrong["control"],
                wrong["return_control"],
                args.ranks,
                rank,
                qalloc,
            )
            assert bad[2].cpu().tolist()[0] == -1
            emit(
                "dual_pa_wrong_f_window_rejected",
                rank,
                generation=phase.generation,
                clean=True,
            )
        rank_prefix, expert_prefix, plan = ops.afd_ffn_piece_plan_v2(
            arena["buffer"],
            arena["workspace"],
            arena["control"],
            arena["return_control"],
            args.ranks,
            rank,
            qalloc,
        )
        stream.synchronize()
        check_owner(owner)
        expected = expected_recv(phase, args.ranks, rank)
        assert selection.cpu().tolist() == [
            phase.generation,
            phase.expected_sources,
            1,
            1,
        ]
        assert plan.cpu().tolist() == [
            1,
            phase.generation,
            0,
            1,
            int(expected.expert_counts.sum()),
            expected.physical_rows,
        ]
        prefix = rank_prefix, expert_prefix
        received = ops.afd_dispatch_recv_piece_v2(
            arena["buffer"],
            arena["workspace"],
            *prefix,
            arena["device_context"],
            arena["control"],
            args.ranks,
            rank,
            qalloc,
            fp8,
        )
        stream.synchronize()
        check_owner(owner)
        check_recv(
            torch, received, prefix, phase, expected, args.ranks, rank, qalloc, fp8
        )
        x = torch.empty((qalloc, HIDDEN), dtype=torch.bfloat16, device=device)
        x[: expected.physical_rows].fill_(index + 1)
        sent = ops.afd_combine_send_piece_v2(
            x,
            received[2],
            received[3],
            rank_prefix,
            arena["buffer"],
            arena["workspace"],
            arena["device_context"],
            arena["return_control"],
            args.ranks,
            rank,
        )
        stream.synchronize()
        check_owner(owner)
        check_combine_send(torch, sent, args.ranks, CAPACITY)
        del x, sent, received, rank_prefix, expert_prefix, prefix
        emit(
            "dual_pa_f_done",
            rank,
            slot=slots[index],
            generation=phase.generation,
            exact_bits=True,
        )
        control.put(phase, rank, "dual_done")
