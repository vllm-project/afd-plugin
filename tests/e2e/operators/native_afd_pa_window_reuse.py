# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Verify consecutive PA rounds reusing one real registered A5 window."""

import argparse
import hashlib
import os
import struct
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
from native_afd_dispatch_round import (
    ACL_MEMCPY_DEVICE_TO_HOST,
    ALIGNMENT,
    HIDDEN,
    TOPK,
    actual_device,
    check_combine_recv,
    check_combine_send,
    check_recv,
    device_to_host_copy,
    emit,
    expected_recv,
    import_extension,
    send_inputs,
)
from native_afd_pa_comm_rounds import (
    CAPACITY,
    GENERATION_STEP,
    RoundStore,
    check_owner,
    pick,
    plan_rounds,
    return_reference,
)

from afd_plugin.config import parse_afd_config


def read_words(tensor):
    raw = np.empty(tensor.numel(), dtype=np.uint8)
    copy = device_to_host_copy()
    if copy(
        raw.ctypes.data,
        raw.nbytes,
        tensor.data_ptr(),
        raw.nbytes,
        ACL_MEMCPY_DEVICE_TO_HOST,
    ):
        raise RuntimeError("Could not read actual PA Done or Credit")
    return raw


def credit(arena):
    return struct.unpack_from("<QQQ", read_words(arena["slot_credit"]))


def send(ops, arena, inputs, ranks, rank, count, generation):
    return ops.afd_native_dispatch_send_reuse(
        *inputs,
        arena["buffer"],
        arena["workspace"],
        arena["device_context"],
        arena["control"],
        arena["slot_credit"],
        ranks,
        rank,
        count,
        generation,
    )


def recv(ops, arena, topk, ranks, rank, count, generation):
    return ops.afd_native_combine_recv_reuse(
        topk,
        arena["buffer"],
        arena["device_context"],
        arena["return_control"],
        arena["slot_credit"],
        ranks,
        rank,
        count,
        (1 << (ranks // 2)) - 1,
        generation,
    )


def run_a(args, torch, owner, arena, control, planned, rank, device, fp8):
    ops = torch.ops.afd_ascend
    stream = torch.npu.current_stream(device)
    destinations = tuple(range(args.ranks // 2, args.ranks))
    retired = 0
    tokens = 0
    for item in planned:
        phase = item.phase
        span = item.spans[rank]
        if span is None:
            control.wait(phase, destinations, "reuse_done")
            assert credit(arena) == (retired, retired, retired)
            emit("pa_reuse_excluded_a", rank, previous_credit=retired, untouched=True)
            continue
        count = span[1] - span[0]
        inputs = send_inputs(
            torch, phase, rank, args.ranks, device, fp8, args.sf_layout
        )
        assert credit(arena) == (retired, retired, retired)
        handles = send(ops, arena, inputs, args.ranks, rank, count, phase.generation)
        stream.synchronize()
        check_owner(owner)
        assert credit(arena) == (phase.generation, retired, phase.generation)
        del handles

        premature_generation = phase.generation + GENERATION_STEP
        poison = torch.empty_like(inputs[0])
        poison.view(torch.uint8).fill_(0x5A)
        handles = send(
            ops,
            arena,
            (poison, *inputs[1:]),
            args.ranks,
            rank,
            count,
            premature_generation,
        )
        stream.synchronize()
        assert credit(arena) == (phase.generation, retired, 0)
        emit(
            "pa_reuse_early_ds_rejected",
            rank,
            generation=phase.generation,
            next_generation=premature_generation,
            words=credit(arena),
        )
        premature = recv(
            ops, arena, inputs[2], args.ranks, rank, count, phase.generation
        )
        stream.synchronize()
        assert credit(arena) == (phase.generation, retired, 0)
        del handles, premature, poison
        emit(
            "pa_reuse_early_cr_rejected",
            rank,
            generation=phase.generation,
            next_generation=premature_generation,
            reserved=phase.generation,
            credit=retired,
        )
        control.put(phase, rank, "reuse_sent")
        if rank == 0 and item.slot == 0:
            control.wait(phase, destinations[:-1], "reuse_done")
            raw = read_words(arena["return_control"])
            observed = np.ndarray(
                (len(destinations),), dtype="<u8", buffer=raw, strides=(128,)
            )
            assert (observed[:-1] == phase.generation).all() and observed[-1] == 0
            partial = recv(
                ops, arena, inputs[2], args.ranks, rank, count, phase.generation
            )
            stream.synchronize()
            assert credit(arena) == (phase.generation, retired, 0)
            del partial
            emit(
                "pa_reuse_partial_done_rejected",
                rank,
                generation=phase.generation,
                observed=observed.tolist(),
                words=credit(arena),
            )
            control.put(phase, rank, "reuse_partial_checked")
        control.wait(phase, destinations, "reuse_done")
        raw_done = read_words(arena["return_control"])
        done = np.ndarray(
            (len(destinations),), dtype="<u8", buffer=raw_done, strides=(128,)
        )
        assert (done == phase.generation).all()
        result = recv(ops, arena, inputs[2], args.ranks, rank, count, phase.generation)
        stream.synchronize()
        check_owner(owner)
        check_combine_recv(
            torch, result, inputs[2], count, return_reference(item, rank)
        )
        assert credit(arena) == (phase.generation, phase.generation, phase.generation)
        retired = phase.generation
        tokens += count
        emit(
            "pa_reuse_credit",
            rank,
            slot=0,
            logical_round=item.slot,
            generation=retired,
            done=done.tolist(),
            exact_bits=True,
            output_visible=True,
        )
        del inputs, result
    emit("pa_reuse_a_complete", rank, tokens=tokens, generation=retired)


def run_f(args, torch, owner, arena, control, planned, rank, device, fp8):
    ops = torch.ops.afd_ascend
    stream = torch.npu.current_stream(device)
    half = args.ranks // 2
    config = parse_afd_config(
        {"afd": {"num_attention_ranks": half, "num_ffn_ranks": half}}
    )
    rows = config.pa_compute_row_limit(CAPACITY * TOPK, ALIGNMENT, topk=TOPK)
    old = None
    for item in planned:
        phase = item.phase
        control.wait(phase, item.members, "reuse_sent")
        if rank == args.ranks - 1 and item.slot == 0:
            control.wait(phase, (0,), "reuse_partial_checked")
        if old is not None:
            earlier, stale_observation = old
            rejection = (
                pick(ops, arena, stale_observation, rank, args.ranks, earlier)
                .cpu()
                .tolist()
            )
            assert rejection == [earlier.generation, earlier.expected_sources, 3, -2]
        observation = ops.afd_native_ffn_poll(arena["control"], args.ranks)
        selection = pick(ops, arena, observation, rank, args.ranks, phase)
        rank_prefix, expert_prefix, plan = ops.afd_native_ffn_piece_plan(
            arena["buffer"],
            arena["workspace"],
            arena["control"],
            arena["return_control"],
            args.ranks,
            rank,
            rows,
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
        prefixes = rank_prefix, expert_prefix
        received = ops.afd_native_dispatch_recv_piece(
            arena["buffer"],
            arena["workspace"],
            *prefixes,
            arena["device_context"],
            arena["control"],
            args.ranks,
            rank,
            rows,
            fp8,
        )
        stream.synchronize()
        check_owner(owner)
        check_recv(
            torch, received, prefixes, phase, expected, args.ranks, rank, rows, fp8
        )
        x = torch.full(
            (rows, HIDDEN), item.slot + 1, device=device, dtype=torch.bfloat16
        )
        sent = ops.afd_native_combine_send_piece(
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
        control.put(phase, rank, "reuse_done")
        emit(
            "pa_reuse_f_complete",
            rank,
            slot=0,
            logical_round=item.slot,
            generation=phase.generation,
            exact_rows=expected.physical_rows,
            exact_bits=True,
        )
        old = phase, observation
        del rank_prefix, expert_prefix, prefixes, received, x, sent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--session", required=True)
    parser.add_argument("--ranks", type=int, choices=(4, 8), required=True)
    parser.add_argument(
        "--physical-devices",
        type=lambda value: list(map(int, value.split(","))),
        required=True,
    )
    parser.add_argument(
        "--case", choices=("1v3", "2v3", "empty", "dual-slot"), required=True
    )
    parser.add_argument("--dtype", choices=("bf16", "fp8"), required=True)
    parser.add_argument("--sf-layout", choices=("row", "col"), default="row")
    parser.add_argument("--load-library", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=360)
    parser.add_argument("--store-port", type=int, default=0)
    args = parser.parse_args()
    if (
        len(args.physical_devices) != args.ranks
        or len(set(args.physical_devices)) != args.ranks
    ):
        parser.error("Specify each of the assigned physical NPUs once")
    if not 1 <= args.timeout <= 600 or (not args.launch and not args.store_port):
        parser.error("Supply a bounded timeout and a launcher-owned store")
    dual = args.case == "dual-slot"
    if dual:
        from pa_dual_slot_cases import plan_dual_slot, run_dual_a, run_dual_f

        planned = plan_dual_slot(args.ranks)
    else:
        _, planned = plan_rounds(args.case, args.ranks)
    timeout = timedelta(seconds=args.timeout)
    extension = args.load_library.resolve(strict=True)

    import torch
    import torch.distributed as dist

    if args.launch:
        store = dist.TCPStore(
            "127.0.0.1", 0, world_size=None, is_master=True, timeout=timeout
        )
        child_args = [arg for arg in sys.argv[1:] if arg != "--launch"]
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node",
            str(args.ranks),
            str(Path(__file__).resolve()),
            *child_args,
            "--store-port",
            str(store.port),
        ]
        emit("launch", None, argv=command)
        return subprocess.run(command, check=True)

    import torch_npu  # noqa: F401

    rank, local, world = (
        int(os.environ[key]) for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE")
    )
    if rank != local or world != args.ranks:
        raise ValueError("Expected one selected local NPU per rank")
    torch.npu.set_device(local)
    _, physical = actual_device()
    if physical != args.physical_devices[rank]:
        raise ValueError(f"Rank {rank} is using physical NPU {physical}")
    module = import_extension(extension)
    fp8 = args.dtype == "fp8"
    device = torch.device(f"npu:{local}")
    store = dist.TCPStore(
        "127.0.0.1", args.store_port, world_size=None, is_master=False, timeout=timeout
    )
    control = RoundStore(store, args.session, timeout)
    with torch.inference_mode():
        windows = 2 if dual else 1
        owner = module.NativeAfdOwner.create(
            store, args.session, rank, world, fp8, args.timeout, False, windows
        )
        owner.wait_peer_ready(store)
        audit = owner.audit()
        arenas = tuple(owner.tensors(slot) for slot in range(windows))
        assert audit["network_layer"] == 1 and audit["capacity"] == CAPACITY
        assert audit["window_count"] == windows and audit["credit_bytes"] == 128
        for slot, arena in enumerate(arenas):
            assert arena["slot_credit"].data_ptr() == (
                arena["workspace"].data_ptr()
                + slot * audit["window_stride_bytes"]
                + audit["credit_offset"]
            )
        with extension.open("rb") as binary:
            digest = hashlib.file_digest(binary, "sha256").hexdigest()
        emit("owner_ready", rank, owner=audit, extension_sha256=digest)
        if dual and rank < world // 2:
            run_dual_a(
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
            )
        elif dual:
            run_dual_f(args, torch, owner, arenas, control, planned, rank, device, fp8)
        else:
            process = run_a if rank < world // 2 else run_f
            process(args, torch, owner, arenas[0], control, planned, rank, device, fp8)
        for arena in arenas:
            arena.clear()
        owner.close(store)
    emit("rank_pass", rank, physical_device=physical, dtype=args.dtype)


if __name__ == "__main__":
    main()
