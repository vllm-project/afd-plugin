# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Drive the private A5 PA compute-slice path and collect actual handoff evidence."""

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
from native_afd_dispatch_round import (
    ACL_MEMCPY_DEVICE_TO_HOST,
    CONTROL_ALIGNMENT_BYTES,
    DISPATCH_CONTROL_STRIDE,
    DISPATCH_READY_OFFSET,
    DispatchRound,
    RoundStore,
    actual_device,
    device_to_host_copy,
    emit,
    import_extension,
    submit_combine_recv,
    submit_send,
)
from stage4_device_adapter import (
    make_send_inputs,
    prepare_cs,
    read_inbox_ids,
    read_partial_feature_bits,
    verify_complete_cr,
)
from stage4_slice_runner import (
    FEATURES,
    GENERATION,
    SOURCE_TOKENS,
    SUPPORTED_CASES,
    fixture_for,
    pieces_for,
    verify_receipts,
)

PIECE_OFFSET_BYTES = 9 * 1024 * 1024 + 128
PIECE_LAYOUT = struct.Struct("<7Q6I12i")


def copy_bytes(tensor, offset, length):
    if offset < 0 or length < 0 or offset + length > tensor.numel():
        raise ValueError("Device byte read outside the owner tensor")
    data = np.empty(length, dtype=np.uint8)
    status = device_to_host_copy()(
        data.ctypes.data,
        length,
        tensor.data_ptr() + offset,
        length,
        ACL_MEMCPY_DEVICE_TO_HOST,
    )
    if status:
        raise RuntimeError(f"Synchronous owner read failed with ACL {status}")
    return data


def source_counts(arena, sources):
    raw = copy_bytes(arena["control"], 0, arena["control"].numel())
    counts = []
    for source in range(sources):
        start = source * DISPATCH_CONTROL_STRIDE
        generation = struct.unpack_from("<Q", raw, start + DISPATCH_READY_OFFSET)[0]
        if generation != GENERATION:
            raise ValueError(f"A{source} Ready has generation {generation}")
        counts.append(struct.unpack_from("<I", raw, start)[0])
    return counts


def read_piece(arena, prefixes):
    raw = copy_bytes(arena["workspace"], PIECE_OFFSET_BYTES, PIECE_LAYOUT.size)
    words = PIECE_LAYOUT.unpack(raw)
    addresses = [
        prefixes[0].data_ptr(),
        prefixes[1].data_ptr(),
        arena["control"].data_ptr(),
        arena["buffer"].data_ptr(),
        arena["return_control"].data_ptr(),
    ]
    if tuple(addresses) != words[1:6]:
        raise ValueError(
            "The device piece did not bind the actual input window and prefixes"
        )
    return dict(
        zip(
            (
                "generation",
                "expected_sources",
                "piece_index",
                "final_piece",
                "valid_rows",
                "physical_rows",
                "q_alloc",
                "source_begin",
                "source_count",
            ),
            (words[0], *words[7:13], words[13:17], words[17:21]),
            strict=True,
        )
    )


def read_done(arena, peer):
    return struct.unpack(
        "<Q", copy_bytes(arena["return_control"], peer * CONTROL_ALIGNMENT_BYTES, 8)
    )[0]


def check_status(owner, stream):
    stream.synchronize()
    status = owner.last_error()
    if status:
        raise RuntimeError(f"Native AFD owner reported device status {status}")


def exchange_key(phase, peer, index, source, suffix):
    return f"{phase.name}:f{peer}:piece{index}:a{source}:{suffix}"


def run_attention(
    args, torch, owner, arena, control, store, phase, fixture, rank, device, fp8
):
    ranks = fixture.geometry.ranks
    sources = fixture.geometry.sources
    stream = torch.npu.current_stream(device)
    operands = make_send_inputs(torch, fixture, rank, device, fp8, args.sf_layout)
    handles = submit_send(
        torch, arena, operands, ranks, rank, fixture.lengths[rank], GENERATION
    )
    check_status(owner, stream)
    del handles
    control.put(phase, rank, "slice_sent")
    for peer in range(sources):
        control.wait(phase, (sources + peer,), "slice_planned")
        limit = int(store.get(exchange_key(phase, peer, 0, 0, "count")))
        for index in range(limit):
            control.wait(phase, (sources + peer,), f"slice_drained_{index}")
            key = exchange_key(phase, peer, index, rank, "ids")
            ids = np.frombuffer(store.get(key), dtype="<i4").astype(np.int64)
            done = read_done(arena, peer)
            expected_done = GENERATION if index == limit - 1 else 0
            if done != expected_done:
                raise ValueError(
                    f"A{rank} observes F{peer} piece {index} Done {done}, "
                    f"expected {expected_done}"
                )
            partial = read_partial_feature_bits(
                torch, fixture, peer, rank, ids, arena["buffer"]
            )
            store.set(
                exchange_key(phase, peer, index, rank, "ack"),
                struct.pack("<Q", done) + partial.tobytes(),
            )
            control.put(phase, rank, f"slice_attested_{peer}_{index}")
    done = np.array(
        [read_done(arena, peer) for peer in range(sources)], dtype=np.uint64
    )
    if (done != GENERATION).any():
        raise ValueError("CR launched without all matching Done generations")
    outputs = submit_combine_recv(
        torch, arena, phase, operands[2], ranks, rank, local_ready=True
    )
    check_status(owner, stream)
    verify_complete_cr(torch, fixture, rank, outputs)
    count = fixture.lengths[rank]
    np.savez(
        args.receipt_dir / f"a{rank}-cr.npz",
        token_ids=np.arange(count) + rank * SOURCE_TOKENS,
        output_feature_bits=outputs[0][:count, :FEATURES]
        .contiguous()
        .view(torch.int16)
        .cpu()
        .numpy()
        .view(np.uint16),
        weights=outputs[1][:count].cpu().numpy().view(np.uint32),
        final_done_before_cr=done,
    )


def run_ffn(
    args, torch, owner, arena, control, store, phase, fixture, rank, device, fp8
):
    ranks = fixture.geometry.ranks
    sources = fixture.geometry.sources
    peer = rank - sources
    budget = fixture.geometry.q_alloc
    stream = torch.npu.current_stream(device)
    ops = torch.ops.afd_ascend
    control.wait(phase, range(sources), "slice_sent")
    observation = ops.afd_native_ffn_poll(arena["control"], ranks)
    selection = ops.afd_native_ffn_scheduler(
        arena["control"],
        arena["workspace"],
        observation,
        ranks,
        rank,
        (1 << sources) - 1,
    )
    check_status(owner, stream)
    if selection.cpu().tolist() != [GENERATION, (1 << sources) - 1, 1, 1]:
        raise ValueError("The F Scheduler did not freeze the intended generation")
    ids = read_inbox_ids(arena["buffer"], source_counts(arena, sources), fixture, fp8)
    pieces = pieces_for(fixture, peer, ids)
    np.save(args.receipt_dir / f"f{peer}-inbox.npy", ids, allow_pickle=False)
    store.set(exchange_key(phase, peer, 0, 0, "count"), str(len(pieces)))
    control.put(phase, rank, "slice_planned")
    for index, piece in enumerate(pieces):
        final = index == len(pieces) - 1
        rank_prefix, expert_prefix, plan = ops.afd_native_ffn_piece_plan(
            arena["buffer"],
            arena["workspace"],
            arena["control"],
            arena["return_control"],
            ranks,
            rank,
            budget,
        )
        check_status(owner, stream)
        plan_values = plan.cpu().tolist()
        plan_values[1] &= (1 << 64) - 1
        if plan_values != [
            1,
            GENERATION,
            index,
            int(final),
            piece.valid,
            piece.physical,
        ]:
            raise ValueError(
                f"Device slice plan {plan_values} disagrees with the independent cut"
            )
        prefixes = rank_prefix, expert_prefix
        capture = read_piece(arena, prefixes)
        dr = ops.afd_native_dispatch_recv_piece(
            arena["buffer"],
            arena["workspace"],
            *prefixes,
            arena["device_context"],
            arena["control"],
            ranks,
            rank,
            budget,
            fp8,
        )
        check_status(owner, stream)
        x, report = prepare_cs(
            torch, fixture, peer, ids, piece, capture, index, final, prefixes, dr, fp8
        )
        sent = ops.afd_native_combine_send_piece(
            x,
            dr[2],
            dr[3],
            rank_prefix,
            arena["buffer"],
            arena["workspace"],
            arena["device_context"],
            arena["return_control"],
            ranks,
            rank,
        )
        check_status(owner, stream)
        del sent
        piece_ids = ids[piece.start : piece.end]
        source_owners = piece_ids // SOURCE_TOKENS
        for source in range(sources):
            owned = piece_ids[source_owners == source].astype("<i4", copy=False)
            store.set(exchange_key(phase, peer, index, source, "ids"), owned.tobytes())
        control.put(phase, rank, f"slice_drained_{index}")
        control.wait(phase, range(sources), f"slice_attested_{peer}_{index}")
        partials = np.empty((len(piece_ids), FEATURES), dtype=np.uint16)
        done = np.empty(sources, dtype=np.uint64)
        for source in range(sources):
            ack = store.get(exchange_key(phase, peer, index, source, "ack"))
            done[source] = struct.unpack_from("<Q", ack)[0]
            partials[source_owners == source] = np.frombuffer(
                ack, dtype="<u2", offset=8
            ).reshape(-1, FEATURES)
        np.savez(
            args.receipt_dir / f"f{peer}-piece{index}.npz",
            **report,
            returned_token_ids=piece_ids,
            partial_feature_bits=partials,
            drained=[True],
            obs_after_drain=np.ones(sources, dtype=bool),
            observed_done=done,
        )
        emit(
            "pa_piece_verified",
            rank,
            index=index,
            final=final,
            generation=GENERATION,
            valid=piece.valid,
            physical=piece.physical,
            observed_done=done.tolist(),
        )
        del dr, x, plan, prefixes, rank_prefix, expert_prefix


def run_rank(args, extension):
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    rank, local, world = (
        int(os.environ[name]) for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE")
    )
    if world != args.ranks or rank != local:
        raise ValueError("Expected one local process per assigned NPU")
    torch.npu.set_device(local)
    _, physical = actual_device()
    if physical != args.physical_devices[rank]:
        raise ValueError(f"Rank {rank} loaded NPU {physical}")
    fixture = fixture_for(args.ranks, args.case)
    timeout = timedelta(seconds=args.timeout)
    store = dist.TCPStore(
        "127.0.0.1", args.store_port, world_size=None, is_master=False, timeout=timeout
    )
    control = RoundStore(store, args.session, timeout)
    device = torch.device(f"npu:{local}")
    half = fixture.geometry.sources
    phase = DispatchRound(
        args.session,
        GENERATION,
        fixture.lengths,
        (1 << half) - 1,
        0,
        capacity=SOURCE_TOKENS,
    )
    fp8 = args.dtype == "fp8"
    with extension.open("rb") as binary:
        extension_sha256 = hashlib.file_digest(binary, "sha256").hexdigest()
    emit("slice_extension", rank, extension_sha256=extension_sha256)
    with torch.inference_mode():
        owner = import_extension(extension).NativeAfdOwner.create(
            store, args.session, rank, world, fp8, args.timeout
        )
        owner.wait_peer_ready(store)
        audit = owner.audit()
        if (
            audit["network_layer"] != 1
            or audit["physical_device"] != physical
            or audit["capacity"] != SOURCE_TOKENS
        ):
            raise ValueError(
                "The actual owner is not on numeric Layer 1 and the required capacity"
            )
        emit("owner_ready", rank, owner=audit)
        arena = owner.tensors()
        run = run_attention if rank < half else run_ffn
        run(
            args, torch, owner, arena, control, store, phase, fixture, rank, device, fp8
        )
        arena.clear()
        owner.close(store)
    emit("rank_pass", rank, physical_device=physical, dtype=args.dtype)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--ranks", type=int, choices=(4, 8), required=True)
    parser.add_argument(
        "--physical-devices",
        type=lambda value: [int(v) for v in value.split(",")],
        required=True,
    )
    parser.add_argument("--session", required=True)
    parser.add_argument("--load-library", type=Path, required=True)
    parser.add_argument("--receipt-dir", type=Path, required=True)
    parser.add_argument("--case", choices=SUPPORTED_CASES, required=True)
    parser.add_argument("--dtype", choices=("bf16", "fp8"), required=True)
    parser.add_argument("--sf-layout", choices=("row", "col"), default="row")
    parser.add_argument("--timeout", type=int, default=360)
    parser.add_argument("--store-port", type=int, default=0)
    args = parser.parse_args()
    if (
        len(set(args.physical_devices)) != args.ranks
        or len(args.physical_devices) != args.ranks
    ):
        parser.error("Specify the assigned, distinct physical devices")
    if not args.launch and args.store_port == 0:
        parser.error("A rank worker needs its launcher's store port")
    if not 1 <= args.timeout <= 600:
        parser.error("Supply a bounded positive timeout")
    extension = args.load_library.resolve(strict=True)
    if not args.launch:
        return run_rank(args, extension)

    import torch.distributed as dist

    args.receipt_dir.mkdir()
    fixture = fixture_for(args.ranks, args.case)
    store = dist.TCPStore(
        "127.0.0.1",
        0,
        world_size=None,
        is_master=True,
        timeout=timedelta(seconds=args.timeout),
    )
    worker_args = [arg for arg in sys.argv[1:] if arg != "--launch"]
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node",
        str(args.ranks),
        str(Path(__file__).resolve()),
        *worker_args,
        "--store-port",
        str(store.port),
    ]
    emit("launch", None, argv=command)
    subprocess.run(command, check=True)
    receipt = {
        "ranks": args.ranks,
        "case": args.case,
        "dtype": args.dtype,
        "q_alloc": fixture.geometry.q_alloc,
        "network_layer": 1,
        "generation": GENERATION,
        "physical_devices": args.physical_devices,
        "rank_exit": [0] * args.ranks,
        "credit_available": False,
    }
    (args.receipt_dir / "launch.json").write_text(
        json.dumps(receipt, indent=2), encoding="utf-8"
    )
    verify_receipts(fixture, args.dtype, args.receipt_dir, require_credit=False)


if __name__ == "__main__":
    main()
