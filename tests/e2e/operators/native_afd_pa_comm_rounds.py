# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Validate 32K Prefill communication rounds in separate registered windows."""

import argparse
import hashlib
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from time import monotonic, sleep

import native_afd_dispatch_round
import numpy as np
from native_afd_dispatch_round import (
    ACL_MEMCPY_DEVICE_TO_HOST,
    ALIGNMENT,
    HIDDEN,
    PREFIX_SENTINEL,
    STORAGE_EXPERTS,
    TOPK,
    DispatchRound,
    RoundStore,
    actual_device,
    bf16_bits,
    check_combine_recv,
    check_combine_send,
    check_recv,
    device_to_host_copy,
    emit,
    expected_recv,
    import_extension,
    route_weights,
    send_inputs,
    submit_combine_recv,
    submit_send,
    trace_input_ready,
)

CAPACITY = 32 * 1024
GENERATION_STEP = 1 << 32
POLL_INTERVAL_SECONDS = 0.002
CASES = ("below-32k", "at-32k", "above-32k", "1v3", "2v3", "empty")


@dataclass(frozen=True)
class PlannedRound:
    slot: int
    phase: DispatchRound
    spans: tuple[tuple[int, int] | None, ...]

    @property
    def members(self):
        return tuple(
            source for source, span in enumerate(self.spans) if span is not None
        )


def case_lengths(case, sources):
    first, second, remaining = {
        "below-32k": (CAPACITY - 1, CAPACITY - 1, CAPACITY - 1),
        "at-32k": (CAPACITY, CAPACITY, CAPACITY),
        "above-32k": (CAPACITY, CAPACITY + 1, CAPACITY),
        "1v3": (CAPACITY, CAPACITY * 2 + 1, CAPACITY),
        "2v3": (CAPACITY * 2, CAPACITY * 2 + 1, CAPACITY * 2),
        "empty": (0, CAPACITY + 1, CAPACITY),
    }[case]
    return (first, second) + (remaining,) * (sources - 2)


def plan_rounds(case, ranks):
    sources = ranks // 2
    lengths = case_lengths(case, sources)
    per_source = tuple(
        tuple(
            (begin, min(begin + CAPACITY, length))
            for begin in range(0, length, CAPACITY)
        )
        for length in lengths
    )
    planned = []
    for slot in range(max(map(len, per_source))):
        spans = tuple(
            intervals[slot] if slot < len(intervals) else None
            for intervals in per_source
        )
        if case == "empty" and slot == 0:
            # An explicit empty participant still publishes Ready and consumes Done.
            spans = ((0, 0), *spans[1:])
        mask = sum(1 << source for source, span in enumerate(spans) if span is not None)
        counts = tuple(0 if span is None else span[1] - span[0] for span in spans)
        phase = DispatchRound(
            f"pa-{case}-{slot}",
            1 + slot * GENERATION_STEP,
            counts,
            mask,
            slot * CAPACITY,
            capacity=CAPACITY,
        )
        planned.append(PlannedRound(slot, phase, spans))
    return lengths, tuple(planned)


def check_plan(case, ranks, lengths, planned):
    sources = ranks // 2
    all_sources = (1 << sources) - 1
    expected_masks = {
        "below-32k": (all_sources,),
        "at-32k": (all_sources,),
        "above-32k": (all_sources, 2),
        "1v3": (all_sources, 2, 2),
        "2v3": (all_sources, all_sources, 2),
        "empty": (all_sources, 2),
    }[case]
    assert tuple(item.phase.expected_sources for item in planned) == expected_masks
    assert tuple(item.slot for item in planned) == tuple(range(len(planned)))
    generations = tuple(item.phase.generation for item in planned)
    assert generations == tuple(
        1 + slot * GENERATION_STEP for slot in range(len(planned))
    )
    for source, length in enumerate(lengths):
        cursor = 0
        for item in planned:
            span = item.spans[source]
            if span is not None:
                assert span == (cursor, min(cursor + CAPACITY, length))
                cursor = span[1]
            else:
                assert cursor == length
        assert cursor == length


def check_cpu_workload(planned, ranks):
    for item in planned:
        routed_rows = np.zeros(ranks // 2, dtype=np.int64)
        for rank in range(ranks // 2, ranks):
            expected = expected_recv(item.phase, ranks, rank)
            assert expected.physical_rows % ALIGNMENT == 0
            assert expected.physical_rows >= int(expected.expert_counts.sum())
            sources, tokens = np.divmod(expected.record_ids, CAPACITY)
            counts = np.asarray(item.phase.tokens_per_attention)
            assert (tokens < counts[sources]).all()
            assert set(sources).issubset(item.members)
            routed_rows[rank - ranks // 2] = expected.expert_counts.sum()
        assert routed_rows.sum() == sum(item.phase.tokens_per_attention) * TOPK


def verify_windows(owner, audit, planned, rank, physical_devices):
    assert audit["capacity"] == CAPACITY and audit["window_count"] == len(planned)
    stride = audit["window_stride_bytes"]
    assert stride * len(planned) == audit["arena_bytes"]
    half = len(physical_devices) // 2
    peers = set(range(half, 2 * half)) if rank < half else set(range(half))
    assert {peer["rank"] for peer in audit["opposite_role_peers"]} == peers
    for peer in audit["opposite_role_peers"]:
        assert peer["physical_device"] == physical_devices[peer["rank"]]
        assert (
            peer["window_count"] == len(planned)
            and peer["arena_bytes"] == audit["arena_bytes"]
        )
    arenas = tuple(owner.tensors(slot=item.slot) for item in planned)
    anchor = arenas[0]["workspace"].data_ptr()
    context = arenas[0]["device_context"].data_ptr()
    for slot, arena in enumerate(arenas):
        assert arena["workspace"].data_ptr() == anchor
        assert arena["device_context"].data_ptr() == context
        for name in ("control", "return_control", "buffer"):
            assert (
                arena[name].data_ptr()
                == anchor + slot * stride + audit[f"{name}_offset"]
            )
            assert arena[name].numel() == audit[f"{name}_bytes"]
            assert audit[f"{name}_offset"] + audit[f"{name}_bytes"] <= stride
    return arenas


def check_owner(owner):
    code = owner.last_error()
    if code:
        raise RuntimeError(f"Native AFD PA round kernel reported error {code}")


def return_reference(item, rank):
    def tile(begin, end):
        tokens = np.arange(begin, end)
        bits = bf16_bits(
            np.full((tokens.size, 1), TOPK * (item.slot + 1), dtype=np.float32)
        )
        weights = route_weights(tokens, np.full(tokens.size, rank), item.phase)
        return np.broadcast_to(bits, (tokens.size, HIDDEN)), weights

    return tile


def check_skipped_window(copy, arena):
    control = arena["return_control"]
    raw = np.empty(control.numel(), dtype=np.uint8)
    status = copy(
        raw.ctypes.data,
        raw.nbytes,
        control.data_ptr(),
        raw.nbytes,
        ACL_MEMCPY_DEVICE_TO_HOST,
    )
    if status or raw.any():
        raise RuntimeError(
            "An excluded A source received return control or its read failed "
            f"(ACL {status})"
        )


def run_attention(
    torch, owner, arenas, control, planned, rank, ranks, device, fp8, sf_layout, total
):
    stream = torch.npu.current_stream(device)
    ffn_ranks = tuple(range(ranks // 2, ranks))
    combined = (
        torch.empty((total, HIDDEN), device=device, dtype=torch.bfloat16),
        torch.empty((total, TOPK), device=device, dtype=torch.float32),
    )
    copy_control = device_to_host_copy()
    written = 0
    checked_spans = []
    for item, arena in zip(planned, arenas, strict=False):
        span, phase = item.spans[rank], item.phase
        if span is None:
            control.wait(phase, ffn_ranks, "pa_returned")
            check_skipped_window(copy_control, arena)
            emit(
                "pa_round_skipped",
                rank,
                slot=item.slot,
                generation=phase.generation,
                return_control_clear=True,
            )
            continue
        if rank == 0 and item.slot == 0:
            control.wait(phase, ffn_ranks[:1], "pa_pending_observed")
        begin, end = span
        count = end - begin
        assert written == begin and count == phase.tokens_per_attention[rank]
        operands = send_inputs(torch, phase, rank, ranks, device, fp8, sf_layout)
        handles = submit_send(
            torch, arena, operands, ranks, rank, count, phase.generation
        )
        stream.synchronize()
        check_owner(owner)
        for handle in handles:
            assert handle.dtype == torch.int32 and tuple(handle.shape) == (
                max(1, count),
                TOPK,
            )
        emit(
            "pa_dispatch_sent",
            rank,
            slot=item.slot,
            generation=phase.generation,
            begin=begin,
            end=end,
        )
        control.put(phase, rank, "pa_sent")
        control.wait(phase, ffn_ranks, "pa_returned")
        trace_input_ready(
            copy_control, arena, phase, rank, ranks, "PA_CR", returning=True
        )
        output = submit_combine_recv(torch, arena, phase, operands[2], ranks, rank)
        stream.synchronize()
        check_owner(owner)
        if count:
            for dst, src in zip(combined, output, strict=False):
                dst[begin:end].copy_(src[:count])
            checked_spans.append((item, span, operands[2]))
        else:
            check_combine_recv(
                torch, output, operands[2], 0, return_reference(item, rank)
            )
            emit(
                "pa_empty_source_verified",
                rank,
                slot=item.slot,
                generation=phase.generation,
            )
        written = end
        del handles, operands, output
    assert written == total
    for item, (begin, end), topk in checked_spans:
        result = tuple(tensor[begin:end] for tensor in combined)
        check_combine_recv(
            torch, result, topk, end - begin, return_reference(item, rank)
        )
        emit(
            "pa_combine_verified",
            rank,
            slot=item.slot,
            generation=item.phase.generation,
            begin=begin,
            end=end,
            exact_bits=True,
        )
    emit("pa_output_assembled", rank, tokens=written, exact_bits=True)


def pick(ops, arena, observation, rank, ranks, phase):
    return ops.afd_native_ffn_scheduler(
        arena["control"],
        arena["workspace"],
        observation,
        ranks,
        rank,
        phase.expected_sources,
    )


def wait_local_ready(ops, arena, phase, rank, ranks, timeout):
    sources = ranks // 2
    expected = [
        phase.generation if phase.expected_sources & (1 << source) else 0
        for source in range(sources)
    ]
    deadline = monotonic() + timeout
    polls = 0
    while True:
        observation = ops.afd_native_ffn_poll(arena["control"], ranks)
        seen = observation.cpu().tolist()[:sources]
        polls += 1
        if seen == expected:
            emit(
                "pa_ready_observed",
                rank,
                generation=phase.generation,
                observed=seen,
                polls=polls,
            )
            return observation
        if any(got not in (0, want) for got, want in zip(seen, expected, strict=False)):
            raise RuntimeError(
                f"Wrong Ready for {phase.name}: expected {expected}, got {seen}"
            )
        if monotonic() >= deadline:
            raise TimeoutError(
                f"Timed out on local Ready for {phase.name}: "
                f"expected {expected}, got {seen}"
            )
        sleep(POLL_INTERVAL_SECONDS)


def run_ffn(torch, owner, arenas, control, planned, rank, ranks, device, fp8):
    ops = torch.ops.afd_ascend
    first_f = ranks // 2
    experts = STORAGE_EXPERTS // ranks
    row_capacity = first_f * CAPACITY * TOPK + experts * (ALIGNMENT - 1)
    stream = torch.npu.current_stream(device)
    previous = None
    for item, arena in zip(planned, arenas, strict=False):
        phase = item.phase
        if item.slot == 0 and rank == first_f + 1:
            control.wait(phase, (first_f,), "pa_returned")
            emit("pa_ffn_resumed", rank, slot=item.slot, after_ffn=first_f)
        if item.slot == 0 and rank == first_f:
            control.wait(
                phase,
                tuple(source for source in item.members if source != 0),
                "pa_sent",
            )
            missing = ops.afd_native_ffn_poll(arena["control"], ranks)
            pending = pick(ops, arena, missing, rank, ranks, phase).cpu().tolist()
            assert missing.cpu().tolist()[:first_f] == [0] + [phase.generation] * (
                first_f - 1
            )
            assert pending == [0, 0, 0, 0], pending
            emit(
                "pa_scheduler_pending",
                rank,
                slot=item.slot,
                generation=phase.generation,
                missing_source=0,
            )
            control.put(phase, rank, "pa_pending_observed")

        observation = wait_local_ready(
            ops, arena, phase, rank, ranks, control.timeout.total_seconds()
        )
        rejection = None
        if previous is not None:
            older, old_observation = previous
            wrong_slot = (
                pick(ops, arenas[older.slot], observation, rank, ranks, phase)
                .cpu()
                .tolist()
            )
            stale = pick(ops, arena, old_observation, rank, ranks, phase).cpu().tolist()
            rejection = [older.phase.generation, older.phase.expected_sources, 3, -2]
            assert wrong_slot == stale == rejection, (wrong_slot, stale)
        selected = pick(ops, arena, observation, rank, ranks, phase)
        busy = pick(ops, arena, observation, rank, ranks, phase)
        prefixes = (
            torch.full((ranks,), PREFIX_SENTINEL, device=device, dtype=torch.int32),
            torch.full((experts,), PREFIX_SENTINEL, device=device, dtype=torch.int32),
        )
        result = ops.afd_native_dispatch_recv_scheduled(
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
        stream.synchronize()
        check_owner(owner)
        identity = [phase.generation, phase.expected_sources]
        assert selected.cpu().tolist() == identity + [1, 1]
        assert busy.cpu().tolist() == identity + [1, -1]
        expected = expected_recv(phase, ranks, rank)
        check_recv(
            torch, result, prefixes, phase, expected, ranks, rank, row_capacity, fp8
        )
        expert_x = torch.empty(
            (row_capacity, HIDDEN), dtype=torch.bfloat16, device=device
        )
        expert_x[: expected.physical_rows].fill_(item.slot + 1)
        send_buffer = ops.afd_native_combine_send_scheduled(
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
        retired = pick(ops, arena, observation, rank, ranks, phase)
        stream.synchronize()
        check_owner(owner)
        assert retired.cpu().tolist() == identity + [3, -2]
        check_combine_send(torch, send_buffer, ranks, CAPACITY)
        previous = (item, observation)
        emit(
            "pa_ffn_round_verified",
            rank,
            slot=item.slot,
            generation=phase.generation,
            members=item.members,
            records=expected.record_ids.size,
            physical_rows=expected.physical_rows,
            selected=identity + [1, 1],
            retired=identity + [3, -2],
            stale_and_wrong_slot=rejection,
            exact_bits=True,
        )
        control.put(phase, rank, "pa_returned")
        del result, expert_x, send_buffer


def run_rank(args, extension, lengths, planned):
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    rank, local, ranks = (
        int(os.environ[name]) for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE")
    )
    if not 0 <= rank < ranks or rank != local or ranks != args.physical_ranks:
        raise ValueError(
            "The PA acceptance runner requires the selected ranks on one host"
        )
    torch.npu.set_device(local)
    _, physical = actual_device()
    if physical != args.physical_devices[rank]:
        raise RuntimeError(f"Rank {rank} is on unexpected physical NPU {physical}")
    with extension.open("rb") as binary:
        digest = hashlib.file_digest(binary, "sha256").hexdigest()
    source_digests = {}
    for path in (
        Path(__file__),
        Path(native_afd_dispatch_round.__file__),
    ):
        with path.open("rb") as source:
            source_digests[path.name] = hashlib.file_digest(
                source, "sha256"
            ).hexdigest()
    emit(
        "device",
        rank,
        physical_device=physical,
        physical_ranks=ranks,
        dtype=args.dtype,
        capacity=CAPACITY,
        extension_sha256=digest,
        sf_layout=args.sf_layout,
        source_sha256=source_digests,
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
    with torch.inference_mode():
        owner = module.NativeAfdOwner.create(
            store, args.session, rank, ranks, fp8, args.timeout, False, len(planned)
        )
        owner.wait_peer_ready(store)
        audit = owner.audit()
        assert audit["network_layer"] == 1 and audit["physical_device"] == physical
        emit("owner_ready", rank, owner=audit)
        arenas = verify_windows(owner, audit, planned, rank, args.physical_devices)
        emit(
            "pa_windows_verified",
            rank,
            slots=len(arenas),
            stride_bytes=audit["window_stride_bytes"],
        )
        if rank < ranks // 2:
            run_attention(
                torch,
                owner,
                arenas,
                control,
                planned,
                rank,
                ranks,
                device,
                fp8,
                args.sf_layout,
                lengths[rank],
            )
        else:
            run_ffn(torch, owner, arenas, control, planned, rank, ranks, device, fp8)
        for arena in arenas:
            arena.clear()
        owner.close(store)
    emit("rank_pass", rank, physical_device=physical, dtype=args.dtype)


def launch(args, extension):
    import torch.distributed as dist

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
        "--case",
        args.case,
        "--store-host",
        args.store_host,
        "--store-port",
        str(store.port),
        "--timeout",
        str(args.timeout),
    ]
    emit("launch", None, argv=command)
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical-ranks", type=int, choices=(4, 8), default=4)
    parser.add_argument(
        "--physical-devices",
        type=lambda value: [int(device) for device in value.split(",")],
    )
    parser.add_argument("--dtype", choices=("bf16", "fp8"), default="bf16")
    parser.add_argument("--sf-layout", choices=("row", "col"), default="row")
    parser.add_argument("--case", choices=CASES, default="1v3")
    parser.add_argument("--session", help="Unique ASCII identifier for this launch.")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--store-host", default="127.0.0.1")
    parser.add_argument("--store-port", type=int, default=0)
    parser.add_argument("--load-library", type=Path)
    parser.add_argument("--cpu-check", action="store_true")
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()

    lengths, planned = plan_rounds(args.case, args.physical_ranks)
    check_plan(args.case, args.physical_ranks, lengths, planned)
    if args.cpu_check or args.launch:
        emit(
            "pa_round_plan",
            None,
            case=args.case,
            ranks=args.physical_ranks,
            capacity=CAPACITY,
            lengths=lengths,
            slots=[
                dict(
                    slot=item.slot,
                    members=item.members,
                    spans=item.spans,
                    generation=item.phase.generation,
                )
                for item in planned
            ],
        )
    if args.cpu_check:
        check_cpu_workload(planned, args.physical_ranks)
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
    if not 1 <= args.timeout <= 600 or not 0 <= args.store_port <= 65535:
        parser.error("Supply a supported timeout and store port")
    extension = args.load_library.resolve(strict=True)
    if args.launch:
        launch(args, extension)
    else:
        run_rank(args, extension, lengths, planned)


if __name__ == "__main__":
    main()
