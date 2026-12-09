# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Check independent F-local DA grouping with the registered Native AFD operators."""

import argparse
import hashlib
import os
import subprocess
import sys
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import native_afd_dispatch_round as native
import numpy as np
from da_group_oracle import Batch, Member, select_ready_batches

CAPACITY = 32 * 1024
QALLOC = 235936
HIGH_WORD = 1 << 32
CASES = ("ready", "capacity", "empty")


def fixture(ranks, case):
    sources = ranks // 2
    lengths = (47, 49, 43, 53)[:sources]
    if case == "empty":
        lengths = (0, *lengths[1:])
    generations = tuple(1 + source * HIGH_WORD for source in range(sources))
    base = native.DispatchRound(
        f"da-{case}",
        1,
        lengths,
        (1 << sources) - 1,
        0,
        capacity=CAPACITY,
        source_expert_stride=13 if case == "capacity" else 0,
    )
    return base, generations


def independent_plan(base, generations, ranks, rank, eligible, budget):
    pending = []
    choices = set()
    for source, generation in enumerate(generations):
        if eligible & (1 << source):
            single = replace(base, expected_sources=1 << source)
            histogram = native.expected_recv(single, ranks, rank).expert_counts
            member = Member(source, 0, generation, tuple(map(int, histogram)))
            pending.append(Batch(source, source, 0, "same-layer", (member,)))
            choices.add(member.identity)
    selected, deferred, rejected, _ = select_ready_batches(
        pending, choices, budget, native.ALIGNMENT
    )
    sources = sum(1 << batch.dp for batch in selected)
    return (
        sources,
        tuple(batch.dp for batch in deferred),
        tuple(batch.dp for batch in rejected),
    )


def capacity_budget(base, generations, ranks, rank, case):
    if case != "capacity":
        return QALLOC
    return max(
        native.expected_recv(
            replace(base, expected_sources=1 << source), ranks, rank
        ).physical_rows
        for source in range(len(generations))
    )


def cpu_check(ranks, case):
    base, generations = fixture(ranks, case)
    for rank in range(ranks // 2, ranks):
        qalloc = capacity_budget(base, generations, ranks, rank, case)
        ready = base.expected_sources
        groups = []
        while ready:
            mask, deferred, rejected = independent_plan(
                base, generations, ranks, rank, ready, qalloc
            )
            assert mask and not rejected
            assert mask | sum(1 << source for source in deferred) == ready
            groups.append(mask)
            ready &= ~mask
        if case == "capacity":
            assert len(groups) > 1, (ranks, rank, qalloc, groups)
        else:
            assert groups == [base.expected_sources]
        native.emit(
            "da_cpu_groups",
            rank,
            case=case,
            qalloc=qalloc,
            groups=groups,
            generations=generations,
        )


def phase_for(base, generations, mask):
    return replace(
        base,
        expected_sources=mask,
        generation=max(
            generation
            for source, generation in enumerate(generations)
            if mask & (1 << source)
        ),
    )


def actual_done(arena, ranks):
    value = arena["return_control"]
    raw = np.empty(value.numel(), dtype=np.uint8)
    copy = native.device_to_host_copy()
    code = copy(
        raw.ctypes.data,
        raw.nbytes,
        value.data_ptr(),
        raw.nbytes,
        native.ACL_MEMCPY_DEVICE_TO_HOST,
    )
    if code:
        raise RuntimeError(f"DA Done read failed with ACL code {code}")
    return np.ndarray(
        (ranks // 2,),
        dtype="<u8",
        buffer=raw,
        strides=(native.CONTROL_ALIGNMENT_BYTES,),
    ).tolist()


def attention(
    torch, owner, arena, store, base, generations, rank, ranks, device, args, fp8
):
    first_f = ranks // 2
    if rank:
        store.wait(base, (first_f,), "da_first_group")
    count = base.tokens_per_attention[rank]
    phase = replace(base, generation=generations[rank])
    operands = native.send_inputs(
        torch, phase, rank, ranks, device, fp8, args.sf_layout
    )
    native.submit_send(torch, arena, operands, ranks, rank, count, phase.generation)
    torch.npu.current_stream(device).synchronize()
    assert owner.last_error() == 0
    native.emit(
        "da_sent",
        rank,
        token_count=count,
        generation=phase.generation,
        transport_window=0,
    )
    store.put(base, rank, "da_sent")
    store.wait(base, range(first_f, ranks), "da_returned_all")
    observed = actual_done(arena, ranks)
    assert observed == [phase.generation] * first_f, (rank, observed)
    values = native.submit_combine_recv(
        torch, arena, phase, operands[2], ranks, rank, local_ready=True
    )
    torch.npu.current_stream(device).synchronize()
    assert owner.last_error() == 0
    native.check_combine_recv(
        torch,
        values,
        operands[2],
        count,
        native.return_reference(phase, rank, ranks, mock=True),
    )
    native.emit(
        "da_cr_checked",
        rank,
        token_count=count,
        done=observed,
        generation=phase.generation,
        exact_bits=True,
        reused_window=False,
    )


def ffn(torch, owner, arena, store, base, generations, rank, ranks, device, args, fp8):
    first_f = ranks // 2
    capacity = capacity_budget(base, generations, ranks, rank, args.case)
    ops = torch.ops.afd_ascend
    stream = torch.npu.current_stream(device)
    groups = []
    processed = 0

    def poll(expected):
        obs = ops.afd_native_ffn_poll(arena["control"], ranks)
        observed = obs.cpu().tolist()[:first_f]
        assert observed == expected, (rank, observed, expected)
        return obs

    def select(observation, rows, eligible):
        return (
            ops.afd_native_ffn_scheduler_da(
                arena["control"],
                arena["workspace"],
                observation,
                ranks,
                rank,
                eligible,
                rows,
            )
            .cpu()
            .tolist()
        )

    def compute(observation, ready):
        nonlocal processed
        available = ready & ~processed
        mask, deferred, rejected = independent_plan(
            base, generations, ranks, rank, available, capacity
        )
        assert mask and not rejected
        phase = phase_for(base, generations, mask)
        observed = select(observation, capacity, base.expected_sources)
        assert observed == [phase.generation, mask, 1, 1], (observed, phase)
        busy = select(observation, capacity, base.expected_sources)
        assert busy == [phase.generation, mask, 1, -1], busy
        prefixes = tuple(
            torch.full((n,), native.PREFIX_SENTINEL, dtype=torch.int32, device=device)
            for n in (ranks, native.STORAGE_EXPERTS // ranks)
        )
        result = ops.afd_native_dispatch_recv_da(
            arena["buffer"],
            arena["workspace"],
            *prefixes,
            arena["device_context"],
            arena["control"],
            ranks,
            rank,
            capacity,
            fp8,
        )
        stream.synchronize()
        assert owner.last_error() == 0
        expected = native.expected_recv(phase, ranks, rank)
        native.check_recv(
            torch, result, prefixes, phase, expected, ranks, rank, capacity, fp8
        )
        expert_x = torch.ones(
            (capacity, native.HIDDEN), device=device, dtype=torch.bfloat16
        )
        sent = ops.afd_native_combine_send_da(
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
        assert owner.last_error() == 0
        native.check_combine_send(torch, sent, ranks, CAPACITY)
        processed |= mask
        groups.append(mask)
        native.emit(
            "da_group_checked",
            rank,
            mask=mask,
            qalloc=capacity,
            physical_rows=expected.physical_rows,
            member_generations=[
                generations[src] for src in range(first_f) if mask & (1 << src)
            ],
            deferred=deferred,
            slot=0,
            exact_bits=True,
            f_local=True,
        )

    if rank == first_f:
        store.wait(base, (0,), "da_sent")
        early = poll([generations[0], *([0] * (first_f - 1))])
        if base.tokens_per_attention[0] and args.case == "capacity":
            assert select(early, native.ALIGNMENT, 1) == [0, 0, 0, -3]
            native.emit(
                "da_whole_admission_rejected",
                rank,
                qalloc=native.ALIGNMENT,
                no_active=True,
            )
        compute(early, 1)
        store.put(base, rank, "da_first_group")
    store.wait(base, range(first_f), "da_sent")
    full = poll(list(generations))
    while processed != base.expected_sources:
        compute(full, base.expected_sources)
    idle = select(full, capacity, base.expected_sources)
    assert idle[2:] == [3, 0], idle
    old_mode = (
        ops.afd_native_ffn_scheduler(
            arena["control"], arena["workspace"], full, ranks, rank, 1
        )
        .cpu()
        .tolist()
    )
    assert old_mode[2:] == [3, -2], old_mode
    native.emit(
        "da_retired",
        rank,
        groups=groups,
        consumed_retry_rejected=True,
        wrong_pa_mode_rejected=True,
    )
    store.put(base, rank, "da_returned_all")


def run_rank(args, extension):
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
    base, generations = fixture(ranks, args.case)
    with extension.open("rb") as library:
        native.emit(
            "device",
            rank,
            physical_device=physical,
            dtype=args.dtype,
            extension_sha256=hashlib.file_digest(library, "sha256").hexdigest(),
        )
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
    fp8 = args.dtype == "fp8"
    device = torch.device(f"npu:{local}")
    with torch.inference_mode():
        owner = module.NativeAfdOwner.create(
            kv, args.session, rank, ranks, fp8, args.timeout, False, 1
        )
        owner.wait_peer_ready(kv)
        audit = owner.audit()
        assert audit["network_layer"] == 1 and audit["physical_device"] == physical
        assert audit["capacity"] == CAPACITY and audit["window_count"] == 1
        native.emit("owner_ready", rank, owner=audit)
        arena = owner.tensors()
        if rank < ranks // 2:
            attention(
                torch,
                owner,
                arena,
                store,
                base,
                generations,
                rank,
                ranks,
                device,
                args,
                fp8,
            )
        else:
            ffn(
                torch,
                owner,
                arena,
                store,
                base,
                generations,
                rank,
                ranks,
                device,
                args,
                fp8,
            )
        arena.clear()
        owner.close(kv)
    native.emit("rank_pass", rank, physical_device=physical, dtype=args.dtype)


def main(rank_entry=run_rank, runner_path=Path(__file__)):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks", type=int, choices=(4, 8), required=True)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--dtype", choices=("bf16", "fp8"), default="bf16")
    parser.add_argument("--sf-layout", choices=("row", "col"), default="row")
    parser.add_argument(
        "--physical-devices",
        dest="devices",
        type=lambda s: tuple(map(int, s.split(","))),
    )
    parser.add_argument("--session")
    parser.add_argument("--timeout", type=int, default=360)
    parser.add_argument("--store-port", type=int, default=0)
    parser.add_argument("--load-library", type=Path)
    parser.add_argument("--cpu-check", action="store_true")
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    if args.cpu_check:
        cpu_check(args.ranks, args.case)
        return
    if (
        args.devices is None
        or len(set(args.devices)) != args.ranks
        or len(args.devices) != args.ranks
    ):
        parser.error("Specify every allocated physical device")
    if not args.session or not args.load_library or not 1 <= args.timeout <= 420:
        parser.error("Specify the session, extension and supported timeout")
    extension = args.load_library.resolve(strict=True)
    if args.launch:
        import torch.distributed as dist

        kv = dist.TCPStore(
            "127.0.0.1",
            0,
            world_size=None,
            is_master=True,
            timeout=timedelta(seconds=args.timeout),
            wait_for_workers=False,
        )
        children = [arg for arg in sys.argv[1:] if arg != "--launch"]
        argv = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node",
            str(args.ranks),
            str(runner_path.resolve()),
            *children,
            "--store-port",
            str(kv.port),
        ]
        native.emit("launch", None, argv=argv)
        subprocess.run(argv, check=True, timeout=args.timeout + 90)
    elif not args.store_port:
        parser.error("A rank requires the launcher TCPStore port")
    else:
        rank_entry(args, extension)


if __name__ == "__main__":
    main()
