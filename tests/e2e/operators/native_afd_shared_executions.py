# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Check one AFD owner with one A queue set and two isolated F execution sets."""

from dataclasses import replace
from hashlib import file_digest
from pathlib import Path

import native_afd_da_groups as da
import native_afd_dispatch_round as native
import numpy as np
from native_afd_two_executions import QUEUE_ID_COLUMNS, QUEUES, attention, ffn, snapshot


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
    first_f = ranks // 2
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
        owner = module.NativeAfdOwner.create(
            kv,
            args.session,
            rank,
            ranks,
            fp8,
            args.timeout,
            False,
            2,
            execution_groups=2,
        )
        owner.wait_peer_ready(kv)
        report = owner.audit()
        assert report["network_layer"] == 1 and report["physical_device"] == physical
        assert report["execution_groups"] == (1 if rank < first_f else 2)
        assert report["local_jetty_count"] == QUEUES * report["execution_groups"]
        for peer in report["opposite_role_peers"]:
            assert peer["local_jetty_count"] == (
                QUEUES * 2 if rank < first_f else QUEUES
            )
        default = torch.npu.current_stream(device)
        streams = (
            (default, default)
            if rank < first_f
            else tuple(torch.npu.Stream(device=device) for _ in range(2))
        )
        arenas = []
        for group, stream in enumerate(streams):
            with torch.npu.stream(stream):
                arenas.append(owner.tensors(slot=group))
        assert (
            arenas[1]["buffer"].data_ptr() - arenas[0]["buffer"].data_ptr()
            == report["window_stride_bytes"]
        )
        native.emit("shared_owner_selected", rank, owner=report, window_count=2)
        if rank < first_f:
            assert (
                arenas[0]["workspace"].data_ptr() == arenas[1]["workspace"].data_ptr()
            )
            assert (
                arenas[0]["device_context"].data_ptr()
                == arenas[1]["device_context"].data_ptr()
            )
            with torch.npu.stream(default):
                auxiliary = owner.audit_auxiliary_attention_queues()
                overlays = (arenas[0], {"device_context": auxiliary})
                before = [
                    snapshot(torch, streams, overlays, index) for index in range(2)
                ]
                np.testing.assert_array_equal(
                    before[0][:, QUEUE_ID_COLUMNS], before[1][:, QUEUE_ID_COLUMNS]
                )
                del auxiliary, overlays
            native.emit(
                "tx_attention_single_jetty_set",
                rank,
                matched_queues=QUEUES,
                shared_endpoints=True,
            )
            attention(
                torch,
                rank,
                ranks,
                device,
                (owner, owner),
                arenas,
                streams,
                store,
                phases,
                args,
                fp8,
            )
        else:
            assert (
                arenas[1]["workspace"].data_ptr() - arenas[0]["workspace"].data_ptr()
                == report["window_stride_bytes"]
            )
            assert (
                arenas[0]["device_context"].data_ptr()
                != arenas[1]["device_context"].data_ptr()
            )
            ffn(
                torch,
                rank,
                ranks,
                device,
                (owner, owner),
                arenas,
                streams,
                store,
                phases,
                fp8,
            )
        for arena in arenas:
            arena.clear()
        owner.close(kv)
    native.emit("rank_pass", rank, physical_device=physical, dtype=args.dtype)


if __name__ == "__main__":
    da.main(run_rank, Path(__file__))
