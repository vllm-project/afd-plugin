# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Exercise model-layer selection from Ready metadata on two independent F streams."""

import os
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import native_afd_da_groups as da
import native_afd_dispatch_round as native
import native_afd_layered_ffn as ff
import numpy as np
from native_afd_two_executions import QUEUES, snapshot, verify_disjoint

MODEL_BY_GROUP = (1, 0)
MODEL_LAYER_COUNT = len(MODEL_BY_GROUP)


def prepare(
    ops, torch, arena, phase, rank, ranks, device, fp8, reject_out_of_range=False
):
    needed = native.expected_recv(phase, ranks, rank)
    observation = ops.afd_native_ffn_poll(arena["control"], ranks)
    if reject_out_of_range:
        invalid, invalid_layer = ops.afd_native_ffn_scheduler_layered(
            arena["control"],
            arena["workspace"],
            observation,
            ranks,
            rank,
            phase.expected_sources,
            0,
            1,
        )
        assert invalid.cpu().tolist() == [0, 0, 0, -2]
        assert invalid_layer.cpu().tolist() == [-1]
        native.emit(
            "layered_range_rejected_before_retry", rank, generation=phase.generation
        )
    selected, layer_index = ops.afd_native_ffn_scheduler_layered(
        arena["control"],
        arena["workspace"],
        observation,
        ranks,
        rank,
        phase.expected_sources,
        0,
        MODEL_LAYER_COUNT,
    )
    prefixes = ops.afd_native_ffn_piece_plan(
        arena["buffer"],
        arena["workspace"],
        arena["control"],
        arena["return_control"],
        ranks,
        rank,
        da.QALLOC,
    )
    counts = torch.full(
        (native.STORAGE_EXPERTS // ranks,), -1, dtype=torch.int64, device=device
    )
    output = ops.afd_native_dispatch_recv_piece_gmm(
        arena["buffer"],
        arena["workspace"],
        *prefixes[:2],
        arena["device_context"],
        arena["control"],
        counts,
        ranks,
        rank,
        da.QALLOC,
        fp8,
    )
    return selected, prefixes, output, counts, needed, layer_index


def finish(
    ops,
    torch,
    owner,
    arena,
    materialized,
    matrices,
    layer,
    phase,
    rank,
    ranks,
    device,
    fp8,
):
    selected, prefixes, output, counts, needed, layer_index = materialized
    recv_x, recv_sf, weights, metadata = output
    rows = needed.physical_rows
    # The layered provider reads the storage shape, so materialize one device element.
    layer_index = layer_index.clone()
    if fp8:
        x, scale = recv_x[:rows], recv_sf[:rows]
    else:
        x, scale = ff.torch_npu_mx_quant(torch, recv_x[:rows])
    sf = (
        scale.view(torch.uint8)
        .reshape(rows, native.HIDDEN // 64, 2)
        .view(torch.float8_e8m0fnu)
    )
    w13, scale13, w2, scale2 = matrices
    gate, gate_sf = ops.gmm_swiglu_quant_v2_layered(
        x, w13, scale13, [], sf, counts, layer_index, 2, 2, 1
    )
    (projection,) = ops.grouped_matmul_layered(
        [gate], w2, [], scale2, layer_index, counts, gate_sf, 1
    )
    assert projection.dtype == torch.bfloat16 and projection.shape == (
        rows,
        native.HIDDEN,
    )
    weighted = torch.empty(
        (da.QALLOC, native.HIDDEN), dtype=torch.bfloat16, device=device
    )
    weighted[:rows] = (projection.float() * weights[:rows, None]).bfloat16()
    sent = ops.afd_native_combine_send_piece(
        weighted,
        weights,
        metadata,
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
    assert selected.cpu().tolist() == [phase.generation, phase.expected_sources, 1, 1]
    assert layer_index.cpu().tolist() == [layer]
    assert prefixes[2].cpu().tolist() == [
        1,
        phase.generation,
        0,
        1,
        int(needed.expert_counts.sum()),
        rows,
    ]
    mapped = metadata[: needed.record_ids.size].cpu().numpy()
    positions, record_index, sources, tokens, original_weights = native.landed_rows(
        phase, needed, ranks, rank, mapped
    )
    local_count = native.STORAGE_EXPERTS // ranks
    routes = (
        native.expert_routes(tokens, sources[:, None], ranks, phase)
        - rank * local_count
    )
    experts = routes[(routes >= 0) & (routes < local_count)]
    golden = ff.expected_value(
        tokens[record_index], sources[record_index], experts, layer
    )
    actual = projection[:, 0].cpu().float().numpy()[positions]
    ends = (needed.expert_prefix + native.ALIGNMENT - 1) & -native.ALIGNMENT
    np.testing.assert_array_equal(counts.cpu().numpy(), np.diff(np.r_[0, ends]))
    np.testing.assert_array_equal(
        weights[positions.tolist()].cpu().numpy().view(np.uint32),
        original_weights.view(np.uint32),
    )
    native.check_combine_send(torch, sent, ranks, da.CAPACITY)
    native.emit(
        "layered_ffn_f",
        rank,
        layer=layer,
        generation=phase.generation,
        rows=rows,
        mxfp8_from_ds=fp8,
        device_group_list=True,
        group_list_type="counts",
        weighted_once=True,
        selector_from_scheduler=True,
        maximum_absolute_error=float(np.abs(actual - golden).max()),
        max_tolerance_use=ff.tolerance_use(actual, golden),
    )


def on_attention(torch, owner, arenas, store, phases, rank, ranks, device, fp8):
    stream = torch.npu.current_stream(device)
    payloads = []
    for group, (arena, phase) in enumerate(zip(arenas, phases, strict=True)):
        inputs = ff.dispatch_inputs(torch, phase, rank, ranks, device, fp8)
        torch.ops.afd_ascend.afd_native_dispatch_send_layered(
            *inputs,
            arena["buffer"],
            arena["workspace"],
            arena["device_context"],
            arena["control"],
            None,
            ranks,
            rank,
            phase.tokens_per_attention[rank],
            phase.generation,
            MODEL_BY_GROUP[group],
        )
        stream.synchronize()
        assert owner.last_error() == 0
        payloads.append(inputs)
        store.put(phase, rank, "layered_sent")
    for layer in (1, 0):
        arena, phase = arenas[layer], phases[layer]
        store.wait(phase, range(ranks // 2, ranks), "layered_returned")
        assert da.actual_done(arena, ranks) == [phase.generation] * (ranks // 2)
        topk = payloads[layer][2]
        output = native.submit_combine_recv(
            torch, arena, phase, topk, ranks, rank, local_ready=True
        )
        stream.synchronize()
        assert owner.last_error() == 0
        ff.check_attention(torch, output, phase, rank, ranks, MODEL_BY_GROUP[layer])
        if layer == 1:
            older_done = da.actual_done(arenas[0], ranks)
            assert older_done == [0] * (ranks // 2)
            native.emit(
                "layered_newer_received_first",
                rank,
                older_done=older_done,
                newer_generation=phase.generation,
            )
            store.put(phase, rank, "layered_newer_consumed")


def on_ffn(torch, owner, arenas, streams, store, phases, rank, ranks, device, fp8):
    ops = torch.ops.afd_ascend
    matrices = ff.layered_weights(torch, device, native.STORAGE_EXPERTS // ranks)
    torch.npu.current_stream(device).synchronize()
    for phase in phases:
        store.wait(phase, range(ranks // 2), "layered_sent")
    initial = [snapshot(torch, streams, arenas, group) for group in ff.LAYERS]
    verify_disjoint(initial)
    with torch.npu.stream(streams[0]):
        older = prepare(
            ops,
            torch,
            arenas[0],
            phases[0],
            rank,
            ranks,
            device,
            fp8,
            reject_out_of_range=True,
        )
        streams[0].synchronize()
    np.testing.assert_array_equal(snapshot(torch, streams, arenas, 0), initial[0])
    with torch.npu.stream(streams[1]):
        newer = prepare(ops, torch, arenas[1], phases[1], rank, ranks, device, fp8)
        finish(
            ops,
            torch,
            owner,
            arenas[1],
            newer,
            matrices,
            MODEL_BY_GROUP[1],
            phases[1],
            rank,
            ranks,
            device,
            fp8,
        )
    store.put(phases[1], rank, "layered_returned")
    store.wait(phases[1], range(ranks // 2), "layered_newer_consumed")
    after_new = [snapshot(torch, streams, arenas, group) for group in ff.LAYERS]
    np.testing.assert_array_equal(after_new[0], initial[0])
    assert (after_new[1][:, 8] != initial[1][:, 8]).any()
    del newer
    with torch.npu.stream(streams[0]):
        finish(
            ops,
            torch,
            owner,
            arenas[0],
            older,
            matrices,
            MODEL_BY_GROUP[0],
            phases[0],
            rank,
            ranks,
            device,
            fp8,
        )
    store.put(phases[0], rank, "layered_returned")
    final = [snapshot(torch, streams, arenas, group) for group in ff.LAYERS]
    verify_disjoint(final)
    np.testing.assert_array_equal(final[1], after_new[1])
    assert (final[0][:, 8] != initial[0][:, 8]).any()
    for group in final:
        np.testing.assert_array_equal(group[:, 8] >> np.uint64(32), group[:, 9])
    np.savez(
        f"queue-r{rank}.npz",
        initial=np.stack(initial),
        after_other=np.stack(after_new),
        final=np.stack(final),
    )
    native.emit(
        "layered_queue_isolation",
        rank,
        old_dr_before_new=True,
        new_cr_before_old_cs=True,
        physical_groups=2,
        local_queues=2 * QUEUES,
        both_drained=True,
    )


def run_rank(args, extension):
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    if args.case != "ready" or args.sf_layout != "row":
        raise ValueError(
            "The combined layered fixture requires the ready case and row scale layout"
        )
    rank, local, ranks = (
        int(os.environ[name]) for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE")
    )
    assert rank == local and ranks == args.ranks
    torch.npu.set_device(local)
    _, physical = native.actual_device()
    assert physical == args.devices[rank]
    api = native.import_extension(extension)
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
    base, _ = da.fixture(ranks, "ready")
    phases = tuple(
        replace(base, generation=1 + layer * da.HIGH_WORD) for layer in ff.LAYERS
    )
    source = rank < ranks // 2
    with torch.inference_mode():
        owner = api.NativeAfdOwner.create(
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
        audit = owner.audit()
        assert audit["network_layer"] == 1 and audit["physical_device"] == physical
        assert audit["execution_groups"] == (1 if source else 2)
        assert audit["local_jetty_count"] == (QUEUES if source else 2 * QUEUES)
        native.emit("owner_ready", rank, owner=audit)
        default = torch.npu.current_stream(device)
        streams = (
            (default, default)
            if source
            else tuple(torch.npu.Stream(device=device) for _ in ff.LAYERS)
        )
        arenas = []
        for group, stream in enumerate(streams):
            with torch.npu.stream(stream):
                arenas.append(owner.tensors(slot=group))
        if source:
            on_attention(torch, owner, arenas, store, phases, rank, ranks, device, fp8)
        else:
            on_ffn(
                torch, owner, arenas, streams, store, phases, rank, ranks, device, fp8
            )
        for arena in arenas:
            arena.clear()
        owner.close(kv)
    native.emit("rank_pass", rank, physical_device=physical, dtype=args.dtype)


if __name__ == "__main__":
    da.main(run_rank, Path(__file__))
