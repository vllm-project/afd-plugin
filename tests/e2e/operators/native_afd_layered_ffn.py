# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Run the Native AFD chain with the A5 MXFP8 layered FFN providers."""

from dataclasses import replace
from pathlib import Path

import native_afd_da_groups as da
import native_afd_dispatch_round as native
import numpy as np

MX_GROUP = 32
SF_ONE = 127
FP8_ONE = 0x38
FP8_HALF = 0x30
FP8_TWO = 0x40
INTERMEDIATE = 256
LAYERS = (0, 1)
REL_TOL = 0.08
ABS_TOL = 0.008


def stimulus_tokens(tokens, rank):
    return (1 + (tokens + rank) % 2).astype(np.float32), (1 + tokens % 2).astype(
        np.float32
    )


def expected_value(tokens, rank, experts, layer):
    gate, up = stimulus_tokens(tokens, rank)
    gate *= 1.0 if layer == 0 else 0.5
    swiglu = gate * up / (1 + np.exp(-gate))
    return swiglu * (0.5 if layer == 0 else 1.0) * (1 + experts % 2)


def tolerance_use(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=REL_TOL, atol=ABS_TOL)
    return float(
        (np.abs(actual - expected) / (np.abs(expected) * REL_TOL + ABS_TOL)).max()
    )


def dispatch_inputs(torch, phase, rank, ranks, device, fp8):
    count = phase.tokens_per_attention[rank]
    assert count > 0
    tokens = np.arange(count)
    x0, x1 = stimulus_tokens(tokens, rank)
    values = torch.zeros((count, native.HIDDEN), dtype=torch.float32)
    values[:, 0] = torch.from_numpy(x0)
    values[:, MX_GROUP] = torch.from_numpy(x1)
    scales = torch.full((count, native.HIDDEN // MX_GROUP), SF_ONE, dtype=torch.uint8)
    if fp8:
        # Both bytes in the first pack contribute to a different live input.
        values[:, 0] *= 0.5
        values[:, MX_GROUP] *= 2
        scales[:, 0] += 1
        scales[:, 1] -= 1
        values = (
            values.to(torch.float8_e4m3fn)
            .view(torch.uint8)
            .to(device)
            .view(torch.float8_e4m3fn)
        )
        scales = scales.view(torch.int16).to(device)
    else:
        values = values.to(torch.bfloat16).to(device)
        scales = torch.zeros((1, 1), dtype=torch.int16, device=device)
    topk = native.expert_routes(tokens, rank, ranks, phase)
    weights = native.route_weights(tokens, np.full(count, rank), phase)
    return (
        values,
        scales,
        torch.from_numpy(topk).to(device),
        torch.from_numpy(weights).to(device),
    )


def layered_weights(torch, device, experts):
    gate_weight, gate_scale, proj_weight, proj_scale = [], [], [], []
    for layer in LAYERS:
        w13 = torch.zeros(
            (experts, native.HIDDEN, INTERMEDIATE * 2), dtype=torch.uint8, device=device
        )
        w13[:, 0, 0] = FP8_ONE if layer == 0 else FP8_HALF
        w13[:, MX_GROUP, INTERMEDIATE] = FP8_ONE
        w2 = torch.zeros(
            (experts, INTERMEDIATE, native.HIDDEN), dtype=torch.uint8, device=device
        )
        w2[:, 0, 0] = FP8_HALF if layer == 0 else FP8_ONE
        w2[1::2, 0, 0] = FP8_ONE if layer == 0 else FP8_TWO
        gate_weight.append(w13.view(torch.float8_e4m3fn))
        proj_weight.append(w2.view(torch.float8_e4m3fn))
        gate_scale.append(
            torch.full(
                (experts, native.HIDDEN // 64, 2 * INTERMEDIATE, 2),
                SF_ONE,
                dtype=torch.uint8,
                device=device,
            ).view(torch.float8_e8m0fnu)
        )
        proj_scale.append(
            torch.full(
                (experts, INTERMEDIATE // 64, native.HIDDEN, 2),
                SF_ONE,
                dtype=torch.uint8,
                device=device,
            ).view(torch.float8_e8m0fnu)
        )
    return gate_weight, gate_scale, proj_weight, proj_scale


def check_attention(torch, result, phase, rank, ranks, layer):
    values, topk_weights = result
    count = phase.tokens_per_attention[rank]
    assert values.shape == (count, native.HIDDEN) and values.dtype == torch.bfloat16
    weights = native.route_weights(np.arange(count), np.full(count, rank), phase)
    np.testing.assert_array_equal(
        topk_weights.cpu().numpy().view(np.uint32), weights.view(np.uint32)
    )
    x = values.cpu().float().numpy()
    np.testing.assert_array_equal(x[:, 1:], 0)
    tokens = np.arange(count)[:, None]
    routes = native.expert_routes(tokens.ravel(), rank, ranks, phase)
    ideal = (expected_value(tokens, rank, routes, layer) * weights).sum(axis=1)
    error_budget = tolerance_use(x[:, 0], ideal)
    native.emit(
        "layered_ffn_attention",
        rank,
        layer=layer,
        generation=phase.generation,
        tokens=count,
        maximum_absolute_error=float(np.abs(x[:, 0] - ideal).max()),
        max_tolerance_use=error_budget,
        weights_exact=True,
    )


def attention(torch, owner, arenas, pending, phases, rank, ranks, device, fp8):
    stream = torch.npu.current_stream(device)
    for layer, (arena, phase) in enumerate(zip(arenas, phases, strict=False)):
        inputs = dispatch_inputs(torch, phase, rank, ranks, device, fp8)
        native.submit_send(
            torch,
            arena,
            inputs,
            ranks,
            rank,
            phase.tokens_per_attention[rank],
            phase.generation,
        )
        stream.synchronize()
        assert owner.last_error() == 0
        pending.put(phase, rank, "ffn_input_dispatched")
        pending.wait(phase, range(ranks // 2, ranks), "ffn_compute_returned")
        assert da.actual_done(arena, ranks) == [phase.generation] * (ranks // 2)
        result = native.submit_combine_recv(
            torch, arena, phase, inputs[2], ranks, rank, local_ready=True
        )
        stream.synchronize()
        assert owner.last_error() == 0
        check_attention(torch, result, phase, rank, ranks, layer)


def ffn(torch, owner, arenas, pending, phases, rank, ranks, device, fp8):
    ops = torch.ops.afd_ascend
    experts = native.STORAGE_EXPERTS // ranks
    matrices = layered_weights(torch, device, experts)
    stream = torch.npu.current_stream(device)
    for layer, (arena, phase) in enumerate(zip(arenas, phases, strict=False)):
        pending.wait(phase, range(ranks // 2), "ffn_input_dispatched")
        observation = ops.afd_native_ffn_poll(arena["control"], ranks)
        selected = ops.afd_native_ffn_scheduler(
            arena["control"],
            arena["workspace"],
            observation,
            ranks,
            rank,
            phase.expected_sources,
        )
        assert selected.cpu().tolist() == [
            phase.generation,
            phase.expected_sources,
            1,
            1,
        ]
        prefixes = ops.afd_native_ffn_piece_plan(
            arena["buffer"],
            arena["workspace"],
            arena["control"],
            arena["return_control"],
            ranks,
            rank,
            da.QALLOC,
        )
        expected = native.expected_recv(phase, ranks, rank)
        assert prefixes[2].cpu().tolist() == [
            1,
            phase.generation,
            0,
            1,
            int(expected.expert_counts.sum()),
            expected.physical_rows,
        ]
        group_list = torch.full((experts,), -1, dtype=torch.int64, device=device)
        recv_x, recv_sf, recv_weights, metadata = (
            ops.afd_native_dispatch_recv_piece_gmm(
                arena["buffer"],
                arena["workspace"],
                *prefixes[:2],
                arena["device_context"],
                arena["control"],
                group_list,
                ranks,
                rank,
                da.QALLOC,
                fp8,
            )
        )
        rows = expected.physical_rows
        layer_index = torch.full((1,), layer, dtype=torch.int64, device=device)
        if fp8:
            x = recv_x[:rows]
            x_scale = (
                recv_sf[:rows].view(torch.uint8).reshape(rows, native.HIDDEN // 64, 2)
            )
            x_scale = x_scale.view(torch.float8_e8m0fnu)
        else:
            x, x_scale = torch_npu_mx_quant(torch, recv_x[:rows])
            x_scale = (
                x_scale.view(torch.uint8)
                .reshape(rows, native.HIDDEN // 64, 2)
                .view(torch.float8_e8m0fnu)
            )
        gate, gate_sf = ops.gmm_swiglu_quant_v2_layered(
            x,
            matrices[0],
            matrices[1],
            [],
            x_scale,
            group_list,
            layer_index,
            2,
            2,
            1,
        )
        (projection,) = ops.grouped_matmul_layered(
            [gate],
            matrices[2],
            [],
            matrices[3],
            layer_index,
            group_list,
            gate_sf,
            1,
        )
        assert projection.dtype == torch.bfloat16 and projection.shape == (
            rows,
            native.HIDDEN,
        )
        mapped = metadata[: expected.record_ids.size].cpu().numpy()
        positions, records, sources, tokens, weights = native.landed_rows(
            phase, expected, ranks, rank, mapped
        )
        actual = projection[:, 0].cpu().float().numpy()
        routes = (
            native.expert_routes(tokens, sources[:, None], ranks, phase)
            - rank * experts
        )
        local_experts = routes[(routes >= 0) & (routes < experts)]
        golden = expected_value(tokens[records], sources[records], local_experts, layer)
        error_budget = tolerance_use(actual[positions], golden)
        ends = (expected.expert_prefix + native.ALIGNMENT - 1) & -native.ALIGNMENT
        np.testing.assert_array_equal(group_list.cpu().numpy(), np.diff(np.r_[0, ends]))
        np.testing.assert_array_equal(
            recv_weights[positions.tolist()].cpu().numpy().view(np.uint32),
            weights.view(np.uint32),
        )
        weighted = torch.empty(
            (da.QALLOC, native.HIDDEN), dtype=torch.bfloat16, device=device
        )
        weighted[:rows] = (projection.float() * recv_weights[:rows, None]).bfloat16()
        sent = ops.afd_native_combine_send_piece(
            weighted,
            recv_weights,
            metadata,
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
        native.check_combine_send(torch, sent, ranks, da.CAPACITY)
        pending.put(phase, rank, "ffn_compute_returned")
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
            max_tolerance_use=error_budget,
            maximum_absolute_error=float(np.abs(actual[positions] - golden).max()),
        )


def torch_npu_mx_quant(torch, x):
    import torch_npu

    return torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)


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
    pending = native.RoundStore(kv, args.session, timeout)
    fp8 = args.dtype == "fp8"
    device = torch.device(f"npu:{local}")
    base, _ = da.fixture(ranks, "ready")
    phases = tuple(
        replace(base, generation=1 + layer * da.HIGH_WORD) for layer in LAYERS
    )
    with torch.inference_mode():
        owner = api.NativeAfdOwner.create(
            kv, args.session, rank, ranks, fp8, args.timeout, False, len(phases)
        )
        owner.wait_peer_ready(kv)
        audit = owner.audit()
        assert audit["network_layer"] == 1 and audit["physical_device"] == physical
        native.emit("owner_ready", rank, owner=audit)
        arenas = tuple(owner.tensors(slot=layer) for layer in LAYERS)
        entry = attention if rank < ranks // 2 else ffn
        entry(torch, owner, arenas, pending, phases, rank, ranks, device, fp8)
        for arena in arenas:
            arena.clear()
        owner.close(kv)
    native.emit("rank_pass", rank, physical_device=physical, dtype=args.dtype)


if __name__ == "__main__":
    da.main(run_rank, Path(__file__))
