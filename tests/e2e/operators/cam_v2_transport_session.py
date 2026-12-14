# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""2A2F session check with real MXFP8 dispatch and an identity FFN.

Use a dedicated TCPStore port and the E2E recipe in CAM_V2_REGRESSION.zh.md.
This deliberately inspects DR rows on the host. It is not a model benchmark.
"""

import json
import os
from datetime import timedelta

import torch
import torch.distributed as dist
import torch_npu

from afd_plugin.connectors.metadata import AFDTransferContext, AFDTransferMetadata
from afd_plugin.connectors.npu.async_cam import AFDAsyncTopology
from afd_plugin.connectors.npu.async_cam_runtime.async_cam_startup import (
    AsyncCAMGraphStartup,
    FFNGraphPlan,
)
from afd_plugin.connectors.npu.async_cam_runtime.cam_v2_a5_pd_session import (
    CamV2A5PDSession,
)

WIDTH = 4096
TOPK = 6
DA_WINDOWS = 3
PA_ROWS = 257
DA_ROWS = 512
SCALE_GROUP = 32
LAYERS = (1, 9, 17)


def emit(rank, **d):
    print(json.dumps(dict(rank=rank, **d)), flush=True)


def inputs(device, role, slot):
    size = PA_ROWS if role == "pa" else DA_ROWS
    key = torch.arange(size)
    base = (key[:, None] + torch.arange(WIDTH)[None, :] + slot * 17) % 23 - 10
    shifts = (torch.arange(WIDTH) // SCALE_GROUP) % 7 - 3
    x = (base * (2.0**shifts)[None, :]).bfloat16().to(device)
    routes = torch.arange(TOPK).repeat(size, 1)
    if role == "da":
        routes += (key[:, None] % 2) * 128
    weights = torch.tensor(
        [0.5, 0.25, 1.0, 0.125, 0.0625, 0.0625], dtype=torch.float32
    ).repeat(size, 1)
    layer = LAYERS[slot] if role == "da" else LAYERS[-1]
    ctx = AFDTransferContext(
        AFDTransferMetadata.create_attention_metadata(
            layer_idx=layer, stage_idx=slot, seq_len=size
        )
    )
    return ctx, x, routes.to(device), weights.to(device), size


def to_bf16(x, packed):
    assert (
        x.dtype == torch.float8_e4m3fn
        and packed.dtype == torch.int16
        and tuple(packed.shape) == (len(x), WIDTH // 64)
    )
    raw = x.view(torch.uint8).cpu().view(torch.float8_e4m3fn).float()
    exp = packed.view(torch.uint8).cpu().int() - 127
    return (
        torch.ldexp(raw.view(-1, WIDTH // 32, 32), exp[..., None])
        .reshape(-1, WIDTH)
        .bfloat16()
    )


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    assert os.environ["WORLD_SIZE"] == "4"
    rank = int(os.environ["RANK"])
    torch.set_num_threads(2)
    torch.npu.set_device(rank)
    device = torch.device("npu", rank)
    dist.init_process_group("gloo", timeout=timedelta(seconds=180))
    store = dist.TCPStore(
        "127.0.0.1",
        int(os.environ["AFD_FIXTURE_STORE_PORT"]),
        4,
        rank == 0,
        timedelta(seconds=180),
    )
    pd = ("pa", "da", "shared_ffn", "shared_ffn")[rank]
    role = "attention" if rank < 2 else "ffn"
    topology = AFDAsyncTopology(role, rank % 2, rank, 2, 2, 128)
    startup = AsyncCAMGraphStartup(rank, 2, 4)
    if role == "ffn":
        startup.plan = FFNGraphPlan(
            signature="transport-check", layer_ids=LAYERS, requires_service_start=True
        )
    session = CamV2A5PDSession(
        startup,
        topology,
        WIDTH,
        TOPK,
        512,
        1,
        8192,
        pd_role=pd,
        da_window_count=DA_WINDOWS,
    )
    startup.initialize(store, session.signature_prefix)
    session.initialize(str(device), "")
    assert session.da_window_count == DA_WINDOWS
    # 128 x 6 / 2 x 1.2, rounded up to the next multiple of 32.
    assert session.pa_rows == 480
    dist.barrier()
    if role == "attention":
        inflight = []
        for slot in range(1) if pd == "pa" else range(DA_WINDOWS):
            ctx, x, ids, w, n = inputs(device, pd, slot)
            q, s = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
            expected = to_bf16(
                q, s.contiguous().view(torch.uint8).reshape(n, -1).view(torch.int16)
            )
            session.dispatch(ctx, x, ids, w, n)
            inflight.append((ctx, expected))
        emit(rank, inflight=len(inflight))
        for ctx, expected in reversed(inflight):
            y = session.combine(ctx.metadata.stage_idx, ctx).cpu()
            assert torch.equal(
                y.view(torch.int16), (expected * 2).bfloat16().view(torch.int16)
            )
            emit(
                rank,
                slot=ctx.metadata.stage_idx,
                layer=ctx.metadata.layer_idx,
                rows=len(y),
                bits_match=True,
            )
    else:
        seen = []
        # F0 uses two pieces for each full round, then one for the tail.
        # F1 has no PA routes but retires all three communication rounds.
        for _ in range((5 if rank == 2 else 3) + DA_WINDOWS):
            result = session.receive(wait=True)
            ctx = result.context
            st = ctx.states
            groups = st.device_group_list.cpu()
            assert int(groups.sum()) == len(result.hidden_states)
            layer = int(st.device_layer_index.item())
            assert layer in (0, 1, 2)
            x = to_bf16(result.hidden_states, st.dispatch_scale)
            if len(x):
                assert torch.isfinite(x).all()
            seen.append((layer, len(x), int(st.transaction)))
            session.send_ffn(x.to(device), ctx)
        assert sorted(len_x for _, len_x, _ in seen) == sorted(
            [1536] * 3 + ([384, 384, 384, 384, 192] if rank == 2 else [0, 0, 0])
        ), seen
        assert sorted(layer for layer, n, _ in seen if n == 1536) == [0, 1, 2]
        emit(rank, finished=seen)
        session.finish_receiver()
    session.prepare_close(initialized=True)
    dist.destroy_process_group()
    emit(rank, clean_exit=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
