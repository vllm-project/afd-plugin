# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Worker extension used only by the Ascend 950 board qualification case."""

from __future__ import annotations

import os
import time
from functools import wraps
from pathlib import Path

import torch

from afd_plugin.connectors.metadata import AFDTransferContext, AFDTransferMetadata
from afd_plugin.connectors.npu.async_cam import CAMAsyncAFDConnector
from afd_plugin.connectors.npu.async_cam_runtime.async_cam_layout import (
    prepare_cam_dispatch_payload,
)
from afd_plugin.model_executor.ffn.npu.afd_async_mxfp import AfdAsyncMXFPExecutor
from afd_plugin.v1.worker.npu.async_ffn_model_runner import AsyncNPUFFNModelRunner
from tests.e2e.models.deepseek_v4_flash.registered_board_gate import (
    ROWS,
    SOURCE_RANKS,
    process_start,
    write_record,
)

FIXTURE_TIMEOUT_S = 180


class Worker:
    """vLLM imports this module in both service roles before device initialization."""


def inputs(dp: int, hidden: int, local_experts: int):
    gen = torch.Generator(device="cpu").manual_seed(676 + dp)
    x = torch.randn(ROWS, hidden, generator=gen, device="cpu").to(torch.bfloat16)
    token = torch.arange(ROWS, device="cpu")[:, None]
    slot = torch.arange(6, device="cpu")[None, :]
    # Each route is unique. Every FFN has empty, small and large expert groups.
    ids = (
        slot.remainder(4) * local_experts
        + slot // 4
        + 2 * (token % 3 == 0)
        + 4 * (token % 11 == 0)
    )
    weights = ((slot + 1).float() / 21).expand(ROWS, -1).contiguous()
    return x, ids, weights


def native_partial(moe, x, ids, weights, expert_rank: int, experts: int, device):
    """Use the pinned native quant scheme with independently routed, unpadded rows."""
    import torch_npu
    from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
    from vllm_ascend.ops.fused_moe.dataclass.moe_quant import (
        MoEMxfpParams,
        MoEQuantParams,
    )

    owner = moe.experts.routed_experts
    scheme = owner.quant_method.quant_method
    local = ids - expert_rank * experts
    tokens, slots = torch.where((local >= 0) & (local < experts))
    selected = local[tokens, slots]
    order = torch.argsort(selected, stable=True)
    tokens, slots = tokens[order], slots[order]
    counts = torch.bincount(selected, minlength=experts)
    quant = MoEQuantParams(
        quant_type=scheme.quant_type,
        mxfp=MoEMxfpParams(
            act_quant_type=torch.float8_e4m3fn,
            weight_quant_type=torch_npu.float4_e2m1fn_x2,
            scale_dtype=torch_npu.float8_e8m0fnu,
            per_token_scale_dtype=torch_npu.float8_e8m0fnu,
        ),
    )
    args = MoEMlpComputeInput(
        hidden_states=x[tokens].to(device),
        group_list=counts.to(device),
        group_list_type=1,
        dynamic_scale=None,
        topk_scales=None,
        weights=scheme.get_fused_mc2_weights(owner),
        quant=quant,
        fusion=True,
        layer=owner,
        activation=owner.activation,
        swiglu_limit=moe.experts.moe_config.swiglu_limit or 0.0,
    )
    activation, scale = scheme.apply_gmm1_act_quant(args)
    out = scheme.apply_gmm2(args, activation, scale).cpu().float()
    partial = torch.zeros(x.shape, dtype=torch.float32, device="cpu")
    partial.index_add_(0, tokens, out * weights[tokens, slots, None])
    return partial, len(tokens), counts[counts > 0].unique().numel() > 1


def all_sources(directory, stage):
    return all((directory / f"{stage}-{r}").exists() for r in SOURCE_RANKS)


def run_source(connector, directory, layers, device):
    rank = connector.world_rank
    dp, tp = divmod(rank, 2)
    x, ids, weights = inputs(dp, connector.hidden_size, connector.expert_per_rank)
    payload = prepare_cam_dispatch_payload(
        x.to(device),
        weights.to(device),
        ids.to(device),
        None,
        use_sequence_parallel=False,
    )
    if payload.layout.tp_rank != tp or payload.layout.tp_size != 2:
        raise RuntimeError("The reference fixture requires Attention DP2/TP2")
    context = AFDTransferContext(
        AFDTransferMetadata(layers[dp], 0, [payload.layout.local_tokens])
    )
    connector.send_attn_output(
        payload.hidden_states,
        context,
        topk_ids=payload.topk_ids,
        topk_weights=payload.topk_weights,
        dispatch_layout=payload.layout,
    )
    # One round fits in each lane. Make both layers available before any FFN polls.
    torch.npu.synchronize(device)
    (directory / f"sent-{rank}").touch()
    actual = connector.recv_ffn_output(payload.hidden_states, context=context)
    torch.save(actual.detach().cpu(), directory / f"combined-{rank}.pt")
    (directory / f"returned-{rank}").touch()


def run_ffn(connector, directory, layers, device, executor):
    session = connector.ffn_session()
    rank = connector.world_rank
    deadline = time.monotonic() + FIXTURE_TIMEOUT_S
    while not all_sources(directory, "sent"):
        if time.monotonic() >= deadline:
            raise TimeoutError("Timed out awaiting the two DP source layers")
        time.sleep(0.01)
    mixed = False
    rows = 0
    while not all_sources(directory, "returned"):
        if time.monotonic() >= deadline:
            raise TimeoutError("Timed out draining the MXFP4 routed fixture")
        batch = session.registered_work.poll_experts()
        if batch is None:
            continue
        # Word 7 of the active header is the valid count before expert padding.
        rows += int(session.owner.active[:40].view(torch.int32)[7].item())
        mixed |= len(batch.groups) > 1
        output = executor(batch.hidden_states, batch.groups, batch.output)
        connector.send_ffn_output(output, batch.context)

    partials = []
    expected_rows = 0
    uneven = True
    for dp, layer_id in enumerate(layers):
        x, ids, weights = inputs(dp, connector.hidden_size, connector.expert_per_rank)
        partial, count, differs = native_partial(
            executor.layers[layer_id],
            x,
            ids,
            weights,
            rank - len(SOURCE_RANKS),
            connector.expert_per_rank,
            device,
        )
        partials.append(partial)
        expected_rows += count
        uneven &= differs
    torch.save(torch.stack(partials), directory / f"reference-{rank}.pt")
    write_record(
        directory / f"slices-{rank}.json",
        {
            "rank": rank,
            "layers": list(layers),
            "valid_rows": rows,
            "expected_valid_rows": expected_rows,
            "mixed_layer_slice": mixed,
            "uneven_experts": uneven,
        },
    )


def install():
    directory = Path(os.environ["AFD_ASYNC_BOARD_DIR"]) / os.environ["AFD_E2E_RUN_ID"]
    directory.mkdir(parents=True, exist_ok=True)
    init = CAMAsyncAFDConnector.init_afd_connector
    close = CAMAsyncAFDConnector.close
    select = AsyncNPUFFNModelRunner._initialize_ffn_executor
    executors = {}

    @wraps(select)
    def selected(runner):
        result = select(runner)
        if not isinstance(runner._afd_async_executor, AfdAsyncMXFPExecutor):
            raise RuntimeError("Board reference requires the eager MXFP4 executor")
        executors[runner.connector] = runner._afd_async_executor
        return result

    def identity(connector):
        return {
            "rank": connector.world_rank,
            "role": connector.topology.role,
            "pid": os.getpid(),
            "start_ticks": process_start(os.getpid()),
            "monotonic": time.monotonic(),
        }

    @wraps(init)
    @torch.inference_mode()
    def initialized(connector):
        already = connector.is_initialized
        result = init(connector)
        if already:
            return result
        if (
            connector.attn_size,
            connector.ffn_size,
            connector.tp_size,
            connector.topk,
        ) != (4, 4, 2, 6):
            raise ValueError("Board fixture requires Flash 4A4F and top-k six")
        session = connector.ffn_session()
        if session.registered_work is None or session.window < (ROWS + 1) // 2:
            raise ValueError("Board fixture requires a registered single-round lane")
        rank = connector.world_rank
        if (directory / f"registered-{rank}.json").exists():
            raise RuntimeError(f"Duplicate registered-buffer worker for rank {rank}")
        write_record(directory / f"registered-{rank}.json", identity(connector))
        layers = session.layout.layers[:2]
        if len(layers) != 2:
            raise ValueError("Two checkpoint MoE layers are required")
        if rank in SOURCE_RANKS:
            run_source(connector, directory, layers, session.device)
        else:
            run_ffn(
                connector, directory, layers, session.device, executors.pop(connector)
            )
        # Finish all fixture writes and reset transaction ownership before serving.
        connector.graph_startup.phase(
            "board-reference-complete", timeout_seconds=FIXTURE_TIMEOUT_S
        )
        return result

    @wraps(close)
    def closed(connector):
        owned = (
            connector.is_initialized
            and connector.cam_pg is not None
            and connector.ffn_session().owner is not None
        )
        result = close(connector)
        if (
            owned
            and not connector.is_initialized
            and connector.cam_pg is None
            and connector.ffn_session().owner is None
        ):
            write_record(
                directory / f"released-{connector.world_rank}.json", identity(connector)
            )
        return result

    CAMAsyncAFDConnector.init_afd_connector = initialized
    CAMAsyncAFDConnector.close = closed
    AsyncNPUFFNModelRunner._initialize_ffn_executor = selected


if os.environ.get("AFD_ASYNC_BOARD_DIR") and os.environ.get("AFD_E2E_PROCESS_ROLE") in {
    "attention",
    "ffn",
}:
    install()
