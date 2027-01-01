# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Real CAM V2 attention for the mixed 1PA idle rank0 / 1DA active rank1 / 2F fixture.

This module is only imported on the active DA rank (rank 1). It drives the
registered DA owner directly with the graph-replay operators, bypassing the
eager ``dispatch``/``combine`` path and all host control simulation.
"""

from __future__ import annotations

from typing import Any

import torch


TOPK = 6
ROUTED_EXPERTS = 384
DA_WINDOW_TOKENS = 512
_STAGE = 0
_ISSUE_DOMAIN_BYTES = 128
_TXN_CELL_BYTES = 128


def _make_inputs(
    device: torch.device,
    hidden: int,
    tokens: int,
    slot: int,
    batch: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic BF16 activations and nonzero routes across both F ranks."""
    key = torch.arange(tokens, device=device)
    base = (
        key[:, None] + torch.arange(hidden, device=device)[None, :] + slot * 17 + batch * 7
    ) % 23 - 10
    shifts = (torch.arange(hidden, device=device) // 32) % 7 - 3
    x = (base * (2.0**shifts)[None, :]).bfloat16()
    routes = torch.arange(TOPK, device=device).repeat(tokens, 1)
    # Straddle F boundaries while touching all local experts equally.
    groups = min(TOPK, 2)
    offsets = routes % groups * (ROUTED_EXPERTS // 2) + routes // groups
    routes = (key[:, None] + offsets) % ROUTED_EXPERTS
    weights = torch.tensor(
        [0.5, 0.25, 1.0, 0.125, 0.0625, 0.0625],
        dtype=torch.float32,
        device=device,
    ).repeat(tokens, 1)
    return x, routes, weights


def run_attention(
    session: Any,
    device: torch.device,
    rank: int,
    store: Any,
    steps: int,
    tokens: int,
    layers: tuple[int, ...],
    windows: int,
    variable: bool = False,
) -> dict[str, Any]:
    """Run real DA attention with graph capture and replay.

    ``session`` must be an initialized ``CamV2A5PDSession`` with
    ``pd_role == "da"`` and a started F service. Only rank 1 calls this.
    """
    if session.pd_role != "da":
        raise RuntimeError("real_attention requires an active DA rank")
    if session.dispatch_fp8:
        raise RuntimeError("real_attention requires BF16 dispatch")
    if windows != session.da_window_count:
        raise RuntimeError("window count does not match the DA owner")
    if tokens <= 0 or tokens > DA_WINDOW_TOKENS:
        raise ValueError("tokens must be in (0, 512]")
    if not layers:
        raise ValueError("layers must not be empty")

    hidden = session.hidden
    stream = torch.npu.Stream(device=device)
    ops = torch.ops.afd_ascend

    # One shared issue domain and a separate transaction cell per window.
    issue_domain = torch.zeros(_ISSUE_DOMAIN_BYTES, dtype=torch.uint8, device=device)
    txn_cells = [
        torch.zeros(_TXN_CELL_BYTES, dtype=torch.uint8, device=device)
        for _ in range(windows)
    ]
    valid_tokens = torch.zeros(1, dtype=torch.int32, device=device)

    # Initial arm only. Replays update valid_tokens on the host before launch.
    issue_domain.view(torch.int64)[0] = 1
    valid_tokens.fill_(tokens)

    x, routes, weights = _make_inputs(device, hidden, tokens, _STAGE, 0)
    sf = session.sf
    stream.wait_stream(torch.npu.current_stream(device))

    def eager_step() -> list[torch.Tensor]:
        outputs = []
        for layer in layers:
            layer_slot = session.layer_slot[layer]
            for window in range(windows):
                arena = session._da_arenas[window]
                cell = txn_cells[window]
                ops.afd_cam_v2_dispatch_send_graph(
                    x,
                    sf,
                    routes,
                    weights,
                    arena["buffer"],
                    arena["workspace"],
                    arena["device_context"],
                    arena["control"],
                    issue_domain,
                    cell,
                    valid_tokens,
                    session.transport_ranks,
                    session.transport_rank,
                    tokens,
                    0,
                    0,
                    0,
                    layer_slot,
                    0,
                )
                y, _ = ops.afd_cam_v2_combine_recv_graph(
                    routes,
                    arena["buffer"],
                    arena["device_context"],
                    arena["return_control"],
                    cell,
                    session.transport_ranks,
                    session.transport_rank,
                    tokens,
                    (1 << session.topology.ffn_size) - 1,
                    0,
                    0,
                )
                outputs.append(y)
        return outputs

    issued = 0

    def verify(outputs, valid):
        nonlocal issued
        stream.synchronize()
        issued += len(outputs)
        cursor = int(issue_domain.view(torch.int64)[0].item())
        if cursor != issued + 1:
            raise RuntimeError(f"cursor={cursor} expected={issued+1}")
        for index, cell in enumerate(txn_cells):
            words = cell.view(torch.int32).cpu().tolist()
            expected = issued - windows + index + 1
            if words[0:4] != [expected, 0, 0, 1] or words[6:8] != [valid, 0]:
                raise RuntimeError(f"window {index} expected {expected}, cell={words[:8]}")
        for y in outputs:
            actual = y[:valid].cpu()
            if not torch.isfinite(actual).all() or not torch.count_nonzero(actual):
                raise RuntimeError("invalid result from F")
        session._check_owner()

    with torch.npu.stream(stream):
        reference = eager_step()
    verify(reference, tokens)
    references = [y.cpu() for y in reference]
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        outputs = eager_step()
    lengths = sorted({1, max(1, tokens // 2 - 1), tokens - 1, tokens} - {0}) if variable else [tokens]
    for step in range(steps):
        valid = lengths[step % len(lengths)]
        with torch.npu.stream(stream):
            valid_tokens.fill_(valid)
            for y in outputs:
                y.fill_(float("nan"))
            graph.replay()
        verify(outputs, valid)
        for expected, actual in zip(references, outputs, strict=True):
            host = actual.cpu()
            torch.testing.assert_close(host[:valid], expected[:valid])
            if not torch.isnan(host[valid:]).all():
                raise RuntimeError("CR overwrote padding")
    with torch.npu.stream(stream):
        valid_tokens.fill_(tokens)
        final = eager_step()
    verify(final, tokens)
    for expected, y in zip(references, final, strict=True):
        torch.testing.assert_close(y.cpu(), expected)
    return dict(lengths=lengths, steps=steps, tokens=tokens, windows=windows, layers=layers, issued=issued)
