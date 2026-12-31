# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Record live Attention steps and optional FFN claim receipts."""

import json
import os
from functools import wraps
from pathlib import Path


def install_observers(merge: bool) -> None:
    # Load Ascend classes only inside the Attention worker.
    from afd_plugin.connectors.npu.async_mega.connector import CAMAsyncMegaAFDConnector
    from afd_plugin.v1.worker.npu.attention_model_runner_v2 import (
        AFDNPUAttentionModelRunnerV2,
    )

    directory = Path(os.environ["AFD_E2E_DSV41_STEPS"])
    execute = AFDNPUAttentionModelRunnerV2.execute_model
    send = CAMAsyncMegaAFDConnector.send_attn_output
    # The two DBO threads publish into the same parent step, one list per slot.
    rows: list[list[tuple[int, int]]] = [[], []]

    tickets: list[list[tuple[int, int, int]]] = [[], []]

    @wraps(send)
    def observe_send(self, hidden_states, context, **kwargs):
        result = send(self, hidden_states, context, **kwargs)
        meta = context.metadata
        rows[meta.stage_idx].append((meta.layer_idx, hidden_states.shape[0]))
        if merge:
            ticket = self.ubatch_tickets[meta.stage_idx]
            tickets[meta.stage_idx].append(
                (ticket.generation, ticket.layer, ticket.rows)
            )
        return result

    @wraps(execute)
    def observe_step(self, scheduler_output, *args, **kwargs):
        for stage in range(len(rows)):
            rows[stage].clear()
            tickets[stage].clear()
        result = execute(self, scheduler_output, *args, **kwargs)
        dummy = kwargs.get("dummy_run", args[1] if len(args) > 1 else False)
        scheduled = scheduler_output.num_scheduled_tokens
        if not dummy and scheduled and directory.is_dir():
            rank = self.vllm_config.parallel_config.data_parallel_rank
            record = {"scheduled": list(scheduled.values()), "sends": rows}
            if merge:
                record["tickets"] = tickets
            with (directory / f"dp{rank}.jsonl").open("a") as log:
                print(json.dumps(record), file=log)
        return result

    CAMAsyncMegaAFDConnector.send_attn_output = observe_send
    AFDNPUAttentionModelRunnerV2.execute_model = observe_step


def install_receipts() -> None:
    import torch

    from afd_plugin.connectors.npu.async_mega import ops
    from afd_plugin.connectors.npu.async_mega.ops.mega.async_mega import (
        ATTENTION,
        RECEIPT_WORDS,
    )

    submit = ops.async_mega_ffn
    finish = ops.AsyncMegaBuffer.finish
    receipts = []

    @wraps(submit)
    def observe_claim(buffer):
        receipt = torch.empty(
            (buffer.merge_capacity, RECEIPT_WORDS), dtype=torch.int32, device="npu"
        )
        submit(buffer, receipt)
        receipts.append(receipt)

    @wraps(finish)
    def save_claims(buffer):
        # Keep preposting asynchronous. Read once after the FFN stream drains.
        finish(buffer)
        directory = Path(os.environ["AFD_E2E_DSV41_STEPS"])
        if receipts and directory.is_dir():
            data = torch.stack(receipts).cpu().tolist()
            path = directory / f"ffn{buffer.rank - ATTENTION}.json"
            path.write_text(json.dumps(data))

    ops.async_mega_ffn = observe_claim
    ops.AsyncMegaBuffer.finish = save_claims


class Worker:
    """The runner loads the observers via vLLM's worker extension entry point."""


_MERGE = os.environ["AFD_DG_MERGE_LIMIT"] != "1"
if os.environ["AFD_E2E_PROCESS_ROLE"] == "attention":
    install_observers(_MERGE)
elif _MERGE:
    install_receipts()
