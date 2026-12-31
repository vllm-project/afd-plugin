# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Record completed live Attention steps and their AsyncMega wire shapes."""

import json
import os
from functools import wraps
from pathlib import Path


def install_observers() -> None:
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

    @wraps(send)
    def observe_send(self, hidden_states, context, **kwargs):
        result = send(self, hidden_states, context, **kwargs)
        meta = context.metadata
        rows[meta.stage_idx].append((meta.layer_idx, hidden_states.shape[0]))
        return result

    @wraps(execute)
    def observe_step(self, scheduler_output, *args, **kwargs):
        for stage in rows:
            stage.clear()
        result = execute(self, scheduler_output, *args, **kwargs)
        dummy = kwargs.get("dummy_run", args[1] if len(args) > 1 else False)
        scheduled = scheduler_output.num_scheduled_tokens
        if not dummy and scheduled and directory.is_dir():
            rank = self.vllm_config.parallel_config.data_parallel_rank
            record = {"scheduled": list(scheduled.values()), "sends": rows}
            with (directory / f"dp{rank}.jsonl").open("a") as log:
                print(json.dumps(record), file=log)
        return result

    CAMAsyncMegaAFDConnector.send_attn_output = observe_send
    AFDNPUAttentionModelRunnerV2.execute_model = observe_step


class Worker:
    """The runner loads the observers via vLLM's worker extension entry point."""


if os.environ["AFD_E2E_PROCESS_ROLE"] == "attention":
    install_observers()
