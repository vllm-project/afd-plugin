# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""DeepSeek-V4.1 AFD watch Case construction."""

from __future__ import annotations

from tests.e2e.case import (
    CLEANUP_PROFILE_STRICT,
    EXECUTION_FULL_DECODE_GRAPH,
    Case,
    CaseEnvironment,
    Deployment,
    Mrv2Check,
    Phase,
    Role,
)
from tests.e2e.models.deepseek_v41_flash import config
from tests.e2e.models.deepseek_v41_flash.watch import WatchTask


def build_case(case_id: str, environment: CaseEnvironment) -> Case:
    if case_id != config.DSV41_WATCH_SCENARIO:
        raise ValueError(f"unsupported DeepSeek-V4.1 case {case_id!r}")
    if environment.device_backend != "npu":
        raise ValueError("DeepSeek-V4.1 watch requires the NPU backend")
    del environment

    return Case(
        id=case_id,
        model=config.DSV41_MODEL_NAME,
        served_model_name_prefix="dsv41-flash",
        deployment=Deployment(
            backend="npu",
            attention=Role(
                config.DSV41_ATTENTION_RANKS,
                1,
                EXECUTION_FULL_DECODE_GRAPH,
                vllm_args=config.DSV41_ATTENTION_ARGS,
            ),
            ffn=Role(
                config.DSV41_FFN_RANKS,
                1,
                EXECUTION_FULL_DECODE_GRAPH,
            ),
            connector=config.DSV41_CONNECTOR,
            compute_gate_on_attention=False,
            connector_extra_config=(("quant_mode", 0),),
            compilation_config=config.DSV41_GRAPH_COMPILATION,
            cudagraph_capture_size=config.DSV41_CUDAGRAPH_CAPTURE_SIZE,
            max_num_seqs=config.DSV41_MAX_NUM_SEQS,
            max_num_batched_tokens=config.DSV41_MAX_NUM_BATCHED_TOKENS,
            cleanup_profile=CLEANUP_PROFILE_STRICT,
        ),
        common_vllm_args=config.DSV41_COMMON_ARGS,
        phases=(
            Phase(
                "watch",
                WatchTask(),
                (Mrv2Check(("attention", "ffn"), graph=True),),
            ),
        ),
    )


if __name__ == "__main__":
    from tests.e2e.runner import case_main

    raise SystemExit(case_main(build_case, (config.DSV41_WATCH_SCENARIO,)))
