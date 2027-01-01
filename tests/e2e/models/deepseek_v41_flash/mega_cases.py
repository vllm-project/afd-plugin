# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Single-node DeepSeek-V4.1 Flash AsyncMega online acceptance."""

from __future__ import annotations

from types import MappingProxyType

from tests.e2e.case import (
    Case,
    CaseEnvironment,
    DboConfig,
    Deployment,
    Gsm8kSettings,
    Gsm8kTask,
    Phase,
    Role,
)
from tests.e2e.models.deepseek_v41_flash import config
from tests.e2e.models.deepseek_v41_flash.mega_prefill import (
    BATCH_TOKENS,
    CHUNK_TOKENS,
    MERGE_LIMIT,
    PrefillTask,
)

# Releasing the last shared Engram mapping can take the worker past 60s.
# Keep the outer deadlines longer so the runner can verify clean exits.
WORKER_SHUTDOWN_TIMEOUT_S = 120
SERVICE_SHUTDOWN_TIMEOUT_S = 150
TERMINATION_TIMEOUT_S = 180

MEGA_CASES = MappingProxyType(
    {
        "mega-4a4f-dbo-gsm8k": Gsm8kTask(
            Gsm8kSettings(
                sample_limit=300, minimum_samples=300, threshold=0.85, num_concurrent=16
            )
        ),
        "mega-4a4f-dbo-variable": PrefillTask("variable"),
        "mega-4a4f-dbo-variable-merge": PrefillTask("variable-merge"),
        "mega-4a4f-dbo-empty-decoder": PrefillTask("empty-decoder"),
        "mega-4a4f-dbo-chunked": PrefillTask("chunked"),
    }
)


def build_case(case_id: str, environment: CaseEnvironment) -> Case:
    if environment.device_backend != "npu":
        raise ValueError("DeepSeek-V4.1 Flash AsyncMega requires the NPU backend")
    task = MEGA_CASES[case_id]
    observe = isinstance(task, PrefillTask)
    phase = task.scenario if isinstance(task, PrefillTask) else "gsm8k"
    additional = (
        ("enable_fused_mc2", False),
        ("enable_flashcomm1", False),
        ("multistream_dsv4_dsa_overlap", False),
        ("enable_cpu_binding", False),
        ("enable_force_eplb", False),
    )
    return Case(
        id=case_id,
        model=config.DSV41_MODEL_NAME,
        served_model_name_prefix="dsv41-mega",
        deployment=Deployment(
            backend="npu",
            connector="CAMAsyncMegaAFDConnector",
            compute_gate_on_attention=True,
            connector_extra_config=(("attn_ranks_per_dp", 1),),
            attention=Role(
                config.DSV41_ATTENTION_RANKS,
                dbo=DboConfig(2, 8),
                vllm_args=("--async-scheduling", "--async-scheduling-depth", "2"),
                additional_config=additional,
            ),
            ffn=Role(
                config.DSV41_FFN_RANKS,
                vllm_args=("--no-async-scheduling",),
                additional_config=additional,
            ),
            max_num_seqs=192 if phase in ("variable", "variable-merge") else 32,
            max_num_batched_tokens=BATCH_TOKENS,
            shutdown_timeout_s=SERVICE_SHUTDOWN_TIMEOUT_S,
            worker_shutdown_timeout_s=WORKER_SHUTDOWN_TIMEOUT_S,
            termination_timeout_s=TERMINATION_TIMEOUT_S,
        ),
        common_vllm_args=(
            "--seed",
            "1024",
            "--api-server-count",
            "1",
            "--dtype",
            "bfloat16",
            "--tokenizer-mode",
            "deepseek_v41",
            "--quantization",
            "deepseek_v4_fp8",
            "--language-model-only",
            "--attention-backend",
            "FLASHMLA_MEGA_ATTN_DSV41",
            "--sparse-indexer-topk-backend",
            "deep_select",
            "--swa-bounded-replay",
            "--max-model-len",
            str(CHUNK_TOKENS + 128 if phase == "chunked" else 32896),
            "--block-size",
            "128",
            "--gpu-memory-utilization",
            "0.80",
            "--no-enable-prefix-caching",
            "--enable-chunked-prefill",
            *config.DSV41_ATTENTION_ARGS,
        ),
        worker_environment=(
            (
                "AFD_DG_MERGE_LIMIT",
                str(MERGE_LIMIT) if phase == "variable-merge" else "1",
            ),
            ("AFD_DG_COMBINE_TRANSPORT", "urma"),
            ("AFD_DG_SOURCE_ORDER", "interleaved"),
            (
                "AFD_E2E_DSV41_STEPS",
                str(environment.output_path.resolve() / phase / "steps"),
            ),
        ),
        worker_extension=(
            "tests.e2e.models.deepseek_v41_flash.mega_evidence.Worker"
            if observe
            else None
        ),
        require_graceful_shutdown=True,
        phases=(Phase(phase, task),),
    )


if __name__ == "__main__":
    from tests.e2e.runner import case_main

    raise SystemExit(case_main(build_case, tuple(MEGA_CASES)))
