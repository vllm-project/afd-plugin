# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""DeepSeek-V4.1 Case construction: the NPU watch and the CUDA DeepEP M2N cases."""

from __future__ import annotations

from tests.e2e.case import (
    CLEANUP_PROFILE_STRICT,
    EXECUTION_EAGER,
    EXECUTION_FULL_DECODE_GRAPH,
    Case,
    CaseEnvironment,
    Deployment,
    FfnService,
    Gsm8kSettings,
    Gsm8kTask,
    Mrv2Check,
    Phase,
    Role,
)
from tests.e2e.models.deepseek_v4_flash.completions import CompletionTask
from tests.e2e.models.deepseek_v4_flash.config import DSV4_CONCURRENT_REQUESTS
from tests.e2e.models.deepseek_v41_flash import config, gpu_config
from tests.e2e.models.deepseek_v41_flash.dspark import DSparkAcceptanceTask
from tests.e2e.models.deepseek_v41_flash.watch import WatchTask

GPU_IDS = gpu_config.DSV41_GPU_SCENARIOS
GSM8K_SAMPLES = 7
GSM8K_THRESHOLD = 0.27


def build_case(case_id: str, environment: CaseEnvironment) -> Case:
    if environment.device_backend == "gpu" and case_id in GPU_IDS:
        return _gpu_case(case_id)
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
        phases=(Phase("watch", WatchTask()),),
    )


def _gpu_case(case_id: str) -> Case:
    """Native control or AFD over DeepEP M2N with the FFN on the service."""
    native, graph, ranks, ffn_ranks = gpu_config.DSV41_GPU_SCENARIO_SETTINGS[case_id]
    dspark = case_id == gpu_config.DSV41_GPU_DSPARK_SCENARIO
    # The AFD eager and graph cases compare their token logprobs with the
    # native control's run of the same phase.
    compared = case_id in gpu_config.DSV41_GPU_AFD_SCENARIOS
    execution = EXECUTION_FULL_DECODE_GRAPH if graph else EXECUTION_EAGER
    checks = () if native else (Mrv2Check(("attention", "ffn"), graph=graph),)
    phases = [
        Phase(
            f"concurrent-{index + 1}",
            CompletionTask(
                first_request_index=index * DSV4_CONCURRENT_REQUESTS,
                answer_repetitions=gpu_config.DSV41_GPU_ANSWER_REPETITIONS,
                top_logprobs=gpu_config.DSV41_GPU_TOP_LOGPROBS
                if case_id in gpu_config.DSV41_GPU_LOGPROB_SCENARIOS
                else 0,
                logprob_tolerance=gpu_config.DSV41_GPU_LOGPROB_TOLERANCE
                if compared
                else None,
                candidate_overlap=gpu_config.DSV41_GPU_CANDIDATE_OVERLAP
                if compared
                else 0.0,
            ),
            checks,
        )
        for index in range(gpu_config.DSV41_GPU_CONCURRENT_ROUNDS)
    ]
    phases.append(
        Phase(
            "gsm8k",
            Gsm8kTask(
                Gsm8kSettings(sample_limit=GSM8K_SAMPLES, threshold=GSM8K_THRESHOLD)
            ),
            checks,
        )
    )
    if dspark:
        # No requests of its own, so no execution checks.
        phases.append(
            Phase(
                "dspark",
                DSparkAcceptanceTask(ranks, gpu_config.DSV41_GPU_DSPARK_MIN_ACCEPTANCE),
            )
        )
    moe_args = gpu_config.DSV41_GPU_MOE_ARGS
    capture_size = (
        gpu_config.DSV41_GPU_DSPARK_CAPTURE_SIZE
        if dspark
        else gpu_config.DSV41_GPU_CAPTURE_SIZE
    )
    return Case(
        id=case_id,
        model=config.DSV41_MODEL_NAME,
        served_model_name_prefix="dsv41-flash-gpu",
        deployment=Deployment(
            backend="gpu",
            attention=Role(
                ranks,
                execution=execution,
                vllm_args=moe_args
                if native
                else gpu_config.DSV41_GPU_DSPARK_ARGS
                if dspark
                else (),
            ),
            ffn=None
            if native
            else Role(ffn_ranks, execution=execution, vllm_args=moe_args),
            connector=None if native else "DeepEPM2NAFDConnector",
            compute_gate_on_attention=not native,
            ffn_service=None
            if native
            else FfnService(
                gpu_config.DSV41_GPU_FFN_SERVICE_BACKEND,
                afd_timeout_s=gpu_config.DSV41_GPU_AFD_TIMEOUT_S,
            ),
            cudagraph_capture_size=capture_size if graph else None,
            max_num_seqs=gpu_config.DSV41_GPU_MAX_NUM_SEQS,
            max_num_batched_tokens=gpu_config.DSV41_GPU_MAX_BATCHED_TOKENS,
            termination_timeout_s=gpu_config.DSV41_GPU_TERMINATION_TIMEOUT_S,
        ),
        common_vllm_args=gpu_config.DSV41_GPU_COMMON_ARGS,
        phases=tuple(phases),
    )


if __name__ == "__main__":
    from tests.e2e.runner import case_main

    raise SystemExit(case_main(build_case, (config.DSV41_WATCH_SCENARIO, *GPU_IDS)))
