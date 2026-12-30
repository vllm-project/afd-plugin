# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""DeepSeek-V2-Lite IDs and model-local Case construction.

Collection imports IDs only. build_case executes in the runner subprocess.
GPU and NPU declarations share capabilities, not scenario selection in the runner.
"""

from __future__ import annotations

from dataclasses import replace

from tests.e2e.case import (
    ATTENTION_ROLE,
    FFN_ROLE,
    Case,
    CaseEnvironment,
    DboConfig,
    FfnService,
    Gsm8kSettings,
    Gsm8kTask,
    Mrv2Check,
    Phase,
)
from tests.e2e.presets import DECODE_GRAPH, EAGER

DEEPEP_M2N_SCENARIOS = (
    "afd-deepep-m2n-eager-2a2f",
    "afd-deepep-m2n-graph-2a2f",
    "afd-deepep-m2n-graph-dbo-2a2f",
    "afd-deepep-m2n-eager-tp2-2a2f",
    "afd-deepep-m2n-graph-tp2-2a2f",
)
# The same DeepEP M2N deployments with the FFN side served by the standalone FFN
# service (torchrun -m afd_plugin.ffn_faas) instead of `vllm serve`; Attention
# launches exactly as in the mirrored case.
DEEPEP_M2N_FFN_SERVICE_SCENARIOS = (
    "afd-deepep-m2n-faas-eager-2a2f",
    "afd-deepep-m2n-faas-graph-2a2f",
    "afd-deepep-m2n-faas-graph-dbo-2a2f",
    "afd-deepep-m2n-faas-eager-tp2-2a2f",
    "afd-deepep-m2n-faas-graph-tp2-2a2f",
)
# The FFN service deployments with `transport: nccl`, as the `_nccl` recipe
# runs them: no afdEP-comm, SM80+ GPUs; DeepSeek-V2-Lite fits 4x L4.
DEEPEP_M2N_NCCL_SCENARIOS = (
    "afd-deepep-m2n-nccl-eager-2a2f",
    "afd-deepep-m2n-nccl-graph-2a2f",
    "afd-deepep-m2n-nccl-eager-dbo-2a2f",
    "afd-deepep-m2n-nccl-graph-dbo-2a2f",
    "afd-deepep-m2n-nccl-eager-tp2-2a2f",
    "afd-deepep-m2n-nccl-graph-tp2-2a2f",
)
NCCL_TRANSPORT_CONFIG = (("transport", "nccl"),)
FFN_SERVICE_BACKEND = "gpu-deepep-m2n"
GPU_IDS = ("baseline-graph",)
NPU_IDS = (
    "baseline-graph",
    "afd-eager-2a2f",
    "afd-graph-2a2f",
    "afd-graph-dbo-2a2f",
    "afd-eager-2a1f",
    "afd-graph-2a1f",
    "afd-graph-dbo-2a1f",
)
V2_DBO_COMPARISON_SCENARIOS = frozenset(
    (
        "afd-deepep-m2n-nccl-eager-2a2f",
        "afd-deepep-m2n-nccl-eager-dbo-2a2f",
        "afd-deepep-m2n-nccl-graph-dbo-2a2f",
    ),
)
DEFAULT_GSM8K_SAMPLE_LIMIT = 7
V2_DBO_SAMPLE_LIMIT = 128
SMOKE_THRESHOLD = 0.25
ACCURACY_THRESHOLD = 0.27
SMOKE_MAX_SAMPLES = 24
COMPARISON_CONCURRENCY = 12
CAPTURE_SIZE = 8
MAX_MODEL_LEN = 4096
# On 950DT, MLA prefill needs an extra packed KV layer after graph capture.
# The Attention-only weights leave most of the default budget for KV blocks.
NPU_GRAPH_ATTENTION_MEMORY_UTILIZATION = 0.85
DBO_DECODE_THRESHOLD = 2
DBO_PREFILL_THRESHOLD = 8


def stable_ids(backend: str) -> tuple[str, ...]:
    if backend == "gpu":
        return GPU_IDS
    if backend == "npu":
        return NPU_IDS
    raise ValueError(f"unknown backend {backend!r}")


def build_case(case_id: str, environment: CaseEnvironment) -> Case:
    backend = environment.device_backend
    allowed = stable_ids(backend) + (
        (
            *DEEPEP_M2N_SCENARIOS,
            *DEEPEP_M2N_FFN_SERVICE_SCENARIOS,
            *DEEPEP_M2N_NCCL_SCENARIOS,
        )
        if backend == "gpu"
        else ()
    )
    if case_id not in allowed:
        raise ValueError(f"unsupported {backend} DeepSeek-V2-Lite case {case_id!r}")
    # The table is model-local. No shared module selects a model or case ID.
    # baseline, graph, dbo, Attention DP/TP, FFN DP/TP
    profiles = {
        "baseline-graph": (True, True, False, 4, 1, 0, 1),
        "afd-eager-2a1f": (False, False, False, 2, 1, 1, 1),
        "afd-graph-2a1f": (False, True, False, 2, 1, 1, 1),
        "afd-graph-dbo-2a1f": (False, True, True, 2, 1, 1, 1),
        "afd-eager-2a2f": (False, False, False, 2, 1, 2, 1),
        "afd-graph-2a2f": (False, True, False, 2, 1, 2, 1),
        "afd-graph-dbo-2a2f": (False, True, True, 2, 1, 2, 1),
        "afd-deepep-m2n-eager-2a2f": (False, False, False, 2, 1, 2, 1),
        "afd-deepep-m2n-graph-2a2f": (False, True, False, 2, 1, 2, 1),
        "afd-deepep-m2n-graph-dbo-2a2f": (False, True, True, 2, 1, 2, 1),
        "afd-deepep-m2n-eager-tp2-2a2f": (False, False, False, 1, 2, 2, 1),
        "afd-deepep-m2n-graph-tp2-2a2f": (False, True, False, 1, 2, 2, 1),
        "afd-deepep-m2n-faas-eager-2a2f": (False, False, False, 2, 1, 2, 1),
        "afd-deepep-m2n-faas-graph-2a2f": (False, True, False, 2, 1, 2, 1),
        "afd-deepep-m2n-faas-graph-dbo-2a2f": (False, True, True, 2, 1, 2, 1),
        "afd-deepep-m2n-faas-eager-tp2-2a2f": (False, False, False, 1, 2, 2, 1),
        "afd-deepep-m2n-faas-graph-tp2-2a2f": (False, True, False, 1, 2, 2, 1),
        "afd-deepep-m2n-nccl-eager-2a2f": (False, False, False, 2, 1, 2, 1),
        "afd-deepep-m2n-nccl-graph-2a2f": (False, True, False, 2, 1, 2, 1),
        "afd-deepep-m2n-nccl-eager-dbo-2a2f": (False, False, True, 2, 1, 2, 1),
        "afd-deepep-m2n-nccl-graph-dbo-2a2f": (False, True, True, 2, 1, 2, 1),
        "afd-deepep-m2n-nccl-eager-tp2-2a2f": (False, False, False, 1, 2, 2, 1),
        "afd-deepep-m2n-nccl-graph-tp2-2a2f": (False, True, False, 1, 2, 2, 1),
    }
    baseline, graph, dbo, a_dp, a_tp, f_dp, f_tp = profiles[case_id]
    execution = DECODE_GRAPH if graph else EAGER
    comparison = case_id in V2_DBO_COMPARISON_SCENARIOS
    nccl = case_id in DEEPEP_M2N_NCCL_SCENARIOS
    ffn_service = case_id in DEEPEP_M2N_FFN_SERVICE_SCENARIOS or nccl
    deepep = case_id in DEEPEP_M2N_SCENARIOS or ffn_service or nccl
    minimum_samples = SMOKE_MAX_SAMPLES if comparison or dbo else 1
    sample_limit = (
        V2_DBO_SAMPLE_LIMIT
        if comparison
        else max(DEFAULT_GSM8K_SAMPLE_LIMIT, minimum_samples)
    )
    deployment = execution.deployment(
        backend=backend,
        connector=(
            None
            if baseline
            else "DeepEPM2NAFDConnector"
            if deepep
            else "CAMP2pAFDConnector"
        ),
        attention=(a_dp, a_tp),
        ffn=None if baseline else (f_dp, f_tp),
        capture_size=CAPTURE_SIZE,
        compute_gate_on_attention=deepep,
        dbo=DboConfig(DBO_DECODE_THRESHOLD, DBO_PREFILL_THRESHOLD) if dbo else None,
    )
    if backend == "npu" and graph and not baseline:
        attention = replace(
            deployment.attention,
            vllm_args=(
                "--gpu-memory-utilization",
                str(NPU_GRAPH_ATTENTION_MEMORY_UTILIZATION),
            ),
        )
        deployment = replace(deployment, attention=attention)
    if ffn_service:
        deployment = replace(deployment, ffn_service=FfnService(FFN_SERVICE_BACKEND))
    if nccl:
        deployment = replace(deployment, connector_extra_config=NCCL_TRANSPORT_CONFIG)
    return Case(
        id=case_id,
        model="DeepSeek-V2-Lite",
        served_model_name_prefix="deepseek-v2-lite-afd",
        deployment=deployment,
        common_vllm_args=(f"--max-model-len={MAX_MODEL_LEN}",),
        phases=(
            Phase(
                name="evaluation",
                task=Gsm8kTask(
                    Gsm8kSettings(
                        sample_limit=sample_limit,
                        threshold=ACCURACY_THRESHOLD if comparison else SMOKE_THRESHOLD,
                        num_concurrent=COMPARISON_CONCURRENCY
                        if comparison or dbo
                        else None,
                        minimum_samples=minimum_samples,
                        smoke_max_samples=SMOKE_MAX_SAMPLES,
                        smoke_threshold=SMOKE_THRESHOLD,
                        larger_sample_threshold=ACCURACY_THRESHOLD,
                    ),
                ),
                checks=(
                    (Mrv2Check((ATTENTION_ROLE, FFN_ROLE), graph=graph, dbo=dbo),)
                    if not baseline and (graph or dbo)
                    else ()
                ),
            ),
        ),
    )


if __name__ == "__main__":
    # The shared entry receives the builder, and never imports this model.
    from tests.e2e.runner import case_main

    raise SystemExit(
        case_main(
            build_case,
            tuple(
                dict.fromkeys(
                    (
                        *GPU_IDS,
                        *NPU_IDS,
                        *DEEPEP_M2N_SCENARIOS,
                        *DEEPEP_M2N_FFN_SERVICE_SCENARIOS,
                        *DEEPEP_M2N_NCCL_SCENARIOS,
                    )
                )
            ),
        )
    )
