# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Model-local CUDA cases; importing IDs never resolves model assets."""

from __future__ import annotations

import os
import sys
from dataclasses import replace

from tests.e2e.case import (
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

SCENARIOS = (
    "baseline-graph",
    "afd-eager-2a1f",
    "afd-graph-2a1f",
    "afd-graph-dbo-2a1f",
)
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
# The FFN service deployments with `transport: nccl`: no afdEP-comm, SM80+
# GPUs. At FFN EP2 each rank holds ~29 GB of BF16 experts, so they need GPUs
# larger than an L4 (validated on H100).
DEEPEP_M2N_NCCL_SCENARIOS = (
    "afd-deepep-m2n-nccl-eager-2a2f",
    "afd-deepep-m2n-nccl-graph-2a2f",
    "afd-deepep-m2n-nccl-graph-dbo-2a2f",
)
NCCL_TRANSPORT_CONFIG = (("transport", "nccl"),)
FFN_SERVICE_BACKEND = "gpu-deepep-m2n"
# The block-FP8 checkpoint on the modular kernel vLLM's `auto` picks: DeepGEMM
# on SM90, TRT-LLM on SM100.
DEEPEP_M2N_FP8_AUTO_SCENARIOS = ("afd-deepep-m2n-faas-fp8-graph-2a2f",)
# DeepEP M2N with the FFN service on vLLM's Humming experts
# (`--moe-backend humming`) and the FP8 payload. Humming runs only quantized
# experts, so these cases load the block-FP8 checkpoint (Qwen3-30B-A3B-FP8),
# not the BF16 one.
DEEPEP_M2N_HUMMING_SCENARIOS = ("afd-deepep-m2n-faas-humming-graph-2a2f",)
# Humming keeps BF16 activations unless told to take block-128 FP8 input,
# which the FP8 payload delivers.
HUMMING_INPUT_QUANT_CONFIG = (
    '{"dtype":"float8e4m3","group_size":128,"quant_mode":"dynamic_group"}'
)
# DeepEP M2N with the FFN service on vLLM's Marlin experts
# (`--moe-backend marlin`) on the block-FP8 checkpoint: a `Standard`-format
# kernel, so the FFN reads the rows as the `standard` wire (BF16 payload:
# Marlin takes BF16 activations).
DEEPEP_M2N_MARLIN_SCENARIOS = ("afd-deepep-m2n-faas-marlin-graph-2a2f",)
# Cases that load Qwen3-30B-A3B-FP8.
DEEPEP_M2N_FP8_SCENARIOS = (
    DEEPEP_M2N_FP8_AUTO_SCENARIOS
    + DEEPEP_M2N_HUMMING_SCENARIOS
    + DEEPEP_M2N_MARLIN_SCENARIOS
)
MULTI_POD_IDS = (
    "afd-deepep-m2n-eager-2a2f",
    "afd-deepep-m2n-graph-2a2f",
    "afd-deepep-m2n-graph-dbo-2a2f",
    "afd-deepep-m2n-faas-eager-2a2f",
    "afd-deepep-m2n-faas-graph-2a2f",
    "afd-deepep-m2n-faas-graph-dbo-2a2f",
)
MULTI_POD_GSM8K_SAMPLES = 100

GSM8K_SAMPLES = 7
GSM8K_THRESHOLD = 0.27
DBO_CONCURRENCY = 12
DBO_MINIMUM_SAMPLES = 2 * DBO_CONCURRENCY
DBO_DECODE_THRESHOLD = 2
DBO_PREFILL_THRESHOLD = 8
CAPTURE_SIZE = 8
MAX_MODEL_LEN = 4096


def build_multi_pod_case(case_id: str, environment: CaseEnvironment) -> Case:
    if case_id not in MULTI_POD_IDS:
        raise ValueError(f"unsupported GPU multi-pod case {case_id!r}")
    case = build_case(case_id, environment)
    dbo = case.deployment.dbo is not None
    return replace(
        case,
        # Preserve the served name used by the existing distributed entry.
        served_model_name_prefix="deepseek-v2-lite-afd",
        phases=(
            Phase(
                "evaluation",
                Gsm8kTask(
                    Gsm8kSettings(
                        sample_limit=MULTI_POD_GSM8K_SAMPLES,
                        threshold=GSM8K_THRESHOLD,
                        num_concurrent=DBO_CONCURRENCY if dbo else None,
                        minimum_samples=DBO_MINIMUM_SAMPLES if dbo else 1,
                    )
                ),
            ),
        ),
    )


def build_case(case_id: str, environment: CaseEnvironment) -> Case:
    if environment.device_backend != "gpu":
        raise ValueError("Qwen3 MoE CUDA E2E requires the gpu backend")
    profiles = {
        "baseline-graph": (True, True, False, 4, 1, 0, 1),
        "afd-eager-2a1f": (False, False, False, 2, 1, 1, 1),
        "afd-graph-2a1f": (False, True, False, 2, 1, 1, 1),
        "afd-graph-dbo-2a1f": (False, True, True, 2, 1, 1, 1),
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
        "afd-deepep-m2n-faas-fp8-graph-2a2f": (False, True, False, 2, 1, 2, 1),
        "afd-deepep-m2n-faas-humming-graph-2a2f": (False, True, False, 2, 1, 2, 1),
        "afd-deepep-m2n-faas-marlin-graph-2a2f": (False, True, False, 2, 1, 2, 1),
        "afd-deepep-m2n-nccl-eager-2a2f": (False, False, False, 2, 1, 2, 1),
        "afd-deepep-m2n-nccl-graph-2a2f": (False, True, False, 2, 1, 2, 1),
        "afd-deepep-m2n-nccl-graph-dbo-2a2f": (False, True, True, 2, 1, 2, 1),
    }
    baseline, graph, dbo, a_dp, a_tp, f_dp, f_tp = profiles[case_id]
    execution = DECODE_GRAPH if graph else EAGER
    humming = case_id in DEEPEP_M2N_HUMMING_SCENARIOS
    marlin = case_id in DEEPEP_M2N_MARLIN_SCENARIOS
    nccl = case_id in DEEPEP_M2N_NCCL_SCENARIOS
    ffn_service = (
        case_id in DEEPEP_M2N_FFN_SERVICE_SCENARIOS
        or case_id in DEEPEP_M2N_FP8_SCENARIOS
        or nccl
    )
    deepep = case_id in DEEPEP_M2N_SCENARIOS or ffn_service or nccl
    deployment = execution.deployment(
        backend="gpu",
        attention=(a_dp, a_tp),
        ffn=None if baseline else (f_dp, f_tp),
        connector=None
        if baseline
        else "DeepEPM2NAFDConnector"
        if deepep
        else "P2pNcclAFDConnector",
        compute_gate_on_attention=deepep,
        dbo=DboConfig(DBO_DECODE_THRESHOLD, DBO_PREFILL_THRESHOLD) if dbo else None,
        capture_size=CAPTURE_SIZE,
    )
    if ffn_service:
        deployment = replace(deployment, ffn_service=FfnService(FFN_SERVICE_BACKEND))
    if nccl:
        deployment = replace(deployment, connector_extra_config=NCCL_TRANSPORT_CONFIG)
    if humming:
        assert deployment.ffn is not None
        deployment = replace(
            deployment,
            ffn=replace(
                deployment.ffn,
                vllm_args=("--moe-backend=humming",),
                environment=(
                    ("VLLM_HUMMING_INPUT_QUANT_CONFIG", HUMMING_INPUT_QUANT_CONFIG),
                ),
            ),
        )
    if marlin:
        assert deployment.ffn is not None
        deployment = replace(
            deployment,
            ffn=replace(deployment.ffn, vllm_args=("--moe-backend=marlin",)),
        )
    # The switch picks the transport of the other DeepEP M2N cases; the NCCL
    # cases always run `transport: nccl`.
    if (
        deepep
        and not nccl
        and (transport := os.environ.get("AFD_DEEPEP_M2N_TRANSPORT"))
    ):
        deployment = replace(
            deployment,
            connector_extra_config=(
                *deployment.connector_extra_config,
                ("transport", transport),
            ),
        )
    return Case(
        id=case_id,
        model="Qwen3 MoE",
        served_model_name_prefix="qwen3-moe-afd",
        deployment=deployment,
        common_vllm_args=(f"--max-model-len={MAX_MODEL_LEN}",),
        phases=(
            Phase(
                "evaluation",
                Gsm8kTask(
                    Gsm8kSettings(
                        sample_limit=DBO_MINIMUM_SAMPLES if dbo else GSM8K_SAMPLES,
                        threshold=GSM8K_THRESHOLD,
                        num_concurrent=DBO_CONCURRENCY if dbo else None,
                        minimum_samples=DBO_MINIMUM_SAMPLES if dbo else 1,
                    )
                ),
                (Mrv2Check(("attention", "ffn"), graph=graph, dbo=dbo),)
                if not baseline and (graph or dbo)
                else (),
            ),
        ),
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["multi-pod"]:
        from tests.e2e.multi_pod.runner import case_main as multi_pod_case_main

        raise SystemExit(
            multi_pod_case_main(build_multi_pod_case, MULTI_POD_IDS, sys.argv[2:])
        )
    from tests.e2e.runner import case_main

    raise SystemExit(
        case_main(
            build_case,
            (
                *SCENARIOS,
                *DEEPEP_M2N_SCENARIOS,
                *DEEPEP_M2N_FFN_SERVICE_SCENARIOS,
                *DEEPEP_M2N_FP8_SCENARIOS,
                *DEEPEP_M2N_NCCL_SCENARIOS,
            ),
        )
    )
