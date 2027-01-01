# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Model-local CUDA cases for Mistral 5 Shortcut Latent MoE.

Importing IDs never resolves model assets or device runtimes.
"""

from __future__ import annotations

import os
from dataclasses import replace

from tests.e2e.case import (
    Case,
    CaseEnvironment,
    FfnService,
    Gsm8kSettings,
    Gsm8kTask,
    Mrv2Check,
    Phase,
)
from tests.e2e.presets import DECODE_GRAPH, EAGER

# Native vLLM controls (single-GPU Nano).
SCENARIOS = (
    "baseline-eager",
    "baseline-graph",
)
# DeepEP M2N routes on Attention with native Shortcut Attention/MoE overlap
# (no DBO). Minimum FFN rank count is 2 because Mistral 5 has 512 routed
# experts and afdEP caps local experts per FFN rank at 256.
DEEPEP_M2N_SCENARIOS = (
    "afd-deepep-m2n-eager-1a2f",
    "afd-deepep-m2n-graph-1a2f",
    "afd-deepep-m2n-eager-2a2f",
    "afd-deepep-m2n-graph-2a2f",
    "afd-deepep-m2n-graph-tp2-2a2f",
)
# Standalone FFN service twins (`torchrun -m afd_plugin.ffn_faas`).
DEEPEP_M2N_FFN_SERVICE_SCENARIOS = (
    "afd-deepep-m2n-faas-eager-1a2f",
    "afd-deepep-m2n-faas-graph-1a2f",
    "afd-deepep-m2n-faas-eager-2a2f",
    "afd-deepep-m2n-faas-graph-2a2f",
    "afd-deepep-m2n-faas-graph-tp2-2a2f",
)
FFN_SERVICE_BACKEND = "gpu-deepep-m2n"
MISTRAL5_VLLM_ARGS = (
    "--tokenizer-mode",
    "mistral",
    "--config-format",
    "mistral",
    "--language-model-only",
)
GSM8K_SAMPLES = 7
GSM8K_THRESHOLD = 0.27
CAPTURE_SIZE = 8
MAX_MODEL_LEN = 4096


def build_case(case_id: str, environment: CaseEnvironment) -> Case:
    if environment.device_backend != "gpu":
        raise ValueError("Mistral 5 CUDA E2E requires the gpu backend")
    # baseline, graph, Attention DP, Attention TP, FFN ranks
    profiles = {
        "baseline-eager": (True, False, 1, 1, 0),
        "baseline-graph": (True, True, 1, 1, 0),
        "afd-deepep-m2n-eager-1a2f": (False, False, 1, 1, 2),
        "afd-deepep-m2n-graph-1a2f": (False, True, 1, 1, 2),
        "afd-deepep-m2n-eager-2a2f": (False, False, 2, 1, 2),
        "afd-deepep-m2n-graph-2a2f": (False, True, 2, 1, 2),
        "afd-deepep-m2n-graph-tp2-2a2f": (False, True, 1, 2, 2),
        "afd-deepep-m2n-faas-eager-1a2f": (False, False, 1, 1, 2),
        "afd-deepep-m2n-faas-graph-1a2f": (False, True, 1, 1, 2),
        "afd-deepep-m2n-faas-eager-2a2f": (False, False, 2, 1, 2),
        "afd-deepep-m2n-faas-graph-2a2f": (False, True, 2, 1, 2),
        "afd-deepep-m2n-faas-graph-tp2-2a2f": (False, True, 1, 2, 2),
    }
    baseline, graph, attention_dp, attention_tp, ffn_ranks = profiles[case_id]
    execution = DECODE_GRAPH if graph else EAGER
    ffn_service = case_id in DEEPEP_M2N_FFN_SERVICE_SCENARIOS
    deployment = execution.deployment(
        backend="gpu",
        attention=(attention_dp, attention_tp),
        ffn=None if baseline else (ffn_ranks, 1),
        connector=None if baseline else "DeepEPM2NAFDConnector",
        compute_gate_on_attention=not baseline,
        capture_size=CAPTURE_SIZE,
    )
    if baseline:
        deployment = replace(deployment, max_num_batched_tokens=None)
    elif ffn_service:
        assert deployment.ffn is not None
        # The standalone FFN service does not inherit common_vllm_args.
        deployment = replace(
            deployment,
            ffn=replace(deployment.ffn, vllm_args=MISTRAL5_VLLM_ARGS),
            ffn_service=FfnService(FFN_SERVICE_BACKEND),
        )
    if not baseline and (transport := os.environ.get("AFD_DEEPEP_M2N_TRANSPORT")):
        deployment = replace(
            deployment,
            connector_extra_config=(
                *deployment.connector_extra_config,
                ("transport", transport),
            ),
        )
    return Case(
        id=case_id,
        model="Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview)",
        served_model_name_prefix="mistral5-afd",
        deployment=deployment,
        common_vllm_args=(
            f"--max-model-len={MAX_MODEL_LEN}",
            *MISTRAL5_VLLM_ARGS,
        ),
        phases=(
            Phase(
                "evaluation",
                Gsm8kTask(
                    Gsm8kSettings(
                        sample_limit=GSM8K_SAMPLES,
                        threshold=GSM8K_THRESHOLD,
                        tokenizer_backend="none",
                    )
                ),
                (Mrv2Check(("attention", "ffn"), graph=True),)
                if not baseline and graph
                else (),
            ),
        ),
    )


if __name__ == "__main__":
    from tests.e2e.runner import case_main

    raise SystemExit(
        case_main(
            build_case,
            (*SCENARIOS, *DEEPEP_M2N_SCENARIOS, *DEEPEP_M2N_FFN_SERVICE_SCENARIOS),
        )
    )
