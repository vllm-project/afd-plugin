# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Model-local CUDA cases; importing IDs never resolves model assets."""

from __future__ import annotations

import json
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

# Native vLLM controls.
SCENARIOS = (
    "baseline-eager",
    "baseline-graph",
)
# DeepEP M2N routes on Attention. The FFN side is the standalone FFN service
# (torchrun -m afd_plugin.ffn_faas), which runs only the routed experts.
DEEPEP_M2N_FFN_SERVICE_SCENARIOS = (
    "afd-deepep-m2n-faas-eager-2a2f",
    "afd-deepep-m2n-faas-graph-2a2f",
)
FFN_SERVICE_BACKEND = "gpu-deepep-m2n"
# The checkpoint names the multimodal class; every role serves the text model.
TEXT_ONLY_ARGS = (
    "--hf-overrides",
    json.dumps({"architectures": ["Gemma4ForCausalLM"]}, separators=(",", ":")),
)
# On H100, vLLM 0.34 picks FA4 for Gemma 4, which corrupts its output even
# without AFD (native GSM8K 1/7); Triton attention is correct.
ATTENTION_BACKEND_ARGS = ("--attention-backend", "TRITON_ATTN")
GSM8K_SAMPLES = 7
GSM8K_THRESHOLD = 0.27
CAPTURE_SIZE = 8
MAX_MODEL_LEN = 4096


def build_case(case_id: str, environment: CaseEnvironment) -> Case:
    if environment.device_backend != "gpu":
        raise ValueError("Gemma 4 CUDA E2E requires the gpu backend")
    # baseline, graph, Attention DP, FFN ranks
    profiles = {
        "baseline-eager": (True, False, 4, 0),
        "baseline-graph": (True, True, 4, 0),
        "afd-deepep-m2n-faas-eager-2a2f": (False, False, 2, 2),
        "afd-deepep-m2n-faas-graph-2a2f": (False, True, 2, 2),
    }
    baseline, graph, attention_dp, ffn_ranks = profiles[case_id]
    execution = DECODE_GRAPH if graph else EAGER
    deployment = execution.deployment(
        backend="gpu",
        attention=(attention_dp, 1),
        ffn=None if baseline else (ffn_ranks, 1),
        connector=None if baseline else "DeepEPM2NAFDConnector",
        compute_gate_on_attention=not baseline,
        capture_size=CAPTURE_SIZE,
    )
    if baseline:
        # Without the preset's 8-token budget, as in the AFD cases: at 8
        # tokens vLLM 0.34's torch.compile traces the router's CuTe GEMM
        # tier, which queries NVML and fails.
        deployment = replace(deployment, max_num_batched_tokens=None)
    else:
        assert deployment.ffn is not None
        # The service takes no common vLLM arguments.
        deployment = replace(
            deployment,
            ffn=replace(deployment.ffn, vllm_args=TEXT_ONLY_ARGS),
            ffn_service=FfnService(FFN_SERVICE_BACKEND),
        )
    return Case(
        id=case_id,
        model="Gemma 4 26B-A4B",
        served_model_name_prefix="gemma4-afd",
        deployment=deployment,
        common_vllm_args=(
            f"--max-model-len={MAX_MODEL_LEN}",
            *TEXT_ONLY_ARGS,
            *ATTENTION_BACKEND_ARGS,
        ),
        phases=(
            Phase(
                "evaluation",
                Gsm8kTask(
                    Gsm8kSettings(
                        sample_limit=GSM8K_SAMPLES,
                        threshold=GSM8K_THRESHOLD,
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
        case_main(build_case, (*SCENARIOS, *DEEPEP_M2N_FFN_SERVICE_SCENARIOS))
    )
