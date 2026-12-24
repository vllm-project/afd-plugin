# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""GLM-5.3 MXFP4xFP8 CUDA cases on one 8-GPU node; IDs only at import.

The native baseline runs DP8 with expert parallelism; the AFD cases run
DeepEP M2N 4A4F with the FFN role on the standalone FFN service. Both run the
MXFP4 experts on the kernel vLLM's ``auto`` picks for the GPU; the FFN accepts
modular kernels only, so the two can differ. The AFD cases cover eager, graph,
graph + DBO (decode-only micro-batching), graph + MTP and graph + MTP + DBO,
the modes the 4A4F recipes run; none runs in CI.
"""

from __future__ import annotations

import json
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
    Task,
)
from tests.e2e.checks.speculative import SpeculativeTask
from tests.e2e.presets import DECODE_GRAPH, EAGER

SCENARIOS = (
    "baseline-eager",
    "afd-deepep-m2n-faas-eager-4a4f",
    "afd-deepep-m2n-faas-graph-4a4f",
    "afd-deepep-m2n-faas-graph-dbo-4a4f",
    "afd-deepep-m2n-faas-graph-mtp-4a4f",
    "afd-deepep-m2n-faas-graph-mtp-dbo-4a4f",
)
GPU_COUNT = 8
GSM8K_SAMPLES = 50
# The AFD eager case evaluates more samples, for a steadier accuracy, and sends
# them concurrently: one at a time takes about 35 minutes.
EAGER_GSM8K_SAMPLES = 100
EAGER_CONCURRENCY = 16
GSM8K_THRESHOLD = 0.85
CAPTURE_SIZE = 16
# Graph DBO replays only when every Attention rank fills more than half of the
# captured requests. The concurrency fills all DBO_CAPTURE_SIZE slots of the
# four ranks, which leaves room for uneven request routing.
DBO_CAPTURE_SIZE = 8
DBO_CONCURRENCY = 32
DBO_MINIMUM_SAMPLES = 2 * DBO_CONCURRENCY
MAX_MODEL_LEN = 4096
COMMON_VLLM_ARGS = (
    f"--max-model-len={MAX_MODEL_LEN}",
    "--kv-cache-dtype=fp8",
    "--enable-ep-weight-filter",
    "--api-server-count=1",
    # BF16 inputs for the MXFP4 linear layers: on SM100, vLLM 0.34 has no kernel
    # for the checkpoint's block-128 FP8 ones and fails to load.
    '--quantization-config={"linear":{"activation":null}}',
)
FFN_SERVICE_BACKEND = "gpu-deepep-m2n"
# The two roles load different shards of the 415 GB checkpoint and can reach
# the M2N rendezvous far apart on a cold load; the service default is 600 s.
FFN_SERVICE_AFD_TIMEOUT_S = 3600
# DBO micro-batches decode steps only: GLM rejects a prefill threshold at or
# below the batched-token budget, so the budget is explicit.
MAX_NUM_BATCHED_TOKENS = MAX_MODEL_LEN
DBO = DboConfig(
    decode_token_threshold=2, prefill_token_threshold=MAX_NUM_BATCHED_TOKENS + 1
)
# MTP runs on the Attention ranks only, with the checkpoint's draft layer.
NUM_SPECULATIVE_TOKENS = 3
MTP_VLLM_ARGS = (
    "--speculative-config="
    + json.dumps(
        {"method": "mtp", "num_speculative_tokens": NUM_SPECULATIVE_TOKENS},
        separators=(",", ":"),
    ),
)


def build_case(case_id: str, environment: CaseEnvironment) -> Case:
    if environment.device_backend != "gpu":
        raise ValueError("GLM-5.3 E2E requires the gpu backend")
    # case -> (baseline, graph, dbo, mtp)
    profiles = {
        "baseline-eager": (True, False, False, False),
        "afd-deepep-m2n-faas-eager-4a4f": (False, False, False, False),
        "afd-deepep-m2n-faas-graph-4a4f": (False, True, False, False),
        "afd-deepep-m2n-faas-graph-dbo-4a4f": (False, True, True, False),
        "afd-deepep-m2n-faas-graph-mtp-4a4f": (False, True, False, True),
        "afd-deepep-m2n-faas-graph-mtp-dbo-4a4f": (False, True, True, True),
    }
    baseline, graph, dbo, mtp = profiles[case_id]
    execution = DECODE_GRAPH if graph else EAGER
    half = GPU_COUNT // 2
    capture_size = DBO_CAPTURE_SIZE if dbo else CAPTURE_SIZE
    deployment = execution.deployment(
        backend="gpu",
        attention=(GPU_COUNT, 1) if baseline else (half, 1),
        ffn=None if baseline else (half, 1),
        connector=None if baseline else "DeepEPM2NAFDConnector",
        compute_gate_on_attention=not baseline,
        capture_size=capture_size,
        dbo=DBO if dbo else None,
    )
    if dbo:
        deployment = replace(deployment, max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS)
    if mtp:
        # Each decode step carries 1 + k tokens per request: capture the
        # largest step of max_num_seqs requests.
        deployment = replace(
            deployment,
            cudagraph_capture_size=capture_size * (1 + NUM_SPECULATIVE_TOKENS),
            attention=replace(deployment.attention, vllm_args=MTP_VLLM_ARGS),
        )
    if baseline:
        # The native baseline keeps vLLM's default prefill chunk.
        deployment = replace(deployment, max_num_batched_tokens=None)
    else:
        deployment = replace(
            deployment,
            ffn_service=FfnService(
                FFN_SERVICE_BACKEND, afd_timeout_s=FFN_SERVICE_AFD_TIMEOUT_S
            ),
        )
    samples, concurrency = GSM8K_SAMPLES, None
    if dbo:
        samples, concurrency = DBO_MINIMUM_SAMPLES, DBO_CONCURRENCY
    elif not (baseline or graph):
        samples, concurrency = EAGER_GSM8K_SAMPLES, EAGER_CONCURRENCY
    task: Task = Gsm8kTask(
        Gsm8kSettings(
            sample_limit=samples,
            threshold=GSM8K_THRESHOLD,
            num_concurrent=concurrency,
            minimum_samples=DBO_MINIMUM_SAMPLES if dbo else 1,
        )
    )
    if mtp:
        # Accuracy and graph replays also pass when every draft is rejected.
        task = SpeculativeTask(task, engines=deployment.attention.dp)
    return Case(
        id=case_id,
        model="GLM-5.3",
        served_model_name_prefix="glm-5-3-afd",
        deployment=deployment,
        common_vllm_args=COMMON_VLLM_ARGS,
        phases=(
            Phase(
                "evaluation",
                task,
                (Mrv2Check(("attention", "ffn"), graph=True, dbo=dbo),)
                if graph
                else (),
            ),
        ),
    )


if __name__ == "__main__":
    from tests.e2e.runner import case_main

    raise SystemExit(case_main(build_case, SCENARIOS))
