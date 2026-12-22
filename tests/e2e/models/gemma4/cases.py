# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Model-local CUDA cases; importing IDs never resolves model assets."""

from __future__ import annotations

import json
import math
import os
import re
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from tests.e2e.case import (
    Case,
    CaseEnvironment,
    DboConfig,
    FfnService,
    Gsm8kSettings,
    Gsm8kTask,
    JsonValue,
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
    "afd-deepep-m2n-faas-graph-dbo-2a2f",
)
# Attention also drafts with the Gemma 4 MTP assistant, a second checkpoint
# (google/gemma-4-26B-A4B-it-assistant) named by MTP_MODEL_ENV.
DEEPEP_M2N_MTP_SCENARIOS = ("afd-deepep-m2n-faas-graph-mtp-2a2f",)
MTP_MODEL_ENV = "AFD_GPU_E2E_MTP_MODEL"
MTP_SPECULATIVE_TOKENS = 3
# With the assistant, vLLM's default H100 attention backend allows only
# piecewise CUDA graphs, and AFD's Attention needs full decode graphs.
MTP_ATTENTION_BACKEND_ARGS = ("--attention-backend", "TRITON_ATTN")
MTP_ACCEPTED_TOKENS_METRIC = "vllm:spec_decode_num_accepted_tokens_total"
METRICS_TIMEOUT_S = 30
FFN_SERVICE_BACKEND = "gpu-deepep-m2n"
# The checkpoint names the multimodal class; every role serves the text model.
TEXT_ONLY_ARGS = (
    "--hf-overrides",
    json.dumps({"architectures": ["Gemma4ForCausalLM"]}, separators=(",", ":")),
)
GSM8K_THRESHOLD = 0.27
# Every case runs 24 questions, 12 at a time: on the first 7 the model gets 1
# to 4 right on either attention backend, too close to the gate, and 12
# requests keep both Attention engines busy in the DBO and MTP cases.
GSM8K_CONCURRENCY = 12
GSM8K_SAMPLES = 2 * GSM8K_CONCURRENCY
DBO_DECODE_THRESHOLD = 2
DBO_PREFILL_THRESHOLD = 8
CAPTURE_SIZE = 8
MAX_MODEL_LEN = 4096


def mtp_accepted_tokens(metrics: str, attention_engines: int) -> dict[str, JsonValue]:
    """Each Attention engine's accepted draft tokens from vLLM's /metrics text.

    Raises unless every engine reports a finite count above zero.
    """
    accepted: dict[str, float] = {}
    for line in metrics.splitlines():
        engine = re.search(r'engine="([^"]+)"', line)
        if line.startswith(MTP_ACCEPTED_TOKENS_METRIC + "{") and engine:
            accepted[engine[1]] = float(line.rsplit(" ", 1)[1])
    if len(accepted) != attention_engines or not all(
        math.isfinite(count) and count > 0 for count in accepted.values()
    ):
        raise RuntimeError(
            f"MTP drafts were not accepted on every Attention engine: {accepted}"
        )
    return {**accepted}


@dataclass(frozen=True)
class MtpGsm8kTask:
    """GSM8K, then vLLM's counters: every Attention engine accepted drafts."""

    gsm8k: Gsm8kTask
    attention_engines: int

    def resolve(
        self, environment: Mapping[str, str]
    ) -> tuple[MtpGsm8kTask, tuple[str, ...]]:
        gsm8k, reasons = self.gsm8k.resolve(environment)
        return replace(self, gsm8k=gsm8k), reasons

    def execute(
        self, *, base_url: str, model_name: str, checkpoint: str, output_path: Path
    ) -> dict[str, JsonValue]:
        result = self.gsm8k.execute(
            base_url=base_url,
            model_name=model_name,
            checkpoint=checkpoint,
            output_path=output_path,
        )
        with urllib.request.urlopen(
            f"{base_url}/metrics", timeout=METRICS_TIMEOUT_S
        ) as response:
            metrics = response.read().decode()
        accepted = mtp_accepted_tokens(metrics, self.attention_engines)
        return {**result, "mtp_accepted_tokens": accepted}


def build_case(case_id: str, environment: CaseEnvironment) -> Case:
    if environment.device_backend != "gpu":
        raise ValueError("Gemma 4 CUDA E2E requires the gpu backend")
    # baseline, graph, DBO, MTP, Attention DP, FFN ranks
    profiles = {
        "baseline-eager": (True, False, False, False, 4, 0),
        "baseline-graph": (True, True, False, False, 4, 0),
        "afd-deepep-m2n-faas-eager-2a2f": (False, False, False, False, 2, 2),
        "afd-deepep-m2n-faas-graph-2a2f": (False, True, False, False, 2, 2),
        "afd-deepep-m2n-faas-graph-dbo-2a2f": (False, True, True, False, 2, 2),
        "afd-deepep-m2n-faas-graph-mtp-2a2f": (False, True, False, True, 2, 2),
    }
    baseline, graph, dbo, mtp, attention_dp, ffn_ranks = profiles[case_id]
    execution = DECODE_GRAPH if graph else EAGER
    deployment = execution.deployment(
        backend="gpu",
        attention=(attention_dp, 1),
        ffn=None if baseline else (ffn_ranks, 1),
        connector=None if baseline else "DeepEPM2NAFDConnector",
        compute_gate_on_attention=not baseline,
        dbo=DboConfig(DBO_DECODE_THRESHOLD, DBO_PREFILL_THRESHOLD) if dbo else None,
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
    if mtp:
        assistant = os.environ.get(MTP_MODEL_ENV)
        if not assistant:
            raise ValueError(f"{MTP_MODEL_ENV} must name the MTP assistant")
        speculative_config = {
            "method": "mtp",
            "model": assistant,
            "num_speculative_tokens": MTP_SPECULATIVE_TOKENS,
        }
        # The assistant has no experts, so only Attention gets it. A decode
        # step verifies 1 + MTP_SPECULATIVE_TOKENS tokens per request.
        deployment = replace(
            deployment,
            attention=replace(
                deployment.attention,
                vllm_args=(
                    "--speculative-config",
                    json.dumps(speculative_config, separators=(",", ":")),
                    *MTP_ATTENTION_BACKEND_ARGS,
                ),
            ),
            cudagraph_capture_size=CAPTURE_SIZE * (1 + MTP_SPECULATIVE_TOKENS),
        )
    gsm8k = Gsm8kTask(
        Gsm8kSettings(
            sample_limit=GSM8K_SAMPLES,
            threshold=GSM8K_THRESHOLD,
            num_concurrent=GSM8K_CONCURRENCY,
            minimum_samples=GSM8K_SAMPLES,
        )
    )
    return Case(
        id=case_id,
        model="Gemma 4 26B-A4B",
        served_model_name_prefix="gemma4-afd",
        deployment=deployment,
        common_vllm_args=(
            f"--max-model-len={MAX_MODEL_LEN}",
            *TEXT_ONLY_ARGS,
        ),
        phases=(
            Phase(
                "evaluation",
                MtpGsm8kTask(gsm8k, attention_dp) if mtp else gsm8k,
                (Mrv2Check(("attention", "ffn"), graph=True, dbo=dbo),)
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
            (
                *SCENARIOS,
                *DEEPEP_M2N_FFN_SERVICE_SCENARIOS,
                *DEEPEP_M2N_MTP_SCENARIOS,
            ),
        )
    )
