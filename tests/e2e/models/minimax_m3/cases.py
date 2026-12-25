# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Manual NPU MiniMax native control and synchronous CAMP2P cases."""

from __future__ import annotations

import json
from pathlib import Path

from tests.e2e.case import (
    CLEANUP_PROFILE_STRICT,
    EXECUTION_EAGER,
    EXECUTION_FULL_DECODE_GRAPH,
    Case,
    CaseEnvironment,
    Deployment,
    Gsm8kSettings,
    Gsm8kTask,
    Mrv2Check,
    Phase,
    Role,
)

MODEL_NAME = "MiniMax-M3.1-Flash"
SCENARIOS = {
    "baseline-minimax-m3-eager-4": (4, EXECUTION_EAGER, True),
    "afd-minimax-m3-sync-camp2p-eager-2a2f": (2, EXECUTION_EAGER, False),
    "afd-minimax-m3-sync-camp2p-graph-2a2f": (2, EXECUTION_FULL_DECODE_GRAPH, False),
    "afd-minimax-m3-sync-camp2p-eager-4a4f": (4, EXECUTION_EAGER, False),
    "afd-minimax-m3-sync-camp2p-graph-4a4f": (4, EXECUTION_FULL_DECODE_GRAPH, False),
}
NATIVE_PLUGINS = (
    "ascend,ascend_model,ascend_model_loader,ascend_kv_connector,"
    "ascend_service_profiling"
)
GSM8K_SAMPLES = 100
GSM8K_THRESHOLD = 0.90
GSM8K_CONCURRENCY = 4
GSM8K_OUTPUT_TOKENS = 2048
MAX_MODEL_LEN = 9216
MAX_NUM_SEQS = 16
MAX_NUM_BATCHED_TOKENS = 3072
GRAPH_CAPTURE_SIZE = 16


def build_case(case_id: str, environment: CaseEnvironment) -> Case:
    if environment.device_backend != "npu":
        raise ValueError("MiniMax-M3 E2E requires the NPU backend")
    ranks, execution, baseline = SCENARIOS[case_id]
    checkpoint = json.loads(
        (Path(environment.model) / "config.json").read_text(encoding="utf-8")
    )
    architectures = checkpoint.get("architectures", [])
    common_args: tuple[str, ...] = (
        "--trust-remote-code",
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--gpu-memory-utilization",
        "0.90",
        "--block-size",
        "128",
        "--kv-cache-dtype",
        "fp8",
    )
    if "MiniMaxM3SparseForConditionalGeneration" in architectures:
        common_args += ("--language-model-only",)
    elif "MiniMaxM3SparseForCausalLM" not in architectures:
        raise ValueError("Select a MiniMax-M3 text or multimodal checkpoint")
    role = Role(
        ranks,
        1,
        execution,
        environment=(
            ("VLLM_PLUGINS", NATIVE_PLUGINS if baseline else NATIVE_PLUGINS + ",afd"),
        ),
    )
    graph = execution == EXECUTION_FULL_DECODE_GRAPH
    return Case(
        id=case_id,
        model=MODEL_NAME,
        served_model_name_prefix="minimax-m3",
        deployment=Deployment(
            backend="npu",
            attention=role,
            ffn=None if baseline else role,
            connector=None if baseline else "CAMP2pAFDConnector",
            compute_gate_on_attention=False,
            connector_extra_config=() if baseline else (("quant_mode", 0),),
            cleanup_profile=CLEANUP_PROFILE_STRICT,
            compilation_config=(
                ("cudagraph_mode", "FULL_DECODE_ONLY"),
                ("cudagraph_capture_sizes", (GRAPH_CAPTURE_SIZE,)),
            )
            if graph
            else (),
            cudagraph_capture_size=GRAPH_CAPTURE_SIZE if graph else None,
            max_num_seqs=MAX_NUM_SEQS,
            max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
        ),
        common_vllm_args=common_args,
        phases=(
            Phase(
                "gsm8k",
                Gsm8kTask(
                    Gsm8kSettings(
                        sample_limit=GSM8K_SAMPLES,
                        threshold=GSM8K_THRESHOLD,
                        num_concurrent=GSM8K_CONCURRENCY,
                        max_gen_toks=GSM8K_OUTPUT_TOKENS,
                        minimum_samples=GSM8K_SAMPLES,
                    )
                ),
                (Mrv2Check(("attention", "ffn"), graph=True),) if graph else (),
            ),
        ),
    )


if __name__ == "__main__":
    from tests.e2e.runner import case_main

    raise SystemExit(case_main(build_case, tuple(SCENARIOS)))
