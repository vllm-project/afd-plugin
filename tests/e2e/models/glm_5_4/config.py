# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""GLM-5.4 two-node synchronous CAMP2P 8A8F E2E settings."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import argparse

GLM54_SYNC_EAGER_SCENARIO = "afd-glm54-sync-camp2p-eager-8a8f"
GLM54_SYNC_GRAPH_SCENARIO = "afd-glm54-sync-camp2p-graph-8a8f"
GLM54_SYNC_SCENARIOS = (
    GLM54_SYNC_EAGER_SCENARIO,
    GLM54_SYNC_GRAPH_SCENARIO,
)
GLM54_SYNC_CONNECTOR = "CAMP2pAFDConnector"
GLM54_SYNC_ATTENTION_RANKS = 8
GLM54_SYNC_FFN_RANKS = 8
GLM54_SYNC_MAX_MODEL_LEN = "16384"
GLM54_SYNC_MAX_NUM_BATCHED_TOKENS = "16384"
GLM54_SYNC_MAX_NUM_SEQS = "128"
GLM54_SYNC_ATTENTION_MEMORY_UTILIZATION = "0.5"
GLM54_SYNC_FFN_MEMORY_UTILIZATION = "0.985"
GLM54_SYNC_GRAPH_CAPTURE_SIZES = (8, 16, 32, 64, 128)


def graph_compilation_config() -> dict[str, object]:
    """Return the same synchronous full-decode graph config as the recipe."""
    return {
        "cudagraph_capture_sizes": list(GLM54_SYNC_GRAPH_CAPTURE_SIZES),
        "cudagraph_mode": "FULL_DECODE_ONLY",
    }


def configure_scenario(args: argparse.Namespace) -> None:
    """Configure the two-node GLM-5.4 sync CAMP2P deployment."""
    args.afd_connector = GLM54_SYNC_CONNECTOR
    args.afd_async = False
    args.compute_gate_on_attention = False
    args.afd_connector_extra_config = []
    args.common_vllm_arg = [
        *args.common_vllm_arg,
        "--max-model-len",
        GLM54_SYNC_MAX_MODEL_LEN,
        "--max-num-batched-tokens",
        GLM54_SYNC_MAX_NUM_BATCHED_TOKENS,
        "--max-num-seqs",
        GLM54_SYNC_MAX_NUM_SEQS,
        "--no-enable-prefix-caching",
        "--trust-remote-code",
    ]
    args.attention_vllm_arg = [
        *args.attention_vllm_arg,
        "--kv-cache-dtype",
        "fp8",
        "--gpu-memory-utilization",
        GLM54_SYNC_ATTENTION_MEMORY_UTILIZATION,
    ]
    args.ffn_vllm_arg = [
        *args.ffn_vllm_arg,
        "--gpu-memory-utilization",
        GLM54_SYNC_FFN_MEMORY_UTILIZATION,
    ]


__all__ = [
    "GLM54_SYNC_ATTENTION_RANKS",
    "GLM54_SYNC_CONNECTOR",
    "GLM54_SYNC_EAGER_SCENARIO",
    "GLM54_SYNC_FFN_RANKS",
    "GLM54_SYNC_GRAPH_CAPTURE_SIZES",
    "GLM54_SYNC_GRAPH_SCENARIO",
    "GLM54_SYNC_SCENARIOS",
    "configure_scenario",
    "graph_compilation_config",
]
