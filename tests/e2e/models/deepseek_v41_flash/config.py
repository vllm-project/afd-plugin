# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Fixed DeepSeek-V4.1 AFD watch deployment on the A5 4A4F layout."""

from __future__ import annotations

import json

DSV41_WATCH_SCENARIO = "afd-dsv41-flash-sync-camp2p-4a4f-watch"
DSV41_MODEL_NAME = "DeepSeek-V4.1-Flash"
DSV41_CONNECTOR = "CAMP2pAFDConnector"
DSV41_ATTENTION_RANKS = 4
DSV41_FFN_RANKS = 4

# The deployment the A5 bring-up validated: official/MXFP checkpoint,
# synchronous CAMP2P, gate on FFN, Engram only on Attention.
DSV41_COMMON_ARGS = (
    "--max-model-len",
    "9216",
    "--gpu-memory-utilization",
    "0.90",
    "--block-size",
    "128",
    "--tokenizer-mode",
    "deepseek_v41",
    "--reasoning-parser",
    "deepseek_v41",
    "--no-swa-bounded-replay",
    "--trust-remote-code",
    "--quantization",
    "deepseek_v4_fp8",
    "--language-model-only",
)

DSV41_ATTENTION_ARGS = (
    "--engram-config",
    json.dumps(
        {"cpu_offload": True, "dp_shared_memory": True},
        separators=(",", ":"),
    ),
)

DSV41_GRAPH_COMPILATION = (("cudagraph_mode", "FULL_DECODE_ONLY"),)
DSV41_CUDAGRAPH_CAPTURE_SIZE = 16
DSV41_MAX_NUM_SEQS = 64
DSV41_MAX_NUM_BATCHED_TOKENS = 3072
