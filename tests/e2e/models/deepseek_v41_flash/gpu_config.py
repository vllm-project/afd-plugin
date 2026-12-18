# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CUDA DeepSeek-V4.1-Flash cases: DeepEP M2N with the FFN on the service."""

from __future__ import annotations

from types import MappingProxyType

# The MXFP4 routed experts take about 269 GiB: four FFN GPUs hold about 67 GiB
# each on 80 GB H100s. The native control spreads them over six GPUs, since
# four would also have to hold the rest of the model.
DSV41_GPU_ATTENTION_RANKS = 2
DSV41_GPU_FFN_RANKS = 4
DSV41_GPU_DEVICE_COUNT = DSV41_GPU_ATTENTION_RANKS + DSV41_GPU_FFN_RANKS
DSV41_GPU_NATIVE_SCENARIO = "baseline-dsv41-flash-eager-dp6"
DSV41_GPU_EAGER_SCENARIO = "afd-dsv41-flash-deepep-m2n-faas-eager-2a4f"
DSV41_GPU_GRAPH_SCENARIO = "afd-dsv41-flash-deepep-m2n-faas-graph-2a4f"
DSV41_GPU_DSPARK_SCENARIO = "afd-dsv41-flash-deepep-m2n-faas-dspark-graph-2a4f"
DSV41_GPU_FFN_SERVICE_BACKEND = "gpu-deepep-m2n"
# The FFN service waits for Attention, which also loads about 190 GiB of Engram
# tables into host memory before its first step.
DSV41_GPU_AFD_TIMEOUT_S = 1800
# vLLM needs longer than the default 20 s to exit after SIGTERM: its workers
# release the pinned Engram tables (seen on H100: still alive after SIGKILL).
DSV41_GPU_TERMINATION_TIMEOUT_S = 120
# Both paths run the MXFP4 experts on vLLM's Marlin kernel; `auto` varies by
# GPU and installed packages.
DSV41_GPU_MOE_ARGS = ("--moe-backend", "marlin")
DSV41_GPU_CAPTURE_SIZE = 8
DSV41_GPU_MAX_NUM_SEQS = 8
DSV41_GPU_MAX_BATCHED_TOKENS = 1024
DSV41_GPU_CONCURRENT_ROUNDS = 2
DSV41_GPU_ANSWER_REPETITIONS = 8
# The native control records the top candidates of every token it generates,
# and the AFD eager and graph cases compare theirs with them: the smallest
# share of the control's candidates that a case must list too, and the largest
# mean logprob gap over the shared ones. Set on H100 from three native runs and
# four AFD runs (eager and graph, twice each): native against native shares 0.87
# to 0.90 at 0.39 to 0.45 apart, AFD against native 0.86 to 0.90 at 0.37 to
# 0.47. With the FFN's routed experts of one MoE layer returning zero, every
# answer is still right, but the run shares 0.78 to 0.80 at 0.73 to 0.77 apart;
# 0.9 of one layer's output stays within the noise.
DSV41_GPU_TOP_LOGPROBS = 20
DSV41_GPU_CANDIDATE_OVERLAP = 0.84
DSV41_GPU_LOGPROB_TOLERANCE = 0.6
# DSpark on Attention: the checkpoint's drafter proposes 5 tokens, so a verify
# step runs 6 tokens per request and one graph holds all 8 requests. The
# drafter's MXFP4 experts run on Marlin, like the FFN's.
DSV41_GPU_DSPARK_DRAFT_TOKENS = 5
DSV41_GPU_DSPARK_CAPTURE_SIZE = DSV41_GPU_MAX_NUM_SEQS * (
    1 + DSV41_GPU_DSPARK_DRAFT_TOKENS
)
DSV41_GPU_DSPARK_ARGS = (
    "--speculative-config",
    '{"method":"dspark"}',
    *DSV41_GPU_MOE_ARGS,
)
# Every Attention engine must keep at least this share of its draft tokens.
# H100 runs of the DSpark recipe kept 46-47% on GSM8K and 5-6% on random tokens.
DSV41_GPU_DSPARK_MIN_ACCEPTANCE = 0.2

# (native, full-decode graph, Attention or native ranks, FFN ranks).
DSV41_GPU_SCENARIO_SETTINGS = MappingProxyType(
    {
        DSV41_GPU_NATIVE_SCENARIO: (True, False, DSV41_GPU_DEVICE_COUNT, 0),
        DSV41_GPU_EAGER_SCENARIO: (
            False,
            False,
            DSV41_GPU_ATTENTION_RANKS,
            DSV41_GPU_FFN_RANKS,
        ),
        DSV41_GPU_GRAPH_SCENARIO: (
            False,
            True,
            DSV41_GPU_ATTENTION_RANKS,
            DSV41_GPU_FFN_RANKS,
        ),
        DSV41_GPU_DSPARK_SCENARIO: (
            False,
            True,
            DSV41_GPU_ATTENTION_RANKS,
            DSV41_GPU_FFN_RANKS,
        ),
    }
)
DSV41_GPU_SCENARIOS = tuple(DSV41_GPU_SCENARIO_SETTINGS)
# The AFD cases that compare their token logprobs with the native control.
DSV41_GPU_AFD_SCENARIOS = (DSV41_GPU_EAGER_SCENARIO, DSV41_GPU_GRAPH_SCENARIO)
DSV41_GPU_LOGPROB_SCENARIOS = (DSV41_GPU_NATIVE_SCENARIO, *DSV41_GPU_AFD_SCENARIOS)

# Text only, without SWA bounded replay: the AFD V4.1 Attention model rejects
# the rest, and the native control runs the same model settings.
DSV41_GPU_COMMON_ARGS = (
    "--max-model-len",
    "4096",
    "--gpu-memory-utilization",
    "0.9",
    "--tokenizer-mode",
    "deepseek_v41",
    "--language-model-only",
    "--no-swa-bounded-replay",
    "--no-enable-prefix-caching",
    "--enable-ep-weight-filter",
    "--seed",
    "1024",
    "--trust-remote-code",
)
