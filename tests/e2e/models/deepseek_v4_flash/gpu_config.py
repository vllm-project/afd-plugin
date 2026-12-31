# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CUDA DeepSeek-V4-Flash qualification profiles, separate from Ascend CAM."""

DSV4_GPU_ROLE_RANKS = 2
DSV4_GPU_DEVICE_COUNT = 2 * DSV4_GPU_ROLE_RANKS
DSV4_GPU_CAPTURE_SIZE = 8
DSV4_GPU_MAX_BATCHED_TOKENS = 1024
DSV4_GPU_CONCURRENT_ROUNDS = 2
DSV4_GPU_ANSWER_REPETITIONS = 8
# DeepEP M2N: Attention routes every layer (the Hash layers by token ID) and
# runs the shared experts; the standalone FFN service runs the MXFP4 routed
# experts, with their SwiGLU clamp.
DSV4_GPU_DEEPEP_M2N_EAGER_SCENARIO = "afd-dsv4-flash-deepep-m2n-faas-eager-2a2f"
DSV4_GPU_DEEPEP_M2N_GRAPH_SCENARIO = "afd-dsv4-flash-deepep-m2n-faas-graph-2a2f"
DSV4_GPU_DEEPEP_M2N_GRAPH_DBO_SCENARIO = "afd-dsv4-flash-deepep-m2n-faas-graph-dbo-2a2f"
DSV4_GPU_DEEPEP_M2N_SCENARIOS = (
    DSV4_GPU_DEEPEP_M2N_EAGER_SCENARIO,
    DSV4_GPU_DEEPEP_M2N_GRAPH_SCENARIO,
    DSV4_GPU_DEEPEP_M2N_GRAPH_DBO_SCENARIO,
)
DSV4_GPU_FFN_SERVICE_BACKEND = "gpu-deepep-m2n"
# Native control of the DeepEP M2N cases, which compare their token logprobs
# with it. DP4/EP4 puts a quarter of the routed experts on each GPU; DP2/EP2
# would hold about 77 GiB of weights per GPU.
DSV4_GPU_NATIVE_REFERENCE_SCENARIO = "baseline-dsv4-flash-eager-dp4"
DSV4_GPU_TOP_LOGPROBS = 20
# Limits against the native control over those candidates: the smallest share
# of the control's candidates that a case must list too, and the largest mean
# logprob gap over the shared ones. Set on H100 from five native runs and
# eleven correct AFD runs: native against native shares 0.86 to 0.89 at 0.58
# to 0.68 apart, AFD against native 0.86 to 0.90 at 0.55 to 0.72. One Hash
# layer routed with another token's routes shares 0.82 at 1.2 apart; all
# three, or top-k weights without the routed scale, share 0.76 or less at 2.2
# or more apart.
DSV4_GPU_CANDIDATE_OVERLAP = 0.84
DSV4_GPU_LOGPROB_TOLERANCE = 1.0

# vLLM arguments of every case. Do not copy Ascend W4A8, HCCL, or MegaMoE
# settings into this CUDA profile.
DSV4_GPU_VLLM_ARGS = (
    "--max-model-len",
    "4096",
    "--gpu-memory-utilization",
    "0.9",
    "--tokenizer-mode",
    "deepseek_v4",
    "--kv-cache-dtype",
    "fp8",
    "--enable-chunked-prefill",
    "--no-enable-prefix-caching",
    "--seed",
    "1024",
    "--trust-remote-code",
)
