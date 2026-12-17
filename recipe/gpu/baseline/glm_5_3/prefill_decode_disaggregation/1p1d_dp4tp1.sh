#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#
# GLM-5.3 (block-128 FP8) native vLLM prefill/decode disaggregation, no AFD,
# 1P1D: one prefill and one decode instance, each one DP4 x TP1
# expert-parallel engine on one pod of 4 GPUs, plus the proxy; one role per
# pod: ROLE=prefill|decode|proxy. 2p2d_dp4tp1.sh runs two of each. Each engine
# holds the whole checkpoint (about 756 GB) on 4 GPUs, so it needs GPUs of
# about 190 GB or more. ENABLE_MTP=1 drafts with GLM's MTP layer: 3 tokens per
# decode step, 1 on the prefill.
# Settings and running in pods: recipe/gpu/common/README.md
# shellcheck disable=SC1090,SC2034  # the sourced launcher reads these variables

MODEL_PATH=${MODEL_PATH:-/path/model_weights/GLM-5.3}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-glm-5.3}
PD_ROLES="prefill decode proxy" DECODE_PORT=18303
GPUS_PER_POD=${GPUS_PER_POD:-4} PODS_PER_INSTANCE=${PODS_PER_INSTANCE:-1}
# The proxy requires exactly this many instance leaders of each role.
PD_PREFILL_INSTANCES=${PREFILL_INSTANCES:-1} PD_DECODE_INSTANCES=${DECODE_INSTANCES:-1}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-1048576}

ENGINE_ARGS=(--enable-ep-weight-filter --max-model-len "$MAX_MODEL_LEN"
             --moe-backend "${MOE_BACKEND:-deep_gemm}")
if [[ ${ENABLE_PREFIX_CACHING:-1} == 1 ]]; then
    ENGINE_ARGS+=(--enable-prefix-caching)
else
    ENGINE_ARGS+=(--no-enable-prefix-caching)
fi
PREFILL_ARGS=(--enforce-eager --max-num-seqs "${MAX_NUM_SEQS_PREFILL:-64}"
              --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-32768}"
              --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION_PREFILL:-0.88}")

# MTP: the decode drafts NUM_SPECULATIVE_TOKENS (3) tokens per step. NIXL
# requires the prefill to run the same draft model (it fills the MTP layer's
# KV), at its own depth NUM_SPECULATIVE_TOKENS_PREFILL (1). A decode step then
# carries 1 + NUM_SPECULATIVE_TOKENS tokens per request, and capture sizes
# count tokens: the default graph stays at 8 requests.
TOKENS_PER_REQUEST=1
if [[ ${ENABLE_MTP:-0} == 1 ]]; then
    NUM_SPECULATIVE_TOKENS=${NUM_SPECULATIVE_TOKENS:-3}
    NUM_SPECULATIVE_TOKENS_PREFILL=${NUM_SPECULATIVE_TOKENS_PREFILL:-1}
    TOKENS_PER_REQUEST=$((1 + NUM_SPECULATIVE_TOKENS))
    PREFILL_ARGS+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${NUM_SPECULATIVE_TOKENS_PREFILL}}")
fi

# Decode: a FULL_DECODE_ONLY graph for 8 requests while 32 are admitted;
# larger batches run without a graph.
CUDAGRAPH_CAPTURE_SIZES=${CUDAGRAPH_CAPTURE_SIZES:-$((8 * TOKENS_PER_REQUEST))}   # ascending
DECODE_ARGS=(--max-num-seqs "${MAX_NUM_SEQS_DECODE:-32}"
             --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION_DECODE:-0.9}"
             --max-cudagraph-capture-size "${CUDAGRAPH_CAPTURE_SIZES##*,}"
             --compilation-config "{\"cudagraph_mode\": \"FULL_DECODE_ONLY\", \"cudagraph_capture_sizes\": [${CUDAGRAPH_CAPTURE_SIZES}]}")
if [[ ${ENABLE_MTP:-0} == 1 ]]; then
    DECODE_ARGS+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${NUM_SPECULATIVE_TOKENS}}")
fi
# A cold load of the 756 GB checkpoint outlasts vLLM's 600 s front-end wait.
export VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-3600}

source "${PD_RECIPE_LIB:-$(dirname "${BASH_SOURCE[0]}")/../../../common/pd_multipod.sh}"
pd_multipod_serve "$@"
