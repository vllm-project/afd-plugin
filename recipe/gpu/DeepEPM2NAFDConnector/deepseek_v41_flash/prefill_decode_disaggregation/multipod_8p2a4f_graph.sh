#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#
# DeepSeek-V4.1-Flash (MXFP4 routed experts) prefill/decode disaggregation: a
# native vLLM prefill on 8 GPUs (DP8 x TP1) and the 2A4F AFD decode of
# ../prefill_decode_colocation/2a4f_graph_dp2tp1.sh, one role per pod:
# ROLE=prefill|afd|proxy. Attention takes the KV over NIXL, the FFN (the
# standalone FFN service) holds none. Not run on GPUs yet.
# Settings and running in pods: ../README.md and recipe/gpu/common/README.md
# shellcheck disable=SC1090,SC2034  # the sourced launchers read these variables

MODEL_PATH=${MODEL_PATH:-/path/model_weights/DeepSeek-V4.1-Flash}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-deepseek-v4.1-flash}
PD_ROLES="prefill afd proxy" DECODE_PORT=18000   # the Attention API
GPUS_PER_POD=${GPUS_PER_POD:-8} PODS_PER_INSTANCE=${PODS_PER_INSTANCE:-1}
LAYOUT=${LAYOUT:-2A4F}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-262144}

# Both sides: text only, without SWA bounded replay. The AFD Attention requires
# both; the prefill matches it, so that NIXL finds the same KV caches there.
MODEL_ARGS=(--enable-ep-weight-filter --tokenizer-mode deepseek_v41 --language-model-only
            --no-swa-bounded-replay)

# Prefill. Its experts run on Marlin, as the FFN's do.
ENGINE_ARGS=("${MODEL_ARGS[@]}" --enable-prefix-caching --moe-backend marlin
             --max-model-len "$MAX_MODEL_LEN")
PREFILL_ARGS=(--enforce-eager --max-num-seqs "${MAX_NUM_SEQS_PREFILL:-8}"
              --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS_PREFILL:-8192}"
              --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION_PREFILL:-0.90}")

# Decode (afd_colocation.sh): the 2A4F graph recipe with a long context and
# vLLM's default prefix caching.
AFD_CONNECTOR=${AFD_CONNECTOR:-DeepEPM2NAFDConnector}
MODE=graph CUDAGRAPH_CAPTURE_SIZES=${CUDAGRAPH_CAPTURE_SIZES:-8,16,32,64}   # ascending
SERVE_ARGS=("${MODEL_ARGS[@]}" --max-num-seqs "${MAX_NUM_SEQS_ATTN:-64}"
            --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS_DECODE:-4096}"
            --max-model-len "$MAX_MODEL_LEN")
FFN_ARGS="--moe-backend marlin ${FFN_ARGS:-}"
# The weights and the Engram tables can outlast vLLM's 600 s front-end wait.
export VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-3600}

source "${PD_RECIPE_LIB:-$(dirname "${BASH_SOURCE[0]}")/../../../common/pd_multipod.sh}"
pd_multipod_serve "$@"
