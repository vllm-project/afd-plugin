#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#
# Gemma 4 26B-A4B (BF16, text model) on DeepEPM2NAFDConnector, 2A2F
# FULL_DECODE_ONLY CUDA graphs and MTP speculative decoding: FFN DP2 x TP1 on
# the standalone FFN service and Attention DP2 x TP1.
# Settings and running in a pod: recipe/gpu/common/README.md
# shellcheck disable=SC1090,SC2034  # the sourced launcher reads these variables

AFD_CONNECTOR=${AFD_CONNECTOR:-DeepEPM2NAFDConnector}
LAYOUT=${LAYOUT:-2A2F}
MODEL_PATH=${MODEL_PATH:-/path/model_weights/gemma-4-26B-A4B-it}
MTP_MODEL_PATH=${MTP_MODEL_PATH:-/path/model_weights/gemma-4-26B-A4B-it-assistant}
NUM_SPECULATIVE_TOKENS=${NUM_SPECULATIVE_TOKENS:-3}
ATTN_TP=${ATTN_TP:-1} FFN_TP=${FFN_TP:-1}
# A decode step verifies 1 + NUM_SPECULATIVE_TOKENS tokens per request, so the
# graphs hold 8, 16, 32 and 64 requests.
TOKENS_PER_REQUEST=$((NUM_SPECULATIVE_TOKENS + 1))
MODE=graph   # ascending
CUDAGRAPH_CAPTURE_SIZES=${CUDAGRAPH_CAPTURE_SIZES:-$((8 * TOKENS_PER_REQUEST)),$((16 * TOKENS_PER_REQUEST)),$((32 * TOKENS_PER_REQUEST)),$((64 * TOKENS_PER_REQUEST))}
# Both roles serve the text model. vLLM 0.34's default FA4 attention corrupts
# Gemma 4's output on H100; Triton attention does not.
SERVE_ARGS=(--hf-overrides '{"architectures": ["Gemma4ForCausalLM"]}' --attention-backend TRITON_ATTN
            --max-num-seqs 64 --max-num-batched-tokens 4096 --max-model-len 4096)
# The MTP assistant has no experts, so only Attention loads and runs it. A
# --speculative-config in ATTN_ARGS overrides this one.
ATTN_ARGS="--speculative-config {\"method\":\"mtp\",\"model\":\"${MTP_MODEL_PATH}\",\"num_speculative_tokens\":${NUM_SPECULATIVE_TOKENS}} ${ATTN_ARGS:-}"

source "${AFD_RECIPE_LIB:-$(dirname "${BASH_SOURCE[0]}")/../../../common/afd_colocation.sh}"
afd_colocation_serve "$@"
