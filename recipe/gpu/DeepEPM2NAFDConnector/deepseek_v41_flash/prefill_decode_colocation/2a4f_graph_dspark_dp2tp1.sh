#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#
# DeepSeek-V4.1-Flash (MXFP4 routed experts) on DeepEPM2NAFDConnector, 2A4F
# FULL_DECODE_ONLY CUDA graphs with DSpark speculative decoding: FFN DP4 x TP1
# and Attention DP2 x TP1. Attention runs the checkpoint's DSpark drafter
# (3 stages, 5 draft tokens) with all its experts on each Attention rank; a
# verify step sends 6 tokens per request through the FFN.
# Settings and running in a pod: recipe/gpu/common/README.md
# shellcheck disable=SC1090,SC2034  # the sourced launcher reads these variables

AFD_CONNECTOR=${AFD_CONNECTOR:-DeepEPM2NAFDConnector}
LAYOUT=${LAYOUT:-2A4F}
MODEL_PATH=${MODEL_PATH:-/path/model_weights/DeepSeek-V4.1-Flash}
# Verify graphs hold 6 tokens per request: 48,96,192,384 = 8 to 64 requests.
MODE=graph CUDAGRAPH_CAPTURE_SIZES=${CUDAGRAPH_CAPTURE_SIZES:-48,96,192,384}   # ascending
SERVE_ARGS=(--enable-ep-weight-filter --tokenizer-mode deepseek_v41 --language-model-only --no-swa-bounded-replay
            --no-enable-prefix-caching --max-num-seqs 64 --max-num-batched-tokens 4096 --max-model-len 4096)
# FFN only: the MXFP4 routed experts and their SwiGLU clamp run on vLLM's
# Marlin kernel. A --moe-backend in FFN_ARGS overrides it.
FFN_ARGS="--moe-backend marlin ${FFN_ARGS:-}"
# Attention only: DSpark, whose drafter experts (MXFP4) also run on Marlin.
ATTN_ARGS="--speculative-config {\"method\":\"dspark\"} --moe-backend marlin ${ATTN_ARGS:-}"

source "${AFD_RECIPE_LIB:-$(dirname "${BASH_SOURCE[0]}")/../../../common/afd_colocation.sh}"
afd_colocation_serve "$@"
