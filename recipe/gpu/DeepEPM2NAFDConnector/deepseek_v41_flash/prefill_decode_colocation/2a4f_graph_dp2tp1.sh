#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#
# DeepSeek-V4.1-Flash (MXFP4 routed experts) on DeepEPM2NAFDConnector, 2A4F
# FULL_DECODE_ONLY CUDA graphs: FFN DP4 x TP1 and Attention DP2 x TP1.
# Settings and running in a pod: recipe/gpu/common/README.md
# shellcheck disable=SC1090,SC2034  # the sourced launcher reads these variables

AFD_CONNECTOR=${AFD_CONNECTOR:-DeepEPM2NAFDConnector}
LAYOUT=${LAYOUT:-2A4F}
MODEL_PATH=${MODEL_PATH:-/path/model_weights/DeepSeek-V4.1-Flash}
MODE=graph CUDAGRAPH_CAPTURE_SIZES=${CUDAGRAPH_CAPTURE_SIZES:-8,16,32,64}   # ascending
SERVE_ARGS=(--enable-ep-weight-filter --tokenizer-mode deepseek_v41 --language-model-only --no-swa-bounded-replay
            --no-enable-prefix-caching --max-num-seqs 64 --max-num-batched-tokens 4096 --max-model-len 4096)
# FFN only: the MXFP4 routed experts and their SwiGLU clamp run on vLLM's
# Marlin kernel. A --moe-backend in FFN_ARGS overrides it.
FFN_ARGS="--moe-backend marlin ${FFN_ARGS:-}"

source "${AFD_RECIPE_LIB:-$(dirname "${BASH_SOURCE[0]}")/../../../common/afd_colocation.sh}"
afd_colocation_serve "$@"
