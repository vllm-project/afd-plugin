#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#
# GLM-5.3 (block-128 FP8) prefill/decode disaggregation with a native vLLM
# prefill and an AFD decode on DeepEPM2NAFDConnector, with MTP:
# multipod_pd_afd_fp8.sh with GLM's MTP layer drafting NUM_SPECULATIVE_TOKENS
# (3) tokens per decode step on the Attention ranks. The prefill is the one of
# baseline/glm_5_3/prefill_decode_disaggregation/multipod_pd_mtp_fp8.sh (MTP
# depth NUM_SPECULATIVE_TOKENS_PREFILL, 1).
# Settings and running in pods: recipe/gpu/common/README.md
# shellcheck disable=SC1091,SC2034  # the sourced recipe reads these variables

NUM_SPECULATIVE_TOKENS=${NUM_SPECULATIVE_TOKENS:-3}
NUM_SPECULATIVE_TOKENS_PREFILL=${NUM_SPECULATIVE_TOKENS_PREFILL:-1}
# Attention graphs for 1, 2, 4, 8, 16, 24, 32, 48 and 64 requests, as the
# 64-request AFD decode. Capture sizes count tokens, and a decode step carries
# 1 + NUM_SPECULATIVE_TOKENS (4) tokens per request; vLLM replays a graph only
# for a multiple of that. Scale them with NUM_SPECULATIVE_TOKENS. The FFN
# captures the sizes Attention asks for.
CUDAGRAPH_CAPTURE_SIZES=${CUDAGRAPH_CAPTURE_SIZES:-4,8,16,32,64,96,128,192,256}   # ascending
MAX_NUM_SEQS_ATTN=${MAX_NUM_SEQS_ATTN:-64}

source "$(dirname "${BASH_SOURCE[0]}")/multipod_pd_afd_fp8.sh"
