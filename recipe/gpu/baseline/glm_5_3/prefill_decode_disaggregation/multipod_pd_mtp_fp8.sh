#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#
# GLM-5.3 (block-128 FP8) native vLLM prefill/decode disaggregation with MTP:
# multipod_pd_fp8.sh with GLM's MTP layer drafting NUM_SPECULATIVE_TOKENS (3)
# tokens per decode step. The prefill runs the same draft model at depth
# NUM_SPECULATIVE_TOKENS_PREFILL (1), as NIXL requires. The control of
# DeepEPM2NAFDConnector/glm_5_3/prefill_decode_disaggregation/multipod_pd_afd_mtp_fp8.sh,
# whose prefill is this recipe's prefill.
# Settings and running in pods: recipe/gpu/common/README.md
# shellcheck disable=SC1091,SC2034  # the sourced recipe reads these variables

NUM_SPECULATIVE_TOKENS=${NUM_SPECULATIVE_TOKENS:-3}
NUM_SPECULATIVE_TOKENS_PREFILL=${NUM_SPECULATIVE_TOKENS_PREFILL:-1}
# Decode graphs for 1, 2, 4, 8 and 16 requests, as the graphs-1..16 native
# decode. Capture sizes count tokens, and a decode step carries
# 1 + NUM_SPECULATIVE_TOKENS (4) tokens per request; vLLM replays a graph only
# for a multiple of that. Scale them with NUM_SPECULATIVE_TOKENS.
CUDAGRAPH_CAPTURE_SIZES=${CUDAGRAPH_CAPTURE_SIZES:-4,8,16,32,64}   # ascending
MAX_NUM_SEQS_DECODE=${MAX_NUM_SEQS_DECODE:-16}

source "$(dirname "${BASH_SOURCE[0]}")/multipod_pd_fp8.sh"
