#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the afd-plugin project
set -e
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
# Container-visible logical device ID; choose an available device.
export ASCEND_RT_VISIBLE_DEVICES="${A_DEVICE:?Set A_DEVICE}"
# compute_gate_on_attention: A computes TopK IDs/weights.
# dynamicQuant=1 satisfies CAM config validation; mock wire data is BF16.
# ffn_mega_moe=false: this recipe installs the MegaFFN Service Graph explicitly.
exec python3 -m vllm.entrypoints.cli.main serve "$MODEL" \
    --tokenizer "$TOKENIZER" \
    --served-model-name afd-service-mock-3layer \
    --shutdown-timeout 30 \
    --host 127.0.0.1 --port "${A_PORT:-59311}" \
    --dtype bfloat16 --block-size 128 \
    --tensor-parallel-size 1 --max-model-len 128 \
    --max-num-batched-tokens 32 --max-num-seqs 2 \
    --gpu-memory-utilization "${A_MEMORY_FRACTION:-0.15}" --enable-expert-parallel \
    --enforce-eager --no-enable-prefix-caching --seed 42 \
    "${SPEC_ARGS[@]}" \
    --additional-config '{
    "afd": {
        "role": "attention",
        "connector": "CAMAsyncAFDConnector",
        "async_dp": true,
        "host": "127.0.0.1",
        "port": 39311,
        "num_attention_ranks": 1,
        "num_ffn_ranks": 1,
        "compute_gate_on_attention": true,
        "connector_extra_config": {
            "dynamicQuant": 1,
            "ffn_mega_moe": false,
            "attn_ranks_per_dp": 1,
            "hccl_buffer_size": 256
        }
    }
}'
