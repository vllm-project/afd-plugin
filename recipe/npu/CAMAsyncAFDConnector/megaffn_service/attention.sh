#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the afd-plugin project
set -e
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
export ASCEND_RT_VISIBLE_DEVICES="${A_DEVICE:?Set A_DEVICE to an available physical NPU}"
exec vllm serve "$RECIPE_DIR/model" \
    --tokenizer "$TOKENIZER" \
    --load-format dummy --served-model-name afd-service-mock-3layer \
    --shutdown-timeout 30 \
    --host 127.0.0.1 --port 59061 \
    --dtype bfloat16 --block-size 128 \
    --tensor-parallel-size 1 --max-model-len 128 \
    --max-num-batched-tokens 32 --max-num-seqs 1 \
    --gpu-memory-utilization 0.10 --enable-expert-parallel \
    --enforce-eager --no-enable-prefix-caching --seed 42 \
    --additional-config '{
    "afd": {
        "role": "attention",
        "connector": "CAMAsyncAFDConnector",
        "async_dp": true,
        "host": "127.0.0.1",
        "port": 39061,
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
