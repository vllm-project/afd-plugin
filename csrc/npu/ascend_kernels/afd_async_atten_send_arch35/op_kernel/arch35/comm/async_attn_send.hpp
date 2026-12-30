/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * Description: Group token indices and routing weights by destination expert.
 * Create: 2026-12-22
 * Note: Adapted from DeepGEMM-Ascend. See mega_utils/LICENSE for the upstream MIT notice.
 * History: 2026-12-30 document AsyncMega source attribution.
 */

#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/layout/async_mega.hpp>
#include <simt_api/common_functions.h>
#include <simt_api/device_functions.h>
#include <utils/debug/asc_assert.h>

namespace deep_gemm::mega_moe::async_attn_send::comm {
using namespace split;

// A single vector core owns each expert counter. A record retains the exact
// FP32 score and the original token/TopK slot, independent of insertion order.
constexpr uint32_t kPerCore = kExperts / kNumAIVs;
__simt_vf__ __aicore__ __launch_bounds__(layout::kNumDispatchThreads)
inline void build_metadata(GM buffer, __gm__ Inbox* remote, uint32_t num_tokens, uint32_t core_idx) {
    const uint32_t thread_idx = threadIdx.x;
    const uint32_t first = core_idx * kPerCore;
    __ubuf__ uint32_t counts[kPerCore];
    if (thread_idx < kPerCore)
        counts[thread_idx] = 0;
    asc_syncthreads();

    for (uint32_t pos = thread_idx; pos < num_tokens * kTopK; pos += layout::kNumDispatchThreads) {
        const int64_t id = *kA.input.topk_idx.get_ptr(buffer, pos);
        assert(id == -1 || (id >= 0 && id < kExperts));
        if (core_idx == 0)
            *kA.token_dst_metadata.get_ptr(buffer, pos) = id == -1 ? ~0u : 0u;
        const uint32_t index = static_cast<uint32_t>(id) - first;
        if (index >= kPerCore)
            continue;
        const uint32_t slot = asc_atomic_add(counts + index, 1u);
        const uint32_t weight = *kA.input.topk_weights.get_ptr<uint32_t>(buffer, pos);
        asc_stcg(&remote->record[first % kLocal + index][slot], (uint64_t{weight} << 32) | pos);
    }
    asc_threadfence();
    asc_syncthreads();
    if (thread_idx < kPerCore)
        asc_stcg(&remote->count[first % kLocal + thread_idx], counts[thread_idx]);
    asc_threadfence();
}
} // namespace deep_gemm::mega_moe::async_attn_send::comm
