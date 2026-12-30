/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * Description: Publish routing records and signal the FFN owners for one Attention slot.
 * Create: 2026-12-22
 * Note: Adapted from DeepGEMM-Ascend. See mega_utils/LICENSE for the upstream MIT notice.
 * History: 2026-12-30 document AsyncMega source attribution.
 */

#pragma once

#include <deep_gemm/comm/async_attn_send.hpp>
#if AFD_DG_SEND_BUCKET
#include <deep_gemm/comm/async_attn_send_bucket.hpp>
#endif

namespace deep_gemm::mega_moe::async_attn_send {
using namespace split;

// Input and scales live in the selected A slot. The F cards pull them directly.
// A zero ticket is an explicit shutdown after draining, never an empty replay.
template <uint32_t CP>
__global__ __vector__ void async_attn_send_impl(layout::SymBuffer sym, uint32_t slot, uint64_t tag) {
    static_assert(CP == 1 || CP == 2 || CP == 4);
    asc_init();
    const uint32_t core = block_idx;
    if (tag == 0) {
        if (core < kOwners)
            asc_store_dev(&control(peer(sym, kAttention + core))->closed[sym.rank_idx].value, uint64_t{1});
        asc_sync_data_barrier(DSB_DDR);
        return;
    }
    const uint32_t lane = sym.rank_idx * kSlots + slot;
#if AFD_DG_SEND_BUCKET
    if (rows(tag) >= kSendBucketMinTokens) {
        bucket::build_metadata<CP>(sym, slot, lane, rows(tag), core);
    } else
#endif
    {
        const auto target = peer(sym, kAttention + core / (kNumAIVs / kOwners));
        asc_vf_call<comm::build_metadata>(dim3(layout::kNumDispatchThreads, 1, 1),
            local_base(sym) + slot_offset(slot), inbox<CP>(target, lane),
            rows(tag), core);
    }
    // Fence every VF's remote writes, including explicit counts of zero.
    constexpr uint32_t kPublished = 12;
    asc_sync_inter_arrive(PIPE_V, kPublished);
    asc_sync_inter_wait(PIPE_S, kPublished);
    asc_sync_data_barrier(DSB_DDR);
    if (core < kOwners) {
        auto dst = control(peer(sym, kAttention + core));
        asc_store_dev(&dst->posted[lane].value, tag);
        asc_sync_data_barrier(DSB_DDR);
    }
}
} // namespace deep_gemm::mega_moe::async_attn_send
