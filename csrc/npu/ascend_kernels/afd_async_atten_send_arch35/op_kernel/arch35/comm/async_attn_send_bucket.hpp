/*
 * SPDX-License-Identifier: Apache-2.0 AND MIT
 * SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * Description: Bucket Attention routes by expert and scatter them into the selected FFN inboxes.
 * Create: 2026-12-28
 * Note: Adapted from puxiaokun3721's Apache-2.0 dual_mte_bucket.patch (55dc4a62).
 *       MIT covers the local adaptations. See SOURCE_NOTES.md and the repository LICENSE.
 * History: 2026-12-30 support CP groups and independent Dispatch and Combine transports.
 */

#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/layout/async_mega.hpp>
#include <simt_api/common_functions.h>
#include <simt_api/device_functions.h>
#include <utils/debug/asc_assert.h>

namespace deep_gemm::mega_moe::async_attn_send::bucket {
using namespace split;

constexpr uint32_t kThreads = layout::kNumDispatchThreads;
constexpr uint32_t kWarp = kBucketWarp;
constexpr uint32_t kExpertsPerCore = kExperts / kNumAIVs;
// Keep all TopK positions for a token on the same core, even for uneven tails.
constexpr uint32_t kStripe = kGeometry.bucket_stripe();
constexpr uint32_t kGrid = kNumAIVs * kExperts;
constexpr uint32_t kOrdinalBits = kBucketOrdinalBits;
constexpr uint32_t kOrdinalMask = kBucketOrdinalMask;
constexpr uint32_t kMasked = ~0u;
static_assert(kNumAIVs == 2 * kWarp && kExperts <= kThreads && kThreads == 512);
static_assert(kOwners == 4 && kExpertsPerCore * kNumAIVs == kExperts);
static_assert(kRoutes <= kOrdinalMask && kExperts < (1u << (32 - kOrdinalBits)));
constexpr uint32_t kScratchWords = 2 * kGrid;
static_assert(kScratchWords * sizeof(uint32_t) <= uint64_t{kRoutes} * kHidden * sizeof(uint16_t));

// Word offsets in one UB allocation shared by the VFs. Prefix can
// overwrite the counts and warp sums, but the bucket starts and ordinals live on.
constexpr uint32_t kWarpSums = kExperts;
constexpr uint32_t kStartAt = kWarpSums + kWarp;
constexpr uint32_t kValid = kStartAt + kExperts;
constexpr uint32_t kLocalIndex = kValid + kWarp;
constexpr uint32_t kDestination = kLocalIndex + kStripe;
constexpr uint32_t kPosition = kDestination + kStripe;
constexpr uint32_t kWeight = kPosition + kStripe;
constexpr uint32_t kWorkWords = kWeight + kStripe;
static_assert(kWorkWords == kGeometry.bucket_words());
static_assert(kWorkWords * sizeof(uint32_t) <= UBSizeBytes);

__simt_callee__ __aicore__ inline uint32_t inclusive(uint32_t x, uint32_t lane) {
    #pragma unroll
    for (uint32_t distance = 1; distance < kWarp; distance *= 2) {
        const uint32_t lower = asc_shfl_up(x, distance);
        if (lane >= distance)
            x += lower;
    }
    return x;
}

// Split whole tokens across cores. Each occurrence gets a unique
// ordinal, even when one token selects the same expert more than once.
__simt_vf__ __aicore__ __launch_bounds__(kThreads)
inline void histogram(GM buffer, __gm__ uint32_t* scratch, __ubuf__ uint32_t* work,
                      uint32_t tokens, uint32_t core) {
    const uint32_t tid = threadIdx.x;
    if (tid < kExperts)
        work[tid] = 0;
    asc_syncthreads();
    const uint32_t begin = (tokens * core / kNumAIVs) * kTopK;
    const uint32_t end = (tokens * (core + 1) / kNumAIVs) * kTopK;
    for (uint32_t pos = begin + tid; pos < end; pos += kThreads) {
        const int64_t id = *kA.input.topk_idx.get_ptr(buffer, pos);
        assert(id == -1 || (id >= 0 && id < kExperts));
        uint32_t code = kMasked;
        if (static_cast<uint64_t>(id) < kExperts) {
            const uint32_t expert = static_cast<uint32_t>(id);
            const uint32_t ordinal = asc_atomic_add(work + expert, 1u);
            code = (expert << kOrdinalBits) | ordinal;
        }
        work[kLocalIndex + pos - begin] = code;
    }
    asc_syncthreads();
    const uint32_t count = tid < kExperts ? work[tid] : 0u;
    if (tid < kExperts)
        asc_stcg(scratch + core * kExperts + tid, count);

    // Scan local counts for the UB buckets. Inactive lanes contribute zero.
    const uint32_t lane = tid % kWarp;
    const uint32_t sum = inclusive(count, lane);
    if (lane == kWarp - 1)
        work[kWarpSums + tid / kWarp] = sum;
    asc_syncthreads();
    if (tid < kWarp) {
        const uint32_t subtotal = tid < kThreads / kWarp ? work[kWarpSums + tid] : 0u;
        const uint32_t base = inclusive(subtotal, tid) - subtotal;
        if (tid < kThreads / kWarp)
            work[kWarpSums + tid] = base;
    }
    asc_syncthreads();
    if (tid < kExperts) {
        const uint32_t cursor = work[kWarpSums + tid / kWarp] + sum;
        work[kStartAt + tid] = cursor - count;
        if (tid == kExperts - 1)
            work[kValid] = cursor;
    }
    asc_syncthreads();
    asc_threadfence();
}

// Each core scans kExpertsPerCore experts across all input stripes. Transpose in UB so
// the two warps for an expert see consecutive stripe counts.
__simt_vf__ __aicore__ __launch_bounds__(kThreads)
inline void prefix(__gm__ uint32_t* scratch, __ubuf__ uint32_t* work, uint32_t core,
                   __gm__ Inbox* f0, __gm__ Inbox* f1, __gm__ Inbox* f2, __gm__ Inbox* f3) {
    const uint32_t tid = threadIdx.x;
    const uint32_t stripe = tid / kExpertsPerCore;
    const uint32_t within = tid % kExpertsPerCore;
    const uint32_t cell = stripe * kExperts + core * kExpertsPerCore + within;
    const uint32_t transposed = within * kNumAIVs + stripe;
    if (tid < kExperts)
        work[transposed] = asc_ldcg(scratch + cell);
    asc_syncthreads();

    const uint32_t offset = tid % kNumAIVs;
    const uint32_t value = tid < kExperts ? work[tid] : 0u;
    const uint32_t sum = inclusive(value, tid % kWarp);
    if (tid < kExperts && offset == kWarp - 1)
        work[kWarpSums + tid / kNumAIVs] = sum;
    asc_syncthreads();
    if (tid < kExperts) {
        const uint32_t through = sum + (offset >= kWarp ? work[kWarpSums + tid / kNumAIVs] : 0u);
        work[tid] = through - value;
        if (offset == kNumAIVs - 1) {
            const uint32_t expert = core * kExpertsPerCore + tid / kNumAIVs;
            const uint32_t owner = expert / kLocal;
            auto remote = owner < 2 ? (owner == 0 ? f0 : f1) : (owner == 2 ? f2 : f3);
            asc_stcg(&remote->count[expert % kLocal], through);
        }
    }
    asc_syncthreads();
    if (tid < kExperts)
        asc_stcg(scratch + kGrid + cell, work[transposed]);
    asc_threadfence();
}

__simt_vf__ __aicore__ __launch_bounds__(kThreads)
inline void scatter(GM buffer, __gm__ uint32_t* scratch, __ubuf__ uint32_t* work,
                    uint32_t tokens, uint32_t core,
                    __gm__ Inbox* f0, __gm__ Inbox* f1, __gm__ Inbox* f2, __gm__ Inbox* f3) {
    const uint32_t tid = threadIdx.x;
    if (tid < kExperts)
        work[tid] = asc_ldcg(scratch + kGrid + core * kExperts + tid);
    asc_syncthreads();
    const uint32_t begin = (tokens * core / kNumAIVs) * kTopK;
    const uint32_t end = (tokens * (core + 1) / kNumAIVs) * kTopK;
    for (uint32_t pos = begin + tid; pos < end; pos += kThreads) {
        const uint32_t code = work[kLocalIndex + pos - begin];
        if (code == kMasked) {
            asc_stcg(kA.token_dst_metadata.get_ptr(buffer, pos), ~0u);
            continue;
        }
        const uint32_t expert = code >> kOrdinalBits;
        const uint32_t local = code & kOrdinalMask;
        const uint32_t ordinal = work[expert] + local;
        const uint32_t weight = *kA.input.topk_weights.get_ptr<uint32_t>(buffer, pos);
        asc_stcg(kA.token_dst_metadata.get_ptr(buffer, pos), 0u);
        const uint32_t i = work[kStartAt + expert] + local;
        work[kDestination + i] = (expert << kOrdinalBits) | ordinal;
        work[kPosition + i] = pos;
        work[kWeight + i] = weight;
    }
    asc_syncthreads();

    // Preserve the wire format: FP32 weight bits and the original TopK position.
    const uint32_t n = work[kValid];
    for (uint32_t i = tid; i < n; i += kThreads) {
        const uint32_t code = work[kDestination + i];
        const uint32_t expert = code >> kOrdinalBits;
        const uint32_t ordinal = code & kOrdinalMask;
        const uint32_t owner = expert / kLocal;
        auto remote = owner < 2 ? (owner == 0 ? f0 : f1) : (owner == 2 ? f2 : f3);
        asc_stcg(&remote->record[expert % kLocal][ordinal],
                 (uint64_t{work[kWeight + i]} << 32) | work[kPosition + i]);
    }
    asc_threadfence();
}

template <uint32_t CP>
__aicore__ __forceinline__ void build_metadata(layout::SymBuffer sym, uint32_t slot, uint32_t lane,
                                              uint32_t tokens, uint32_t core) {
    // Slot acquisition waits for its previous Recv. Until the caller publishes
    // this ticket, the first two grids of the slot's return area are scratch.
    const auto buffer = local_base(sym) + slot_offset(slot);
    auto scratch = reinterpret_cast<__gm__ uint32_t*>(kA.combine_input.get_ptr(buffer));
    alignas(32) __ubuf__ uint32_t work[kWorkWords];
    const auto threads = dim3(kThreads, 1, 1);
    asc_vf_call<histogram>(threads, buffer, scratch, work, tokens, core);
    constexpr uint32_t kCounted = 11;
    asc_sync_inter_arrive(PIPE_V, kCounted);
    asc_sync_inter_wait(PIPE_S, kCounted);
    asc_sync_data_barrier(DSB_DDR);

    const auto f0 = inbox<CP>(peer(sym, kAttention), lane);
    const auto f1 = inbox<CP>(peer(sym, kAttention + 1), lane);
    const auto f2 = inbox<CP>(peer(sym, kAttention + 2), lane);
    const auto f3 = inbox<CP>(peer(sym, kAttention + 3), lane);
    asc_vf_call<prefix>(threads, scratch, work, core, f0, f1, f2, f3);
    constexpr uint32_t kScanned = 10;
    asc_sync_inter_arrive(PIPE_V, kScanned);
    asc_sync_inter_wait(PIPE_S, kScanned);
    asc_sync_data_barrier(DSB_DDR);
    asc_vf_call<scatter>(threads, buffer, scratch, work, tokens, core, f0, f1, f2, f3);
}
} // namespace deep_gemm::mega_moe::async_attn_send::bucket
