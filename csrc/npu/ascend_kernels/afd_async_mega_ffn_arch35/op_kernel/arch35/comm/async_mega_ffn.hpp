/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * Description: Claim ready slots from one layer and record per-source routing counts.
 * Create: 2026-12-22
 * Note: Adapted from DeepGEMM-Ascend. See mega_utils/LICENSE for the upstream MIT notice.
 * History: 2026-12-30 document AsyncMega source attribution.
 */

#pragma once

#include <deep_gemm/comm/progress.hpp>
#include <deep_gemm/layout/async_mega.hpp>

namespace deep_gemm::mega_moe::async_mega_ffn {
using namespace split;

#ifndef AFD_DG_FFN_PROFILE
#define AFD_DG_FFN_PROFILE 0
#endif
constexpr bool kProfile = AFD_DG_FFN_PROFILE != 0;

__aicore__ inline uint64_t cycle() {
    if constexpr (kProfile)
        return static_cast<uint64_t>(asc_get_system_cycle());
    return 0;
}

// CP1 packs up to eight physical (rank, slot) lanes in bits 0..23 and
// their count in bits 24..31. Static CP groups retain their logical queue.
constexpr uint32_t kLaneBits = 3;
constexpr uint32_t kSizeShift = kLaneBits * kLanes;
static_assert(kLanes == (1u << kLaneBits) && kSizeShift <= 24);
template <uint32_t CP>
constexpr __aicore__ uint32_t member_lane(uint32_t selection, uint32_t m) {
    if constexpr (CP == 1 && kMergeCapacity > 1)
        return (selection >> (kLaneBits * m)) & (kLanes - 1);
    return physical_lane<CP>(selection, m);
}

template <uint32_t CP>
constexpr __aicore__ uint32_t member_count(uint32_t selection) {
    if constexpr (CP == 1 && kMergeCapacity > 1)
        return selection >> kSizeShift;
    return CP;
}

// Scalar AIC counterpart of the native SIMT comm::get_src_m_stride.
// A coprime stride visits every routed row once across all blocks of an expert.
constexpr __aicore__ uint32_t source_stride(uint32_t rows, uint32_t ranks) {
    if (ranks <= 1)
        return 1;
    for (uint32_t stride = (rows + ranks - 1) / ranks;; ++stride) {
        uint32_t a = stride, b = rows;
        while (b) {
            const uint32_t remainder = a % b;
            a = b;
            b = remainder;
        }
        if (a == 1)
            return stride;
    }
}

// Each F has one claimant. Probe complete DP/slot groups without consuming
// any partial group or forcing a ready DBO slot to wait for its sibling.
template <uint32_t CP>
__aicore__ inline void claim(__gm__ Control* ctl, GM base, uint64_t step,
                             __gm__ uint32_t* receipt, uint32_t owner, uint32_t layers,
                             uint32_t merge_limit, uint32_t interleaved, __gm__ uint64_t* profile) {
    constexpr uint32_t queues = kLanes / CP;
    constexpr uint32_t width = kSources<CP>;
    constexpr bool dynamic = CP == 1 && kMergeCapacity > 1;
    static_assert(kF<CP>.config.get_num_max_m_blocks() >= kLocal + width * kRoutes / layout::BLOCK_M);
    const auto begin = cycle();
    uint32_t lane = asc_load_dev(&ctl->next);
    uint64_t tag = 0;
    uint64_t members[width]{};
    // One second at 1 GHz on 950DT. Leave the longer watchdog in place
    // for stalled cores and for the compute and return paths.
    constexpr uint64_t kIdleCycles = 1'000'000'000ull;
    constexpr uint32_t kIdleLane = 0xffffffffu;  // int32 -1 in a zero-generation receipt
    const auto start = kReturnOnIdle ? static_cast<uint64_t>(asc_get_system_cycle()) : 0ull;
    bool idle = false;
    comm::wait_until([&]() __aicore__ {
        for (uint32_t attempt = 0; attempt < queues; ++attempt) {
            uint32_t total = 0, ready = 0;
            for (uint32_t m = 0; m < CP; ++m) {
                const uint32_t src = physical_lane<CP>(lane, m);
                const uint64_t posted = asc_load_dev(&ctl->posted[src].value);
                const uint64_t previous = asc_load_dev(&ctl->consumed[src].value);
                if (posted == previous)
                    break;
                if (generation(posted) != generation(previous) + 1 || layer(posted) >= layers ||
                    rows(posted) > kCapacity || (m && (posted >> kRowBits) != (members[0] >> kRowBits))) {
                    __asc_aicore::printf("FFN mismatched CP ticket F=%u lane=%u src=%u tag=%llu prior=%llu first=%llu\n",
                                         owner, lane, src, posted, previous, members[0]);
                    trap();
                }
                members[m] = posted;
                total += rows(posted);
                ++ready;
            }
            if (ready == CP) {
                tag = ticket(generation(members[0]), layer(members[0]), total);
                return true;
            }
            lane = (lane + 1) % queues;
        }
        // An A may only close after both receives have drained on the device.
        for (uint32_t a = 0; a < kAttention; ++a) {
            if (asc_load_dev(&ctl->closed[a].value) == 0) {
                if constexpr (kReturnOnIdle) {
                    if (static_cast<uint64_t>(asc_get_system_cycle()) - start >= kIdleCycles) {
                        // Publish a zero tag and the normal claim_step below so
                        // every AIC/AIV retires without advancing any queue.
                        idle = true;
                        return true;
                    }
                }
                comm::backoff();
                return false;
            }
        }
        return true;
    }, [&]() __aicore__ { __asc_aicore::printf("FFN idle timeout F=%u step=%llu\n", owner, step); });

    const auto found = cycle();
    asc_sync_data_barrier(DSB_DDR);
    uint32_t selection = lane;
    if constexpr (dynamic) {
        // The first ready lane owns this turn. Scan once without waiting for
        // other DPs or for the other stage. Generation is local to each lane.
        if (tag) {
            uint32_t size = 1, total = rows(tag);
            for (uint32_t i = 1; i < kLanes && size < merge_limit && size < width; ++i) {
                const uint32_t src = (lane + i) % kLanes;
                const uint64_t posted = asc_load_dev(&ctl->posted[src].value);
                const uint64_t previous = asc_load_dev(&ctl->consumed[src].value);
                if (posted == previous || layer(posted) != layer(tag))
                    continue;
                if (generation(posted) != generation(previous) + 1 || rows(posted) > kCapacity) {
                    __asc_aicore::printf("FFN invalid merged ticket F=%u src=%u\n", owner, src);
                    trap();
                }
                selection |= src << (kLaneBits * size);
                members[size++] = posted;
                total += rows(posted);
            }
            selection |= size << kSizeShift;
            tag = ticket(generation(tag), layer(tag), total);
            asc_sync_data_barrier(DSB_DDR);
        }
    }
    const uint32_t size = member_count<CP>(selection);
    uint32_t routes = 0, blocks = 0;
    uint32_t remaining[width]{};
    if (tag) {
        const auto scratch = base + kStart;
        __gm__ Inbox* inputs[width];
        #pragma unroll
        for (uint32_t m = 0; m < width; ++m) {
            inputs[m] = inbox<CP>(base, member_lane<CP>(selection, m));
            remaining[m] = rows(members[m]) * kTopK;
        }
        const bool permute = interleaved && size > 1;
        // Repeat the final prefix through unused columns. The expert cursor
        // reads the last column, even when only one source was ready.
        for (uint32_t e = 0; e < kLocal; ++e) {
            const auto ends = kF<CP>.expert_src_m_end.get_ptr(scratch, e * kF<CP>.config.src_m_end_gm_stride);
            uint32_t prefix = 0, rank_mask = 0, ranks = 0;
            #pragma unroll
            for (uint32_t m = 0; m < width; ++m) {
                const uint32_t count = m < size ? asc_load_dev(&inputs[m]->count[e]) : 0u;
                if (count > remaining[m]) {
                    __asc_aicore::printf("FFN overflow F=%u lane=%u member=%u tag=%llu expert=%u\n",
                                         owner, lane, m, members[m], e);
                    trap();
                }
                remaining[m] -= count;
                if (permute && count) {
                    // Both DBO slots of an A rank share its link, even across lane wrap.
                    const uint32_t bit = 1u << (member_lane<CP>(selection, m) / kSlots);
                    ranks += (rank_mask & bit) == 0;
                    rank_mask |= bit;
                }
                prefix += count;
                asc_store_dev(ends + m, prefix);
            }
            if (permute)
                asc_store_dev(kF<CP>.expert_src_m_stride.get_ptr(scratch, e), source_stride(prefix, ranks));
            routes += prefix;
            blocks += kF<CP>.config.template get_routed_m_blocks<false>(prefix);
        }
        asc_store_dev(kF<CP>.routed_m_block_count.get_ptr(scratch), blocks);
        for (uint32_t m = 0; m < size; ++m)
            asc_store_dev(&ctl->consumed[member_lane<CP>(selection, m)].value, members[m]);
        // Advance past the anchor, even when a later lane was merged. This
        // gives intervening ready layers their turn under a continuous load.
        asc_store_dev(&ctl->next, (lane + 1) % queues);
    }
    asc_store_dev(&ctl->lane, selection);
    asc_store_dev(&ctl->selected, tag);
    if (receipt != nullptr) {
        // Dynamic launches carry one original receipt per source. An unused
        // record is all zeros. A zero first generation still means idle/close.
        constexpr uint32_t records = dynamic ? width : 1;
        #pragma unroll
        for (uint32_t m = 0; m < records; ++m) {
            auto dst = receipt + m * kTicketWords;
            const uint64_t original = dynamic ? members[m] : tag;
            const uint32_t src = dynamic && tag ? member_lane<CP>(selection, m) : (m ? 0u : lane);
            asc_store_dev(dst, generation(original));
            asc_store_dev(dst + 1, idle && m == 0 ? kIdleLane : src);
            asc_store_dev(dst + 2, layer(original));
            asc_store_dev(dst + 3, rows(original));
            asc_store_dev(dst + 4, dynamic ? rows(original) * kTopK - remaining[m] : routes);
        }
    }
    asc_sync_data_barrier(DSB_DDR);
    if constexpr (kProfile) {
        const auto ready = cycle();
        asc_store_dev(profile, step);
        asc_store_dev(profile + 1, found - begin);
        asc_store_dev(profile + 2, ready - found);
    }
    asc_store_dev(&ctl->claim_step.value, step);
    asc_sync_data_barrier(DSB_DDR);
}

__aicore__ inline layout::LinearWeights load_pair(__gm__ uint64_t* p) {
    return {__builtin_bit_cast(__gm__ const uint8_t*, asc_load_dev(p)),
            __builtin_bit_cast(__gm__ const int16_t*, asc_load_dev(p + 1))};
}
} // namespace deep_gemm::mega_moe::async_mega_ffn
