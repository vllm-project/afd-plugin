// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#pragma once

#include "afd_native_dispatch_protocol.hpp"
#include <deep_ep/comm/barrier.hpp>
#include <deep_ep/common/simt.hpp>

namespace deep_ep::afd {

using namespace __cce_simt;

// The first warp produces the physical source prefix. The second warp sums
// the source-owned expert counters and uses Native's aligned-end scan.
// The two outputs are the inputs of Native dispatch_copy_epilogue_impl.
template <int Ranks, int LocalExperts, int Alignment, int ValidatedTopK, bool Dual = false, bool EmitGroups = false>
__simt_callee__ __forceinline__ void dispatch_prefix_body(
    const __gm__ AfdDispatchControl* control, const uint32_t expected_sources,
    __gm__ int* rank_prefix, __gm__ int* expert_prefix, __gm__ int* totals, uint64_t stride = 0,
    __gm__ int64_t* groups = nullptr)
{
    constexpr int Sources = Dual ? Ranks : Ranks / 2;
    const auto source_at = [&](int member) __simt_callee__ -> const __gm__ AfdDispatchSource& {
        if constexpr (Dual) {
            const auto* bytes = reinterpret_cast<const __gm__ uint8_t*>(control);
            const auto* window = reinterpret_cast<const __gm__ AfdDispatchControl*>(
                bytes + (member / (Ranks / 2)) * stride);
            return window->source[member % (Ranks / 2)];
        } else {
            return control->source[member];
        }
    };
    static_assert(warpSize == 32, "Dispatch prefixes require two 32-lane warps");
    const auto tid = static_cast<int>(threadIdx.x);
    const auto lane = tid % warpSize;
    if (tid < warpSize) {
        int count = 0;
        if (lane < Sources && (expected_sources & (1u << lane))) {
            count = static_cast<int>(asc_ldcg(const_cast<__gm__ uint32_t*>(&source_at(lane).token_count.value)));
        }
        const int end = simt::warp_inclusive_sum(count, lane);
        if (lane < Ranks) {
            asc_stcg(rank_prefix + lane, end);
        }
        return;
    }

    int prior = 0;
    int valid_rows = 0;
    int malformed = 0;
    int source_total[Sources]{};
    uint32_t source_tokens[Sources]{};
    if constexpr (ValidatedTopK > 0) {
        #pragma unroll
        for (int source = 0; source < Sources; ++source) {
            if (expected_sources & (1u << source)) {
                source_tokens[source] = asc_ldcg(const_cast<__gm__ uint32_t*>(&source_at(source).token_count.value));
            }
        }
    }
    #pragma unroll
    for (int tile = 0; tile < math::ceil_div(LocalExperts, warpSize); ++tile) {
        const int expert = tile * warpSize + lane;
        int count = 0;
        #pragma unroll
        for (int source = 0; source < Sources; ++source) {
            if (expert < LocalExperts && (expected_sources & (1u << source))) {
                const auto* expertCount = &source_at(source).expert_counts.value[expert];
                auto raw = asc_ldcg(const_cast<__gm__ uint32_t*>(expertCount));
                if constexpr (ValidatedTopK > 0) {
                    if (raw > source_tokens[source] * ValidatedTopK) {
                        malformed = 1;
                        raw = 0;
                    }
                    source_total[source] += static_cast<int>(raw);
                }
                count += static_cast<int>(raw);
            }
        }
        const int padded = math::align(count, Alignment);
        const int inclusive = simt::warp_inclusive_sum(padded, lane);
        if (expert < LocalExperts) {
            asc_stcg(expert_prefix + expert, prior + inclusive - padded + count);
            if constexpr (EmitGroups) {
                // Same int64 physical counts as consecutive aligned expert ends.
                if (groups != nullptr) asc_stcg(groups + expert, static_cast<int64_t>(padded));
            }
        }
        prior += simt::exchange(inclusive, warpSize - 1);
        if constexpr (ValidatedTopK > 0) {
            valid_rows += count;
        }
    }
    if constexpr (ValidatedTopK > 0) {
        const int valid = simt::warp_inclusive_sum(valid_rows, lane);
        int bad = simt::warp_inclusive_sum(malformed, lane);
        #pragma unroll
        for (int source = 0; source < Sources; ++source) {
            const auto rows = static_cast<uint32_t>(simt::warp_inclusive_sum(source_total[source], lane));
            bad |= (rows < source_tokens[source] || rows > source_tokens[source] * ValidatedTopK);
        }
        if (lane == warpSize - 1) {
            asc_stcg(totals, valid);
            asc_stcg(totals + 1, prior);
            asc_stcg(totals + 2, bad);
        }
    }
}

template <int Ranks, int LocalExperts, int Alignment>
__simt_vf__ __aicore__ __launch_bounds__(64) void build_dispatch_prefixes(
    const __gm__ AfdDispatchControl* control, const uint32_t expected_sources,
    __gm__ int* rank_prefix, __gm__ int* expert_prefix)
{
    dispatch_prefix_body<Ranks, LocalExperts, Alignment, 0>(control, expected_sources,
        rank_prefix, expert_prefix, nullptr);
}

template <int Ranks, int LocalExperts, int Alignment>
__simt_vf__ __aicore__ __launch_bounds__(64) void build_dual_da_prefixes(
    const __gm__ AfdDispatchControl* control, const uint32_t mask,
    __gm__ int* ranks, __gm__ int* experts, uint64_t stride)
{
    dispatch_prefix_body<Ranks, LocalExperts, Alignment, 0, true>(control, mask,
        ranks, experts, nullptr, stride);
}

template <int Ranks, int LocalExperts, int Alignment>
__simt_vf__ __aicore__ __launch_bounds__(64) void build_dual_da_group_counts(
    const __gm__ AfdDispatchControl* control, const uint32_t mask,
    __gm__ int* ranks, __gm__ int* experts, uint64_t stride, __gm__ int64_t* groups)
{
    dispatch_prefix_body<Ranks, LocalExperts, Alignment, 0, true, true>(control, mask,
        ranks, experts, nullptr, stride, groups);
}

template <int Ranks, int LocalExperts, int Alignment, int TopK>
__simt_vf__ __aicore__ __launch_bounds__(64) void build_checked_pa_prefixes(
    const __gm__ AfdDispatchControl* control, const uint32_t expected_sources,
    __gm__ int* rank_prefix, __gm__ int* expert_prefix, __gm__ int* totals)
{
    dispatch_prefix_body<Ranks, LocalExperts, Alignment, TopK>(control, expected_sources,
        rank_prefix, expert_prefix, totals);
}

template <int Ranks, int LocalExperts, int Alignment, int64_t TimeoutCycles>
__aicore__ __forceinline__ void wait_and_build_dispatch_prefixes(
    const __gm__ AfdDispatchControl* control, __gm__ layout::DeviceContext* context,
    const uint32_t expected_sources, const uint64_t generation,
    __gm__ int* rank_prefix, __gm__ int* expert_prefix)
{
    constexpr int Sources = Ranks / 2;
    if (AscendC::GetBlockIdx() == 0) {
        uint32_t remaining = expected_sources;
        if (remaining != 0) {
            auto* error_status = layout::DeviceContext::get_error_status(*context);
            comm::scalar::timeout_while<TimeoutCycles>([&](const bool&) __aicore__ {
                #pragma unroll
                for (int source = 0; source < Sources; ++source) {
                    const uint32_t bit = 1u << source;
                    const auto* ready = &control->source[source].ready.generation;
                    if ((remaining & bit) &&
                        AscendC::ReadGmByPassDCache(const_cast<__gm__ uint64_t*>(ready)) == generation) {
                        remaining &= ~bit;
                    }
                }
                return remaining == 0;
            }, 0, error_status);
        }

        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        asc_vf_call<build_dispatch_prefixes<Ranks, LocalExperts, Alignment>>(
            dim3(64, 1, 1), control, expected_sources, rank_prefix, expert_prefix);
        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    AscendC::SyncAll<true>();
}

}  // namespace deep_ep::afd
