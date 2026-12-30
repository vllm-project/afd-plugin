/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * Description: Wait for all FFN owners to acknowledge the requested slot generation.
 * Create: 2026-12-22
 * Note: Adapted from DeepGEMM-Ascend. See mega_utils/LICENSE for the upstream MIT notice.
 * History: 2026-12-30 document AsyncMega source attribution.
 */

#pragma once

#include <deep_gemm/comm/progress.hpp>
#include <deep_gemm/layout/async_mega.hpp>

namespace deep_gemm::mega_moe::async_attn_recv {
using namespace split;

__aicore__ inline void wait_for_owner_writes(layout::SymBuffer sym, uint32_t slot, uint64_t tag) {
    const auto ctl = control(local_base(sym));
    for (uint32_t f = 0; f < kOwners; ++f) {
        const auto ack = &ctl->done[slot][f].value;
        comm::wait_until([&]() __aicore__ {
            if (asc_load_dev(ack) == tag)
                return true;
            comm::backoff();
            return false;
        }, [&]() __aicore__ {
            __asc_aicore::printf("Recv timeout A=%u slot=%u F=%u tag=%llu observed=%llu\n",
                                 sym.rank_idx, slot, f, tag, asc_load_dev(ack));
        });
    }
    asc_sync_data_barrier(DSB_DDR);
}

#if AFD_DG_EARLY_REDUCE
// One AIV pair owns tokens core + i * 32. AIV0 consumes any ready token
// during shared Linear2. Once all shared rows exist, the pair splits only
// the remaining work. AIV1 always releases its FIX credits before joining.
template <typename Emit>
__aicore__ inline void reduce_ready_tokens(layout::SymBuffer sym, GM buffer, uint32_t slot, uint64_t tag,
                                          uint32_t aiv_idx, const Emit& emit) {
    static_assert(layout::BLOCK_M % kNumAICores == 0);
    const auto ctl = control(local_base(sym));
    const uint32_t count = rows(tag), core = aiv_idx / 2, sub = aiv_idx % 2;
    if (core >= count)
        return;
    // A never uses the synchronous fast dispatch records. Reuse this scratch
    // inside the current slot, with a separate cache sector per pair.
    constexpr uint32_t word_rows = 64 * kNumAICores;
    constexpr uint32_t max_words = ceil_div(kCapacity, word_rows);
    constexpr uint32_t pitch = aligned(max_words + 1, static_cast<uint32_t>(kL2SectorBytes / sizeof(uint64_t)));
    static_assert(kNumAICores * pitch <= layout::kNumMaxExperts * layout::kNumFastSrcSlotsPerExpert);
    const auto handoff = kA.fast_src_metadata.get_ptr(buffer, core * pitch);
    const uint32_t words = ceil_div(count, word_rows);
    uint64_t emitted[max_words]{};
    uint32_t end[kOwners]{};
    uint32_t scanned = 0;

    const auto consume = [&](uint32_t begin, uint32_t limit, uint32_t stride) __aicore__ {
        bool all_done = true;
        for (uint32_t f = 0; f < kOwners; ++f) {
            if (end[f] == kLocal)
                continue;
            if (asc_load_dev(&ctl->done[slot][f].value) == tag) {
                end[f] = kLocal;
                scanned = 0;
                continue;
            }
            all_done = false;
            const auto prefix = asc_load_dev(kA.combine_ready_prefix.get_ptr(buffer, f));
            const uint32_t bound = rows(prefix);
            if (prefix == expert_prefix(tag, bound) && bound < kLocal && bound > end[f]) {
                end[f] = bound;
                scanned = 0;
            }
        }
        // Changes in F progress retry deferred rows. A new shared block
        // alone requires a first pass only over its newly available rows.
        if (limit <= scanned) {
            comm::backoff();
            return false;
        }
        asc_sync_data_barrier(DSB_DDR);
        bool pending = false;
        for (uint32_t idx = scanned + begin; idx < limit; idx += stride) {
            const uint32_t row = idx / kNumAICores;
            const uint64_t bit = uint64_t{1} << (row % 64);
            if (emitted[row / 64] & bit)
                continue;
            bool ready = true;
            if (!all_done) {
                for (uint32_t k = 0; k < kTopK; ++k) {
                    const auto id = static_cast<uint32_t>(asc_load_dev(
                        kA.input.topk_idx.get_ptr<uint64_t>(buffer, idx * kTopK + k)));
                    if (id == ~0u)
                        continue;
                    if (id >= kExperts || id % kLocal >= end[id / kLocal]) {
                        ready = false;
                        break;
                    }
                }
            }
            if (ready) {
                emit(idx);
                emitted[row / 64] |= bit;
            } else {
                pending = true;
            }
        }
        scanned = limit;
        return !pending;
    };
    const auto timeout = [&]() __aicore__ {
        __asc_aicore::printf("Early reduce timeout A=%u slot=%u tag=%llu AIV=%u F=%u,%u,%u,%u\n",
                             sym.rank_idx, slot, tag, aiv_idx, end[0], end[1], end[2], end[3]);
    };
    if (sub == 0) {
        const uint32_t blocks = ceil_div(count, layout::BLOCK_M);
        uint32_t shared = 0;
        comm::wait_until([&]() __aicore__ {
            while (shared < blocks && comm::is_block_ready<kA>(
                       buffer, layout::kLinear2Ready, shared, kA.config.get_num_linear2_n_blocks()))
                ++shared;
            if (shared == blocks)
                return true;
            if (shared)
                consume(core, shared * layout::BLOCK_M, kNumAICores);
            else
                comm::backoff();
            return false;
        }, timeout);
        for (uint32_t w = 0; w < words; ++w)
            asc_store_dev(handoff + 1 + w, emitted[w]);
        asc_sync_data_barrier(DSB_DDR);
        asc_store_dev(handoff, tag);
        asc_sync_data_barrier(DSB_DDR);
        scanned = 0;
    } else {
        comm::wait_until([&]() __aicore__ {
            if (asc_load_dev(handoff) == tag)
                return true;
            comm::backoff();
            return false;
        }, timeout);
        asc_sync_data_barrier(DSB_DDR);
        for (uint32_t w = 0; w < words; ++w)
            emitted[w] = asc_load_dev(handoff + 1 + w);
    }
    comm::wait_until([&]() __aicore__ {
        return consume(core + sub * kNumAICores, count, kNumAIVs);
    }, timeout);
}
#endif
} // namespace deep_gemm::mega_moe::async_attn_recv
