/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * Description: Define synchronization and buffer ownership for split execution.
 * Create: 2026-11-16
 * Note: MIT covers this split-development code; see the repository LICENSE.
 * History: 2026-11-30 distinguish MIT adaptations and normalize English comments.
 */

#pragma once
#include "mega_sequence_ring.h"

namespace MegaFusedMoeImpl {

// Split protocol, MTE only. Each control word has exactly one remote writer.
// Counts retain the original in-band epoch; the ring sequence gates DP admission.
constexpr uint32_t SPLIT_PUBLISHED = 0U;
constexpr uint32_t SPLIT_TAKEN = 1U;
constexpr uint32_t SPLIT_READY = 2U;
constexpr uint32_t SPLIT_CONSUMED = 3U;
__aicore__ inline __gm__ int32_t *SplitWord(GM_ADDR window, uint32_t peer, uint32_t field)
{
    return reinterpret_cast<__gm__ int32_t *>(window + static_cast<uint64_t>(peer) * 64U + field * 4U);
}
__aicore__ inline void SplitWait(__gm__ int32_t *word, uint32_t sequence, bool previous = false)
{
    while (!AfdAsync::SplitSequenceReached(static_cast<uint32_t>(ReadGmByPassDCache(word)), sequence, previous)) {
        int64_t start = GetSystemCycle();
        while (GetSystemCycle() - start < GM_FLAG_POLL_BACKOFF_CYCLES) {}
    }
}
// FFN-local words: next DP to inspect, then the last claimed generation for each DP.
__aicore__ inline void SplitClaimNextDp(GM_ADDR window, __gm__ int32_t *claims, uint32_t dpCount, uint32_t width)
{
    // ### PATCH START: stop only idle, unclaimed launches
    // The host owns word zero of the first FFN slot. Only Attention ranks
    // publish into this local window. The claim leader alone writes claims.
    const uint32_t start = ReadGmByPassDCache(claims);
    auto *stop = SplitWord(window, dpCount * width, 0U);
    bool finalSweep = false;
    uint32_t dp = start;
    while (dp != dpCount) {
        // ### PATCH END: stop only idle, unclaimed launches
        int32_t sequence = ReadGmByPassDCache(claims + 1 + dp) % AfdAsync::SPLIT_SEQUENCE_MAX + 1;
        uint32_t member = 0;
        while (member < width && ReadGmByPassDCache(SplitWord(window, dp * width + member, SPLIT_PUBLISHED)) == sequence) {
            ++member;
        }
        uint32_t next = (dp + 1 == dpCount) ? 0 : dp + 1;
        if (member == width) {
            WriteGmByPassDCache(claims + 1 + dp, sequence);
            WriteGmByPassDCache(claims, static_cast<int32_t>(next));
            return;
        }
        // ### PATCH START: retire a drained FFN queue
        // A source need not wait for READY from an empty expert owner. Scan
        // once more after observing stop so that final publication is claimed.
        if (next == start) {
            if (finalSweep) {
                WriteGmByPassDCache(claims, static_cast<int32_t>(dpCount));
                return;
            }
            finalSweep = ReadGmByPassDCache(stop) != 0;
        }
        // ### PATCH END: retire a drained FFN queue
        dp = next;
    }
}
__aicore__ inline bool SplitMember(const MegaFusedMoeTilingData *td, uint32_t rank)
{
    return rank >= td->splitDpStart && rank < td->splitDpStart + td->splitDpSize;
}
__aicore__ inline void SplitPublish(const Params &params, GM_ADDR *windows, uint32_t peer, uint32_t field)
{
    WriteGmByPassDCache(SplitWord(windows[peer], params.tilingData->splitRank, field),
                       static_cast<int32_t>(params.tilingData->splitSequence));
}
// Nonblocking fan-in: the last AIV1 to finish all of its pulls publishes the ACK.
// No AIC waits for this fan-in, so it does not cut the existing tile pipeline.
__aicore__ inline void SplitDispatchTaken(const Params &params, GM_ADDR *windows, uint32_t block, uint32_t blocks)
{
    const auto *td = params.tilingData;
    GM_ADDR own = params.peermemInfo.rankSyncInWorldPtr;
    auto *done = reinterpret_cast<__gm__ int32_t *>(own + 48U * 1024U);
    WriteGmByPassDCache(done + block * 16U, static_cast<int32_t>(td->splitLaunch));
    for (uint32_t index = 0; index < blocks; ++index) {
        if (static_cast<uint32_t>(ReadGmByPassDCache(done + index * 16U)) != td->splitLaunch) { return; }
    }
    for (uint32_t index = 0; index < td->splitDpSize; ++index) {
        SplitPublish(params, windows, td->splitDpStart + index, SPLIT_TAKEN);
    }
}
__aicore__ inline void SplitWaitOutputSlot(const Params &params, uint32_t source)
{
    SplitWait(SplitWord(params.peermemInfo.rankSyncInWorldPtr, source, SPLIT_CONSUMED),
              params.tilingData->splitSequence, true);
}


// Each AIV1 advances its completed GMM2/Combine prefix at an existing Wave boundary.
// Completion is per source Attention, with a nonblocking local fan-in: no new
// inter-core barrier and no wait for unrelated later source ranges / experts.
__aicore__ inline void SplitCombineProgress(const Params &params, GM_ADDR *windows,
                                           uint32_t block, uint32_t blocks, uint32_t completedRows,
                                           __gm__ int32_t *prefix)
{
    const auto *td = params.tilingData;
    auto *progress = reinterpret_cast<__gm__ int32_t *>(params.peermemInfo.rankSyncInWorldPtr + 48U * 1024U);
    WriteGmByPassDCache(progress + block * 16U + 1U, static_cast<int32_t>(completedRows));
    uint32_t commonEnd = completedRows;
    for (uint32_t index = 0; index < blocks; ++index) {
        uint32_t end = static_cast<uint32_t>(ReadGmByPassDCache(progress + index * 16U + 1U));
        commonEnd = end < commonEnd ? end : commonEnd;
    }
    for (uint32_t member = 0; member < td->splitDpSize; ++member) {
        uint32_t source = td->splitDpStart + member;
        // Prefix is expert-major, then source-major, and has already been snapshotted
        // in local workspace. It remains valid after dispatch_taken releases input metadata.
        uint32_t lastRequired = 0U;
        for (uint32_t expert = td->moeExpertPerRank; expert > 0U; --expert) {
            uint32_t offset = (expert - 1U) * td->epWorldSize + source;
            uint32_t end = static_cast<uint32_t>(ReadGmByPassDCache(prefix + offset));
            uint32_t begin = offset == 0U ? 0U : static_cast<uint32_t>(ReadGmByPassDCache(prefix + offset - 1U));
            if (end > begin) { lastRequired = end; break; }
        }
        if (lastRequired != 0U && commonEnd >= lastRequired) {
            SplitPublish(params, windows, source, SPLIT_READY);
        }
    }
}
}
