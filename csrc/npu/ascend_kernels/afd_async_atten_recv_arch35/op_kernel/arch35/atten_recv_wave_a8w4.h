/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * Description: Schedule dynamic A8W4 waves for MegaCombineRecv.
 * Create: 2026-11-16
 * Note: MIT covers the adaptations; original CANN code retains its notice above.
 * History: 2026-11-30 distinguish MIT adaptations and normalize English comments.
 */

#ifndef MEGA_COMBINE_RECV_WAVE_A8W4_H
#define MEGA_COMBINE_RECV_WAVE_A8W4_H

#include "common/atten_recv_utils.h"
#include "atten_recv_arch35.h"

namespace MegaCombineRecvImpl {

#define TemplateMegaCombineRecvA8W4WaveTypeClass \
    typename XType, typename OutputType, typename TopkWeightsType, typename Weight1Type, int32_t QuantMode, \
        int32_t CombineQuantMode, bool TopkWeightsPrefetch
#define TemplateMegaCombineRecvA8W4WaveTypeFunc \
    XType, OutputType, TopkWeightsType, Weight1Type, QuantMode, CombineQuantMode, TopkWeightsPrefetch

template <TemplateMegaCombineRecvA8W4WaveTypeClass>
class MegaCombineRecvA8W4Wave : public MegaCombineRecv<TemplateMegaCombineRecvA8W4WaveTypeFunc, false> {
private:
    using MegaCombineRecvBase = MegaCombineRecv<TemplateMegaCombineRecvA8W4WaveTypeFunc, false>;
    friend MegaCombineRecvBase;

public:
    using MegaCombineRecvBase::Init;
    __aicore__ inline void Process();

private:
    using QuantOutType = typename MegaCombineRecvBase::QuantOutType;
    using ActivationType = typename MegaCombineRecvBase::ActivationType;
    using QuantScaleOutType = typename MegaCombineRecvBase::QuantScaleOutType;
    using ActivationQuantOutType = typename MegaCombineRecvBase::ActivationQuantOutType;

    static constexpr uint32_t A_ELEMS_PER_BYTE = MegaCombineRecvBase::A_ELEMS_PER_BYTE;
    static constexpr uint32_t GMM1_TILE_M = MegaCombineRecvBase::GMM1_TILE_M;
    static constexpr uint32_t EPILOGUE_TILE_M = MegaCombineRecvBase::EPILOGUE_TILE_M;

    using MegaCombineRecvBase::DispatchBuffInit;
    using MegaCombineRecvBase::RunGmm2CombineForExpert;
    using MegaCombineRecvBase::exceptionDump_;
    using MegaCombineRecvBase::gmmLoopCount_;
    using MegaCombineRecvBase::epilogueOp_;
    using MegaCombineRecvBase::commonConfig_;
    using MegaCombineRecvBase::countWorkspace_;
    using MegaCombineRecvBase::gmmExecutionConfig_;
    using MegaCombineRecvBase::gmmTileSequence_;
    using MegaCombineRecvBase::mGroupsPerWave_;
    using MegaCombineRecvBase::syncWorkspaceLayout_;
    using MegaCombineRecvBase::moeWeightTensorListAddrs_;
    using MegaCombineRecvBase::params_;
    using MegaCombineRecvBase::startBlockIdx_;
    using MegaCombineRecvBase::tokenDispatchConfig_;
    using MegaCombineRecvBase::tokenDispatchScratch_;
    using MegaCombineRecvBase::waveCombineScratch_;
    __aicore__ inline bool IsPositionWithinWave(const ExpertTokenPosition &position, uint32_t waveMGroupCount) const
    {
        return position.expertIdx < commonConfig_.moeExpertPerRank && waveMGroupCount < mGroupsPerWave_;
    }

    __aicore__ inline void RunGmm1ActivationForExpert(ExpertLoopState &state, GMMAddrInfo &gmmAddrInfo,
                                                      uint32_t &startBlockIdx, uint32_t tokenStartIndexInExpert,
                                                      uint32_t sliceTokenCount, uint32_t gmm1TilesPerMGroup);
    __aicore__ inline ExpertTokenPosition DispatchFirstWave();
    __aicore__ inline void DispatchNextWaveExpertSlice(ExpertTokenPosition &dispatchPosition,
                                                       uint32_t &nextDispatchWaveMGroupCount);
    __aicore__ inline ExpertTokenRange ProcessNextDispatchAndCurrentGmm1(
        const ExpertTokenPosition &waveBeginPosition, ExpertTokenPosition &dispatchPosition, ExpertLoopState &gmm1State,
        GMMAddrInfo &gmm1AddrInfo, uint32_t &startBlockIdx, uint32_t gmm1TilesPerMGroup);
    __aicore__ inline void RunGmm2CombineForWaveRange(const ExpertTokenRange &waveRange, ExpertLoopState &gmm2State,
                                                      GMMAddrInfo &gmm2AddrInfo,
                                                      WaveCombineBufferConfig &combineBufferConfig,
                                                      uint32_t &combineRowSequence);
    __aicore__ inline void ProcessMoeExpertStages();
};

// Update input, output and synchronization addresses for the current expert slice, then run GMM1 and Activation.
template <TemplateMegaCombineRecvA8W4WaveTypeClass>
__aicore__ inline void MegaCombineRecvA8W4Wave<TemplateMegaCombineRecvA8W4WaveTypeFunc>::RunGmm1ActivationForExpert(
    ExpertLoopState &state, GMMAddrInfo &gmmAddrInfo, uint32_t &startBlockIdx, uint32_t tokenStartIndexInExpert,
    uint32_t sliceTokenCount, uint32_t gmm1TilesPerMGroup)
{
    uint32_t problemTileCount = GetMGroupCountForRows(sliceTokenCount, GMM1_TILE_M) * gmm1TilesPerMGroup;
    if (HandleWaveProblemWithoutWork(problemTileCount, gmmExecutionConfig_.blockJob, startBlockIdx)) {
        return;
    }
    UpdateMoeExpertGmm1GlobalBuffer<ActivationType, Weight1Type, ActivationQuantOutType, QuantScaleOutType,
                                    A_ELEMS_PER_BYTE, true, TopkWeightsPrefetch>(
        gmmExecutionConfig_, syncWorkspaceLayout_, params_.workspaceInfo, moeWeightTensorListAddrs_, epilogueOp_,
        gmmAddrInfo, state, tokenStartIndexInExpert, gmm1TilesPerMGroup);
    ProblemShape sliceProblemShape = state.problemShape;
    Get<M_VALUE>(sliceProblemShape) = sliceTokenCount;
    RunGmm1A8W4<QuantOutType, Weight1Type, bfloat16_t, QuantScaleOutType, QuantScaleOutType, GMM1_TILE_M,
                EPILOGUE_TILE_M, TopkWeightsPrefetch, false, true>(
        epilogueOp_, params_, sliceProblemShape, gmmAddrInfo, startBlockIdx, gmmTileSequence_,
        gmmExecutionConfig_.blockJob, static_cast<uint32_t>(state.globalTokenStartIndex) + tokenStartIndexInExpert,
        state.expertIdx);
}

template <TemplateMegaCombineRecvA8W4WaveTypeClass>
__aicore__ inline ExpertTokenPosition MegaCombineRecvA8W4Wave<TemplateMegaCombineRecvA8W4WaveTypeFunc>::DispatchFirstWave()
{
    ExpertTokenPosition dispatchPosition{};
    // Startup: AIV1 dispatches the first full wave before GMM1 starts consuming inputs.
    if constexpr (g_coreType == AIV) {
        if (GetSubBlockIdx() != 1U) {
            return dispatchPosition;
        }
        ExpertTokenRange firstDispatchRange{dispatchPosition, dispatchPosition};
        ExpertTokenPosition plannedDispatchPosition = dispatchPosition;
        uint32_t firstDispatchWaveMGroupCount = 0U;
        while (IsPositionWithinWave(plannedDispatchPosition, firstDispatchWaveMGroupCount)) {
            ExpertTokenRange nextDispatchRange = PlanNextExpertTokenRangeInWave<GMM1_TILE_M>(
                params_.workspaceInfo.expertRevTokenNumsPtr, countWorkspace_, commonConfig_.moeExpertPerRank,
                mGroupsPerWave_, firstDispatchWaveMGroupCount, plannedDispatchPosition);
            plannedDispatchPosition = nextDispatchRange.end;
            firstDispatchRange.end = nextDispatchRange.end;
        }
        // The freshly prepared count-table prefix is still valid in UB; the first wave needs no GM restore.
        DispatchTokenRange<ActivationType, QuantScaleOutType, GMM1_TILE_M, TopkWeightsPrefetch>(
            tokenDispatchConfig_, commonConfig_, gmmExecutionConfig_.blockJob, syncWorkspaceLayout_, params_,
            g_winRankAddr_, tokenDispatchScratch_, firstDispatchRange);
        // Commit dispatch progress only after all data and ready flags for the first wave are published.
        dispatchPosition = plannedDispatchPosition;
        this->MaybePublishDispatchTaken(dispatchPosition.expertIdx >= commonConfig_.moeExpertPerRank);
    }
    return dispatchPosition;
}

template <TemplateMegaCombineRecvA8W4WaveTypeClass>
__aicore__ inline void MegaCombineRecvA8W4Wave<TemplateMegaCombineRecvA8W4WaveTypeFunc>::DispatchNextWaveExpertSlice(
    ExpertTokenPosition &dispatchPosition, uint32_t &nextDispatchWaveMGroupCount)
{
    if constexpr (g_coreType == AIV) {
        if (GetSubBlockIdx() != 1U) {
            return;
        }
        ExpertTokenRange nextExpertDispatchRange = PlanNextExpertTokenRangeInWave<GMM1_TILE_M>(
            params_.workspaceInfo.expertRevTokenNumsPtr, countWorkspace_, commonConfig_.moeExpertPerRank,
            mGroupsPerWave_, nextDispatchWaveMGroupCount, dispatchPosition);
        // Check for a valid expert slice after planning; the scheduling function itself does not branch execution.
        if (nextExpertDispatchRange.end.globalTokenIndex > nextExpertDispatchRange.begin.globalTokenIndex) {
            // Current-wave Activation may overwrite prefix UB; restore only the prefix needed by this expert slice.
            ReloadDispatchCumsumRange(commonConfig_, tokenDispatchScratch_, nextExpertDispatchRange.begin.expertIdx,
                                      nextExpertDispatchRange.begin.expertIdx);
            DispatchTokenRange<ActivationType, QuantScaleOutType, GMM1_TILE_M, TopkWeightsPrefetch>(
                tokenDispatchConfig_, commonConfig_, gmmExecutionConfig_.blockJob, syncWorkspaceLayout_, params_,
                g_winRankAddr_, tokenDispatchScratch_, nextExpertDispatchRange);
        }
        // Commit the planned endpoint after dispatching a valid slice or skipping empty experts.
        dispatchPosition = nextExpertDispatchRange.end;
        this->MaybePublishDispatchTaken(dispatchPosition.expertIdx >= commonConfig_.moeExpertPerRank);
    }
}

template <TemplateMegaCombineRecvA8W4WaveTypeClass>
__aicore__ inline ExpertTokenRange MegaCombineRecvA8W4Wave<TemplateMegaCombineRecvA8W4WaveTypeFunc>::ProcessNextDispatchAndCurrentGmm1(
    const ExpertTokenPosition &waveBeginPosition, ExpertTokenPosition &dispatchPosition, ExpertLoopState &gmm1State,
    GMMAddrInfo &gmm1AddrInfo, uint32_t &startBlockIdx, uint32_t gmm1TilesPerMGroup)
{
    ExpertTokenRange waveRange{waveBeginPosition, waveBeginPosition};
    uint32_t currentWaveMGroupCount = 0U;
    bool currentWaveNeedsGmm1 = true;
    uint32_t nextDispatchWaveMGroupCount = 0U;
    bool nextWaveNeedsDispatch = false;
    if constexpr (g_coreType == AIV) {
        if (GetSubBlockIdx() == 1U) {
            nextWaveNeedsDispatch = IsPositionWithinWave(dispatchPosition, nextDispatchWaveMGroupCount);
        }
    }
    while (currentWaveNeedsGmm1 || nextWaveNeedsDispatch) {
        // Each round, AIV1 dispatches one next-wave expert slice before processing one current-wave expert slice.
        if (nextWaveNeedsDispatch) {
            DispatchNextWaveExpertSlice(dispatchPosition, nextDispatchWaveMGroupCount);
            nextWaveNeedsDispatch = IsPositionWithinWave(dispatchPosition, nextDispatchWaveMGroupCount);
        }
        if (currentWaveNeedsGmm1) {
            if (waveRange.end.tokenIndexInExpert == 0U) {
                this->template PrepareGmmExpertState<true>(gmm1State, waveRange.end.expertIdx);
            }
            uint32_t expertTokenCount = static_cast<uint32_t>(Get<M_VALUE>(gmm1State.problemShape));
            uint32_t sliceTokenStartIndexInExpert = waveRange.end.tokenIndexInExpert;
            uint32_t sliceTokenCount = AdvanceExpertTokenPositionInWave<GMM1_TILE_M>(
                expertTokenCount, mGroupsPerWave_, currentWaveMGroupCount, waveRange.end);
            if (sliceTokenCount != 0U) {
                RunGmm1ActivationForExpert(gmm1State, gmm1AddrInfo, startBlockIdx, sliceTokenStartIndexInExpert,
                                           sliceTokenCount, gmm1TilesPerMGroup);
            }
            currentWaveNeedsGmm1 = IsPositionWithinWave(waveRange.end, currentWaveMGroupCount);
        }
    }
    return waveRange;
}

// Consume a completed wave's GMM2/Combine; the loop is extracted unchanged and scheduling lives in RunGmm2CombineForExpert.
// Include an expert if the wave ends inside it; at an expert boundary, range.end already points to the next expert.
template <TemplateMegaCombineRecvA8W4WaveTypeClass>
__aicore__ inline void MegaCombineRecvA8W4Wave<TemplateMegaCombineRecvA8W4WaveTypeFunc>::RunGmm2CombineForWaveRange(
    const ExpertTokenRange &waveRange, ExpertLoopState &gmm2State, GMMAddrInfo &gmm2AddrInfo,
    WaveCombineBufferConfig &combineBufferConfig, uint32_t &combineRowSequence)
{
    uint32_t waveGmm2ExpertEndExclusive = waveRange.end.expertIdx + (waveRange.end.tokenIndexInExpert == 0U ? 0U : 1U);
    for (uint32_t expertIdx = waveRange.begin.expertIdx; expertIdx < waveGmm2ExpertEndExclusive; ++expertIdx) {
        uint32_t sliceTokenStartIndexInExpert =
            expertIdx == waveRange.begin.expertIdx ? waveRange.begin.tokenIndexInExpert : 0U;
        // Initialize GMM2 state when a wave starts at an expert boundary; slices spanning waves reuse existing state.
        if (sliceTokenStartIndexInExpert == 0U) {
            this->template PrepareGmmExpertState<false>(gmm2State, expertIdx);
        }
        uint32_t expertTokenCount = static_cast<uint32_t>(Get<M_VALUE>(gmm2State.problemShape));
        uint32_t sliceTokenEndIndexInExpert =
            expertIdx == waveRange.end.expertIdx ? waveRange.end.tokenIndexInExpert : expertTokenCount;
        uint32_t sliceTokenCount = sliceTokenEndIndexInExpert - sliceTokenStartIndexInExpert;
        if (sliceTokenCount != 0U) {
            uint64_t sliceGlobalEndIndex =
                static_cast<uint64_t>(gmm2State.globalTokenStartIndex) + sliceTokenEndIndexInExpert;
            bool isFinalCombine = waveRange.end.expertIdx >= commonConfig_.moeExpertPerRank &&
                                  sliceGlobalEndIndex >= waveRange.end.globalTokenIndex;
            // The base class owns W4 GMM2/Combine scheduling; derived templates supply only the current expert slice.
            RunGmm2CombineForExpert(gmm2State, gmm2AddrInfo, startBlockIdx_, sliceTokenStartIndexInExpert,
                                    sliceTokenCount, combineBufferConfig, combineRowSequence, gmmTileSequence_,
                                    isFinalCombine);
        }
    }
    if constexpr (CombineQuantMode != COMBINE_NO_QUANT) {
        DrainCombineRowBuffers(combineRowSequence, combineBufferConfig.rowBufferCount);
    }
}

/*
 * Partition experts into dynamic waves by GMM1 load. Dispatch the first full wave at startup; in steady state AIV1
 * alternates next-wave Dispatch and current-wave Activation by expert slice while AIC/AIV0 run current-wave GMM1.
 * Full waves and expert slices both pass explicit [begin, end) ranges to DispatchTokenRange. Start GMM2/Combine
 * immediately after a wave completes, without waiting for every expert's GMM1.
 * For large bs, lag GMM2 by one wave: defer GMM2/Combine(w) until after GMM1(w+1), hiding AIC activation waits
 * behind next-wave GMM1, as with A8W8's gmm2LaggedTarget. A8W4's AIV0 prologue and AIV1 Combine both do work
 * inside GMM2, so all three roles defer the entire call in the same order.
 */
template <TemplateMegaCombineRecvA8W4WaveTypeClass>
__aicore__ inline void MegaCombineRecvA8W4Wave<TemplateMegaCombineRecvA8W4WaveTypeFunc>::ProcessMoeExpertStages()
{
    // Record one phase entry for interleaved GMM1/GMM2; independent counters track wave completion rounds.
    exceptionDump_.UpdateStage(MegaCombineRecvImpl::Stage::MOE_GMM1_ACTIVATION);
    uint64_t gmm1Count = 0U;
    uint64_t gmm2Count = 0U;
    DispatchBuffInit();
    PrepareMoeExpertTokenCountTable<true>(commonConfig_, countWorkspace_, params_, tokenDispatchScratch_);
    WaveCombineBufferConfig combineBufferConfig{};
    if constexpr (CombineQuantMode != COMBINE_NO_QUANT) {
        combineBufferConfig = InitWaveCombineBuffers<CombineQuantMode>(commonConfig_, waveCombineScratch_);
    }
    uint32_t combineRowSequence = 0U;

    ExpertLoopState gmm1State = CreateExpertLoopState(commonConfig_);
    ExpertLoopState gmm2State = CreateExpertLoopState(commonConfig_);
    GMMAddrInfo gmm1AddrInfo{};
    GMMAddrInfo gmm2AddrInfo{};

    // MoE GMM1 and GMM2 share a core-partition cursor that advances continuously in tile order.

    const uint32_t gmm1TilesPerMGroup =
        Ops::Base::CeilDiv(commonConfig_.gmm1OutputDim / ACTIVATION_N_HALF, static_cast<uint32_t>(L1_TILE_N));

    ExpertTokenPosition dispatchPosition = DispatchFirstWave();
    // Gate the one-wave GMM2 lag at the same GMM2_LAG_MIN_TOKEN_NUM (4096) threshold as A8W8.
    // With lag disabled, retain the existing immediate-consumption behavior after each wave completes.
    const bool gmm2LagActive = commonConfig_.tokenNum >= 4096U;
    bool hasPendingWave = false;
    ExpertTokenRange pendingWaveRange{};
    ExpertTokenPosition gmm1Position{};
    while (gmm1Position.expertIdx < commonConfig_.moeExpertPerRank) {
        ExpertTokenRange waveRange = ProcessNextDispatchAndCurrentGmm1(
            gmm1Position, dispatchPosition, gmm1State, gmm1AddrInfo, startBlockIdx_, gmm1TilesPerMGroup);
        gmm1Position = waveRange.end;
        UpdateGmmLoopCount(gmmLoopCount_, LoopCountIndex::GMM1, ++gmm1Count);
        if (!gmm2LagActive) {
            RunGmm2CombineForWaveRange(waveRange, gmm2State, gmm2AddrInfo, combineBufferConfig, combineRowSequence);
            UpdateGmmLoopCount(gmmLoopCount_, LoopCountIndex::GMM2, ++gmm2Count);
        } else {
            if (hasPendingWave) {
                RunGmm2CombineForWaveRange(pendingWaveRange, gmm2State, gmm2AddrInfo, combineBufferConfig,
                                           combineRowSequence);
                UpdateGmmLoopCount(gmmLoopCount_, LoopCountIndex::GMM2, ++gmm2Count);
            }
            pendingWaveRange = waveRange;
            hasPendingWave = true;
        }
    }
    // Drain the lagged pipeline: all three roles execute GMM2/Combine for the final wave.
    if (hasPendingWave) {
        RunGmm2CombineForWaveRange(pendingWaveRange, gmm2State, gmm2AddrInfo, combineBufferConfig, combineRowSequence);
        UpdateGmmLoopCount(gmmLoopCount_, LoopCountIndex::GMM2, ++gmm2Count);
    }
}

template <TemplateMegaCombineRecvA8W4WaveTypeClass>
__aicore__ inline void MegaCombineRecvA8W4Wave<TemplateMegaCombineRecvA8W4WaveTypeFunc>::Process()
{
    this->ProcessWave(*this);
}

} // namespace MegaCombineRecvImpl

#undef TemplateMegaCombineRecvA8W4WaveTypeClass
#undef TemplateMegaCombineRecvA8W4WaveTypeFunc

#endif
