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
 * Description: Implement the MegaDispatchSend A8W8 wave pipeline.
 * Create: 2026-11-16
 * Note: MIT covers the adaptations; original CANN code retains its notice above.
 * History: 2026-11-30 distinguish MIT adaptations and normalize English comments.
 */

#ifndef MEGA_DISPATCH_SEND_WAVE_A8W8_H
#define MEGA_DISPATCH_SEND_WAVE_A8W8_H

#include "common/atten_send_utils.h"
#include "atten_send_arch35.h"

namespace MegaDispatchSendImpl {

constexpr uint32_t GMM2_LAG_MIN_TOKEN_NUM = 4096U;

#define TemplateMegaDispatchSendA8W8WaveTypeClass \
    typename XType, typename OutputType, typename TopkWeightsType, typename Weight1Type, int32_t QuantMode, \
        int32_t CombineQuantMode, bool TopkWeightsPrefetch, bool IsGmm1Interleaved
#define TemplateMegaDispatchSendA8W8WaveTypeFunc \
    XType, OutputType, TopkWeightsType, Weight1Type, QuantMode, CombineQuantMode, TopkWeightsPrefetch, IsGmm1Interleaved

/*
 * The MegaDispatchSend base class owns Init, input preparation, shared experts and Unpermute; this class retains
 * A8W8-specific two-wave lookahead, interleaved GMM1/GMM2 scheduling and quantized Combine orchestration.
 */
template <TemplateMegaDispatchSendA8W8WaveTypeClass>
class MegaDispatchSendA8W8Wave : public MegaDispatchSend<TemplateMegaDispatchSendA8W8WaveTypeFunc> {
private:
    using MegaDispatchSendBase = MegaDispatchSend<TemplateMegaDispatchSendA8W8WaveTypeFunc>;
    friend MegaDispatchSendBase;

public:
    using MegaDispatchSendBase::Init;
    __aicore__ inline void Process();

private:
    using CombineBufferConfig = WaveCombineBufferConfig;
    using QuantOutType = typename MegaDispatchSendBase::QuantOutType;
    using ActivationType = typename MegaDispatchSendBase::ActivationType;
    using QuantScaleOutType = typename MegaDispatchSendBase::QuantScaleOutType;

    static constexpr uint32_t GMM1_TILE_M = MegaDispatchSendBase::GMM1_TILE_M;
    static constexpr uint32_t EPILOGUE_TILE_M = MegaDispatchSendBase::EPILOGUE_TILE_M;

    using MegaDispatchSendBase::DispatchBuffInit;
    using MegaDispatchSendBase::commonConfig_;
    using MegaDispatchSendBase::countWorkspace_;
    using MegaDispatchSendBase::epilogueOp_;
    using MegaDispatchSendBase::exceptionDump_;
    using MegaDispatchSendBase::gmm1PingPongIdx_;
    using MegaDispatchSendBase::gmmExecutionConfig_;
    using MegaDispatchSendBase::gmmLoopCount_;
    using MegaDispatchSendBase::gmmTileSequence_;
    using MegaDispatchSendBase::mGroupsPerWave_;
    using MegaDispatchSendBase::moeExpertPerRank_;
    using MegaDispatchSendBase::moeWeightTensorListAddrs_;
    using MegaDispatchSendBase::params_;
    using MegaDispatchSendBase::startBlockIdx_;
    using MegaDispatchSendBase::syncWorkspaceLayout_;
    using MegaDispatchSendBase::tokenDispatchConfig_;
    using MegaDispatchSendBase::tokenDispatchScratch_;
    using MegaDispatchSendBase::waveCombineJob_;
    using MegaDispatchSendBase::waveCombineScratch_;

    /*
     * AIV1 reuses UB by phase for Dispatch and Combine; the dynamic Dispatch ring is drained before Combine:
     *   [0, 64 KiB)       Persistent Dispatch state including cumsum; after the MoE pipeline, reuse up to 36 KiB
     *                     to restore and compact token counts for up to 1024 experts from GM.
     *   [64, 160 KiB)     Six BF16 row buffers for unquantized Combine (H up to 8 KiB);
     *                     quantized Combine uses two [BF16 row | FP8 data + scale] slots and shared quantization scratch.
     *   [160, 184 KiB)    Free.
     *   [184, 187.5 KiB)  GM loads of GMM2-ready sequences and per-AIC-lane checks.
     *   [187.5, 200 KiB)  Free.
     *   [200, 248 KiB)    Shared Combine metadata for 1536 tokens * 8 int32 values.
     *   [248, 256 KiB)    Reserved by hardware; unused.
     */
    struct DispatchWaveState {
        ExpertTokenPosition position{};
        ExpertTokenPosition preparedEnd{};
        bool hasPreparedWave = false;
    };

    struct Gmm2WaveState {
        ExpertTokenPosition position{};
        ExpertLoopState expertState{};
        GMMAddrInfo addrInfo{};
        ExpertLoopState combineExpertState{};
        GMMAddrInfo combineAddrInfo{};
        ExpertLoopState allCoreCombineExpertState{};
        uint32_t combineBeginExpertIndex = 0U;
        uint32_t allCoreCombineExpertIndex = 0U;
        uint64_t loopCount = 0U;
    };

    __aicore__ inline uint32_t FindAllCoreCombineExpert();
    __aicore__ inline ExpertTokenPosition PrepareDispatchWave(const ExpertTokenPosition &waveBeginPosition,
                                                              DispatchWaveState &state);
    __aicore__ inline void ProcessGmm2AndCombineWave(const ExpertTokenPosition &waveEndPosition, Gmm2WaveState &state,
                                                     const CombineBufferConfig &combineBufferConfig);
    __aicore__ inline CombineBufferConfig InitCombineBuffers();
    __aicore__ inline CombineBufferConfig PrepareMoeExpertStages();
    __aicore__ inline void ProcessGmm2WithWaveLag(const ExpertTokenPosition &waveEndPosition,
                                                  ExpertTokenPosition &gmm2PendingWaveEnd, bool &hasPendingGmm2Wave,
                                                  Gmm2WaveState &gmm2State,
                                                  const CombineBufferConfig &combineBufferConfig, bool gmm2LagActive);
    __aicore__ inline void ProcessMoeExpertStages();
    __aicore__ inline bool IsSameExpertTokenPosition(const ExpertTokenPosition &currentPosition,
                                                     const ExpertTokenPosition &targetPosition) const;
    __aicore__ inline ExpertTokenPosition DispatchNextWave(ExpertTokenPosition &dispatchPosition);
    __aicore__ inline ExpertTokenPosition ProcessGmm1Wave(ExpertTokenPosition &gmm1Position,
                                                          ExpertLoopState &gmm1ExpertState, GMMAddrInfo &gmm1AddrInfo,
                                                          GmmRuntimeState &runtimeState);
    __aicore__ inline void ProcessGmm1WaveProblem(const ExpertTokenPosition &gmm1Position,
                                                  uint32_t waveEndTokenIndexInExpert,
                                                  const ExpertLoopState &gmm1ExpertState, GMMAddrInfo &gmm1AddrInfo,
                                                  GmmRuntimeState &runtimeState);
    __aicore__ inline void AdvanceStartBlockIdxForSkippedGmm1(const ExpertTokenPosition &waveBeginPosition,
                                                              const ExpertTokenPosition &waveEndPosition);
    __aicore__ inline void ProcessGmm2Wave(ExpertTokenPosition &gmm2Position,
                                           const ExpertTokenPosition &waveEndPosition, ExpertLoopState &gmm2ExpertState,
                                           GMMAddrInfo &gmm2AddrInfo, uint32_t &startBlockIdx, int32_t &gmmTileSequence,
                                           uint32_t allCoreCombineExpertIndex,
                                           ExpertLoopState &allCoreCombineExpertState);
    __aicore__ inline void ProcessGmm2WaveProblem(const ExpertTokenPosition &gmm2Position,
                                                  uint32_t waveEndTokenIndexInExpert,
                                                  const ExpertLoopState &gmm2ExpertState, GMMAddrInfo &gmm2AddrInfo,
                                                  uint32_t &startBlockIdx, int32_t &gmmTileSequence);
    __aicore__ inline void AdvanceGmm2WavePosition(ExpertTokenPosition &gmm2Position,
                                                   uint32_t waveEndTokenIndexInExpert,
                                                   const ExpertLoopState &gmm2ExpertState,
                                                   uint32_t allCoreCombineExpertIndex,
                                                   ExpertLoopState &allCoreCombineExpertState);
    __aicore__ inline void ProcessCombineExperts(uint32_t expertBegin, uint32_t expertEnd,
                                                 ExpertLoopState &combineState, GMMAddrInfo &combineAddrInfo,
                                                 const CombineBufferConfig &bufferConfig,
                                                 uint32_t allCoreCombineExpertIndex,
                                                 const ExpertLoopState &allCoreCombineExpertState);

    uint32_t gmm1TilesPerMGroup_ = 1U;
    uint32_t gmm2TilesPerMGroup_ = 1U;
};

template <TemplateMegaDispatchSendA8W8WaveTypeClass>
__aicore__ inline typename MegaDispatchSendA8W8Wave<TemplateMegaDispatchSendA8W8WaveTypeFunc>::CombineBufferConfig
MegaDispatchSendA8W8Wave<TemplateMegaDispatchSendA8W8WaveTypeFunc>::InitCombineBuffers()
{
    return InitWaveCombineBuffers<CombineQuantMode, false, WAVE_COMBINE_STEADY_ROW_BUFFER_COUNT>(commonConfig_,
                                                                                                 waveCombineScratch_);
}

template <TemplateMegaDispatchSendA8W8WaveTypeClass>
__aicore__ inline bool MegaDispatchSendA8W8Wave<TemplateMegaDispatchSendA8W8WaveTypeFunc>::IsSameExpertTokenPosition(
    const ExpertTokenPosition &currentPosition, const ExpertTokenPosition &targetPosition) const
{
    return currentPosition.expertIdx == targetPosition.expertIdx &&
           currentPosition.tokenIndexInExpert == targetPosition.tokenIndexInExpert;
}

// Plan and dispatch the next full wave, returning the updated global expert position.
template <TemplateMegaDispatchSendA8W8WaveTypeClass>
__aicore__ inline ExpertTokenPosition MegaDispatchSendA8W8Wave<TemplateMegaDispatchSendA8W8WaveTypeFunc>::DispatchNextWave(
    ExpertTokenPosition &dispatchPosition)
{
    ExpertTokenRange dispatchRange{dispatchPosition, dispatchPosition};
    ExpertTokenPosition plannedDispatchPosition = dispatchPosition;
    uint32_t dispatchWaveMGroupCount = 0U;
    while (plannedDispatchPosition.expertIdx < moeExpertPerRank_ && dispatchWaveMGroupCount < mGroupsPerWave_) {
        ExpertTokenRange nextDispatchRange = PlanNextExpertTokenRangeInWave<GMM1_TILE_M>(
            params_.workspaceInfo.expertRevTokenNumsPtr, countWorkspace_, moeExpertPerRank_, mGroupsPerWave_,
            dispatchWaveMGroupCount, plannedDispatchPosition);
        plannedDispatchPosition = nextDispatchRange.end;
        dispatchRange.end = nextDispatchRange.end;
    }
    DispatchTokenRange<ActivationType, QuantScaleOutType, GMM1_TILE_M, TopkWeightsPrefetch>(
        tokenDispatchConfig_, commonConfig_, gmmExecutionConfig_.blockJob, syncWorkspaceLayout_, params_,
        g_winRankAddr_, tokenDispatchScratch_, dispatchRange);
    // Commit dispatch progress only after the full wave's data and ready flags are published.
    dispatchPosition = plannedDispatchPosition;
    return dispatchPosition;
}

template <TemplateMegaDispatchSendA8W8WaveTypeClass>
__aicore__ inline void MegaDispatchSendA8W8Wave<TemplateMegaDispatchSendA8W8WaveTypeFunc>::AdvanceStartBlockIdxForSkippedGmm1(
    const ExpertTokenPosition &waveBeginPosition, const ExpertTokenPosition &waveEndPosition)
{
    if (IsSameExpertTokenPosition(waveBeginPosition, waveEndPosition) || gmmExecutionConfig_.blockJob.totalJobs == 0U) {
        return;
    }
    // AIV1 dispatches during GMM1 without entering its scheduler. Account for each problem's tiles so subsequent
    // GMM2 starts at the same startBlockIdx as the paired AIC, without performing any GMM1 transfers.
    uint32_t lastExpertIdx =
        waveEndPosition.tokenIndexInExpert != 0U ? waveEndPosition.expertIdx : waveEndPosition.expertIdx - 1U;
    for (uint32_t expertIdx = waveBeginPosition.expertIdx; expertIdx <= lastExpertIdx && expertIdx < moeExpertPerRank_;
         ++expertIdx) {
        uint32_t expertTokenCount = GetExpertTokenCountFromWorkspace(params_.workspaceInfo.expertRevTokenNumsPtr,
                                                                     countWorkspace_, moeExpertPerRank_, expertIdx);
        uint32_t partBegin = expertIdx == waveBeginPosition.expertIdx ? waveBeginPosition.tokenIndexInExpert : 0U;
        uint32_t partEnd = (expertIdx == waveEndPosition.expertIdx && waveEndPosition.tokenIndexInExpert != 0U) ?
                               waveEndPosition.tokenIndexInExpert :
                               expertTokenCount;
        if (partEnd <= partBegin) {
            continue;
        }
        uint32_t problemMGroupCount = GetMGroupCountForRows(partEnd - partBegin, GMM1_TILE_M);
        uint32_t problemTileCount = problemMGroupCount * gmm1TilesPerMGroup_;
        startBlockIdx_ = (startBlockIdx_ + problemTileCount) % gmmExecutionConfig_.blockJob.totalJobs;
    }
}

template <TemplateMegaDispatchSendA8W8WaveTypeClass>
__aicore__ inline void MegaDispatchSendA8W8Wave<TemplateMegaDispatchSendA8W8WaveTypeFunc>::ProcessGmm1WaveProblem(
    const ExpertTokenPosition &gmm1Position, uint32_t waveEndTokenIndexInExpert, const ExpertLoopState &gmm1ExpertState,
    GMMAddrInfo &gmm1AddrInfo, GmmRuntimeState &runtimeState)
{
    uint64_t expertRowCount = Get<M_VALUE>(gmm1ExpertState.problemShape);
    uint32_t waveRowCount = waveEndTokenIndexInExpert - gmm1Position.tokenIndexInExpert;
    uint32_t problemMGroupCount = GetMGroupCountForRows(waveRowCount, GMM1_TILE_M);
    bool skipGmm1Problem = false;
    if constexpr (g_coreType == AIC) {
        uint32_t problemTileCount = problemMGroupCount * gmm1TilesPerMGroup_;
        skipGmm1Problem =
            HandleWaveProblemWithoutWork(problemTileCount, gmmExecutionConfig_.blockJob, runtimeState.startBlockIdx);
    }
    if (skipGmm1Problem) {
        return;
    }
    ProblemShape gmm1WaveProblemShape = gmm1ExpertState.problemShape;
    Get<M_VALUE>(gmm1WaveProblemShape) = waveEndTokenIndexInExpert - gmm1Position.tokenIndexInExpert;
    UpdateMoeExpertGmm1GlobalBuffer<ActivationType, Weight1Type, ActivationType, QuantScaleOutType,
                                    PackedElementTraits<QuantOutType>::ELEMENTS_PER_BYTE, false, TopkWeightsPrefetch>(
        gmmExecutionConfig_, syncWorkspaceLayout_, params_.workspaceInfo, moeWeightTensorListAddrs_, epilogueOp_,
        gmm1AddrInfo, gmm1ExpertState, gmm1Position.tokenIndexInExpert, gmm1TilesPerMGroup_);
    /*
     * Only a problem covering the expert from row zero through its end ensures later waves will not reread its GMM1 weights.
     * Every hot-expert wave problem returns false; keep normal L2 caching even when this slice has fewer than 256 rows.
     */
    bool isWholeExpert =
        gmm1Position.tokenIndexInExpert == 0U && static_cast<uint64_t>(waveEndTokenIndexInExpert) == expertRowCount;
    uint32_t waveTokenStartIndex =
        static_cast<uint32_t>(gmm1ExpertState.globalTokenStartIndex) + gmm1Position.tokenIndexInExpert;
    RunGmm1GenericByWeightFormat<QuantOutType, ActivationType, QuantScaleOutType, GMM1_TILE_M, EPILOGUE_TILE_M,
                                 TopkWeightsPrefetch, IsGmm1Interleaved, true>(
        gmmExecutionConfig_, params_, epilogueOp_, gmm1AddrInfo, gmm1WaveProblemShape, waveTokenStartIndex,
        runtimeState, gmm1Position.expertIdx, nullptr, isWholeExpert);
}

template <TemplateMegaDispatchSendA8W8WaveTypeClass>
__aicore__ inline ExpertTokenPosition MegaDispatchSendA8W8Wave<TemplateMegaDispatchSendA8W8WaveTypeFunc>::ProcessGmm1Wave(
    ExpertTokenPosition &gmm1Position, ExpertLoopState &gmm1ExpertState, GMMAddrInfo &gmm1AddrInfo,
    GmmRuntimeState &runtimeState)
{
    if constexpr (g_coreType == AIV) {
        if (GetSubBlockIdx() == 1U) {
            return gmm1Position;
        }
    }

    uint32_t processedMGroupCount = 0U;
    while (gmm1Position.expertIdx < moeExpertPerRank_ && processedMGroupCount < mGroupsPerWave_) {
        if (gmm1Position.tokenIndexInExpert == 0U) {
            if (!gmm1ExpertState.expertCountTableReady) {
                WaitForMoeExpertTokenCountReady(params_.workspaceInfo.flagSendCntCalToUpdParamsPtr, countWorkspace_,
                                                0U);
                gmm1ExpertState.expertCountTableReady = true;
            }
            uint32_t expertTokenCount =
                GetExpertTokenCountFromWorkspace(params_.workspaceInfo.expertRevTokenNumsPtr, countWorkspace_,
                                                 moeExpertPerRank_, gmm1Position.expertIdx);
            UpdateExpertLoopState(gmm1ExpertState, gmm1Position.expertIdx, expertTokenCount);
        }

        uint64_t expertRowCount = Get<M_VALUE>(gmm1ExpertState.problemShape);
        if (expertRowCount == 0U || gmm1Position.tokenIndexInExpert >= expertRowCount) {
            ++gmm1Position.expertIdx;
            gmm1Position.tokenIndexInExpert = 0U;
            continue;
        }

        uint32_t remainingMGroupCount = mGroupsPerWave_ - processedMGroupCount;
        uint32_t waveEndTokenIndexInExpert = GetWaveEndRowOffsetInExpert(
            expertRowCount, gmm1Position.tokenIndexInExpert, remainingMGroupCount, GMM1_TILE_M);
        uint32_t waveRowCount = waveEndTokenIndexInExpert - gmm1Position.tokenIndexInExpert;
        uint32_t problemMGroupCount = GetMGroupCountForRows(waveRowCount, GMM1_TILE_M);
        ProcessGmm1WaveProblem(gmm1Position, waveEndTokenIndexInExpert, gmm1ExpertState, gmm1AddrInfo, runtimeState);

        processedMGroupCount += problemMGroupCount;
        gmm1Position.tokenIndexInExpert = waveEndTokenIndexInExpert;
        gmm1Position.globalTokenIndex += waveRowCount;
        if (gmm1Position.tokenIndexInExpert >= expertRowCount) {
            ++gmm1Position.expertIdx;
            gmm1Position.tokenIndexInExpert = 0U;
        }
    }
    return gmm1Position;
}

template <TemplateMegaDispatchSendA8W8WaveTypeClass>
__aicore__ inline void MegaDispatchSendA8W8Wave<TemplateMegaDispatchSendA8W8WaveTypeFunc>::ProcessGmm2WaveProblem(
    const ExpertTokenPosition &gmm2Position, uint32_t waveEndTokenIndexInExpert, const ExpertLoopState &gmm2ExpertState,
    GMMAddrInfo &gmm2AddrInfo, uint32_t &startBlockIdx, int32_t &gmmTileSequence)
{
    uint64_t expertRowCount = Get<M_VALUE>(gmm2ExpertState.problemShape);
    uint32_t waveRowCount = waveEndTokenIndexInExpert - gmm2Position.tokenIndexInExpert;
    uint32_t problemMGroupCount = GetMGroupCountForRows(waveRowCount, GMM1_TILE_M);
    bool skipGmm2Problem = false;
    if constexpr (g_coreType == AIC) {
        uint32_t problemTileCount = problemMGroupCount * gmm2TilesPerMGroup_;
        skipGmm2Problem = HandleWaveProblemWithoutWork(problemTileCount, gmmExecutionConfig_.blockJob, startBlockIdx);
    }
    if (skipGmm2Problem) {
        return;
    }

    ProblemShape gmm2WaveProblemShape = gmm2ExpertState.problemShape;
    Get<M_VALUE>(gmm2WaveProblemShape) = waveEndTokenIndexInExpert - gmm2Position.tokenIndexInExpert;
    UpdateMoeExpertGmm2GlobalBuffer<Weight1Type, ActivationType, QuantScaleOutType>(
        gmmExecutionConfig_, syncWorkspaceLayout_, params_.workspaceInfo, moeWeightTensorListAddrs_, gmm2AddrInfo,
        gmm2ExpertState, gmm2Position.tokenIndexInExpert);
    if constexpr (CombineQuantMode == COMBINE_NO_QUANT) {
        gmm2AddrInfo.gmmToEpilogueFlag =
            reinterpret_cast<__gm__ int32_t *>(params_.workspaceInfo.flagGmmToEpiloguePtr) +
            static_cast<uint64_t>(gmmExecutionConfig_.blockJob.jobIndex) * INT_CACHELINE;
    }
    // Protect GMM2 like GMM1: consider L2 bypass only for a complete-expert problem.
    bool isWholeExpert =
        gmm2Position.tokenIndexInExpert == 0U && static_cast<uint64_t>(waveEndTokenIndexInExpert) == expertRowCount;
    int32_t *tileSequence = nullptr;
    if constexpr (CombineQuantMode == COMBINE_NO_QUANT) {
        tileSequence = &gmmTileSequence;
    }
    RunGmm2GenericByWeightFormat<COMBINE_NO_QUANT, QuantOutType, QuantOutType, bfloat16_t, QuantScaleOutType,
                                 QuantScaleOutType, false, GMM1_TILE_M, TopkWeightsPrefetch, false, IsGmm1Interleaved,
                                 true, CombineQuantMode == COMBINE_NO_QUANT>(
        gmmExecutionConfig_, gmm2WaveProblemShape, gmm2AddrInfo, startBlockIdx, nullptr, isWholeExpert,
        gmm2Position.tokenIndexInExpert, &params_, tileSequence);
}

template <TemplateMegaDispatchSendA8W8WaveTypeClass>
__aicore__ inline void MegaDispatchSendA8W8Wave<TemplateMegaDispatchSendA8W8WaveTypeFunc>::AdvanceGmm2WavePosition(
    ExpertTokenPosition &gmm2Position, uint32_t waveEndTokenIndexInExpert, const ExpertLoopState &gmm2ExpertState,
    uint32_t allCoreCombineExpertIndex, ExpertLoopState &allCoreCombineExpertState)
{
    uint64_t expertRowCount = Get<M_VALUE>(gmm2ExpertState.problemShape);
    uint32_t waveRowCount = waveEndTokenIndexInExpert - gmm2Position.tokenIndexInExpert;
    gmm2Position.tokenIndexInExpert = waveEndTokenIndexInExpert;
    gmm2Position.globalTokenIndex += waveRowCount;
    if (gmm2Position.tokenIndexInExpert >= expertRowCount) {
        if constexpr (CombineQuantMode != COMBINE_NO_QUANT) {
            if constexpr (g_coreType == AIV) {
                if (GetSubBlockIdx() == 0U && gmm2Position.expertIdx == allCoreCombineExpertIndex) {
                    allCoreCombineExpertState = gmm2ExpertState;
                }
            }
            NotifyWaveGmm2Ready(waveCombineJob_, params_, gmm2Position.expertIdx);
        }
        ++gmm2Position.expertIdx;
        gmm2Position.tokenIndexInExpert = 0U;
    }
}

template <TemplateMegaDispatchSendA8W8WaveTypeClass>
__aicore__ inline void MegaDispatchSendA8W8Wave<TemplateMegaDispatchSendA8W8WaveTypeFunc>::ProcessGmm2Wave(
    ExpertTokenPosition &gmm2Position, const ExpertTokenPosition &waveEndPosition, ExpertLoopState &gmm2ExpertState,
    GMMAddrInfo &gmm2AddrInfo, uint32_t &startBlockIdx, int32_t &gmmTileSequence, uint32_t allCoreCombineExpertIndex,
    ExpertLoopState &allCoreCombineExpertState)
{
    if constexpr (CombineQuantMode != COMBINE_NO_QUANT && g_coreType == AIV) {
        if (GetSubBlockIdx() == 1U) {
            return;
        }
    }

    while (!IsSameExpertTokenPosition(gmm2Position, waveEndPosition) && gmm2Position.expertIdx < moeExpertPerRank_) {
        if (gmm2Position.tokenIndexInExpert == 0U) {
            uint32_t expertTokenCount =
                GetExpertTokenCountFromWorkspace(params_.workspaceInfo.expertRevTokenNumsPtr, countWorkspace_,
                                                 moeExpertPerRank_, gmm2Position.expertIdx);
            UpdateExpertLoopState(gmm2ExpertState, gmm2Position.expertIdx, expertTokenCount);
        }

        uint64_t expertRowCount = Get<M_VALUE>(gmm2ExpertState.problemShape);
        if (expertRowCount == 0U || gmm2Position.tokenIndexInExpert >= expertRowCount) {
            ++gmm2Position.expertIdx;
            gmm2Position.tokenIndexInExpert = 0U;
            continue;
        }

        uint32_t waveEndTokenIndexInExpert = static_cast<uint32_t>(expertRowCount);
        if (gmm2Position.expertIdx == waveEndPosition.expertIdx) {
            waveEndTokenIndexInExpert = waveEndPosition.tokenIndexInExpert;
        }
        ProcessGmm2WaveProblem(gmm2Position, waveEndTokenIndexInExpert, gmm2ExpertState, gmm2AddrInfo, startBlockIdx,
                               gmmTileSequence);
        AdvanceGmm2WavePosition(gmm2Position, waveEndTokenIndexInExpert, gmm2ExpertState, allCoreCombineExpertIndex,
                                allCoreCombineExpertState);
    }
}

// Quantized Combine retains expert granularity: consume only experts completed by this wave; all AIVs handle the last nonempty expert.
template <TemplateMegaDispatchSendA8W8WaveTypeClass>
__aicore__ inline void MegaDispatchSendA8W8Wave<TemplateMegaDispatchSendA8W8WaveTypeFunc>::ProcessCombineExperts(
    uint32_t expertBegin, uint32_t expertEnd, ExpertLoopState &combineState, GMMAddrInfo &combineAddrInfo,
    const CombineBufferConfig &bufferConfig, uint32_t allCoreCombineExpertIndex,
    const ExpertLoopState &allCoreCombineExpertState)
{
    if constexpr (g_coreType == AIC) {
        return;
    }
    if (GetSubBlockIdx() == 0U) {
        if (allCoreCombineExpertIndex < expertBegin || allCoreCombineExpertIndex >= expertEnd) {
            return;
        }
        CombineBufferConfig activeBufferConfig =
            PrepareFinalWaveCombineBuffers<CombineQuantMode>(commonConfig_, bufferConfig, waveCombineScratch_);
        UpdateMoeExpertCombineGlobalBuffer(params_.workspaceInfo, combineAddrInfo, allCoreCombineExpertState);
        uint32_t rowSequence = 0U;
        RunWaveCombineStage<CombineQuantMode, true>(commonConfig_, waveCombineJob_, activeBufferConfig,
                                                    waveCombineScratch_, params_, combineAddrInfo,
                                                    allCoreCombineExpertState, allCoreCombineExpertIndex, rowSequence);
        DrainCombineRowBuffers(rowSequence, activeBufferConfig.rowBufferCount);
        return;
    }

    CombineBufferConfig activeBufferConfig = bufferConfig;
    uint32_t rowSequence = 0U;
    for (uint32_t expertIdx = expertBegin; expertIdx < expertEnd; ++expertIdx) {
        uint32_t expertTokenCount = GetExpertTokenCountFromWorkspace(params_.workspaceInfo.expertRevTokenNumsPtr,
                                                                     countWorkspace_, moeExpertPerRank_, expertIdx);
        UpdateExpertLoopState(combineState, expertIdx, expertTokenCount);
        if (expertTokenCount == 0U) {
            continue;
        }
        bool useAllAivCores = expertIdx == allCoreCombineExpertIndex;
        UpdateMoeExpertCombineGlobalBuffer(params_.workspaceInfo, combineAddrInfo, combineState);
        if (useAllAivCores) {
            activeBufferConfig =
                PrepareFinalWaveCombineBuffers<CombineQuantMode>(commonConfig_, bufferConfig, waveCombineScratch_);
            RunWaveCombineStage<CombineQuantMode, true>(commonConfig_, waveCombineJob_, activeBufferConfig,
                                                        waveCombineScratch_, params_, combineAddrInfo, combineState,
                                                        combineState.expertIdx, rowSequence);
        } else {
            RunWaveCombineStage<CombineQuantMode>(commonConfig_, waveCombineJob_, activeBufferConfig,
                                                  waveCombineScratch_, params_, combineAddrInfo, combineState,
                                                  combineState.expertIdx, rowSequence);
        }
    }
    DrainCombineRowBuffers(rowSequence, activeBufferConfig.rowBufferCount);
}

template <TemplateMegaDispatchSendA8W8WaveTypeClass>
__aicore__ inline uint32_t MegaDispatchSendA8W8Wave<TemplateMegaDispatchSendA8W8WaveTypeFunc>::FindAllCoreCombineExpert()
{
    if constexpr (g_coreType == AIV) {
        if (GetSubBlockIdx() == 0U) {
            WaitForMoeExpertTokenCountReady(params_.workspaceInfo.flagSendCntCalToUpdParamsPtr, countWorkspace_, 0U);
        }
        if constexpr (CombineQuantMode != COMBINE_NO_QUANT) {
            for (uint32_t expertEnd = moeExpertPerRank_; expertEnd > 0U; --expertEnd) {
                uint32_t expertIdx = expertEnd - 1U;
                uint64_t countOffset =
                    GetExpertCountWorkspaceOffset(countWorkspace_, moeExpertPerRank_, expertIdx, true);
                __gm__ int32_t *expertTokenCountAddr =
                    reinterpret_cast<__gm__ int32_t *>(params_.workspaceInfo.expertRevTokenNumsPtr) + countOffset;
                if (AscendC::ReadGmByPassDCache(expertTokenCountAddr) != 0) {
                    return expertIdx;
                }
            }
        }
    }

    return moeExpertPerRank_;
}

template <TemplateMegaDispatchSendA8W8WaveTypeClass>
__aicore__ inline ExpertTokenPosition MegaDispatchSendA8W8Wave<TemplateMegaDispatchSendA8W8WaveTypeFunc>::PrepareDispatchWave(
    const ExpertTokenPosition &waveBeginPosition, DispatchWaveState &state)
{
    ExpertTokenPosition waveEndPosition = state.hasPreparedWave ? state.preparedEnd : DispatchNextWave(state.position);
    if (waveEndPosition.expertIdx < moeExpertPerRank_) {
        state.preparedEnd = DispatchNextWave(state.position);
        state.hasPreparedWave = true;
    } else {
        state.hasPreparedWave = false;
    }
    if constexpr (CombineQuantMode == COMBINE_NO_QUANT) {
        AdvanceStartBlockIdxForSkippedGmm1(waveBeginPosition, waveEndPosition);
    }
    this->MaybePublishDispatchTaken(waveEndPosition.expertIdx >= commonConfig_.moeExpertPerRank);
    return waveEndPosition;
}

template <TemplateMegaDispatchSendA8W8WaveTypeClass>
__aicore__ inline void MegaDispatchSendA8W8Wave<TemplateMegaDispatchSendA8W8WaveTypeFunc>::ProcessGmm2AndCombineWave(
    const ExpertTokenPosition &waveEndPosition, Gmm2WaveState &state, const CombineBufferConfig &combineBufferConfig)
{
    ProcessGmm2Wave(state.position, waveEndPosition, state.expertState, state.addrInfo, startBlockIdx_,
                    gmmTileSequence_, state.allCoreCombineExpertIndex, state.allCoreCombineExpertState);
    UpdateGmmLoopCount(gmmLoopCount_, LoopCountIndex::GMM2, ++state.loopCount);
    if constexpr (CombineQuantMode != COMBINE_NO_QUANT) {
        ProcessCombineExperts(state.combineBeginExpertIndex, waveEndPosition.expertIdx, state.combineExpertState,
                              state.combineAddrInfo, combineBufferConfig, state.allCoreCombineExpertIndex,
                              state.allCoreCombineExpertState);
        state.combineBeginExpertIndex = waveEndPosition.expertIdx;
    }
}

template <TemplateMegaDispatchSendA8W8WaveTypeClass>
__aicore__ inline typename MegaDispatchSendA8W8Wave<TemplateMegaDispatchSendA8W8WaveTypeFunc>::CombineBufferConfig
MegaDispatchSendA8W8Wave<TemplateMegaDispatchSendA8W8WaveTypeFunc>::PrepareMoeExpertStages()
{
    const uint32_t gmm1SchedulerWidth =
        IsGmm1Interleaved ? commonConfig_.gmm1OutputDim : commonConfig_.gmm1OutputDim / ACTIVATION_N_HALF;
    gmm1TilesPerMGroup_ = Ops::Base::CeilDiv(gmm1SchedulerWidth, static_cast<uint32_t>(L1_TILE_N));
    gmm2TilesPerMGroup_ = Ops::Base::CeilDiv(commonConfig_.tokenHiddenDim, static_cast<uint32_t>(L1_TILE_N));

    // Record one phase entry for interleaved GMM1/GMM2; independent counters track wave completion rounds.
    exceptionDump_.UpdateStage(MegaDispatchSendImpl::Stage::MOE_GMM1_ACTIVATION);
    DispatchBuffInit();
    CombineBufferConfig combineBufferConfig{};
    if constexpr (CombineQuantMode != COMBINE_NO_QUANT) {
        combineBufferConfig = InitCombineBuffers();
    }
    PrepareMoeExpertTokenCountTable(commonConfig_, countWorkspace_, params_, tokenDispatchScratch_);
    return combineBufferConfig;
}

template <TemplateMegaDispatchSendA8W8WaveTypeClass>
__aicore__ inline void MegaDispatchSendA8W8Wave<TemplateMegaDispatchSendA8W8WaveTypeFunc>::ProcessGmm2WithWaveLag(
    const ExpertTokenPosition &waveEndPosition, ExpertTokenPosition &gmm2PendingWaveEnd, bool &hasPendingGmm2Wave,
    Gmm2WaveState &gmm2State, const CombineBufferConfig &combineBufferConfig, bool gmm2LagActive)
{
    if (gmm2LagActive) {
        if (hasPendingGmm2Wave) {
            ProcessGmm2AndCombineWave(gmm2PendingWaveEnd, gmm2State, combineBufferConfig);
        }
        gmm2PendingWaveEnd = waveEndPosition;
        hasPendingGmm2Wave = true;
    } else {
        ProcessGmm2AndCombineWave(waveEndPosition, gmm2State, combineBufferConfig);
    }
}

/*
 * Advance the A8W8 MoE pipeline by dynamic wave boundaries. AIV1 prepares W0/W1 at startup, then dispatches the next
 * wave while consuming a prepared wave, retaining one-wave lookahead. Plan each full [begin, end) range before using
 * DispatchTokenRange to move data and publish readiness; GMM1, Activation, GMM2 and Combine share its endpoint.
 */

template <TemplateMegaDispatchSendA8W8WaveTypeClass>
__aicore__ inline void MegaDispatchSendA8W8Wave<TemplateMegaDispatchSendA8W8WaveTypeFunc>::ProcessMoeExpertStages()
{
    CombineBufferConfig combineBufferConfig = PrepareMoeExpertStages();
    uint64_t gmm1Count = 0U;

    GMMAddrInfo gmm1AddrInfo{};
    ExpertLoopState gmm1ExpertState = CreateExpertLoopState(commonConfig_);
    Gmm2WaveState gmm2State{};
    gmm2State.expertState = CreateExpertLoopState(commonConfig_);
    gmm2State.combineExpertState = CreateExpertLoopState(commonConfig_);
    gmm2State.allCoreCombineExpertState = CreateExpertLoopState(commonConfig_);
    DispatchWaveState dispatchState{};
    int32_t vecSetSyncCom = 0;
    GmmRuntimeState gmm1RuntimeState{startBlockIdx_, vecSetSyncCom, gmm1PingPongIdx_};

    ExpertTokenPosition waveBeginPosition{};
    ExpertTokenPosition gmm1Position{};
    // Lagged GMM2 consumption target; initially zero, leaving GMM2 idle for the first round.
    // Shape gate: lagging removes AIC activation waits, with gains increasing with wave count, but adds one GMM2 wave
    // of pipeline tail. Small bs has few waves and a larger relative tail: measured bs2048 regressed by median 45us,
    // while bs8192 improved by 820us. Enable only above the per-rank token threshold; intermediate sizes were not measured.
    // Use a conservative midpoint threshold; validate intermediate shapes before extending support.
    const bool gmm2LagActive = commonConfig_.tokenNum >= GMM2_LAG_MIN_TOKEN_NUM;
    // Cache the previous wave boundary to lag all three roles by one wave.
    ExpertTokenPosition gmm2PendingWaveEnd{};
    bool hasPendingGmm2Wave = false;

    gmm2State.allCoreCombineExpertIndex = FindAllCoreCombineExpert();

    while (waveBeginPosition.expertIdx < moeExpertPerRank_) {
        const uint32_t waveStartBlockIndex = startBlockIdx_;
        ExpertTokenPosition waveEndPosition =
            ProcessGmm1Wave(gmm1Position, gmm1ExpertState, gmm1AddrInfo, gmm1RuntimeState);
        if constexpr (g_coreType == AIV) {
            if (GetSubBlockIdx() == 1U) {
                waveEndPosition = PrepareDispatchWave(waveBeginPosition, dispatchState);
            }
        }
        UpdateGmmLoopCount(gmmLoopCount_, LoopCountIndex::GMM1, ++gmm1Count);
        const uint32_t gmm1EndBlockIndex = startBlockIdx_;

        ProcessGmm2WithWaveLag(waveEndPosition, gmm2PendingWaveEnd, hasPendingGmm2Wave, gmm2State, combineBufferConfig,
                               gmm2LagActive);

        const bool hasNextWave = waveEndPosition.expertIdx < moeExpertPerRank_;
        const bool fixedRoleResonance =
            startBlockIdx_ == waveStartBlockIndex && gmm1EndBlockIndex != waveStartBlockIndex;
        if (hasNextWave && fixedRoleResonance) {
            startBlockIdx_ = gmm1EndBlockIndex;
        }

        waveBeginPosition = waveEndPosition;
    }

    // Drain the lagged pipeline: all three roles run final-wave GMM2/Combine, matching the lagged loop branch.
    if (hasPendingGmm2Wave) {
        ProcessGmm2AndCombineWave(gmm2PendingWaveEnd, gmm2State, combineBufferConfig);
    }

    if constexpr (!TopkWeightsPrefetch) {
        EndSync<IsGmm1Interleaved>(vecSetSyncCom, gmm1PingPongIdx_);
    }
    gmm1PingPongIdx_ = 0;
}

template <TemplateMegaDispatchSendA8W8WaveTypeClass>
__aicore__ inline void MegaDispatchSendA8W8Wave<TemplateMegaDispatchSendA8W8WaveTypeFunc>::Process()
{
    this->ProcessWave(*this);
}

#undef TemplateMegaDispatchSendA8W8WaveTypeClass
#undef TemplateMegaDispatchSendA8W8WaveTypeFunc

} // namespace MegaDispatchSendImpl
#endif
