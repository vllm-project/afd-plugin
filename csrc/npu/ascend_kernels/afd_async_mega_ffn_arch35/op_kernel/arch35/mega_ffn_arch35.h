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
 * Description: Implement the device-side AFD Mega execution pipeline.
 * Create: 2026-11-16
 * Note: MIT covers the adaptations; original CANN code retains its notice above.
 * History: 2026-11-30 distinguish MIT adaptations and normalize English comments.
 */

#ifndef MEGA_FUSED_MOE_ARCH35_H
#define MEGA_FUSED_MOE_ARCH35_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
// ### PATCH START: AFD merged source layout
#include "mc2_kernel_utils.h"
// ### PATCH END: AFD merged source layout

#include "kernel_operator_list_tensor_intf.h"
#include "common/mega_ffn_types.h"
#include "common/mega_ffn_workspace.h"
#include "common/mega_ffn_utils.h"
#include "common/mega_ffn_exception_dump_policy.h"
// ### PATCH START: AFD merged source layout
#include "blaze/epilogue/afd_async_mega_ffn_block_epilogue_activation_mx_quant.h"
// ### PATCH END: AFD merged source layout
#include "common/mega_ffn_split_protocol.h"
#include "stage/mega_ffn_token_quant.h"
#include "stage/mega_ffn_workspace_reset.h"
#include "stage/mega_ffn_token_dispatch.h"
#include "stage/mega_ffn_gmm1_activation.h"
#include "stage/mega_ffn_gmm2_combine.h"
#include "stage/mega_ffn_unpermute.h"
// ### PATCH START: AFD merged source layout
#include "quantize_functions.h"
// ### PATCH END: AFD merged source layout


namespace MegaFusedMoeImpl {

using namespace AscendC;

// Reserved: XType OutputType TopkWeightsType Weight1Type.
#define TemplateMegaFusedMoeTypeClass \
    typename XType, typename OutputType, typename TopkWeightsType, typename Weight1Type, int32_t QuantMode, \
        int32_t CombineQuantMode, bool TopkWeightsPrefetch, bool IsGmm1Interleaved
#define TemplateMegaFusedMoeTypeFunc \
    XType, OutputType, TopkWeightsType, Weight1Type, QuantMode, CombineQuantMode, TopkWeightsPrefetch, IsGmm1Interleaved

template <TemplateMegaFusedMoeTypeClass>
class MegaFusedMoe {
public:
    template <int32_t QM>
    struct QuantTraits {
        using OutType = fp8_e4m3fn_t;
    };
    template <>
    struct QuantTraits<E5M2_QUANT> {
        using OutType = fp8_e5m2_t;
    };
    template <>
    struct QuantTraits<E2M1_QUANT> {
        using OutType = fp4x2_e2m1_t;
    };
    using QuantOutType = typename QuantTraits<QuantMode>::OutType;
    using ActivationType =
        typename std::conditional<Std::IsSame<QuantOutType, fp4x2_e2m1_t>::value, uint8_t, QuantOutType>::type;
    using QuantScaleOutType = typename std::conditional<(QuantMode >= E5M2_QUANT), fp8_e8m0_t, float>::type;
    __aicore__ inline MegaFusedMoe(){};
    __aicore__ inline void Init(GM_ADDR context, GM_ADDR weight1, GM_ADDR weight2,
                                GM_ADDR weightScales1, GM_ADDR weightScales2, GM_ADDR expertTokenNumsOut,
                                GM_ADDR workspaceGM, MegaFusedMoeTilingData *tilingData, GM_ADDR tilingGM);

protected:
    __aicore__ inline void ResetSplitWorkspace()
    {
        if constexpr (g_coreType == AIV) {
            LocalTensor<int32_t> zeros(TPosition::VECCALC, 0U, DISPATCH_RESET_BATCH);
            Duplicate<int32_t>(zeros, 0, DISPATCH_RESET_BATCH);
            ResetSyncStatus<TopkWeightsPrefetch>(aivJob_, params_, DISPATCH_RESET_BATCH, zeros);
            if (GetSubBlockIdx() == 1U) {
                auto *progress = reinterpret_cast<__gm__ int32_t *>(params_.peermemInfo.rankSyncInWorldPtr + 48U * 1024U);
                // Invalidate this core's done tag before the existing launch barrier.
                WriteGmByPassDCache(progress + blockIdx_ * 16U, 0);
                WriteGmByPassDCache(progress + blockIdx_ * 16U + 1U, 0);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void MaybePublishDispatchTaken(bool finished)
    {
        if constexpr (g_coreType == AIV) {
            if (GetSubBlockIdx() == 1U && finished && !dispatchTaken_) {
                PipeBarrier<PIPE_ALL>();
                SplitDispatchTaken(params_, g_winRankAddr_, blockIdx_, blockNum_);
                dispatchTaken_ = true;
            }
        }
    }
    __aicore__ inline void PublishSourceCombineProgress(const ExpertTokenPosition &position)
    {
        if constexpr (g_coreType == AIV) {
            if (GetSubBlockIdx() == 1U) {
                uint32_t bytes = Ops::Base::CeilAlign(worldSize_ * moeExpertPerRank_ * uint32_t(sizeof(int32_t)), uint32_t(ALIGN_32));
                auto *prefix = reinterpret_cast<__gm__ int32_t *>(params_.workspaceInfo.cumsumInfoPtr + uint64_t(bytes) * blockIdx_);
                uint32_t completed = static_cast<uint32_t>(position.globalTokenIndex);
                if constexpr (CombineQuantMode != COMBINE_NO_QUANT) {
                    // A8W8 quant combine can defer an incomplete expert; conservatively
                    // report only complete experts for both variants.
                    if (position.tokenIndexInExpert != 0U) {
                        completed = position.expertIdx == 0U ? 0U : uint32_t(ReadGmByPassDCache(prefix + position.expertIdx * worldSize_ - 1U));
                    }
                }
                PipeBarrier<PIPE_ALL>(); // Drain this writer's result stores before advancing its prefix.
                SplitCombineProgress(params_, g_winRankAddr_, blockIdx_, blockNum_, completed, prefix);
            }
        }
    }
    bool dispatchTaken_ = false;
private:
    using UnpermuteBufferConfig = MegaFusedMoeUnpermuteBufferConfig;

    __aicore__ inline void InitEpilogueAndCommonConfig(MegaFusedMoeTilingData *tilingData);
    __aicore__ inline void InitInputPrepareConfigs();
    __aicore__ inline void InitSyncWorkspaceConfigs(int32_t dispatchFlagSlotsPerExpert,
                                                    int32_t activationFlagSlotsPerExpert);
    __aicore__ inline void InitGmmConfigs();

protected:
    __aicore__ inline void DispatchBuffInit();
    __aicore__ inline void RunGmm2CombineForExpert(ExpertLoopState &state, GMMAddrInfo &gmmAddrInfo,
                                                   uint32_t &startBlockIdx, uint32_t tokenStartIndexInExpert,
                                                   uint32_t sliceTokenCount,
                                                   WaveCombineBufferConfig &combineBufferConfig,
                                                   uint32_t &combineRowSequence, int32_t &gmmTileSequence,
                                                   bool isFinalCombine);
    template <bool WaitForTokenCountReady>
    __aicore__ inline void PrepareGmmExpertState(ExpertLoopState &state, uint32_t expertIdx);
    template <typename Derived>
    __aicore__ inline void ProcessWave(Derived &derived);

    __gm__ Mc2MoeContext *mc2Context_{nullptr};
    Params params_{};
    ExpertWeightTensorListAddrs moeWeightTensorListAddrs_{};
    MoeStageCommonConfig commonConfig_{};
    GmmExecutionConfig gmmExecutionConfig_{};
    BlockWorkspaceContext countWorkspace_{};
    MoeSyncWorkspaceLayout syncWorkspaceLayout_{};
    // Elements per reset batch, matching the clear region described by syncWorkspaceLayout_.
    int32_t resetBatchElementCount_ = 0;
    // Per-AIV task partition shared by quant/mask/reset/shared-prepare/unpermute input-preparation stages.
    AivJobContext aivJob_{};
    TokenDispatchConfig tokenDispatchConfig_;
    QuantProcessConfig quantProcessConfig_;
    QuantTokenBufferConfig quantTokenBufferConfig_;
    // Wave Combine logical task partition at block granularity; AIV1 gating is handled inside the function.
    AivJobContext waveCombineJob_{};
    TokenUnpermuteConfig tokenUnpermuteConfig_;

    uint32_t k_ = 0;
    uint32_t rankId_ = 0;
    uint32_t worldSize_ = 0;
    uint32_t blockNum_ = GetBlockNum();
    uint32_t blockAivNum_ = GetBlockNum() * 2;
    uint32_t blockIdx_ = GetBlockIdx() / GetTaskRation();
    uint32_t aivCoreIdx_ = GetBlockIdx();
    uint16_t gmm1PingPongIdx_ = 0;
    // Each AIC/AIV pair reuses gmmToEpilogueFlag; its sequence increases across related GMM stages within a launch.
    int32_t gmmTileSequence_ = 0;
    // MoE GMM1/GMM2 share the core-partition cursor; A8W8 shared-expert GMM2 continues using it.
    uint32_t startBlockIdx_ = 0;
    // Shared-expert members retained from the main implementation.
    uint32_t sharedExpertNum_ = 0;
    uint32_t moeExpertPerRank_ = 0;
    uint32_t mGroupsPerWave_ = 1U;

    static constexpr uint32_t A_ELEMS_PER_BYTE = PackedElementTraits<QuantOutType>::ELEMENTS_PER_BYTE;
    static constexpr uint32_t B_ELEMS_PER_BYTE = PackedElementTraits<Weight1Type>::ELEMENTS_PER_BYTE;
    // ENABLE_A8W4: FP8 activations + FP4 weights; GMM1 uses the A8W4 prologue (W4-to-W8 conversion + MMAD).
    static constexpr bool ENABLE_A8W4 =
        Std::IsSame<Weight1Type, fp4x2_e2m1_t>::value && Std::IsSame<QuantOutType, fp8_e4m3fn_t>::value;
    // ENABLE_A4W4: FP4 activations + FP4 weights; GMM2 reuses the A8W4 prologue.
    // In A4W4 mode, GMM1 uses generic A4W4 and GMM2 uses A8W4 to avoid excessive error from two A4W4 stages.
    static constexpr bool ENABLE_A4W4 =
        Std::IsSame<Weight1Type, fp4x2_e2m1_t>::value && Std::IsSame<QuantOutType, fp4x2_e2m1_t>::value;
    static constexpr bool ENABLE_A8W8 = (QuantMode == E4M3_QUANT && Std::IsSame<Weight1Type, fp8_e4m3fn_t>::value) ||
                                        (QuantMode == E5M2_QUANT && Std::IsSame<Weight1Type, fp8_e5m2_t>::value);
    static constexpr uint32_t GMM1_TILE_M = L1_TILE_M_256;
    static constexpr uint32_t EPILOGUE_TILE_M = TopkWeightsPrefetch ? L1_TILE_M_128 : L1_TILE_M_256;
    QuantProcessScratch<ActivationType> quantScratch_;
    LocalTensor<int32_t> resetTensor_;

    // When GMM2 uses A8W4 and QuantMode is A4W4 (E2M1), promote ActivationQuant output to fp8_e4m3fn_t.
    // Promotion is also needed when Weight2 is not FP4 but QuantMode==E2M1 in generic GMM2;
    // otherwise A=QuantOutType(FP4) and B=Weight1Type(FP8) have incompatible types.
    using ActivationQuantOutType =
        typename std::conditional<(QuantMode == E2M1_QUANT), fp8_e4m3fn_t, QuantOutType>::type;

    // ActivationQuant output density: two elements/byte for FP4, one element/byte for FP8.
    static constexpr uint32_t C_ELEMS_PER_BYTE = PackedElementTraits<ActivationQuantOutType>::ELEMENTS_PER_BYTE;

    using BlockEpilogue = BlockEpilogueActivationMxQuant<ActivationQuantOutType, bfloat16_t, EPILOGUE_TILE_M, L1_TILE_N,
                                                         TopkWeightsPrefetch, IsGmm1Interleaved>;
    using SharedBlockEpilogue = BlockEpilogueActivationMxQuant<ActivationQuantOutType, bfloat16_t, L1_TILE_M_256,
                                                               L1_TILE_N, false, IsGmm1Interleaved>;
    BlockEpilogue epilogueOp_;
    SharedBlockEpilogue sharedEpilogueOp_;
    TokenDispatchScratch<ActivationType> tokenDispatchScratch_;
    WaveCombineScratch waveCombineScratch_;
    TokenUnpermuteScratch tokenUnpermuteScratch_;
    MegaFusedMoeImpl::ExceptionDumpEngine exceptionDump_;
    __gm__ MegaFusedMoeImpl::GmmLoopCount *gmmLoopCount_{nullptr};
};

template <TemplateMegaFusedMoeTypeClass>
__aicore__ inline void MegaFusedMoe<TemplateMegaFusedMoeTypeFunc>::InitInputPrepareConfigs()
{
    aivJob_ = {.jobIndex = aivCoreIdx_, .totalJobs = blockAivNum_};
    quantProcessConfig_ =
        CreateQuantProcessConfig<ActivationType, QuantScaleOutType, TopkWeightsPrefetch, A_ELEMS_PER_BYTE>(k_, params_);
}

template <TemplateMegaFusedMoeTypeClass>
__aicore__ inline void MegaFusedMoe<TemplateMegaFusedMoeTypeFunc>::InitSyncWorkspaceConfigs(int32_t dispatchFlagSlotsPerExpert,
                                                                                  int32_t activationFlagSlotsPerExpert)
{
    countWorkspace_ = {.blockIdx = blockIdx_, .blockNum = params_.tilingData->aicNum};
    syncWorkspaceLayout_ = {.dispatchFlagSlotCountPerExpert = dispatchFlagSlotsPerExpert,
                            .activationFlagSlotCountPerExpert = activationFlagSlotsPerExpert,
                            .gmm1TileStatusCountPerExpert = params_.tilingData->maxTilesPerExpert};
}

template <TemplateMegaFusedMoeTypeClass>
__aicore__ inline void MegaFusedMoe<TemplateMegaFusedMoeTypeFunc>::InitGmmConfigs()
{
    gmmExecutionConfig_ = {.blockJob = {.jobIndex = blockIdx_, .totalJobs = blockNum_},
                           .groupedMatmulMode = params_.tilingData->groupedMatmulMode,
                           .isPerExpertWeightTensor = params_.tilingData->isPerExpertWeightTensor};
    waveCombineJob_ = {.jobIndex = blockIdx_, .totalJobs = blockNum_};
}



template <TemplateMegaFusedMoeTypeClass>
__aicore__ inline void MegaFusedMoe<TemplateMegaFusedMoeTypeFunc>::InitEpilogueAndCommonConfig(MegaFusedMoeTilingData *tilingData)
{
    epilogueOp_.Init({.yGmAddr = params_.workspaceInfo.activationQuantDataPtr,
                      .yScaleGmAddr = params_.workspaceInfo.activationQuantScalePtr,
                      .clampLimit = tilingData->clampLimit,
                      .actMode = tilingData->actMode,
                      .actSubMode = tilingData->actSubMode,
                      .activationAlpha = tilingData->activationAlpha,
                      .activationBeta = tilingData->activationBeta});
    commonConfig_ = {.rankId = rankId_,
                     .worldSize = worldSize_,
                     .moeExpertPerRank = moeExpertPerRank_,
                     .sharedExpertNum = sharedExpertNum_,
                     .tokenNum = tilingData->bs,
                     .topK = tilingData->topK,
                     .tokenHiddenDim = k_,
                     .gmm1OutputDim = tilingData->hiddenDim};
}

// ========================
// Init: initialization and offset calculation.
// ========================
template <TemplateMegaFusedMoeTypeClass>
__aicore__ inline void MegaFusedMoe<TemplateMegaFusedMoeTypeFunc>::Init(GM_ADDR context, GM_ADDR weight1, GM_ADDR weight2,
                                GM_ADDR weightScales1, GM_ADDR weightScales2, GM_ADDR expertTokenNumsOut,
                                GM_ADDR workspaceGM, MegaFusedMoeTilingData *tilingData, GM_ADDR tilingGM)
{
    k_ = tilingData->h;
    worldSize_ = tilingData->epWorldSize;
    moeExpertPerRank_ = tilingData->moeExpertPerRank;
    sharedExpertNum_ = tilingData->sharedExpertNum;
    mGroupsPerWave_ = tilingData->mGroupsPerWave;
    gmm1PingPongIdx_ = 0;
    gmmTileSequence_ = 0;
    startBlockIdx_ = 0;
    mc2Context_ = reinterpret_cast<__gm__ Mc2MoeContext *>(context);
    rankId_ = mc2Context_->epRankId;
    tilingData->splitRank = rankId_;
    GM_ADDR dumpBase = reinterpret_cast<GM_ADDR>(mc2Context_->epHcclBuffer_[rankId_]);
    for (int i = 0; i < worldSize_; i++) {
        // g_winRankAddr_ starts 60KB into the window; the first 60KB holds exception dumps.
        g_winRankAddr_[i] = reinterpret_cast<GM_ADDR>(mc2Context_->epHcclBuffer_[i]) + EXCEPTION_DUMP_REGION_SIZE;
    }
    moeWeightTensorListAddrs_ = {
        .weight1 = weight1, .weightScales1 = weightScales1, .weight2 = weight2, .weightScales2 = weightScales2};
    moeWeightTensorListAddrs_.localExperts = moeExpertPerRank_;
    params_.expertTokenNumsOutGmAddr = expertTokenNumsOut;
    {
        WorkspaceLayout workspaceLayout(tilingData);
        params_.workspaceInfo.Bind(workspaceGM, workspaceLayout);
    }
    params_.peermemInfo = PeermemInfo(g_winRankAddr_[rankId_], tilingData, A_ELEMS_PER_BYTE);
    params_.tilingData = tilingData;
    InitEpilogueAndCommonConfig(tilingData);
    const int64_t maxOutput = static_cast<int64_t>(tilingData->maxOutputSize);
    const int64_t tileM = static_cast<int64_t>(GMM1_TILE_M);
    int32_t dispatchFlagSlotsPerExpert = static_cast<int32_t>(Ops::Base::CeilDiv(maxOutput, tileM)) * INT_CACHELINE;
    int32_t activationFlagSlotsPerExpert =
        static_cast<int32_t>(Ops::Base::CeilDiv(maxOutput, static_cast<int64_t>(L1_TILE_M_256))) * INT_CACHELINE;
    InitInputPrepareConfigs();
    tokenDispatchConfig_ = CreateTokenDispatchConfig(params_, quantProcessConfig_);
    InitSyncWorkspaceConfigs(dispatchFlagSlotsPerExpert, activationFlagSlotsPerExpert);
    InitGmmConfigs();

    gmmLoopCount_ =
        MegaFusedMoeImpl::RegisterMegaFfnExceptionDump(exceptionDump_, dumpBase, tilingGM, tilingData, params_.peermemInfo,
                                                  reinterpret_cast<GM_ADDR>(&mc2Context_->epRankId));
}

// UB/GM views used by Token Dispatch in the generic template.
template <TemplateMegaFusedMoeTypeClass>
__aicore__ inline void MegaFusedMoe<TemplateMegaFusedMoeTypeFunc>::DispatchBuffInit()
{
    const TokenDispatchConfig &context = tokenDispatchConfig_;
    TokenDispatchScratch<ActivationType> &scratch = tokenDispatchScratch_;
    scratch.expertRevNumsGlobalTensor.SetGlobalBuffer(
        reinterpret_cast<__gm__ int32_t *>(params_.workspaceInfo.expertRevTokenNumsPtr));
    if constexpr (g_coreType == AIC) {
        return;
    }
    if (GetSubBlockIdx() != 1U) {
        return;
    }

    const MegaFusedMoeDispatchBufferConfig &bufferConfig = context.bufferConfig;
    scratch.revTokenElemCnt = commonConfig_.tokenHiddenDim / A_ELEMS_PER_BYTE;
    scratch.revScaleElemCnt = Ops::Base::CeilDiv(static_cast<int64_t>(commonConfig_.tokenHiddenDim),
                                                 static_cast<int64_t>(MXFP_DIVISOR_SIZE)) *
                              MXFP_MULTI_BASE_SIZE;
    uint32_t cumsumInfoTensorSize = Ops::Base::CeilAlign(
        static_cast<int64_t>(commonConfig_.worldSize * commonConfig_.moeExpertPerRank * sizeof(int32_t)),
        static_cast<int64_t>(ALIGN_32));
    scratch.cumsumInfoGlobalTensor.SetGlobalBuffer(
        reinterpret_cast<__gm__ int32_t *>(params_.workspaceInfo.cumsumInfoPtr +
            static_cast<uint64_t>(cumsumInfoTensorSize) * countWorkspace_.blockIdx));

    // Lay out addresses in order. The tensor stores prefix sums of all [expert][source rank] counts.
    // Tensor size: worldSize_ * moeExpertPerRank_ * sizeof(int32_t), rounded up to 32 bytes.
    uint32_t cumsumInfoTensorAddr = 0U;
    scratch.cumsumInfoTensor =
        LocalTensor<int32_t>(TPosition::VECCALC, cumsumInfoTensorAddr, cumsumInfoTensorSize / sizeof(int32_t));
    // Compact routes eliminate mask scanning; retain only one receive-index batch.
    // Tensor purpose: receive the current batch of compact topkIndex values.
    uint32_t validTopkIndexTensorAddr = cumsumInfoTensorAddr + cumsumInfoTensorSize;
    uint32_t validTopkIndexTensorSize = Ops::Base::CeilAlign(
        static_cast<int64_t>(bufferConfig.routeItemsPerBatch * sizeof(int32_t)), static_cast<int64_t>(ALIGN_32));
    scratch.validTopkIndexTensor =
        LocalTensor<int32_t>(TPosition::VECCALC, validTopkIndexTensorAddr, validTopkIndexTensorSize / sizeof(int32_t));
    // Follow the route-batch tensor with the copyTmp ring and then the 32B metaInfo ring.
    // Tensor purpose: dynamic dispatch ring in DispatchExpertTokens, using
    // EVENT_ID0 through EVENT_ID(bufferCount-1) for software pipelining.
    // Store only the base address; GetDispatchCopyBuffer constructs slot views in the hot path.
    // Tensor size: bufferConfig.bufferCount blocks (2-6 selected by the adaptive UB budget),
    // each containing tokenDispatchConfig_.quantTokenScaleAlignBytes.
    // This equals Init's Align256(token) + Align32(scale) + optional Align32(weight), matching host
    // CalcDispatchBufferConfig's copyBufferBytes, so every contiguous ring slot remains 32B aligned.
    scratch.copyTmpBaseAddr = validTopkIndexTensorAddr + validTopkIndexTensorSize;
    uint32_t copyTmpTotalSize = static_cast<uint32_t>(bufferConfig.bufferCount) * context.quantTokenScaleAlignBytes;
    uint32_t expertTokenNumsOutTensorAddr = scratch.copyTmpBaseAddr + copyTmpTotalSize;
    uint32_t expertTokenNumsOutTensorSize = Ops::Base::CeilAlign(
        static_cast<int64_t>(commonConfig_.moeExpertPerRank * sizeof(int32_t)), static_cast<int64_t>(ALIGN_32));
    scratch.expertTokenNumsOutTensor = LocalTensor<int32_t>(TPosition::VECCALC, expertTokenNumsOutTensorAddr,
                                                            expertTokenNumsOutTensorSize / sizeof(int32_t));
    // Tensor purpose: CopyTokensAndMetaForDispatch metadata ring, written immediately to GM per token.
    // Tensor size: bufferCount * 32B, corresponding one-to-one with copyTmp slots and event IDs.
    uint32_t metaInfoTensorAddr = expertTokenNumsOutTensorAddr + expertTokenNumsOutTensorSize;
    uint32_t metaInfoTensorSize = static_cast<uint32_t>(bufferConfig.bufferCount) * INT32_PER_256B * sizeof(int32_t);
    scratch.metaInfoTensor =
        LocalTensor<int32_t>(TPosition::VECCALC, metaInfoTensorAddr, metaInfoTensorSize / sizeof(int32_t));
}



// ======================================================================================
// InitQuantScratchTensors lays out quantization scratch (mxTemp, double-buffered xOut and xIn).
// Shared preparation reuses both xOut buffers; return the first free address after quantization storage.
// ======================================================================================


// ======================================================================================
// SendAndQuantBuffInit allocates buffers for per-core mask/reset/quant/shared-preparation stages.
// Shared preparation reuses the quantized output buffers; reset is capped at DISPATCH_RESET_BATCH.
// ======================================================================================


// Construct generic-template Unpermute UB views and return the configuration for this AIV.










// The W4 base class owns A8W4/A4W4 expert GMM2/Combine; derived templates supply only the current expert slice.
// Unquantized AIV1 calls the shared CombineTokenRange per tile inside the GMM2 scheduler.
template <TemplateMegaFusedMoeTypeClass>
__aicore__ inline void MegaFusedMoe<TemplateMegaFusedMoeTypeFunc>::RunGmm2CombineForExpert(
    ExpertLoopState &state, GMMAddrInfo &gmmAddrInfo, uint32_t &startBlockIdx, uint32_t tokenStartIndexInExpert,
    uint32_t sliceTokenCount, WaveCombineBufferConfig &combineBufferConfig, uint32_t &combineRowSequence,
    int32_t &gmmTileSequence, bool isFinalCombine)
{
    uint32_t expertTokenCount = static_cast<uint32_t>(Get<M_VALUE>(state.problemShape));
    uint32_t gmm2NTileCount = Ops::Base::CeilDiv(commonConfig_.tokenHiddenDim, static_cast<uint32_t>(L1_TILE_N));
    uint32_t problemTileCount = GetMGroupCountForRows(sliceTokenCount, GMM1_TILE_M) * gmm2NTileCount;
    if (!HandleWaveProblemWithoutWork(problemTileCount, gmmExecutionConfig_.blockJob, startBlockIdx)) {
        UpdateMoeExpertGmm2GlobalBuffer<Weight1Type, ActivationQuantOutType, QuantScaleOutType>(
            gmmExecutionConfig_, syncWorkspaceLayout_, params_.workspaceInfo, moeWeightTensorListAddrs_, gmmAddrInfo,
            state, tokenStartIndexInExpert);
        if constexpr (CombineQuantMode == COMBINE_NO_QUANT) {
            // Unquantized Combine consumes paired GMM2 tiles, requiring an independent completion flag for each AIC.
            gmmAddrInfo.gmmToEpilogueFlag =
                reinterpret_cast<__gm__ int32_t *>(params_.workspaceInfo.flagGmmToEpiloguePtr) +
                static_cast<uint64_t>(gmmExecutionConfig_.blockJob.jobIndex) * INT_CACHELINE;
        }
        ProblemShape sliceProblemShape = state.problemShape;
        Get<M_VALUE>(sliceProblemShape) = sliceTokenCount;
        int32_t *gmm2TileSequence = nullptr;
        if constexpr (CombineQuantMode == COMBINE_NO_QUANT) {
            gmm2TileSequence = &gmmTileSequence;
        }
        RunGmm2A8W4<ActivationQuantOutType, Weight1Type, bfloat16_t, QuantScaleOutType, QuantScaleOutType, GMM1_TILE_M,
                    TopkWeightsPrefetch, false, false, true, CombineQuantMode == COMBINE_NO_QUANT>(
            sliceProblemShape, gmmAddrInfo, startBlockIdx, gmmExecutionConfig_.blockJob, expertTokenCount,
            tokenStartIndexInExpert, &params_, gmm2TileSequence);
    }

    if constexpr (CombineQuantMode == COMBINE_NO_QUANT) {
        // AIV1 already consumed this slice inside GMM2 above; no external scheduler rebuild is needed.
        return;
    }

    // Quantized Combine preserves W4 behavior: an expert spanning waves is consumed only after its final slice completes.
    if (tokenStartIndexInExpert + sliceTokenCount < expertTokenCount) {
        return;
    }

    NotifyWaveGmm2Ready(waveCombineJob_, params_, state.expertIdx);
    UpdateMoeExpertCombineGlobalBuffer(params_.workspaceInfo, gmmAddrInfo, state);
    if (isFinalCombine) {
        if constexpr (g_coreType == AIV) {
            if (GetSubBlockIdx() == 0U) {
                // Final-round AIV0 may reuse this UB area through MTE2 only after the W4 prologue finishes.
                SyncFuncStatic<HardEvent::MTE3_MTE2, SYNC_EVENT_ID0>();
            }
        }
        combineBufferConfig =
            PrepareFinalWaveCombineBuffers<CombineQuantMode>(commonConfig_, combineBufferConfig, waveCombineScratch_);
        RunWaveCombineStage<CombineQuantMode, true>(commonConfig_, waveCombineJob_, combineBufferConfig,
                                                    waveCombineScratch_, params_, gmmAddrInfo, state, state.expertIdx,
                                                    combineRowSequence);
        return;
    }
    RunWaveCombineStage<CombineQuantMode>(commonConfig_, waveCombineJob_, combineBufferConfig, waveCombineScratch_,
                                          params_, gmmAddrInfo, state, state.expertIdx, combineRowSequence);
}

// Read token counts from workspace and prepare GMM expert state; GMM1 may first wait for count readiness.
template <TemplateMegaFusedMoeTypeClass>
template <bool WaitForTokenCountReady>
__aicore__ inline void MegaFusedMoe<TemplateMegaFusedMoeTypeFunc>::PrepareGmmExpertState(ExpertLoopState &state,
                                                                               uint32_t expertIdx)
{
    if constexpr (WaitForTokenCountReady) {
        if (GetSubBlockIdx() == 0U && !state.expertCountTableReady) {
            moeWeightTensorListAddrs_.layerIndex = WaitForMoeExpertTokenCountReady(
                params_.workspaceInfo.flagSendCntCalToUpdParamsPtr, countWorkspace_, 0U);
            state.expertCountTableReady = true;
        }
    }
    uint32_t expertTokenCount = GetExpertTokenCountFromWorkspace(
        params_.workspaceInfo.expertRevTokenNumsPtr, countWorkspace_, commonConfig_.moeExpertPerRank, expertIdx);
    UpdateExpertLoopState(state, expertIdx, expertTokenCount);
}



/*
 * All MTE Wave paths share stage boundaries; derived classes own only MoE expert-wave orchestration.
 */
template <TemplateMegaFusedMoeTypeClass>
template <typename Derived>
__aicore__ inline void MegaFusedMoe<TemplateMegaFusedMoeTypeFunc>::ProcessWave(Derived &derived)
{
    int64_t originalOverflow = GetCtrlSpr<OVERFLOW_MODE_CTRL, OVERFLOW_MODE_CTRL>();
    SetCtrlSpr<OVERFLOW_MODE_CTRL, OVERFLOW_MODE_CTRL>(0);
    auto *td = params_.tilingData;
    auto &window = params_.peermemInfo;
    auto *claims = reinterpret_cast<__gm__ int32_t *>(window.rankSyncInWorldPtr + window.mte.ffnEnd);
    uint32_t dpCount = td->splitAttentionRanks / td->splitDpSize;
    if constexpr (g_coreType == AIV) {
        ResetSplitWorkspace();
        if (aivCoreIdx_ == 0U) {
            SplitClaimNextDp(window.rankSyncInWorldPtr, claims, dpCount, td->splitDpSize);
        }
        PipeBarrier<PIPE_ALL>();
    }
    SyncAll<false>();
    // A single stream owns the window: the DP before the new cursor is this call's claim.
    uint32_t next = ReadGmByPassDCache(claims);
    // ### PATCH START: uniform exit for unclaimed FFN launches
    // The existing mixed-core barrier keeps the terminal branch uniform.
    if (next == dpCount) {
        SetCtrlSpr<OVERFLOW_MODE_CTRL, OVERFLOW_MODE_CTRL>(originalOverflow);
        return;
    }
    // ### PATCH END: uniform exit for unclaimed FFN launches
    uint32_t dp = next == 0 ? dpCount - 1 : next - 1;
    td->splitDpStart = dp * td->splitDpSize;
    td->splitSequence = ReadGmByPassDCache(claims + 1 + dp);
    derived.ProcessMoeExpertStages();
    MaybePublishDispatchTaken(true); // Includes the all-empty / trailing-empty expert case.
    if constexpr (g_coreType == AIV) {
        ExportCompactExpertTokenCounts(commonConfig_, countWorkspace_, params_, tokenDispatchScratch_);
        PipeBarrier<PIPE_ALL>();
        SyncAll<true>();
        if (aivCoreIdx_ == 0U) {
            for (uint32_t member = 0; member < params_.tilingData->splitDpSize; ++member) {
                // All input readers have drained. Reaffirm TAKEN because the
                // nonblocking early fan-in may miss its last writer.
                SplitPublish(params_, g_winRankAddr_, td->splitDpStart + member, SPLIT_TAKEN);
                SplitPublish(params_, g_winRankAddr_, td->splitDpStart + member, SPLIT_READY);
            }
            // Empty routes skip the payload path's output-slot wait. Bound
            // their READY/CONSUMED skew after publishing READY to all sources.
            for (uint32_t member = 0; member < params_.tilingData->splitDpSize; ++member) {
                SplitWaitOutputSlot(params_, td->splitDpStart + member);
            }
        }
    }
    SetCtrlSpr<OVERFLOW_MODE_CTRL, OVERFLOW_MODE_CTRL>(originalOverflow);
}



} // namespace MegaFusedMoeImpl
#undef TemplateMegaFusedMoeTypeClass
#undef TemplateMegaFusedMoeTypeFunc
#endif
