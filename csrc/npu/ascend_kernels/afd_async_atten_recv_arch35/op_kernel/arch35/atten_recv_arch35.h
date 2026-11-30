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

#ifndef MEGA_COMBINE_RECV_ARCH35_H
#define MEGA_COMBINE_RECV_ARCH35_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
// ### PATCH START: AFD merged source layout
#include "mc2_kernel_utils.h"
// ### PATCH END: AFD merged source layout

#include "kernel_operator_list_tensor_intf.h"
#include "common/atten_recv_types.h"
#include "common/atten_recv_workspace.h"
#include "common/atten_recv_utils.h"
#include "common/atten_recv_exception_dump_policy.h"
// ### PATCH START: AFD merged source layout
#include "blaze/epilogue/afd_async_atten_recv_block_epilogue_activation_mx_quant.h"
// ### PATCH END: AFD merged source layout
#include "common/atten_recv_split_protocol.h"
#include "stage/atten_recv_token_quant.h"
#include "stage/atten_recv_workspace_reset.h"
#include "stage/atten_recv_token_dispatch.h"
#include "stage/atten_recv_gmm1_activation.h"
#include "stage/atten_recv_gmm2_combine.h"
#include "stage/atten_recv_unpermute.h"
// ### PATCH START: AFD merged source layout
#include "quantize_functions.h"
// ### PATCH END: AFD merged source layout


namespace MegaCombineRecvImpl {

using namespace AscendC;

// Reserved: XType OutputType TopkWeightsType Weight1Type.
#define TemplateMegaCombineRecvTypeClass \
    typename XType, typename OutputType, typename TopkWeightsType, typename Weight1Type, int32_t QuantMode, \
        int32_t CombineQuantMode, bool TopkWeightsPrefetch, bool IsGmm1Interleaved
#define TemplateMegaCombineRecvTypeFunc \
    XType, OutputType, TopkWeightsType, Weight1Type, QuantMode, CombineQuantMode, TopkWeightsPrefetch, IsGmm1Interleaved

template <TemplateMegaCombineRecvTypeClass>
class MegaCombineRecv {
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
    __aicore__ inline MegaCombineRecv(){};
    __aicore__ inline void Init(GM_ADDR context, GM_ADDR topkIds, GM_ADDR topkWeights,
                                GM_ADDR sharedWeight1, GM_ADDR sharedWeight2,
                                GM_ADDR sharedWeightScales1, GM_ADDR sharedWeightScales2, GM_ADDR yOut,
                                GM_ADDR workspaceGM, MegaCombineRecvTilingData *tilingData, GM_ADDR tilingGM);

    __aicore__ inline void ProcessSplit(GM_ADDR snapshotData = nullptr, GM_ADDR snapshotScale = nullptr);
protected:
    __aicore__ inline void ResetSplitWorkspace()
    {
        if constexpr (g_coreType == AIV) {
            LocalTensor<int32_t> zeros(TPosition::VECCALC, 0U, DISPATCH_RESET_BATCH);
            Duplicate<int32_t>(zeros, 0, DISPATCH_RESET_BATCH);
            ResetSyncStatus<TopkWeightsPrefetch>(aivJob_, params_, DISPATCH_RESET_BATCH, zeros);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    using UnpermuteBufferConfig = MegaCombineRecvUnpermuteBufferConfig;

    __aicore__ inline void InitEpilogueAndCommonConfig(MegaCombineRecvTilingData *tilingData);
    __aicore__ inline void InitInputPrepareConfigs();
    __aicore__ inline void InitSyncWorkspaceConfigs(int32_t dispatchFlagSlotsPerExpert,
                                                    int32_t activationFlagSlotsPerExpert);
    __aicore__ inline void InitGmmConfigs();
    __aicore__ inline void InitTokenUnpermuteConfig();

protected:
    __aicore__ inline void InitQuantTokenBufferConfig();
    __aicore__ inline UnpermuteBufferConfig InitTokenUnpermuteBuffers();
    __aicore__ inline void RunSharedExpertGmm1Activation(const GMMAddrInfo &gmmAddrInfo,
                                                         const ProblemShape &problemShape,
                                                         const GmmExecutionConfig &gmmConfig,
                                                         GmmRuntimeState &runtimeState, uint32_t sharedExpertIdx);
    __aicore__ inline void RunSharedExpertGmm2(const GMMAddrInfo &gmmAddrInfo, const ProblemShape &problemShape,
                                               uint32_t &startBlockIdx);
    __aicore__ inline void ProcessSharedExpertGmm1();
    __aicore__ inline void ProcessSharedExpertGmm2();

    __gm__ Mc2MoeContext *mc2Context_{nullptr};
    Params params_{};
    ExpertWeightTensorListAddrs sharedWeightTensorListAddrs_{};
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
    MegaCombineRecvImpl::ExceptionDumpEngine exceptionDump_;
    __gm__ MegaCombineRecvImpl::GmmLoopCount *gmmLoopCount_{nullptr};
};

template <TemplateMegaCombineRecvTypeClass>
__aicore__ inline void MegaCombineRecv<TemplateMegaCombineRecvTypeFunc>::InitInputPrepareConfigs()
{
    aivJob_ = {.jobIndex = aivCoreIdx_, .totalJobs = blockAivNum_};
    quantProcessConfig_ =
        CreateQuantProcessConfig<ActivationType, QuantScaleOutType, TopkWeightsPrefetch, A_ELEMS_PER_BYTE>(k_, params_);
}

template <TemplateMegaCombineRecvTypeClass>
__aicore__ inline void MegaCombineRecv<TemplateMegaCombineRecvTypeFunc>::InitSyncWorkspaceConfigs(int32_t dispatchFlagSlotsPerExpert,
                                                                                  int32_t activationFlagSlotsPerExpert)
{
    countWorkspace_ = {.blockIdx = blockIdx_, .blockNum = params_.tilingData->aicNum};
    syncWorkspaceLayout_ = {.dispatchFlagSlotCountPerExpert = dispatchFlagSlotsPerExpert,
                            .activationFlagSlotCountPerExpert = activationFlagSlotsPerExpert,
                            .gmm1TileStatusCountPerExpert = params_.tilingData->maxTilesPerExpert};
}

template <TemplateMegaCombineRecvTypeClass>
__aicore__ inline void MegaCombineRecv<TemplateMegaCombineRecvTypeFunc>::InitGmmConfigs()
{
    gmmExecutionConfig_ = {.blockJob = {.jobIndex = blockIdx_, .totalJobs = blockNum_},
                           .groupedMatmulMode = params_.tilingData->groupedMatmulMode,
                           .isPerExpertWeightTensor = params_.tilingData->isPerExpertWeightTensor};
    waveCombineJob_ = {.jobIndex = blockIdx_, .totalJobs = blockNum_};
}

template <TemplateMegaCombineRecvTypeClass>
__aicore__ inline void MegaCombineRecv<TemplateMegaCombineRecvTypeFunc>::InitTokenUnpermuteConfig()
{
    tokenUnpermuteConfig_ = {.job = {.jobIndex = aivCoreIdx_, .totalJobs = blockAivNum_},
                             .quantTokenSizeBytes = quantTokenBufferConfig_.quantTokenSizeBytes,
                             .fullTokenChunkJobCount = params_.tilingData->unpermuteFullTokenChunkCoreCount,
                             .fullTokenChunkConfig = params_.tilingData->unpermuteConfigForFullTokenChunk,
                             .tailTokenChunkConfig = params_.tilingData->unpermuteConfigForTailTokenChunk};
}

template <TemplateMegaCombineRecvTypeClass>
__aicore__ inline void MegaCombineRecv<TemplateMegaCombineRecvTypeFunc>::InitEpilogueAndCommonConfig(MegaCombineRecvTilingData *tilingData)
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
template <TemplateMegaCombineRecvTypeClass>
__aicore__ inline void MegaCombineRecv<TemplateMegaCombineRecvTypeFunc>::Init(GM_ADDR context, GM_ADDR topkIds, GM_ADDR topkWeights,
                                GM_ADDR sharedWeight1, GM_ADDR sharedWeight2,
                                GM_ADDR sharedWeightScales1, GM_ADDR sharedWeightScales2, GM_ADDR yOut,
                                GM_ADDR workspaceGM, MegaCombineRecvTilingData *tilingData, GM_ADDR tilingGM)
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
    params_.expertIdxGmAddr = topkIds;
    if (sharedExpertNum_ > 0U) {
        sharedWeightTensorListAddrs_ = {.weight1 = sharedWeight1,
                                        .weightScales1 = sharedWeightScales1,
                                        .weight2 = sharedWeight2,
                                        .weightScales2 = sharedWeightScales2};
    }
    params_.y2GmAddr = yOut;
    params_.probsGmAddr = topkWeights;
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
    InitQuantTokenBufferConfig();
    InitTokenUnpermuteConfig();

    gmmLoopCount_ =
        MegaCombineRecvImpl::RegisterAttenRecvExceptionDump(exceptionDump_, dumpBase, tilingGM, tilingData, params_.peermemInfo,
                                                  reinterpret_cast<GM_ADDR>(&mc2Context_->epRankId));
}

// UB/GM views used by Token Dispatch in the generic template.


template <TemplateMegaCombineRecvTypeClass>
__aicore__ inline void MegaCombineRecv<TemplateMegaCombineRecvTypeFunc>::InitQuantTokenBufferConfig()
{
    quantTokenBufferConfig_ = {.quantTokenSizeBytes = 0U};
    if constexpr (CombineQuantMode != COMBINE_NO_QUANT && g_coreType == AIV) {
        quantTokenBufferConfig_ = CreateQuantTokenBufferConfig(k_);
    }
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
template <TemplateMegaCombineRecvTypeClass>
__aicore__ inline typename MegaCombineRecv<TemplateMegaCombineRecvTypeFunc>::UnpermuteBufferConfig
MegaCombineRecv<TemplateMegaCombineRecvTypeFunc>::InitTokenUnpermuteBuffers()
{
    return CreateTokenUnpermuteBuffers<TopkWeightsType, CombineQuantMode>(
        tokenUnpermuteConfig_, commonConfig_.tokenHiddenDim, tokenUnpermuteScratch_);
}

template <TemplateMegaCombineRecvTypeClass>
__aicore__ inline void MegaCombineRecv<TemplateMegaCombineRecvTypeFunc>::RunSharedExpertGmm1Activation(
    const GMMAddrInfo &gmmAddrInfo, const ProblemShape &problemShape, const GmmExecutionConfig &gmmConfig,
    GmmRuntimeState &runtimeState, uint32_t sharedExpertIdx)
{
    uint32_t expertBeforeCnt = sharedExpertIdx * commonConfig_.tokenNum;
    if constexpr (ENABLE_A8W4) {
        RunGmm1A8W4<QuantOutType, Weight1Type, bfloat16_t, QuantScaleOutType, QuantScaleOutType, GMM1_TILE_M,
                    L1_TILE_M_256, false, true, true>(sharedEpilogueOp_, params_, problemShape, gmmAddrInfo,
                                                      runtimeState.startBlockIdx, gmmTileSequence_, gmmConfig.blockJob,
                                                      expertBeforeCnt, sharedExpertIdx);
    } else {
        RunGmm1GenericByWeightFormat<QuantOutType, ActivationQuantOutType, QuantScaleOutType, GMM1_TILE_M,
                                     L1_TILE_M_256, false, IsGmm1Interleaved, true, true>(
            gmmConfig, params_, sharedEpilogueOp_, gmmAddrInfo, problemShape, expertBeforeCnt, runtimeState,
            sharedExpertIdx, nullptr, ENABLE_A8W8);
    }
}

template <TemplateMegaCombineRecvTypeClass>
__aicore__ inline void MegaCombineRecv<TemplateMegaCombineRecvTypeFunc>::ProcessSharedExpertGmm1()
{
    if (gmmExecutionConfig_.blockJob.totalJobs == 0U ||
        gmmExecutionConfig_.blockJob.jobIndex >= gmmExecutionConfig_.blockJob.totalJobs) {
        return;
    }
    typename SharedBlockEpilogue::Params epilogueParams{
        .yGmAddr = params_.workspaceInfo.sharedExpertActivationDataPtr,
        .yScaleGmAddr = params_.workspaceInfo.sharedExpertActivationScalePtr,
        .clampLimit = params_.tilingData->clampLimit,
        .actMode = params_.tilingData->actMode,
        .actSubMode = params_.tilingData->actSubMode,
        .activationAlpha = params_.tilingData->activationAlpha,
        .activationBeta = params_.tilingData->activationBeta};
    sharedEpilogueOp_.Init(epilogueParams);

    ProblemShape problemShape;
    Get<M_VALUE>(problemShape) = commonConfig_.tokenNum;
    Get<N_VALUE>(problemShape) = commonConfig_.gmm1OutputDim;
    Get<K_VALUE>(problemShape) = commonConfig_.tokenHiddenDim;
    GMMAddrInfo gmmAddrInfo{};
    uint32_t startBlockIdx = 0U;
    int32_t vecSetSyncCom = 0;
    uint16_t pingPongIdx = 0U;
    GmmRuntimeState runtimeState{startBlockIdx, vecSetSyncCom, pingPongIdx};
    for (uint32_t sharedExpertIdx = 0U; sharedExpertIdx < sharedExpertNum_; ++sharedExpertIdx) {
        UpdateSharedExpertGmm1GlobalBuffer<ActivationType, Weight1Type, ActivationQuantOutType, QuantScaleOutType,
                                           ENABLE_A8W4>(commonConfig_, gmmExecutionConfig_, params_.workspaceInfo,
                                                        sharedWeightTensorListAddrs_, sharedEpilogueOp_, gmmAddrInfo,
                                                        sharedExpertIdx);
        RunSharedExpertGmm1Activation(gmmAddrInfo, problemShape, gmmExecutionConfig_, runtimeState, sharedExpertIdx);
    }
    EndSync<IsGmm1Interleaved>(runtimeState.vecSetSyncCom, runtimeState.pingpongIdx);
}

template <TemplateMegaCombineRecvTypeClass>
__aicore__ inline void MegaCombineRecv<TemplateMegaCombineRecvTypeFunc>::RunSharedExpertGmm2(const GMMAddrInfo &gmmAddrInfo,
                                                                             const ProblemShape &problemShape,
                                                                             uint32_t &startBlockIdx)
{
    // Shared GMM1/GMM2 hand off activations in 256-token groups for every quantization mode.
    // TopK weight prefetch remains disabled; weight L2 bypass remains limited to A8W8.
    if constexpr (ENABLE_A8W4 || ENABLE_A4W4) {
        RunGmm2A8W4<ActivationQuantOutType, Weight1Type, bfloat16_t, QuantScaleOutType, QuantScaleOutType, GMM1_TILE_M,
                    false, true, false, true>(problemShape, gmmAddrInfo, startBlockIdx, gmmExecutionConfig_.blockJob,
                                              static_cast<uint32_t>(Get<M_VALUE>(problemShape)), 0U);
    } else {
        RunGmm2GenericByWeightFormat<COMBINE_NO_QUANT, QuantOutType, QuantOutType, bfloat16_t, QuantScaleOutType,
                                     QuantScaleOutType, false, GMM1_TILE_M, false, true, IsGmm1Interleaved, true>(
            gmmExecutionConfig_, problemShape, gmmAddrInfo, startBlockIdx, nullptr, ENABLE_A8W8);
    }
}

template <TemplateMegaCombineRecvTypeClass>
__aicore__ inline void MegaCombineRecv<TemplateMegaCombineRecvTypeFunc>::ProcessSharedExpertGmm2()
{
    ProblemShape problemShape;
    Get<M_VALUE>(problemShape) = commonConfig_.tokenNum;
    Get<N_VALUE>(problemShape) = commonConfig_.gmm1OutputDim;
    Get<K_VALUE>(problemShape) = commonConfig_.tokenHiddenDim;
    // Preserve core partitioning: A8W8 continues the MoE cursor; W4 shared GMM2 starts at local position zero.
    // Unify cursor progression after the shared-activation synchronization fix; resetting the cursor alone adds no synchronization.
    uint32_t w4SharedGmm2StartBlockIdx = 0U;
    uint32_t &sharedGmm2StartBlockIdx = ENABLE_A8W8 ? startBlockIdx_ : w4SharedGmm2StartBlockIdx;
    GMMAddrInfo gmmAddrInfo{};
    for (uint32_t sharedExpertIdx = 0U; sharedExpertIdx < sharedExpertNum_; ++sharedExpertIdx) {
        UpdateSharedExpertGmm2GlobalBuffer<ActivationQuantOutType, Weight1Type, QuantScaleOutType, GMM1_TILE_M>(
            commonConfig_, gmmExecutionConfig_, params_.workspaceInfo, sharedWeightTensorListAddrs_, gmmAddrInfo,
            sharedExpertIdx);
        RunSharedExpertGmm2(gmmAddrInfo, problemShape, sharedGmm2StartBlockIdx);
    }
}

template <TemplateMegaCombineRecvTypeClass>
__aicore__ inline void MegaCombineRecv<TemplateMegaCombineRecvTypeFunc>::ProcessSplit(GM_ADDR snapshotData, GM_ADDR snapshotScale)
{
    // Unpermute also runs on AIV1 and idle shared-GMM1 AIV0 cores. They must
    // use the same per-instruction saturation mode as the active epilogue cores.
    int64_t originalOverflow = GetCtrlSpr<OVERFLOW_MODE_CTRL, OVERFLOW_MODE_CTRL>();
    SetCtrlSpr<OVERFLOW_MODE_CTRL, OVERFLOW_MODE_CTRL>(0);
    params_.workspaceInfo.sharedExpertInputDataPtr = snapshotData;
    params_.workspaceInfo.sharedExpertInputScalePtr = snapshotScale;
    if constexpr (g_coreType == AIV) {
        ResetSplitWorkspace();
        PipeBarrier<PIPE_ALL>();
    }
    SyncAll<false>();
    if (sharedExpertNum_ > 0U && params_.tilingData->bs > 0U) {
        ProcessSharedExpertGmm1();
        ProcessSharedExpertGmm2();
    }
    if constexpr (g_coreType == AIV) {
        const auto *td = params_.tilingData;
        if (aivCoreIdx_ == 0U) {
            auto *ids = reinterpret_cast<__gm__ int32_t *>(params_.expertIdxGmAddr);
            for (uint32_t owner = 0; owner < td->splitMoeRanks; ++owner) {
                bool required = false;
                for (uint32_t item = 0; item < td->bs * td->topK; ++item) {
                    required = required || uint32_t(ReadGmByPassDCache(ids + item)) / moeExpertPerRank_ == owner;
                }
                if (required) {
                    SplitWait(SplitWord(params_.peermemInfo.rankSyncInWorldPtr,
                                        td->splitAttentionRanks + owner, SPLIT_READY), td->splitSequence);
                }
            }
        }
        SyncAll<true>();
        if (td->bs > 0U) {
            auto buffers = InitTokenUnpermuteBuffers();
            UnpermuteTokens<CombineQuantMode, TopkWeightsType, TopkWeightsPrefetch, GMM1_TILE_M>(
                tokenUnpermuteConfig_, commonConfig_, params_, tokenUnpermuteScratch_, buffers);
        }
        PipeBarrier<PIPE_ALL>();
        SyncAll<true>();
        if (aivCoreIdx_ == 0U) {
            for (uint32_t owner = td->splitAttentionRanks; owner < worldSize_; ++owner) {
                SplitPublish(params_, g_winRankAddr_, owner, SPLIT_CONSUMED);
            }
        }
    }
    SetCtrlSpr<OVERFLOW_MODE_CTRL, OVERFLOW_MODE_CTRL>(originalOverflow);
}
} // namespace MegaCombineRecvImpl
#undef TemplateMegaCombineRecvTypeClass
#undef TemplateMegaCombineRecvTypeFunc
#endif
