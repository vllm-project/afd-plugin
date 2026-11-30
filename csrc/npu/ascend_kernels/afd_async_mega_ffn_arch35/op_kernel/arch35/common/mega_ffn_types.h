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
 * Description: Provide shared mega fused moe types definitions for split Mega execution.
 * Create: 2026-11-16
 * Note: MIT covers the adaptations; original CANN code retains its notice above.
 * History: 2026-11-30 distinguish MIT adaptations and normalize English comments.
 */

#ifndef MEGA_FUSED_MOE_TYPES_H
#define MEGA_FUSED_MOE_TYPES_H

#include "lib/std/tuple.h"
#include "tensor_api/tensor.h"
// ### PATCH START: AFD merged source layout
#include "../../afd_async_mega_ffn_tiling.h"
// ### PATCH END: AFD merged source layout
#include "mega_ffn_constants.h"
#include "mega_ffn_workspace.h"
#if defined(ENABLE_MEGA_FUSED_MOE_LAYERED_KERNEL)
#include "adv_api/hcomm/hcomm.h"
#endif
// ### PATCH START: AFD merged source layout
#include "mc2_moe_context.h"
// ### PATCH END: AFD merged source layout


namespace MegaFusedMoeImpl {

using namespace AscendC;

enum DispatchQuantOutDtype : int64_t {
    E5M2_QUANT = 3U,
    E4M3_QUANT = 4U,
    E2M1_QUANT = 5U,
};

using ProblemShape = Shape<int64_t, int64_t, int64_t, int64_t>;

// Shared per-expert traversal state for GMM1/GMM2. expertIdx identifies the current expert; globalTokenStartIndex
// is its starting index in this rank's compact MoE token sequence.
struct ExpertLoopState {
    ProblemShape problemShape;
    int64_t globalTokenStartIndex = 0;
    uint32_t expertIdx = 0U;
    bool expertCountTableReady = false;
};

// Shared GMM1 pipeline state; reference members write updates directly back to caller-owned state.
struct GmmRuntimeState {
    uint32_t &startBlockIdx;
    int32_t &vecSetSyncCom;
    uint16_t &pingpongIdx;
};

// A two-dimensional token position in the MoE expert sequence.
struct ExpertTokenPosition {
    uint32_t expertIdx = 0U;
    uint32_t tokenIndexInExpert = 0U;
    // Global contiguous row counted from all local MoE experts, avoiding a scalar count-table rescan in final-wave Combine.
    uint64_t globalTokenIndex = 0U;
};

// Half-open [begin, end) range in the compact MoE expert token sequence.
struct ExpertTokenRange {
    ExpertTokenPosition begin{};
    ExpertTokenPosition end{};
};

using Mc2MoeContext = Mc2Aclnn::Mc2MoeContext;

struct GMMAddrInfo {
    GM_ADDR aGlobal;
    GM_ADDR bGlobal;
    GM_ADDR aScaleGlobal;
    GM_ADDR bScaleGlobal;
    GM_ADDR gmm1OutGlobal;
    GM_ADDR gmm2OutGlobal;
    GM_ADDR metaInfoGlobal;
    __gm__ int32_t *activationToGmm2Flag;
    __gm__ int32_t *dispatchToGmm1Flag;
    __gm__ int32_t *gmm2CombineSyncCounter;
    __gm__ int32_t *gmmToEpilogueFlag;
    __gm__ int32_t *gmm1TileStatus;
    __gm__ int32_t *sharedExpertGmm2TileCounter;
    uint32_t gmm2CombineLogicalCoreCount = 0U;
};

#if defined(ENABLE_MEGA_FUSED_MOE_LAYERED_KERNEL)
struct CombineCommParams {
    Hcomm<COMM_PROTOCOL_UBC_CTP> *hcomm;
};
#endif

// Store TensorList entry addresses to resolve current expert weights by expert layout.
struct ExpertWeightTensorListAddrs {
    GM_ADDR weight1 = nullptr;
    GM_ADDR weightScales1 = nullptr;
    GM_ADDR weight2 = nullptr;
    GM_ADDR weightScales2 = nullptr;
    uint32_t layerIndex = 0U;
    uint32_t localExperts = 0U;
};

struct Params {
    GM_ADDR aGmAddr;
    GM_ADDR expertIdxGmAddr;
    GM_ADDR bGmAddr;
    GM_ADDR bScaleGmAddr;
    GM_ADDR b2GmAddr;
    GM_ADDR b2ScaleGmAddr;
    GM_ADDR sharedBGmAddr;
    GM_ADDR sharedBScaleGmAddr;
    GM_ADDR sharedB2GmAddr;
    GM_ADDR sharedB2ScaleGmAddr;
    GM_ADDR probsGmAddr;
    GM_ADDR y2GmAddr;
    GM_ADDR expertTokenNumsOutGmAddr;
    WorkspaceInfo workspaceInfo;
    PeermemInfo peermemInfo;
    MegaFusedMoeTilingData *tilingData;
#if defined(ENABLE_MEGA_FUSED_MOE_LAYERED_KERNEL)
    CombineCommParams combineCommParams;
#endif
};

enum class AddrUpdateMode : int32_t {
    GMM1,
    GMM2
};

struct BlockJobContext {
    uint32_t jobIndex;
    uint32_t totalJobs;
};

// Physical count/flag partition; currently matches BlockJobContext, but IDs are agreed by producers and consumers.
struct BlockWorkspaceContext {
    uint32_t blockIdx;
    uint32_t blockNum;
};

template <typename T>
struct PackedElementTraits {
    static constexpr uint32_t ELEMENTS_PER_BYTE = Std::IsSame<T, fp4x2_e2m1_t>::value ? 2U : 1U;
};

struct AivJobContext {
    uint32_t jobIndex;
    uint32_t totalJobs;
};

struct MoeStageCommonConfig {
    uint32_t rankId;
    uint32_t worldSize;
    uint32_t moeExpertPerRank;
    uint32_t sharedExpertNum;
    uint32_t tokenNum;
    uint32_t topK;
    uint32_t tokenHiddenDim;
    uint32_t gmm1OutputDim;
};

// Shared GMM1/GMM2 execution settings: current block's tasks, matrix-template mode and expert-weight layout.
struct GmmExecutionConfig {
    BlockJobContext blockJob;
    int32_t groupedMatmulMode;
    bool isPerExpertWeightTensor;
};

// Synchronization workspace slots reserved per expert by each pipeline stage.
struct MoeSyncWorkspaceLayout {
    int32_t dispatchFlagSlotCountPerExpert;
    int32_t activationFlagSlotCountPerExpert;
    uint32_t gmm1TileStatusCountPerExpert;
};

struct GroupSyncSlotLayout {
    uint32_t baseSlotCountPerGroup;
    uint32_t extraSlotGroupCount;
};

} // namespace MegaFusedMoeImpl

#endif // MEGA_FUSED_MOE_TYPES_H
