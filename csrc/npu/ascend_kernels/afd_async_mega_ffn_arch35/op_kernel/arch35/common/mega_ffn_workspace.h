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
 * Description: Provide shared mega fused moe workspace definitions for split Mega execution.
 * Create: 2026-11-16
 * Note: MIT covers the adaptations; original CANN code retains its notice above.
 * History: 2026-11-30 distinguish MIT adaptations and normalize English comments.
 */

#ifndef MEGA_FUSED_MOE_WORKSPACE_H
#define MEGA_FUSED_MOE_WORKSPACE_H

// Peermem window layout and sizes, including HOST_DEVICE/GM_ADDR macros and basic includes.
#include "mega_ffn_peermem.h"

namespace MegaFusedMoeImpl {

constexpr int64_t EXCEPTION_DUMP_REGION_SIZE = 60 * 1024LL; // Exception dump region.
constexpr int64_t SIZE_INT_8 = 1U;
constexpr int64_t SIZE_INT_32 = 4U;
constexpr int64_t SIZE_BF_16 = 2U;

constexpr int64_t INVALID_WORKSPACE_OFFSET = -1LL;

// Reserve independent synchronization slots per 256-token group for each shared expert in every quantization mode.
HOST_DEVICE int64_t CalcSharedActivationFlagElementsPerExpert(int64_t tokenNum)
{
    return Ops::Base::CeilDiv(tokenNum, static_cast<int64_t>(L1_TILE_M_256)) * static_cast<int64_t>(INT_CACHELINE);
}

// Describe byte offsets relative to workspace bases without holding or constructing addresses.
struct WorkspaceLayout {
    int64_t dispatchRevDataOffset{INVALID_WORKSPACE_OFFSET};
    int64_t dispatchRevScaleOffset{INVALID_WORKSPACE_OFFSET};
    int64_t dispatchRevWeightsOffset{INVALID_WORKSPACE_OFFSET};
    int64_t activationQuantDataOffset{INVALID_WORKSPACE_OFFSET};
    int64_t activationQuantScaleOffset{INVALID_WORKSPACE_OFFSET};
    int64_t expertRevTokenNumsOffset{INVALID_WORKSPACE_OFFSET};
    int64_t metaInfoOffset{INVALID_WORKSPACE_OFFSET};
    int64_t flagActivationToGmm2Offset{INVALID_WORKSPACE_OFFSET};
    int64_t sharedActivationToGmm2Offset{INVALID_WORKSPACE_OFFSET};
    int64_t flagDispatchToGmm1Offset{INVALID_WORKSPACE_OFFSET};
    int64_t flagSendCntCalToUpdParamsOffset{INVALID_WORKSPACE_OFFSET};
    int64_t flagGmmToEpilogueOffset{INVALID_WORKSPACE_OFFSET};
    int64_t gmm2ReadyOffset{INVALID_WORKSPACE_OFFSET};
    int64_t gmm2CombineSyncCounterOffset{INVALID_WORKSPACE_OFFSET};
    int64_t cumsumInfoOffset{INVALID_WORKSPACE_OFFSET};
    int64_t gmm1MmadResOffset{INVALID_WORKSPACE_OFFSET};
    int64_t gmm2MmadResOffset{INVALID_WORKSPACE_OFFSET};
    int64_t sharedExpertResultOffset{INVALID_WORKSPACE_OFFSET};
    int64_t sharedExpertGmm1OutOffset{INVALID_WORKSPACE_OFFSET};
    int64_t sharedExpertInputDataOffset{INVALID_WORKSPACE_OFFSET};
    int64_t sharedExpertInputScaleOffset{INVALID_WORKSPACE_OFFSET};
    int64_t sharedExpertActivationDataOffset{INVALID_WORKSPACE_OFFSET};
    int64_t sharedExpertActivationScaleOffset{INVALID_WORKSPACE_OFFSET};
    int64_t gmm1TileStatusOffset{INVALID_WORKSPACE_OFFSET}; // GMM1 tile-ready flags, allocated only for prefetch software synchronization.
    int64_t sharedExpertGmm2TileCounterOffset{INVALID_WORKSPACE_OFFSET};
    int64_t maskSlotOffset{INVALID_WORKSPACE_OFFSET};               // Temporary GM for URMA send masks.
    int64_t dispatchRelaySendQueueOffset{INVALID_WORKSPACE_OFFSET}; // First-level relay send queues partitioned by destination server.
    int64_t dispatchRemoteReadyFlagSnapshotOffset{
        INVALID_WORKSPACE_OFFSET}; // Fixed 256-token remote-ready flag window for each logical core.

    // Total int32 elements in the contiguous flag-notification area starting at flagActivationToGmm2Offset.
    // Record sizes at allocation so ResetSyncStatus clears exactly the allocated region.
    int64_t flagResetElementCount{0};
    // Int32 element count of prefetch GMM1 tile-status storage; zero when unallocated.
    int64_t gmm1TileStatusElementCount{0};

    int64_t workspaceSize{0};
    HOST_DEVICE explicit WorkspaceLayout(const MegaFusedMoeTilingData *tilingData)
    {
        uint32_t rankNumPerServer =
            tilingData->rankNumPerServer == 0U ? tilingData->epWorldSize : tilingData->rankNumPerServer;
        uint32_t serverNum = Ops::Base::CeilDiv(tilingData->epWorldSize, rankNumPerServer);
        Initialize(tilingData, serverNum);
    }

    HOST_DEVICE WorkspaceLayout(const MegaFusedMoeTilingData *tilingData, uint32_t serverNum)
    {
        Initialize(tilingData, serverNum);
    }

private:
    HOST_DEVICE void Initialize(const MegaFusedMoeTilingData *tilingData, uint32_t serverNum)
    {
        workspaceSize = 0;
        // Tiling admits only MTE and URMA. Each path preserves its original allocation order.
        if (tilingData->topoType == TOPO_TYPE_MTE) {
            InitializeMte(tilingData);
        } else {
            InitializeUrma(tilingData, serverNum);
        }
    }

    HOST_DEVICE void InitializeMte(const MegaFusedMoeTilingData *tilingData)
    {
        InitializeDispatchBuffers(tilingData);
        int64_t countStride = static_cast<int64_t>(
            Ops::Base::CeilAlign(tilingData->moeExpertPerRank, static_cast<uint32_t>(INT_CACHELINE)));
        int64_t countBytes = countStride * static_cast<int64_t>(sizeof(int32_t)) * tilingData->aicNum;
        InitializeActivationAndMetadata(tilingData, countBytes);
        InitializeMteSyncFlags(tilingData);
        // Source-completion checks need a stable prefix even after an input-slot ACK.
        InitializeGmmIntermediateBuffers(tilingData, true);
        workspaceSize = Ops::Base::CeilAlign(workspaceSize, static_cast<int64_t>(ALIGN_512));
        int64_t outputBytes = SIZE_BF_16 * tilingData->maxOutputSize * tilingData->h;
        gmm2MmadResOffset = workspaceSize;
        workspaceSize += Ops::Base::CeilAlign(outputBytes, static_cast<int64_t>(ALIGN_512));
        InitializeGmmTileStatus(tilingData);
        InitializeSharedExpertBuffers(tilingData);
    }

    HOST_DEVICE void InitializeUrma(const MegaFusedMoeTilingData *tilingData, uint32_t serverNum)
    {
        InitializeDispatchBuffers(tilingData);
        InitializeUrmaPrefetchWeights(tilingData);
        int64_t countBytes = static_cast<int64_t>(tilingData->moeExpertPerRank) * ALIGN_32 * tilingData->aicNum;
        InitializeActivationAndMetadata(tilingData, countBytes);
        InitializeUrmaSyncFlags(tilingData);
        // All URMA GMM modes retain dispatch cumsum across activation.
        InitializeGmmIntermediateBuffers(tilingData, true);
        gmm2MmadResOffset = workspaceSize;
        workspaceSize += SIZE_BF_16 * tilingData->maxOutputSize * tilingData->h;
        InitializeGmmTileStatus(tilingData);
        InitializeUrmaBuffers(tilingData, serverNum);
        InitializeSharedExpertBuffers(tilingData);
    }

    HOST_DEVICE void InitializeDispatchBuffers(const MegaFusedMoeTilingData *tilingData)
    {
        dispatchRevDataOffset = workspaceSize;
        workspaceSize += Ops::Base::CeilAlign(SIZE_INT_8 * tilingData->maxOutputSize * tilingData->h, ALIGN_512);
        dispatchRevScaleOffset = workspaceSize;

        int64_t dispatchScaleElementsPerToken =
            Ops::Base::CeilDiv(static_cast<int64_t>(tilingData->h), static_cast<int64_t>(MXFP_DIVISOR_SIZE)) *
            MXFP_MULTI_BASE_SIZE;
        workspaceSize +=
            Ops::Base::CeilAlign(SIZE_INT_8 * tilingData->maxOutputSize * dispatchScaleElementsPerToken, ALIGN_512);
    }

    HOST_DEVICE void InitializeUrmaPrefetchWeights(const MegaFusedMoeTilingData *tilingData)
    {
        if (tilingData->topkWeightsPrefetch == 1) {
            dispatchRevWeightsOffset = workspaceSize;
            uint32_t weightAlignBytes = Ops::Base::CeilAlign(static_cast<uint32_t>(tilingData->topK * sizeof(float)),
                                                             static_cast<uint32_t>(ALIGN_32));
            workspaceSize += Ops::Base::CeilAlign(
                static_cast<int64_t>(tilingData->maxOutputSize) * static_cast<int64_t>(weightAlignBytes), ALIGN_512);
        }
    }

    HOST_DEVICE void InitializeActivationAndMetadata(const MegaFusedMoeTilingData *tilingData,
                                                     int64_t expertCountWorkspaceBytes)
    {
        activationQuantDataOffset = workspaceSize;
        workspaceSize += Ops::Base::CeilAlign(
            SIZE_INT_8 * tilingData->maxOutputSize * tilingData->hiddenDim / ACTIVATION_N_HALF, ALIGN_512);

        activationQuantScaleOffset = workspaceSize;
        workspaceSize +=
            Ops::Base::CeilAlign(SIZE_INT_8 * tilingData->maxOutputSize *
                                     Ops::Base::CeilDiv(static_cast<int64_t>(tilingData->hiddenDim / ACTIVATION_N_HALF),
                                                        static_cast<int64_t>(MXFP_DIVISOR_SIZE)) *
                                     MXFP_MULTI_BASE_SIZE,
                                 ALIGN_512);

        expertRevTokenNumsOffset = workspaceSize;
        workspaceSize += Ops::Base::CeilAlign(expertCountWorkspaceBytes, ALIGN_512);

        metaInfoOffset = workspaceSize;
        workspaceSize += Ops::Base::CeilAlign(tilingData->maxOutputSize * ALIGN_32, ALIGN_512);
    }

    HOST_DEVICE void InitializeMteSyncFlags(const MegaFusedMoeTilingData *tilingData)
    {
        // Keep all scalar flags contiguous for ResetFlagList.
        int64_t flagRegionBeginOffset = workspaceSize;
        int64_t moeExpertCount = static_cast<int64_t>(tilingData->moeExpertPerRank);
        flagActivationToGmm2Offset = workspaceSize;
        int64_t wavesPerExpert =
            Ops::Base::CeilDiv(static_cast<int64_t>(tilingData->maxOutputSize), static_cast<int64_t>(L1_TILE_M_256));
        workspaceSize += SIZE_INT_32 * moeExpertCount * wavesPerExpert * INT_CACHELINE;
        if (tilingData->sharedExpertNum > 0) {
            sharedActivationToGmm2Offset = workspaceSize;
            workspaceSize += SIZE_INT_32 *
                             CalcSharedActivationFlagElementsPerExpert(static_cast<int64_t>(tilingData->bs)) *
                             static_cast<int64_t>(tilingData->sharedExpertNum);
        }
        InitializeRoutingFlags(tilingData);
        bool isW4Mode = tilingData->groupedMatmulMode == GROUPED_MATMUL_MODE_A8W4 ||
                        tilingData->groupedMatmulMode == GROUPED_MATMUL_MODE_A4W4 ||
                        tilingData->groupedMatmulMode == GROUPED_MATMUL_MODE_A4W4_NZ;
        if (isW4Mode || tilingData->combineQuantMode == COMBINE_NO_QUANT) {
            flagGmmToEpilogueOffset = workspaceSize;
            workspaceSize += static_cast<int64_t>(tilingData->aicNum) * INT_CACHELINE * SIZE_INT_32;
        }
        if (tilingData->combineQuantMode != COMBINE_NO_QUANT) {
            gmm2ReadyOffset = workspaceSize;
            workspaceSize += SIZE_INT_32 * moeExpertCount * tilingData->aicNum * INT_CACHELINE;
        }
        if (tilingData->sharedExpertNum > 0) {
            sharedExpertGmm2TileCounterOffset = workspaceSize;
            int64_t tokenGroupCount =
                Ops::Base::CeilDiv(static_cast<int64_t>(tilingData->bs), static_cast<int64_t>(L1_TILE_M_256));
            workspaceSize +=
                SIZE_INT_32 * tokenGroupCount * static_cast<int64_t>(tilingData->sharedExpertNum) * INT_CACHELINE;
        }
        flagResetElementCount = (workspaceSize - flagRegionBeginOffset) / SIZE_INT_32;
    }

    HOST_DEVICE void InitializeUrmaSyncFlags(const MegaFusedMoeTilingData *tilingData)
    {
        // Keep all scalar flags contiguous for ResetFlagList.
        int64_t flagRegionBeginOffset = workspaceSize;
        int64_t moeExpertCount = static_cast<int64_t>(tilingData->moeExpertPerRank);
        flagActivationToGmm2Offset = workspaceSize;
        // URMA activation uses only the first slot of each expert.
        workspaceSize += SIZE_INT_32 * moeExpertCount * INT_CACHELINE;
        InitializeRoutingFlags(tilingData);
        bool isW4Mode = tilingData->groupedMatmulMode == GROUPED_MATMUL_MODE_A8W4 ||
                        tilingData->groupedMatmulMode == GROUPED_MATMUL_MODE_A4W4 ||
                        tilingData->groupedMatmulMode == GROUPED_MATMUL_MODE_A4W4_NZ;
        if (isW4Mode) {
            flagGmmToEpilogueOffset = workspaceSize;
            workspaceSize += static_cast<int64_t>(tilingData->aicNum) * INT_CACHELINE * SIZE_INT_32;
        }
        gmm2CombineSyncCounterOffset = workspaceSize;
        workspaceSize += static_cast<int64_t>(tilingData->combineSyncSlotCountPerExpert) * moeExpertCount *
                         INT_CACHELINE * SIZE_INT_32;
        flagResetElementCount = (workspaceSize - flagRegionBeginOffset) / SIZE_INT_32;
    }

    HOST_DEVICE void InitializeRoutingFlags(const MegaFusedMoeTilingData *tilingData)
    {
        int64_t moeExpertCount = static_cast<int64_t>(tilingData->moeExpertPerRank);
        int64_t maxWavesPerExpert =
            Ops::Base::CeilDiv(static_cast<int64_t>(tilingData->maxOutputSize), static_cast<int64_t>(L1_TILE_M_256));
        int64_t waveFlagSlotsPerExpert = maxWavesPerExpert * static_cast<int64_t>(INT_CACHELINE);
        flagDispatchToGmm1Offset = workspaceSize;
        workspaceSize += SIZE_INT_32 * moeExpertCount * waveFlagSlotsPerExpert;

        // Each (expert, aiCore) pair occupies its own cache line.
        flagSendCntCalToUpdParamsOffset = workspaceSize;
        workspaceSize += SIZE_INT_32 * INT_CACHELINE * moeExpertCount * tilingData->aicNum;
    }

    HOST_DEVICE void InitializeGmmIntermediateBuffers(const MegaFusedMoeTilingData *tilingData, bool reserveCumsum)
    {
        if (reserveCumsum) {
            // cumsumInfo: per-core cumsum backup, with moeExpertPerRank * epWorldSize int32 values per core.
            cumsumInfoOffset = workspaceSize;
            workspaceSize += Ops::Base::CeilAlign(static_cast<int64_t>(SIZE_INT_32 * tilingData->moeExpertPerRank *
                                                                       tilingData->epWorldSize),
                                                  ALIGN_32) *
                             tilingData->aicNum;
        }
        if (tilingData->groupedMatmulMode == GROUPED_MATMUL_MODE_A8W4 || tilingData->topkWeightsPrefetch == 1) {
            // gmm1MmadRes: GMM1 matmul output, maxOutputSize * hiddenDim BF16 values.
            gmm1MmadResOffset = workspaceSize;
            workspaceSize += SIZE_BF_16 * tilingData->maxOutputSize * tilingData->hiddenDim;
        }
    }

    HOST_DEVICE void InitializeGmmTileStatus(const MegaFusedMoeTilingData *tilingData)
    {
        // GMM1 tile-status storage, allocated only for prefetch AIC-to-AIV software synchronization.
        // Each tile status and the final allDone status occupy separate 64B cache lines.
        gmm1TileStatusOffset = INVALID_WORKSPACE_OFFSET;
        if (tilingData->topkWeightsPrefetch == 1) {
            gmm1TileStatusOffset = workspaceSize;
            int64_t statusSlots =
                static_cast<int64_t>(tilingData->moeExpertPerRank) * tilingData->maxTilesPerExpert + 1;
            gmm1TileStatusElementCount = statusSlots * INT_CACHELINE;
            int64_t statusBytes = SIZE_INT_32 * statusSlots * INT_CACHELINE;
            workspaceSize += Ops::Base::CeilAlign(statusBytes, ALIGN_512);
        }
    }

    HOST_DEVICE void InitializeUrmaBuffers(const MegaFusedMoeTilingData *tilingData, uint32_t serverNum)
    {
        maskSlotOffset = workspaceSize;
        // Remote mask-slot counts follow the common capacity region; local send scratch must use the same slot width.
        const int64_t maskAlignSize = CalcDispatchMaskAlignSize(tilingData);
        int64_t maskSlotSize = maskAlignSize + static_cast<int64_t>(ALIGN_32); // mask + 32B count

        workspaceSize += Ops::Base::CeilAlign(
            static_cast<int64_t>(tilingData->moeExpertPerRank) * tilingData->epWorldSize * maskSlotSize,
            static_cast<int64_t>(ALIGN_512));

        dispatchRelaySendQueueOffset = workspaceSize;
        int64_t serverWorkspaceBytes = static_cast<int64_t>(ALIGN_32) + static_cast<int64_t>(tilingData->bs) * ALIGN_32;
        workspaceSize += Ops::Base::CeilAlign(static_cast<int64_t>(serverNum) * serverWorkspaceBytes,
                                              static_cast<int64_t>(ALIGN_512));

        dispatchRemoteReadyFlagSnapshotOffset = workspaceSize;
        // Each logical core caches only the current 256-token window; read sparse tokens in matching window chunks.
        int64_t flagSnapshotBytes = static_cast<int64_t>(L1_TILE_M_256) * sizeof(uint64_t);
        int64_t relayFlagSnapshotBytesPerBlock =
            Ops::Base::CeilAlign(flagSnapshotBytes, static_cast<int64_t>(ALIGN_512));
        workspaceSize += static_cast<int64_t>(tilingData->aicNum) * relayFlagSnapshotBytesPerBlock;
    }

    HOST_DEVICE void InitializeSharedExpertBuffers(const MegaFusedMoeTilingData *tilingData)
    {
        // Shared-expert workspace buffers.
        if (tilingData->sharedExpertNum > 0) {
            // sharedExpertResult: shared-expert GMM2 output [sharedExpertNum * bs * h].
            sharedExpertResultOffset = workspaceSize;
            workspaceSize += Ops::Base::CeilAlign(
                SIZE_BF_16 * tilingData->bs * tilingData->sharedExpertNum * tilingData->h, ALIGN_512);
            // sharedExpertGmm1Out: shared-expert GMM1 output [sharedExpertNum * bs * hiddenDim].
            sharedExpertGmm1OutOffset = workspaceSize;
            workspaceSize += Ops::Base::CeilAlign(
                SIZE_BF_16 * tilingData->bs * tilingData->sharedExpertNum * tilingData->hiddenDim, ALIGN_512);
            // sharedExpertInputData: GMM1 input data [bs * h].
            sharedExpertInputDataOffset = workspaceSize;
            workspaceSize += Ops::Base::CeilAlign(SIZE_INT_8 * tilingData->bs * tilingData->h, ALIGN_512);
            // sharedExpertInputScale: GMM1 input scales [bs * CeilDiv(h, 32) * 2].
            sharedExpertInputScaleOffset = workspaceSize;
            workspaceSize += Ops::Base::CeilAlign(SIZE_INT_8 * tilingData->bs *
                                                      Ops::Base::CeilDiv(static_cast<uint32_t>(tilingData->h),
                                                                         static_cast<uint32_t>(MXFP_SCALE_GROUP_NUM)) *
                                                      MXFP_MULTI_BASE_SIZE,
                                                  ALIGN_512);
            // sharedExpertActivationData: quantized SwiGLU output [sharedExpertNum * bs * hiddenDim / 2] in FP8.
            sharedExpertActivationDataOffset = workspaceSize;
            workspaceSize += Ops::Base::CeilAlign(
                SIZE_INT_8 * tilingData->bs * tilingData->sharedExpertNum * tilingData->hiddenDim / ACTIVATION_N_HALF,
                ALIGN_512);
            // sharedExpertActivationScale: two multi-base components per MXFP scale group.
            sharedExpertActivationScaleOffset = workspaceSize;
            workspaceSize += Ops::Base::CeilAlign(
                SIZE_INT_8 * tilingData->bs * tilingData->sharedExpertNum *
                    Ops::Base::CeilDiv(static_cast<int64_t>(tilingData->hiddenDim / ACTIVATION_N_HALF),
                                       static_cast<int64_t>(MXFP_DIVISOR_SIZE)) *
                    MXFP_MULTI_BASE_SIZE,
                ALIGN_512);
        }
    }
};

struct WorkspaceInfo {
    GM_ADDR dispatchRevDataPtr{nullptr};
    GM_ADDR dispatchRevScalePtr{nullptr};
    GM_ADDR dispatchRevWeightsPtr{nullptr};
    GM_ADDR activationQuantDataPtr{nullptr};
    GM_ADDR activationQuantScalePtr{nullptr};
    GM_ADDR expertRevTokenNumsPtr{nullptr};
    GM_ADDR metaInfoPtr{nullptr};
    GM_ADDR flagActivationToGmm2Ptr{nullptr};
    GM_ADDR sharedActivationToGmm2Ptr{nullptr};
    GM_ADDR flagDispatchToGmm1Ptr{nullptr};
    GM_ADDR flagSendCntCalToUpdParamsPtr{nullptr};
    GM_ADDR flagGmmToEpiloguePtr{nullptr};
    GM_ADDR gmm2ReadyPtr{nullptr};
    GM_ADDR gmm2CombineSyncCounterPtr{nullptr};
    GM_ADDR cumsumInfoPtr{nullptr};
    GM_ADDR gmm1MmadResPtr{nullptr};
    GM_ADDR gmm2MmadResPtr{nullptr};
    GM_ADDR sharedExpertResultPtr{nullptr};
    GM_ADDR sharedExpertGmm1OutPtr{nullptr};
    GM_ADDR sharedExpertInputDataPtr{nullptr};
    GM_ADDR sharedExpertInputScalePtr{nullptr};
    GM_ADDR sharedExpertActivationDataPtr{nullptr};
    GM_ADDR sharedExpertActivationScalePtr{nullptr};
    GM_ADDR gmm1TileStatusPtr{nullptr};
    GM_ADDR sharedExpertGmm2TileCounterPtr{nullptr};

    GM_ADDR maskSlotPtr{nullptr};
    GM_ADDR dispatchRelaySendQueuePtr{nullptr};
    GM_ADDR dispatchRemoteReadyFlagSnapshotPtr{nullptr};

    int64_t flagResetElementCount{0};
    int64_t gmm1TileStatusElementCount{0};

private:
    // Bind valid offsets to accessible addresses only after obtaining the real workspace base.
    HOST_DEVICE static GM_ADDR ResolveWorkspaceAddress(GM_ADDR base, int64_t offset)
    {
        if (base == nullptr || offset < 0) {
            return nullptr;
        }
        return base + offset;
    }

public:
    HOST_DEVICE void Bind(GM_ADDR base, const WorkspaceLayout &layout)
    {
        dispatchRevDataPtr = ResolveWorkspaceAddress(base, layout.dispatchRevDataOffset);
        dispatchRevScalePtr = ResolveWorkspaceAddress(base, layout.dispatchRevScaleOffset);
        dispatchRevWeightsPtr = ResolveWorkspaceAddress(base, layout.dispatchRevWeightsOffset);
        activationQuantDataPtr = ResolveWorkspaceAddress(base, layout.activationQuantDataOffset);
        activationQuantScalePtr = ResolveWorkspaceAddress(base, layout.activationQuantScaleOffset);
        expertRevTokenNumsPtr = ResolveWorkspaceAddress(base, layout.expertRevTokenNumsOffset);
        metaInfoPtr = ResolveWorkspaceAddress(base, layout.metaInfoOffset);
        flagActivationToGmm2Ptr = ResolveWorkspaceAddress(base, layout.flagActivationToGmm2Offset);
        sharedActivationToGmm2Ptr = ResolveWorkspaceAddress(base, layout.sharedActivationToGmm2Offset);
        flagDispatchToGmm1Ptr = ResolveWorkspaceAddress(base, layout.flagDispatchToGmm1Offset);
        flagSendCntCalToUpdParamsPtr = ResolveWorkspaceAddress(base, layout.flagSendCntCalToUpdParamsOffset);
        flagGmmToEpiloguePtr = ResolveWorkspaceAddress(base, layout.flagGmmToEpilogueOffset);
        gmm2ReadyPtr = ResolveWorkspaceAddress(base, layout.gmm2ReadyOffset);
        gmm2CombineSyncCounterPtr = ResolveWorkspaceAddress(base, layout.gmm2CombineSyncCounterOffset);
        cumsumInfoPtr = ResolveWorkspaceAddress(base, layout.cumsumInfoOffset);
        gmm1MmadResPtr = ResolveWorkspaceAddress(base, layout.gmm1MmadResOffset);
        gmm2MmadResPtr = ResolveWorkspaceAddress(base, layout.gmm2MmadResOffset);
        sharedExpertResultPtr = ResolveWorkspaceAddress(base, layout.sharedExpertResultOffset);
        sharedExpertGmm1OutPtr = ResolveWorkspaceAddress(base, layout.sharedExpertGmm1OutOffset);
        sharedExpertInputDataPtr = ResolveWorkspaceAddress(base, layout.sharedExpertInputDataOffset);
        sharedExpertInputScalePtr = ResolveWorkspaceAddress(base, layout.sharedExpertInputScaleOffset);
        sharedExpertActivationDataPtr = ResolveWorkspaceAddress(base, layout.sharedExpertActivationDataOffset);
        sharedExpertActivationScalePtr = ResolveWorkspaceAddress(base, layout.sharedExpertActivationScaleOffset);
        gmm1TileStatusPtr = ResolveWorkspaceAddress(base, layout.gmm1TileStatusOffset);
        sharedExpertGmm2TileCounterPtr = ResolveWorkspaceAddress(base, layout.sharedExpertGmm2TileCounterOffset);
        maskSlotPtr = ResolveWorkspaceAddress(base, layout.maskSlotOffset);
        dispatchRelaySendQueuePtr = ResolveWorkspaceAddress(base, layout.dispatchRelaySendQueueOffset);
        dispatchRemoteReadyFlagSnapshotPtr =
            ResolveWorkspaceAddress(base, layout.dispatchRemoteReadyFlagSnapshotOffset);
        flagResetElementCount = layout.flagResetElementCount;
        gmm1TileStatusElementCount = layout.gmm1TileStatusElementCount;
    }
};

} // namespace MegaFusedMoeImpl

#endif // MEGA_FUSED_MOE_WORKSPACE_H
