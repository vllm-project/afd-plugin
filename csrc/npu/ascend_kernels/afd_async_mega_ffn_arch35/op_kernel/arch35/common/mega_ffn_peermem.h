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
 * Description: Compute cross-rank peermem communication-window layout and sizes. Derive every
 *              region from the common numMaxTokensPerRank bound; actual bs may vary across ranks.
 *              Cross-rank accesses use the destination role's layout. Share these formulas between
 *              host tiling validation and device address construction.
 * Create: 2026-11-16
 * Note: MIT covers the adaptations; original CANN code retains its notice above.
 * History: 2026-11-30 distinguish MIT adaptations and normalize English comments.
 */

#ifndef MEGA_FUSED_MOE_PEERMEM_H
#define MEGA_FUSED_MOE_PEERMEM_H

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
#include "kernel_operator.h"
#include "op_kernel/math_util.h"
#define HOST_DEVICE __forceinline__[aicore]
#else
#define GM_ADDR uint8_t *
// Host namespace-level functions need explicit inline for ODR; class members are already implicitly inline.
#define HOST_DEVICE inline
// Include the providers of Ops::Base::CeilAlign/CeilDiv so host use is independent of caller include order.
#include "op_common/op_host/util/math_util.h"
#endif
// ### PATCH START: AFD merged source layout
#include "../../afd_async_mega_ffn_tiling.h"
// ### PATCH END: AFD merged source layout
#include "mega_ffn_constants.h"
// ### PATCH START: AFD merged source layout
#include "mega_layer_selection.h"
#include "mega_mte_window.h"
// ### PATCH END: AFD merged source layout

namespace MegaFusedMoeImpl {

// Original synchronization layout: 48 KiB of rank slots followed by 12 KiB of per-AIV counters.
// Expand URMA rank slots if they exceed the reserved area; MTE retains the fixed 60 KiB layout.
constexpr int64_t PEERMEM_MIN_RANK_SYNC_SIZE = 1024 * 48LL;
constexpr int64_t PEERMEM_DATA_OFFSET = 1024 * 60LL;
constexpr int64_t PEERMEM_SYNC_COUNT_REGION_SIZE = PEERMEM_DATA_OFFSET - PEERMEM_MIN_RANK_SYNC_SIZE;
constexpr int64_t PEERMEM_SYNC_SLOT_SIZE = static_cast<int64_t>(INT_CACHELINE) * sizeof(int32_t);

// Communication topology selects MTE or URMA advancement through window data regions.
constexpr int64_t TOPO_TYPE_MTE = 0U;  // mte
constexpr int64_t TOPO_TYPE_URMA = 1U; // urma

HOST_DEVICE int64_t CalcUrmaSyncCountOffset(int64_t epWorldSize)
{
    int64_t rankSyncSize = epWorldSize * PEERMEM_SYNC_SLOT_SIZE;
    return rankSyncSize > PEERMEM_MIN_RANK_SYNC_SIZE ? rankSyncSize : PEERMEM_MIN_RANK_SYNC_SIZE;
}

HOST_DEVICE int64_t CalcPeermemDataOffset(int64_t topoType, int64_t epWorldSize)
{
    if (topoType == TOPO_TYPE_URMA) {
        return Ops::Base::CeilAlign(CalcUrmaSyncCountOffset(epWorldSize) + PEERMEM_SYNC_COUNT_REGION_SIZE, ALIGN_512);
    }
    return PEERMEM_DATA_OFFSET;
}

// ============================ Region sizes shared by host and device ============================

// URMA layered execution still uses mask slots; MTE Wave no longer uses this layout.
HOST_DEVICE int64_t CalcDispatchMaskAlignSizeBy(int64_t numMaxTokensPerRank, int64_t topK)
{
    int64_t sendTotalNum = numMaxTokensPerRank * topK;
    int64_t alignedRouteCount = Ops::Base::CeilAlign(sendTotalNum * static_cast<int64_t>(sizeof(int32_t)), ALIGN_256) /
                                static_cast<int64_t>(sizeof(int32_t));
    return Ops::Base::CeilAlign(alignedRouteCount / static_cast<int64_t>(BITS_PER_BYTE), ALIGN_32);
}

HOST_DEVICE int64_t CalcDispatchMaskAlignSize(const MegaFusedMoeTilingData *tilingData)
{
    return CalcDispatchMaskAlignSizeBy(static_cast<int64_t>(tilingData->numMaxTokensPerRank),
                                       static_cast<int64_t>(tilingData->topK));
}

// Each (localExpert, srcRank) slot directly stores ordered topkIndex values.
// Each token has distinct topK IDs, so an expert receives at most numMaxTokensPerRank indices from one source.
HOST_DEVICE int64_t CalcDispatchRouteIndexAlignSize(const MegaFusedMoeTilingData *tilingData)
{
    return Ops::Base::CeilAlign(
        static_cast<int64_t>(tilingData->numMaxTokensPerRank) * static_cast<int64_t>(sizeof(int32_t)), ALIGN_32);
}

// Compact route slots no longer contain trailing counts; counts use the separate contiguous table below.
HOST_DEVICE int64_t CalcRouteIndexRecvSize(int64_t routeIndexAlignSize, int64_t moeExpertPerRank, int64_t epWorldSize)
{
    return Ops::Base::CeilAlign(moeExpertPerRank * epWorldSize * routeIndexAlignSize, ALIGN_512);
}

HOST_DEVICE int64_t CalcMaskRecvSize(int64_t maskAlignSize, int64_t moeExpertPerRank, int64_t epWorldSize)
{
    int64_t maskSlotSize = maskAlignSize + ALIGN_32;
    return Ops::Base::CeilAlign(moeExpertPerRank * epWorldSize * maskSlotSize, ALIGN_512);
}

// The separate raw-count table is indexed by [localExpert][sourceRank] for receiver prefix-sum construction.
HOST_DEVICE int64_t CalcExpertCountRecvSize(int64_t moeExpertPerRank, int64_t epWorldSize)
{
    return Ops::Base::CeilAlign(moeExpertPerRank * epWorldSize * static_cast<int64_t>(sizeof(int32_t)), ALIGN_512);
}

// A quantized token record contains data + MX scales (+ topK weights for prefetch), aligned to 32B.
HOST_DEVICE int64_t CalcQuantTokenScaleBytes(int64_t h, uint32_t elemsPerByte, int64_t topK, bool topkWeightsPrefetch)
{
    uint32_t mxScaleNum = Ops::Base::CeilDiv(static_cast<uint32_t>(h), static_cast<uint32_t>(ALIGN_32));
    uint32_t dataBytes =
        Ops::Base::CeilAlign(static_cast<uint32_t>(h) / elemsPerByte, static_cast<uint32_t>(ALIGN_256)) *
        static_cast<uint32_t>(sizeof(int8_t));
    uint32_t scaleBytes = mxScaleNum * static_cast<uint32_t>(sizeof(int8_t));
    uint32_t tokenScaleBytes = Ops::Base::CeilAlign(dataBytes + scaleBytes, static_cast<uint32_t>(ALIGN_32));
    if (topkWeightsPrefetch) {
        uint32_t weightBytes = Ops::Base::CeilAlign(static_cast<uint32_t>(topK) * static_cast<uint32_t>(sizeof(float)),
                                                    static_cast<uint32_t>(ALIGN_32));
        tokenScaleBytes = Ops::Base::CeilAlign(tokenScaleBytes + weightBytes, static_cast<uint32_t>(ALIGN_32));
    }
    return static_cast<int64_t>(tokenScaleBytes);
}

// Bytes per combine receive record must match the kernel InitCombineBuffers record layout.
HOST_DEVICE int64_t CalcCombineTokenBytes(int64_t h, int64_t yDtypeSize, bool isQuantCombine)
{
    if (!isQuantCombine) {
        return h * yDtypeSize;
    }
    int64_t tokenStorageBytes = Ops::Base::CeilAlign(h, ALIGN_256);
    int64_t scaleCount = Ops::Base::CeilDiv(h, static_cast<int64_t>(MXFP_SCALE_GROUP_NUM));
    int64_t storedScaleBytes = Ops::Base::CeilAlign(scaleCount, static_cast<int64_t>(MXFP_MULTI_BASE_SIZE));
    return Ops::Base::CeilAlign(tokenStorageBytes + storedScaleBytes, ALIGN_32);
}

// Inputs to total window-size calculation, used by host tiling to validate cclBufferSize.
struct PeermemSizeParams {
    int64_t numMaxTokensPerRank;
    int64_t topK;
    int64_t h;
    int64_t moeExpertPerRank;
    int64_t epWorldSize;
    int64_t yDtypeSize;
    uint32_t elemsPerByte;
    bool topkWeightsPrefetch;
    bool isQuantCombine;
    int64_t topoType;
    int64_t serverNum;
    int64_t attentionRanks;
    int64_t attnRanksPerDp = 1;
};

// Peermem region sizes shared by host diagnostics and minimum-window checks to avoid duplicate formulas.
struct PeermemLayoutSizes {
    int64_t dataOffset;
    int64_t maskAlignSize;
    int64_t maskRecvSize;
    int64_t routeTaskMetaSize;
    int64_t expertCountRecvSize;
    int64_t tokenScaleBytes;
    int64_t relayDataSize;
    int64_t relayFlagSize;
    int64_t dispatchRecordAreaSize;
    int64_t combineTokenBytes;
    int64_t combineSendSize;
};

HOST_DEVICE PeermemLayoutSizes CalcPeermemLayoutSizes(const PeermemSizeParams &params)
{
    PeermemLayoutSizes sizes{};
    sizes.dataOffset = CalcPeermemDataOffset(params.topoType, params.epWorldSize);
    sizes.maskAlignSize = CalcDispatchMaskAlignSizeBy(params.numMaxTokensPerRank, params.topK);
    if (params.topoType == TOPO_TYPE_MTE) {
        int64_t routeIndexAlignSize =
            Ops::Base::CeilAlign(params.numMaxTokensPerRank * static_cast<int64_t>(sizeof(int32_t)), ALIGN_32);
        sizes.maskRecvSize = CalcRouteIndexRecvSize(routeIndexAlignSize, params.moeExpertPerRank, params.attentionRanks);
    } else {
        sizes.maskRecvSize = CalcMaskRecvSize(sizes.maskAlignSize, params.moeExpertPerRank, params.epWorldSize);
    }
    sizes.routeTaskMetaSize = params.topoType == TOPO_TYPE_MTE ?
        static_cast<int64_t>(AfdAsyncLayer::TaskAreaBytes(static_cast<uint32_t>(params.attentionRanks))) : 0;
    sizes.expertCountRecvSize = CalcExpertCountRecvSize(params.moeExpertPerRank,
        params.topoType == TOPO_TYPE_MTE ? params.attentionRanks : params.epWorldSize);
    sizes.tokenScaleBytes =
        CalcQuantTokenScaleBytes(params.h, params.elemsPerByte, params.topK, params.topkWeightsPrefetch);
    sizes.dispatchRecordAreaSize = Ops::Base::CeilAlign(params.numMaxTokensPerRank * sizes.tokenScaleBytes, ALIGN_512);
    if (params.topoType == TOPO_TYPE_URMA) {
        int64_t relayRecordBytes = Ops::Base::CeilAlign(sizes.tokenScaleBytes, ALIGN_512);
        sizes.relayDataSize =
            Ops::Base::CeilAlign(params.numMaxTokensPerRank * relayRecordBytes * params.serverNum, ALIGN_512);
        sizes.relayFlagSize = Ops::Base::CeilAlign(
            params.serverNum * params.numMaxTokensPerRank * static_cast<int64_t>(sizeof(uint64_t)), ALIGN_512);
        sizes.dispatchRecordAreaSize = sizes.relayDataSize + sizes.relayFlagSize;
    }
    sizes.combineTokenBytes = CalcCombineTokenBytes(params.h, params.yDtypeSize, params.isQuantCombine);
    sizes.combineSendSize =
        Ops::Base::CeilAlign(params.numMaxTokensPerRank * params.topK * sizes.combineTokenBytes, ALIGN_512);
    return sizes;
}

/*
 * Minimum peermem window bytes, derived from the same region offsets as the PeermemInfo constructor below:
 *   MTE uses the end offset of the role's final region; URMA sums regions in the original order.
 * Host tiling uses this to validate cclBufferSize instead of maintaining separate layout formulas.
 */
HOST_DEVICE int64_t CalcPeermemLeastSize(const PeermemSizeParams &params)
{
    PeermemLayoutSizes sizes = CalcPeermemLayoutSizes(params);
    if (params.topoType == TOPO_TYPE_MTE) {
        int64_t claimWords = 1 + params.attentionRanks / params.attnRanksPerDp;
        return AfdAsync::MteOffsets(sizes).ffnEnd +
               Ops::Base::CeilAlign(claimWords * static_cast<int64_t>(sizeof(int32_t)), ALIGN_512);
    }
    return sizes.dataOffset + sizes.maskRecvSize + sizes.routeTaskMetaSize + sizes.expertCountRecvSize + sizes.dispatchRecordAreaSize +
           sizes.combineSendSize;
}

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
// Device-side region bases; advancement order matches the regions in CalcPeermemLeastSize above.
struct PeermemInfo {
    AfdAsync::MteWindowOffsets mte{};
    GM_ADDR rankSyncInWorldPtr{nullptr};
    GM_ADDR maskRecvPtr{nullptr};
    GM_ADDR routeTaskMetaPtr{nullptr};
    GM_ADDR expertCountRecvPtr{nullptr};
    GM_ADDR quantTokenScalePtr{nullptr};
    GM_ADDR dispatchReceivePtr{nullptr};
    GM_ADDR dispatchFlagPtr{nullptr};
    GM_ADDR combineSendPtr{nullptr};

    __aicore__ inline PeermemInfo() = default;
    __aicore__ inline PeermemInfo(GM_ADDR base, const MegaFusedMoeTilingData *tilingData, uint32_t elemsPerByte = 1,
                                  uint32_t serverNum = 1)
    {
        PeermemSizeParams params{};
        params.numMaxTokensPerRank = static_cast<int64_t>(tilingData->numMaxTokensPerRank);
        params.topK = static_cast<int64_t>(tilingData->topK);
        params.h = static_cast<int64_t>(tilingData->h);
        params.moeExpertPerRank = static_cast<int64_t>(tilingData->moeExpertPerRank);
        params.epWorldSize = static_cast<int64_t>(tilingData->epWorldSize);
        params.yDtypeSize = static_cast<int64_t>(sizeof(bfloat16_t));
        params.elemsPerByte = elemsPerByte;
        params.topkWeightsPrefetch = tilingData->topkWeightsPrefetch == 1;
        params.isQuantCombine = tilingData->combineQuantMode != COMBINE_NO_QUANT;
        params.topoType = tilingData->topoType;
        params.attentionRanks = tilingData->splitAttentionRanks;
        params.serverNum = static_cast<int64_t>(serverNum);
        PeermemLayoutSizes sizes = CalcPeermemLayoutSizes(params);

        rankSyncInWorldPtr = base;
        if (params.topoType == TOPO_TYPE_MTE) {
            mte = AfdAsync::MteOffsets(sizes);
            maskRecvPtr = base + mte.routes;
            routeTaskMetaPtr = base + mte.taskMeta;
            expertCountRecvPtr = base + mte.counts;
            return;
        }
        int64_t offset = sizes.dataOffset;
        maskRecvPtr = base + offset;
        offset += sizes.maskRecvSize;

        expertCountRecvPtr = base + offset;
        offset += sizes.expertCountRecvSize;

        if (tilingData->topoType == TOPO_TYPE_URMA) {
            dispatchReceivePtr = base + offset;
            offset += sizes.relayDataSize;
            dispatchFlagPtr = base + offset;
            offset += sizes.relayFlagSize;
        }
        combineSendPtr = base + offset;
    }
};
#endif

} // namespace MegaFusedMoeImpl

#endif // MEGA_FUSED_MOE_PEERMEM_H
