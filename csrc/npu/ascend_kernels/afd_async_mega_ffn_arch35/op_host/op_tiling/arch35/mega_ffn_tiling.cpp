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
 * Description: Compute host tiling parameters and workspace requirements.
 * Create: 2026-11-16
 * Note: MIT covers the adaptations; original CANN code retains its notice above.
 * History: 2026-11-30 distinguish MIT adaptations and normalize English comments.
 */

#include "mega_host_compat.h"
#include "mega_sequence_limit.h"
#include "mega_pair_plan_contract.h"
#include <vector>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <limits>

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "graph/utils/type_utils.h"
#include "register/op_def_registry.h"
#include "platform/platform_infos_def.h"
// ### PATCH START: AFD merged source layout
#include "../../../op_kernel/afd_async_mega_ffn_tiling.h"
// ### PATCH END: AFD merged source layout
// ### PATCH START: AFD merged source layout
#include "../../../op_kernel/afd_async_mega_ffn_tiling_key.h"
// ### PATCH END: AFD merged source layout
#include "../../../op_kernel/arch35/common/mega_ffn_constants.h"
#include "../../../op_kernel/arch35/common/mega_ffn_workspace.h"

using namespace Mc2Tiling;
using namespace AscendC;
using namespace MegaFusedMoeImpl;
namespace optiling {
namespace {
constexpr uint32_t GMM_TILE_N = 256U;
constexpr uint32_t GMM1_MIN_LOGICAL_TILES_PER_CORE = 4U;
constexpr int64_t GMM_TILE_STATUS_COUNT_ALIGN = 16LL;

static uint32_t WeightTensorCount(const gert::TilingContext *context, uint32_t input)
{
    uint32_t count = 0U;
    while (count < AfdAsyncLayer::MAX_TENSORS && context->GetDynamicInputShape(input, count) != nullptr) {
        ++count;
    }
    return context->GetDynamicInputShape(input, count) == nullptr ? count : 0U;
}

// Descriptor-only validation: the current task layer remains device-resident.
static bool CheckWeightBank(const gert::TilingContext *context, MegaFusedMoeTilingData *td)
{
    uint32_t count = WeightTensorCount(context, 1U);
    td->weightLayerCount = AfdAsyncLayer::LayerCount(count, td->moeExpertPerRank, td->isPerExpertWeightTensor);
    if (td->weightLayerCount == 0U) { return false; }
    std::vector<std::vector<int64_t>> dimensions{
        {td->hiddenDim, td->h}, {td->h, td->hiddenDim / 2},
        {td->hiddenDim, td->h / 64, 2}, {td->h, td->hiddenDim / 2 / 64, 2}};
    for (uint32_t input = 1U; input <= 4U; ++input) {
        if (WeightTensorCount(context, input) != count) { return false; }
        const auto *firstDesc = context->GetDynamicInputDesc(input, 0U);
        if (firstDesc == nullptr) { return false; }
        auto expected = dimensions[input - 1U];
        if (!td->isPerExpertWeightTensor) { expected.insert(expected.begin(), td->moeExpertPerRank); }
        for (uint32_t tensor = 0U; tensor < count; ++tensor) {
            const auto *shape = context->GetDynamicInputShape(input, tensor);
            const auto *desc = context->GetDynamicInputDesc(input, tensor);
            if (shape == nullptr || desc == nullptr || desc->GetDataType() != firstDesc->GetDataType() ||
                desc->GetStorageFormat() != firstDesc->GetStorageFormat() ||
                shape->GetOriginShape().GetDimNum() != expected.size()) { return false; }
            for (size_t dim = 0; dim < expected.size(); ++dim) {
                if (shape->GetOriginShape().GetDim(dim) != expected[dim]) { return false; }
            }
        }
    }
    return true;
}

uint32_t CalcMGroupsPerWave(const MegaFusedMoeTilingData *tilingData, uint32_t aicNum)
{
    if (tilingData->hiddenDim == 0U || tilingData->h == 0U || aicNum == 0U) {
        return 1U;
    }

    /*
     * hiddenDim includes gate and up. Interleaved mode schedules at least four independent N tiles per core;
     * non-interleaved mode pairs gate/up per physical task, so two physical tasks also represent four logical N tiles.
     * hiddenDim is validated as a multiple of GMM_TILE_N (256). CeilDiv's tail tile for the
     * non-interleaved half-width affects only wave-size estimates, not correctness; both modes use this formula.
     */
    uint64_t gmm1LogicalTilesPerMGroup = ops::CeilDiv<uint64_t>(tilingData->hiddenDim, GMM_TILE_N);
    uint64_t gmm2TilesPerMGroup = ops::CeilDiv<uint64_t>(tilingData->h, GMM_TILE_N);
    uint64_t gmm1RequiredMGroups = ops::CeilDiv<uint64_t>(
        static_cast<uint64_t>(aicNum) * GMM1_MIN_LOGICAL_TILES_PER_CORE, gmm1LogicalTilesPerMGroup);
    uint64_t gmm2RequiredMGroups = ops::CeilDiv<uint64_t>(static_cast<uint64_t>(aicNum), gmm2TilesPerMGroup);
    return static_cast<uint32_t>(std::max(gmm1RequiredMGroups, gmm2RequiredMGroups));
}
static void SetPrefetchAndWaveParams(MegaFusedMoeTilingData *tilingData, const uint32_t aicNum)
{
    // Maximum GMM1 tile-status entries per expert, used only by the prefetch software-synchronization path.
    // Non-interleaved scheduling visits hiddenDim / 2; interleaved scheduling visits all of hiddenDim.
    // Reserve the full width for both clencode modes so interleaved status writes cannot overlap the next expert.
    tilingData->maxTilesPerExpert = 0;
    if (tilingData->topkWeightsPrefetch == 1) {
        int64_t maxSchedulerN = static_cast<int64_t>(tilingData->hiddenDim);
        int64_t maxTilesM = ops::CeilDiv(static_cast<int64_t>(tilingData->maxOutputSize), static_cast<int64_t>(256));
        int64_t maxTilesN = ops::CeilDiv(maxSchedulerN, static_cast<int64_t>(256));
        tilingData->maxTilesPerExpert =
            static_cast<uint32_t>(ops::CeilAlign(maxTilesM * maxTilesN, GMM_TILE_STATUS_COUNT_ALIGN));
    }

    tilingData->mGroupsPerWave = CalcMGroupsPerWave(tilingData, aicNum);
}
static uint32_t CalcDispatchCopyBufferBytes(const MegaFusedMoeTilingData *tilingData, uint32_t activationElementsPerByte)
{
    // copyBufferBytes is the quantized-token and scale copy area in each dispatch slot.
    uint32_t quantTokenBytes =
        ops::CeilAlign(tilingData->h / activationElementsPerByte, static_cast<uint32_t>(ALIGN_256));
    uint32_t quantScaleAlignBytes = ops::CeilAlign(
        ops::CeilDiv(tilingData->h, static_cast<uint32_t>(ALIGN_32)) * static_cast<uint32_t>(sizeof(int8_t)),
        static_cast<uint32_t>(ALIGN_32));
    uint32_t copyBufferBytes = quantTokenBytes + quantScaleAlignBytes;
    if (tilingData->topkWeightsPrefetch == 1) {
        uint32_t weightBytes =
            ops::CeilAlign(static_cast<uint32_t>(tilingData->topK * sizeof(float)), static_cast<uint32_t>(ALIGN_32));
        copyBufferBytes += weightBytes;
    }
    return copyBufferBytes;
}

/*
 * Compute fixed dispatch UB usage, independent of ring depth and route batch size.
 */
static uint32_t CalcDispatchFixedBufferBytes(const MegaFusedMoeTilingData *tilingData)
{
    // fixedBufferBytes includes cumsumInfoTensor_ and expertTokenNumsOutTensor_.
    uint32_t fixedBufferBytes =
        static_cast<uint32_t>(ops::CeilAlign(
            static_cast<uint64_t>(tilingData->epWorldSize) * tilingData->moeExpertPerRank * sizeof(int32_t),
            static_cast<uint64_t>(ALIGN_32))) +
        static_cast<uint32_t>(ops::CeilAlign(static_cast<uint64_t>(tilingData->moeExpertPerRank) * sizeof(int32_t),
                                             static_cast<uint64_t>(ALIGN_32)));
    return fixedBufferBytes;
}

/*
 * Allocate dispatch UB in two steps:
 *   First choose a conservative route batch and use the remaining UB for ring slots to deepen the pipeline.
 *   Then fix the ring depth and enlarge the route batch with spare UB to reduce the number of batches.
 * Use saturating subtraction to prevent unsigned underflow; cap bufferCount before enforcing the minimum ring depth.
 */
static void SelectDispatchRingAndRouteBatch(MegaFusedMoeDispatchBufferConfig &bufferConfig, uint64_t sendTotalNum,
                                            uint64_t alignedTotalRouteItems, uint32_t fixedBufferBytes,
                                            uint32_t dispatchSlotBytes, uint32_t availableUbBytes)
{
    // Step 1: determine ring depth using the baseline batch.
    bufferConfig.routeItemsPerBatch =
        static_cast<int32_t>(std::min(alignedTotalRouteItems, static_cast<uint64_t>(BASE_RECV_ROUTE_ITEMS_PER_BATCH)));
    bufferConfig.routeBatchCount =
        static_cast<int32_t>(ops::CeilDiv(sendTotalNum, static_cast<uint64_t>(bufferConfig.routeItemsPerBatch)));

    // MTE receive keeps one int32 batch of valid topK indices, without a mask or second index tensor.
    // routeIndexBufferBytes is the size of that valid-index tensor.
    uint32_t routeIndexBufferBytes =
        static_cast<uint32_t>(bufferConfig.routeItemsPerBatch) * static_cast<uint32_t>(sizeof(int32_t));
    // bytesWithoutDispatchSlots includes fixed count/prefix storage and one valid-index tensor.
    uint32_t bytesWithoutDispatchSlots = fixedBufferBytes + routeIndexBufferBytes;
    // dispatchSlotBudgetBytes is the UB remaining for dispatch slots after non-ring tensors.
    uint32_t dispatchSlotBudgetBytes =
        availableUbBytes > bytesWithoutDispatchSlots ? availableUbBytes - bytesWithoutDispatchSlots : 0U;
    bufferConfig.bufferCount = static_cast<int32_t>(dispatchSlotBudgetBytes / dispatchSlotBytes);
    bufferConfig.bufferCount = std::min(bufferConfig.bufferCount, MAX_DISPATCH_BUFFER_COUNT);
    bufferConfig.bufferCount = std::max(bufferConfig.bufferCount, MIN_DISPATCH_BUFFER_COUNT);

    // Step 2: fix ring depth and enlarge the route batch with remaining UB.
    if (static_cast<uint64_t>(bufferConfig.routeItemsPerBatch) < sendTotalNum) {
        // fixedBytesWithDispatchSlots includes fixed tensors and all selected dispatch slots.
        uint32_t fixedBytesWithDispatchSlots =
            fixedBufferBytes + static_cast<uint32_t>(bufferConfig.bufferCount) * dispatchSlotBytes;
        // routeItemBudgetBytes is the UB available for the valid-index tensor.
        uint32_t routeItemBudgetBytes =
            availableUbBytes > fixedBytesWithDispatchSlots ? availableUbBytes - fixedBytesWithDispatchSlots : 0U;
        uint32_t expandedRouteItems = routeItemBudgetBytes / static_cast<uint32_t>(sizeof(int32_t));
        expandedRouteItems = expandedRouteItems / static_cast<uint32_t>(ALIGN_256) * ALIGN_256;
        expandedRouteItems =
            static_cast<uint32_t>(std::min(static_cast<uint64_t>(expandedRouteItems), alignedTotalRouteItems));
        if (expandedRouteItems > static_cast<uint32_t>(bufferConfig.routeItemsPerBatch)) {
            bufferConfig.routeItemsPerBatch = static_cast<int32_t>(expandedRouteItems);
            bufferConfig.routeBatchCount = static_cast<int32_t>(
                ops::CeilDiv(sendTotalNum, static_cast<uint64_t>(bufferConfig.routeItemsPerBatch)));
        }
    }
}

static MegaFusedMoeDispatchBufferConfig CalcDispatchBufferConfig(const MegaFusedMoeTilingData *tilingData,
                                                            uint32_t activationElementsPerByte,
                                                            uint32_t availableUbBytes)
{
    MegaFusedMoeDispatchBufferConfig bufferConfig{};
    uint64_t sendTotalNum = static_cast<uint64_t>(tilingData->numMaxTokensPerRank);
    uint64_t alignedTotalRouteItems = ops::CeilAlign(sendTotalNum, static_cast<uint64_t>(ALIGN_256));
    uint32_t copyBufferBytes = CalcDispatchCopyBufferBytes(tilingData, activationElementsPerByte);
    bufferConfig.copyBufferBytes = copyBufferBytes;
    uint32_t fixedBufferBytes = CalcDispatchFixedBufferBytes(tilingData);
    // Each dispatch ring slot holds a token/scale copy buffer and one 32B triple.
    uint32_t dispatchSlotBytes = copyBufferBytes + static_cast<uint32_t>(ALIGN_32);

    SelectDispatchRingAndRouteBatch(bufferConfig, sendTotalNum, alignedTotalRouteItems, fixedBufferBytes,
                                    dispatchSlotBytes, availableUbBytes);
    return bufferConfig;
}

static uint64_t CalcTopkValidIndexRingSlotBytes(uint32_t routeItemsPerBatch, uint32_t topK)
{
    // routeItemsPerBatch is aligned to 256 items, but topK may not divide 256, so later batches can start
    // inside a token's topK segment. Its experts are distinct, so each expert matches at most one index per token.
    // A batch spans at most CeilDiv(routeItemsPerBatch + topK - 1, topK) tokens; reserve slots for that bound.
    uint64_t maxMatchedRouteItems =
        ops::CeilDiv(static_cast<uint64_t>(routeItemsPerBatch) + topK - 1U, static_cast<uint64_t>(topK));
    uint64_t validIndexBytes = ops::CeilAlign(maxMatchedRouteItems * sizeof(int32_t), static_cast<uint64_t>(ALIGN_32));
    return static_cast<uint64_t>(routeItemsPerBatch) / BITS_PER_BYTE + validIndexBytes;
}

// MTE Wave producer: each ring slot stores a temporary compare mask and this expert's valid topK indices.
static MegaFusedMoeSendMaskBufferConfig CalcTopkValidIndexBufferConfig(const MegaFusedMoeTilingData *tilingData,
                                                                  uint32_t fixedBufferBytes, uint32_t ownedExpertCount,
                                                                  uint32_t availableUbBytes)
{
    MegaFusedMoeSendMaskBufferConfig bufferConfig{};
    // sendTotalNum bounds valid topK indices across all experts, not tokens. Partition send batches using
    // the numMaxTokensPerRank * topK capacity so all ranks use the same batch count; the kernel clips
    // each batch to this rank's actual bs * topK extent.
    uint64_t sendTotalNum = static_cast<uint64_t>(tilingData->numMaxTokensPerRank) * tilingData->topK;
    uint64_t alignedTotalRouteItems = ops::CeilAlign(sendTotalNum, static_cast<uint64_t>(ALIGN_256));

    // Stage 1: determine route ring depth using the baseline batch.
    bufferConfig.routeItemsPerBatch =
        static_cast<int32_t>(std::min(alignedTotalRouteItems, static_cast<uint64_t>(BASE_SEND_ROUTE_ITEMS_PER_BATCH)));
    bufferConfig.routeBatchCount =
        static_cast<int32_t>(ops::CeilDiv(sendTotalNum, static_cast<uint64_t>(bufferConfig.routeItemsPerBatch)));
    bufferConfig.bufferBytes = static_cast<uint32_t>(
        CalcTopkValidIndexRingSlotBytes(static_cast<uint32_t>(bufferConfig.routeItemsPerBatch), tilingData->topK));

    // topkIdsTensor and the gather output each occupy one int32 route batch.
    uint32_t routeIndexBufferBytes =
        static_cast<uint32_t>(bufferConfig.routeItemsPerBatch) * static_cast<uint32_t>(sizeof(int32_t));
    uint32_t bytesWithoutRouteBuffers = fixedBufferBytes + 2U * routeIndexBufferBytes;
    // routeBufferBudgetBytes is the UB left for ring slots after fixed tensors and two route tensors.
    uint32_t routeBufferBudgetBytes =
        availableUbBytes > bytesWithoutRouteBuffers ? availableUbBytes - bytesWithoutRouteBuffers : 0U;
    bufferConfig.bufferCount = static_cast<int32_t>(routeBufferBudgetBytes / bufferConfig.bufferBytes);
    bufferConfig.bufferCount = std::min(bufferConfig.bufferCount, MAX_SEND_MASK_BUFFER_COUNT);

    // Ring depth beyond this core's actual send count adds no pipeline overlap.
    uint64_t routePushCount = static_cast<uint64_t>(bufferConfig.routeBatchCount) * ownedExpertCount;
    if (routePushCount > 0U && static_cast<uint64_t>(bufferConfig.bufferCount) > routePushCount) {
        bufferConfig.bufferCount = static_cast<int32_t>(routePushCount);
    }
    bufferConfig.bufferCount = std::max(bufferConfig.bufferCount, MIN_SEND_MASK_BUFFER_COUNT);

    // Stage 2: fix ring depth and enlarge the route batch, accounting for valid topK index storage.
    if (static_cast<uint64_t>(bufferConfig.routeItemsPerBatch) < sendTotalNum) {
        // Reserve 32B alignment and batch-boundary slack per slot; use remaining UB for batch-dependent data.
        uint64_t fixedBytesWithRoutePadding =
            static_cast<uint64_t>(fixedBufferBytes) +
            static_cast<uint64_t>(bufferConfig.bufferCount) * (ALIGN_32 + 2U * sizeof(int32_t));
        uint64_t routeItemBudgetBytes =
            availableUbBytes > fixedBytesWithRoutePadding ? availableUbBytes - fixedBytesWithRoutePadding : 0U;
        // Each route tensor uses 32 bits/item; each ring slot uses a 1-bit mask and about 32/topK bits for valid indices.
        uint64_t expandedRouteItems =
            routeItemBudgetBytes * BITS_PER_BYTE /
            (2U * sizeof(int32_t) * BITS_PER_BYTE + static_cast<uint64_t>(bufferConfig.bufferCount) +
             ops::CeilDiv(static_cast<uint64_t>(bufferConfig.bufferCount) * sizeof(int32_t) * BITS_PER_BYTE,
                          static_cast<uint64_t>(tilingData->topK)));
        expandedRouteItems = expandedRouteItems / ALIGN_256 * ALIGN_256;
        expandedRouteItems = std::min(expandedRouteItems, alignedTotalRouteItems);
        if (expandedRouteItems > static_cast<uint64_t>(bufferConfig.routeItemsPerBatch)) {
            bufferConfig.routeItemsPerBatch = static_cast<int32_t>(expandedRouteItems);
            bufferConfig.routeBatchCount = static_cast<int32_t>(
                ops::CeilDiv(sendTotalNum, static_cast<uint64_t>(bufferConfig.routeItemsPerBatch)));
            bufferConfig.bufferBytes = static_cast<uint32_t>(
                CalcTopkValidIndexRingSlotBytes(static_cast<uint32_t>(expandedRouteItems), tilingData->topK));
        }
    }
    return bufferConfig;
}

/*
 * Compute unpermute slot/scale sizes: per-token BF16 input, FP32 computation and combine-quant scale expansion.
 * Return dataSlotBytes and scaleBytes through output parameters for both allocation stages.
 */
static void CalcUnpermuteSlotAndScaleBytes(const MegaFusedMoeTilingData *tilingData,
                                           MegaFusedMoeUnpermuteBufferConfig &bufferConfig, uint32_t &dataSlotBytes,
                                           uint32_t &scaleBytes)
{
    uint32_t bf16SlotBytes = static_cast<uint32_t>(
        ops::CeilAlign(static_cast<uint64_t>(tilingData->h) * sizeof(uint16_t), static_cast<uint64_t>(ALIGN_32)));
    uint32_t fp32SlotBytes = static_cast<uint32_t>(
        ops::CeilAlign(static_cast<uint64_t>(tilingData->h) * sizeof(float), static_cast<uint64_t>(ALIGN_32)));
    // dataSlotBytes combines the BF16 input and FP32 computation areas for one token.
    dataSlotBytes = bf16SlotBytes + fp32SlotBytes;
    bufferConfig.bf16SlotElementCount = bf16SlotBytes / sizeof(uint16_t);
    bufferConfig.fp32SlotElementCount = fp32SlotBytes / sizeof(float);

    // scaleBytes is the BF16/FP32 scale expansion storage for combine quantization.
    scaleBytes = 0U;
    if (tilingData->combineQuantMode != COMBINE_NO_QUANT) {
        uint32_t scaleElementCount = (tilingData->h + ALIGN_32 - 1U) / ALIGN_32;
        scaleBytes = static_cast<uint32_t>(ops::CeilAlign(
                         static_cast<uint64_t>(scaleElementCount) * sizeof(uint16_t) * DEQUANT_BF16_SCALE_EXPANSION,
                         static_cast<uint64_t>(ALIGN_32))) +
                     static_cast<uint32_t>(ops::CeilAlign(
                         static_cast<uint64_t>(scaleElementCount) * sizeof(float) * DEQUANT_FP32_SCALE_EXPANSION,
                         static_cast<uint64_t>(ALIGN_32)));
    }
}

/*
 * Recompute unpermute weight storage from the element count: always allocate the FP32 area, and allocate
 * conversion scratch only when needed. Both stages reuse this after determining tokensPerBatch.
 */
static void SetUnpermuteWeightBufferBytes(MegaFusedMoeUnpermuteBufferConfig &bufferConfig, uint32_t weightElementCount,
                                          uint32_t topKWeightsConversionElementBytes)
{
    bufferConfig.topKWeightsBufferBytes = static_cast<uint32_t>(
        ops::CeilAlign(static_cast<uint64_t>(weightElementCount) * sizeof(float), static_cast<uint64_t>(ALIGN_32)));
    if (topKWeightsConversionElementBytes > 0U) {
        bufferConfig.topKWeightsConversionBufferBytes = static_cast<uint32_t>(
            ops::CeilAlign(static_cast<uint64_t>(weightElementCount) * topKWeightsConversionElementBytes,
                           static_cast<uint64_t>(ALIGN_32)));
    }
}

static MegaFusedMoeUnpermuteBufferConfig CalcUnpermuteBufferConfig(const MegaFusedMoeTilingData *tilingData,
                                                              uint32_t coreTokenCount,
                                                              uint32_t topKWeightsConversionElementBytes,
                                                              uint32_t availableUbBytes)
{
    MegaFusedMoeUnpermuteBufferConfig bufferConfig{};
    if (coreTokenCount == 0U) {
        return bufferConfig;
    }

    uint32_t dataSlotBytes = 0U;
    uint32_t scaleBytes = 0U;
    CalcUnpermuteSlotAndScaleBytes(tilingData, bufferConfig, dataSlotBytes, scaleBytes);

    // Step 1: size tokens/weights from the baseline weight batch, then allocate input ring slots with remaining UB.
    uint32_t baseTokensPerBatch = UNPERMUTE_WEIGHT_ITEMS_PER_BATCH / tilingData->topK;
    bufferConfig.tokensPerBatch = static_cast<int32_t>(std::min(baseTokensPerBatch, coreTokenCount));
    uint32_t weightElementCount = static_cast<uint32_t>(bufferConfig.tokensPerBatch) * tilingData->topK;
    SetUnpermuteWeightBufferBytes(bufferConfig, weightElementCount, topKWeightsConversionElementBytes);

    // bytesBeforeInputBuffers includes weights, scales and one accumulation/output data slot.
    uint32_t bytesBeforeInputBuffers = bufferConfig.topKWeightsBufferBytes +
                                       bufferConfig.topKWeightsConversionBufferBytes + scaleBytes + dataSlotBytes;
    uint32_t inputBufferBudgetBytes =
        availableUbBytes > bytesBeforeInputBuffers ? availableUbBytes - bytesBeforeInputBuffers : 0U;
    bufferConfig.inputBufferCount = static_cast<int32_t>(inputBufferBudgetBytes / dataSlotBytes);
    bufferConfig.inputBufferCount = std::min(bufferConfig.inputBufferCount, MAX_UNPERMUTE_INPUT_BUFFER_COUNT);
    int32_t accumulationItemCount =
        bufferConfig.tokensPerBatch * static_cast<int32_t>(tilingData->topK + tilingData->sharedExpertNum);
    bufferConfig.inputBufferCount = std::min(bufferConfig.inputBufferCount, accumulationItemCount);
    bufferConfig.inputBufferCount = std::max(bufferConfig.inputBufferCount, MIN_UNPERMUTE_INPUT_BUFFER_COUNT);

    // Step 2: fix ring depth and enlarge the weight batch with spare UB.
    if (baseTokensPerBatch < coreTokenCount) {
        // fixedBytes includes scales, one accumulation/output slot and all selected input slots.
        uint32_t fixedBytes = scaleBytes + (static_cast<uint32_t>(bufferConfig.inputBufferCount) + 1U) * dataSlotBytes;
        // weightBudgetBytes is available for FP32 weights and optional conversion scratch.
        uint32_t weightBudgetBytes = availableUbBytes - fixedBytes - UNPERMUTE_WEIGHT_ALIGNMENT_RESERVE_BYTES;
        uint32_t weightBytesPerToken =
            tilingData->topK * (static_cast<uint32_t>(sizeof(float)) + topKWeightsConversionElementBytes);
        uint32_t expandedTokensPerBatch = std::min(weightBudgetBytes / weightBytesPerToken, coreTokenCount);
        if (expandedTokensPerBatch > static_cast<uint32_t>(bufferConfig.tokensPerBatch)) {
            bufferConfig.tokensPerBatch = static_cast<int32_t>(expandedTokensPerBatch);
            weightElementCount = expandedTokensPerBatch * tilingData->topK;
            SetUnpermuteWeightBufferBytes(bufferConfig, weightElementCount, topKWeightsConversionElementBytes);
        }
    }
    return bufferConfig;
}

static uint64_t CalcCombineSyncSlotCountPerExpert(const MegaFusedMoeTilingData *tilingData)
{
    // MTE uses per-expert AIC-ready entries; the group counter serves quantized and unquantized URMA layered Combine.
    if (tilingData->topoType != TOPO_TYPE_URMA || tilingData->moeExpertPerRank == 0U) {
        return 0U;
    }

    // The guard above leaves only URMA; layered Combine runs on the AIV half with subBlockIdx=1.
    uint64_t combineCoreCount = tilingData->blockAivNum / 2U;
    // Each token has distinct topK expert IDs, so an expert receives at most bs tokens from each rank.
    uint64_t maxTokenCountForOneExpert =
        static_cast<uint64_t>(tilingData->numMaxTokensPerRank) * tilingData->epWorldSize;
    uint64_t maxTokenGroupCountForOneExpert =
        ops::CeilDiv(maxTokenCountForOneExpert, static_cast<uint64_t>(COMBINE_TOKEN_GROUP_SIZE));
    // Workspace is allocated before routing, so reserve an independent worst-case slot for each local MoE expert.
    return std::max(maxTokenGroupCountForOneExpert, combineCoreCount);
}

static uint64_t CalcHostFlagElementCount(const MegaFusedMoeTilingData *tilingData)
{
    uint64_t maxWavesPerExpert = ops::CeilDiv<uint64_t>(tilingData->maxOutputSize, L1_TILE_M_256);
    uint64_t waveFlagSlotsPerExpert = maxWavesPerExpert * INT_CACHELINE;
    uint64_t activationFlagSlotsPerExpert =
        tilingData->topoType == TOPO_TYPE_MTE ? waveFlagSlotsPerExpert : INT_CACHELINE;
    uint64_t moeExpertCount = tilingData->moeExpertPerRank;

    uint64_t flagElementCount = moeExpertCount * (activationFlagSlotsPerExpert + waveFlagSlotsPerExpert +
                                                  static_cast<uint64_t>(INT_CACHELINE) * tilingData->aicNum);
    bool isW4Mode = tilingData->groupedMatmulMode == GROUPED_MATMUL_MODE_A8W4 ||
                    tilingData->groupedMatmulMode == GROUPED_MATMUL_MODE_A4W4 ||
                    tilingData->groupedMatmulMode == GROUPED_MATMUL_MODE_A4W4_NZ;
    if (isW4Mode || (tilingData->topoType == TOPO_TYPE_MTE && tilingData->combineQuantMode == COMBINE_NO_QUANT)) {
        flagElementCount += static_cast<uint64_t>(tilingData->aicNum) * INT_CACHELINE;
    }
    if (tilingData->topoType == TOPO_TYPE_MTE && tilingData->combineQuantMode != COMBINE_NO_QUANT) {
        flagElementCount += moeExpertCount * tilingData->aicNum * INT_CACHELINE;
    }
    if (tilingData->topoType == TOPO_TYPE_URMA) {
        flagElementCount += tilingData->combineSyncSlotCountPerExpert * moeExpertCount * INT_CACHELINE;
    }
    if (tilingData->sharedExpertNum > 0 && tilingData->topoType == TOPO_TYPE_MTE) {
        uint64_t tokenGroupCount = ops::CeilDiv<uint64_t>(tilingData->bs, L1_TILE_M_256);
        flagElementCount += tokenGroupCount * tilingData->sharedExpertNum * INT_CACHELINE;
        flagElementCount +=
            static_cast<uint64_t>(CalcSharedActivationFlagElementsPerExpert(static_cast<int64_t>(tilingData->bs))) *
            tilingData->sharedExpertNum;
    }
    return flagElementCount;
}

/*
 * Set two UB configurations for valid-topK-index sending: fixed usage first, then the two expert/core partitions.
 * This function reads tilingData->combineSyncSlotCountPerExpert via CalcHostFlagElementCount;
 * populate that field before calling it.
 */
static void SetTopkValidIndexBufferConfigs(MegaFusedMoeTilingData *tilingData, uint32_t activationElementsPerByte,
                                           uint32_t availableUbBytes)
{
    uint64_t totalFlagElementCount = CalcHostFlagElementCount(tilingData);
    uint32_t resetElementCountPerCore =
        static_cast<uint32_t>(ops::CeilDiv(totalFlagElementCount, static_cast<uint64_t>(tilingData->blockAivNum)));
    uint32_t resetBatchElementCount = std::min(resetElementCountPerCore, static_cast<uint32_t>(DISPATCH_RESET_BATCH));
    uint32_t resetTensorBytes =
        ops::CeilAlign(resetBatchElementCount, static_cast<uint32_t>(INT32_PER_256B)) * sizeof(int32_t);
    uint32_t quantTokenBytes =
        ops::CeilAlign(tilingData->h / activationElementsPerByte, static_cast<uint32_t>(ALIGN_256));
    uint32_t quantScaleAlignBytes = ops::CeilAlign(
        ops::CeilDiv(tilingData->h, static_cast<uint32_t>(ALIGN_32)) * static_cast<uint32_t>(sizeof(int8_t)),
        static_cast<uint32_t>(ALIGN_32));
    // Match kernel xOutTensorSize: align token and scale separately, then append aligned weights for prefetch.
    uint32_t quantOutputBufferBytes = quantTokenBytes + quantScaleAlignBytes;
    if (tilingData->topkWeightsPrefetch == 1) {
        quantOutputBufferBytes +=
            ops::CeilAlign(static_cast<uint32_t>(tilingData->topK * sizeof(float)), static_cast<uint32_t>(ALIGN_32));
    }
    uint32_t quantInputBufferBytes = ops::CeilAlign(tilingData->h, static_cast<uint32_t>(ALIGN_128)) * sizeof(uint16_t);
    // Size sendCntAccTensor_ by the local MoE expert count, matching the kernel layout.
    uint32_t maxExpertCountPerCore =
        ops::CeilDiv(tilingData->splitMoeRanks * tilingData->moeExpertPerRank, tilingData->blockAivNum);
    uint32_t sendCountAccumulatorBytes = static_cast<uint32_t>(ops::CeilAlign(
        static_cast<uint64_t>(maxExpertCountPerCore) * sizeof(int32_t), static_cast<uint64_t>(ALIGN_32)));
    // mxTempTensor_ occupies 2KB; xOutTensor_ and xInTensor_ each use two buffers.
    uint32_t sendMaskFixedBufferBytes = resetTensorBytes + 2U * 1024U + 2U * quantOutputBufferBytes +
                                        2U * quantInputBufferBytes + sendCountAccumulatorBytes;

    /*
     * Match the kernel's contiguous, balanced expert partition for valid-topK-index sending. Divide totalExpertCount
     * by blockAivNum: the first remainder AIV jobs get one extra expert; all others get quotient experts.
     * Thus only two configurations are needed. Dispatch/Combine rotate tokens within waves independently.
     *
     * If the send-stage expert partition, ownedExpertCount or routePushCount changes, update these
     * two core classes and the kernel configuration-selection condition together.
     */
    uint32_t totalExpertCount = tilingData->splitMoeRanks * tilingData->moeExpertPerRank;
    uint32_t expertCountPerCoreWithoutExtraExpert = totalExpertCount / tilingData->blockAivNum;
    tilingData->sendMaskCoreCountWithExtraExpert = totalExpertCount % tilingData->blockAivNum;
    uint32_t expertCountPerCoreWithExtraExpert = expertCountPerCoreWithoutExtraExpert + 1U;
    tilingData->sendMaskConfigForCoreWithExtraExpert = CalcTopkValidIndexBufferConfig(
        tilingData, sendMaskFixedBufferBytes, expertCountPerCoreWithExtraExpert, availableUbBytes);
    tilingData->sendMaskConfigForCoreWithoutExtraExpert = CalcTopkValidIndexBufferConfig(
        tilingData, sendMaskFixedBufferBytes, expertCountPerCoreWithoutExtraExpert, availableUbBytes);
}

/*
 * Set Unpermute UB configurations for full and tail chunks, and record the number of full-chunk cores.
 */
static void SetUnpermuteBufferConfigs(MegaFusedMoeTilingData *tilingData, ge::DataType topKWeightsDataType,
                                      uint32_t availableUbBytes)
{
    /*
     * Match TilingByCore(m_, ..., align=1) at the start of kernel Unpermute. TilingByCore assigns
     *   fullTokenChunkSize = ceil(bs / blockAivNum)
     * equal full chunks to consecutive cores; the last active core may handle a tail. Subsequent cores have
     * coreLen=0 and return before reading configuration. The host therefore needs only full/tail configurations
     * and the full-chunk core count as the kernel selection boundary.
     *
     * If TilingByCore, Unpermute alignment or core partitioning changes, update the chunk derivation below
     * and the configuration-selection condition in kernel UnpermuteBuffInit together.
     */
    // FP32 loads directly into the computation buffer; other supported types reserve conversion storage by dtype size.
    uint32_t topKWeightsConversionElementBytes =
        topKWeightsDataType == ge::DT_FLOAT ? 0U : static_cast<uint32_t>(ge::GetSizeByDataType(topKWeightsDataType));
    if (tilingData->bs == 0U) { return; }
    uint32_t fullTokenChunkSize = ops::CeilDiv(tilingData->bs, tilingData->blockAivNum);
    uint32_t activeCoreCount = ops::CeilDiv(tilingData->bs, fullTokenChunkSize);
    uint32_t tailTokenChunkSize = tilingData->bs - (activeCoreCount - 1U) * fullTokenChunkSize;
    bool tailIsFullTokenChunk = tailTokenChunkSize == fullTokenChunkSize;
    tilingData->unpermuteFullTokenChunkCoreCount = tailIsFullTokenChunk ? activeCoreCount : activeCoreCount - 1U;
    tilingData->unpermuteConfigForFullTokenChunk =
        CalcUnpermuteBufferConfig(tilingData, fullTokenChunkSize, topKWeightsConversionElementBytes, availableUbBytes);
    tilingData->unpermuteConfigForTailTokenChunk =
        tailIsFullTokenChunk ? MegaFusedMoeUnpermuteBufferConfig{} :
                               CalcUnpermuteBufferConfig(tilingData, tailTokenChunkSize,
                                                         topKWeightsConversionElementBytes, availableUbBytes);
}


static ge::graphStatus Tile(gert::TilingContext *context)
{
    const char *nodeName = context->GetNodeName();
    auto *attrs = context->GetAttrs();
    auto *values = attrs->GetAttrPointer<gert::ContinuousVector>(0);
    auto *activation = attrs->GetAttrPointer<gert::ContinuousVector>(1);
    if (!values || (values->GetSize() != 17 && values->GetSize() != 22) ||
        !activation || activation->GetSize() != 3) { return ge::GRAPH_FAILED; }
    auto *config = reinterpret_cast<const int64_t *>(values->GetData());
    auto *parameters = reinterpret_cast<const float *>(activation->GetData());
    MegaPairPlan::Plan pair_plan;
    const MegaPairPlan::Error pair_error = MegaPairPlan::Parse(config, values->GetSize(), pair_plan);
    if (pair_error != MegaPairPlan::Error::None) {
        OP_LOGE(nodeName, "Invalid Mega pair plan: %s", MegaPairPlan::ErrorName(pair_error));
        return ge::GRAPH_FAILED;
    }
    const MegaPairPlan::Error execution_error = MegaPairPlan::CheckExecution(pair_plan);
    if (execution_error != MegaPairPlan::Error::None) {
        OP_LOGE(nodeName, "Mega pair plan execution rejected: %s", MegaPairPlan::ErrorName(execution_error));
        return ge::GRAPH_FAILED;
    }
    if (config[0] < 1 || config[1] < 1 || config[0] + config[1] > 768 || config[2] < config[1] ||
        config[2] > 2048 || (config[0] + config[1]) * (config[2] / config[1]) > 16384 || config[2] % config[1] != 0 || config[2] / config[1] > 1024 ||
        config[3] < 1 || config[3] >= (1 << 24) || config[4] < 1024 || config[4] > 8192 || config[4] % 64 ||
        config[5] < 512 || config[5] > 8192 || config[5] % 256 || config[6] < 1 || config[6] > 32 ||
        config[6] > config[2] || (config[7] != 3 && config[7] != 4) ||
        (config[8] != 0 && config[8] != 3 && config[8] != 4) || (config[9] != 0 && config[9] != 1) ||
        config[11] < 1 || config[0] % config[11] != 0 || config[12] < 0 || config[12] > 4 ||
        config[13] < 0 || config[13] > config[3] || config[14] < 1 || config[14] > AfdAsync::SPLIT_SEQUENCE_MAX ||
        config[15] < 0 || config[15] > 3 || config[16] < 0 || config[16] > 1) {
        OP_LOGE(nodeName, "Invalid split configuration; see docs/mega_split/README.md");
        return ge::GRAPH_FAILED;
    }
    auto *td = context->GetTilingData<MegaFusedMoeTilingData>();
    if (!td) { return ge::GRAPH_FAILED; }
    *td = {};
    td->splitAttentionRanks = config[0];
    td->splitMoeRanks = config[1];
    td->epWorldSize = config[0] + config[1];
    td->moeExpertPerRank = config[2] / config[1];
    td->numMaxTokensPerRank = config[3];
    td->h = config[4];
    td->hiddenDim = config[5];
    td->topK = config[6];
    td->combineQuantMode = config[8];
    td->topkWeightsPrefetch = config[9];
    td->splitDpSize = config[11];
    td->sharedExpertNum = config[12];
    td->bs = config[13];
    td->splitLaunch = config[14];
    td->actMode = config[15];
    td->actSubMode = config[16];
    td->pairMode = pair_plan.explicit_plan ? 1U : 0U;
    td->pairSourceCount = pair_plan.source_count;
    for (uint32_t index = 0; index < 2U; ++index) {
        if (pair_plan.explicit_plan && index < pair_plan.source_count) {
            td->pairDp[index] = static_cast<uint32_t>(pair_plan.sources[index].dp);
            td->pairSequence[index] = static_cast<uint32_t>(pair_plan.sources[index].sequence);
        } else {
            td->pairDp[index] = std::numeric_limits<uint32_t>::max();
            td->pairSequence[index] = 0U;
        }
    }
    td->clampLimit = parameters[0];
    td->activationAlpha = parameters[1];
    td->activationBeta = parameters[2];
    td->topoType = 0;
    td->rankNumPerServer = td->epWorldSize;
    if (pair_plan.max_output > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return ge::GRAPH_FAILED;
    }
    td->maxOutputSize = static_cast<uint32_t>(pair_plan.max_output);
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    td->aicNum = platform.GetCoreNumAic();
    td->blockAivNum = platform.GetCoreNumAiv();
    td->blockNumPerEP = td->aicNum;
    if (td->aicNum == 0 || td->aicNum > 192 || td->blockAivNum != td->aicNum * 2) { return ge::GRAPH_FAILED; }
    uint64_t ub = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    context->SetBlockDim(platform.CalcTschBlockDim(td->blockAivNum, td->aicNum, td->blockAivNum));
    context->SetScheduleMode(1);
    td->isPerExpertWeightTensor = false;
    td->groupedMatmulMode = GROUPED_MATMUL_MODE_GENERAL;
    if (true) {
        auto *shape = context->GetDynamicInputShape(1, 0);
        auto *desc = context->GetDynamicInputDesc(1, 0);
        if (!shape || !desc) { return ge::GRAPH_FAILED; }
        if (shape->GetOriginShape().GetDimNum() != 2U && shape->GetOriginShape().GetDimNum() != 3U) {
            return ge::GRAPH_FAILED;
        }
        td->isPerExpertWeightTensor = shape->GetOriginShape().GetDimNum() == 2;
        if (!CheckWeightBank(context, td)) {
            OP_LOGE(nodeName, "Expected matching layer-major weight banks: L*N matrices or L tensors of N experts");
            return ge::GRAPH_FAILED;
        }
        auto dtype = desc->GetDataType();
        auto *second = context->GetDynamicInputDesc(2, 0);
        if (!second || second->GetDataType() != dtype) { return ge::GRAPH_FAILED; }
        auto firstFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(desc->GetStorageFormat()));
        auto secondFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(second->GetStorageFormat()));
        if (dtype == ge::DT_FLOAT4_E2M1) {
            if (desc->GetStorageFormat() != ge::FORMAT_FRACTAL_NZ_C0_32 ||
                second->GetStorageFormat() != ge::FORMAT_FRACTAL_NZ_C0_32) { return ge::GRAPH_FAILED; }
        } else if (firstFormat != secondFormat ||
                   (firstFormat != ge::FORMAT_ND && firstFormat != ge::FORMAT_FRACTAL_NZ) ||
                   (dtype == ge::DT_FLOAT8_E5M2 && firstFormat != ge::FORMAT_ND)) { return ge::GRAPH_FAILED; }
        if (dtype == ge::DT_FLOAT4_E2M1) {
            if (config[7] != 4) { return ge::GRAPH_FAILED; }
            td->groupedMatmulMode = GROUPED_MATMUL_MODE_A8W4;
        } else if ((dtype == ge::DT_FLOAT8_E4M3FN && config[7] == 4) ||
                   (dtype == ge::DT_FLOAT8_E5M2 && config[7] == 3)) {
            if (firstFormat == ge::FORMAT_FRACTAL_NZ) { td->groupedMatmulMode = GROUPED_MATMUL_MODE_A8W8_NZ; }
        } else { return ge::GRAPH_FAILED; }
    }
    td->sharedExpertNum = 0; // MoE ranks never allocate dense Attention experts.
    SetPrefetchAndWaveParams(td, td->aicNum);
    td->combineSyncSlotCountPerExpert = 0;
    td->dispatchBufferConfig = CalcDispatchBufferConfig(td, 1U, ub);
    PeermemSizeParams sizes{int64_t(td->numMaxTokensPerRank), int64_t(td->topK), int64_t(td->h),
        int64_t(td->moeExpertPerRank), int64_t(td->epWorldSize), 2, 1, bool(td->topkWeightsPrefetch),
        bool(td->combineQuantMode), 0, 1, td->splitAttentionRanks, td->splitDpSize};
    if (CalcPeermemLeastSize(sizes) + EXCEPTION_DUMP_REGION_SIZE > config[10]) {
        OP_LOGE(nodeName, "Split communication window is too small");
        return ge::GRAPH_FAILED;
    }
    WorkspaceLayout workspace(td);
    context->GetWorkspaceSizes(1)[0] = platform.GetLibApiWorkSpaceSize() + workspace.workspaceSize + 50 * 1024 * 1024;
    context->SetTilingKey(GET_TPL_TILING_KEY(4, config[7], config[8], 0, bool(config[9])));
    return ge::GRAPH_SUCCESS;
}
struct CompileInfo {};
static ge::graphStatus Parse(gert::TilingParseContext *) { return ge::GRAPH_SUCCESS; }
}
IMPL_OP_OPTILING(AfdAsyncMegaFfnArch35).Tiling(Tile).TilingParse<CompileInfo>(Parse);
}
