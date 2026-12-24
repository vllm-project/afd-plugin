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
 * Description: Define the host-to-kernel tiling parameter layout.
 * Create: 2026-11-16
 * Note: MIT covers the adaptations; original CANN code retains its notice above.
 * History: 2026-11-30 distinguish MIT adaptations and normalize English comments.
 */

#ifndef ASCENDC_MEGA_FUSED_MOE_TILING
#define ASCENDC_MEGA_FUSED_MOE_TILING

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

// MegaFusedMoe adaptive UB buffer policy shared by host tiling and kernel address binding.
// Host tiling obtains the actual UB budget from the platform and passes availableUbBytes to these calculations.

/*
 * Unpermute buffer policy
 *
 * Unpermute reserves one accumulation/output buffer and supports 2-6 input buffers on EVENT_ID0 through EVENT_ID5.
 * Allocate UB only for the selected input buffer count; the limit does not reserve six buffers unconditionally.
 *
 * The baseline batch requires at least two buffers. For worst-case k=8192, BF16 topK weights and quantized Combine:
 *   one accumulation slot + two input slots = 3 * (8192 * 2B + 8192 * 4B) = 144KB;
 *   8192 weight items                      = 8192 * (4B + 2B) = 48KB;
 *   BF16/FP32 scale scratch   = 1KB + 4KB                     = 5KB；
 *   total about 197KB; the supported platform's dynamically queried UB budget accommodates this layout.
 * Revalidate this assumption if MAX_H, the baseline weight batch, scale scratch or minimum buffer count changes.
 *
 * Preserve the weight-batch baseline: tokensPerBatch * topK is at most 1024 * 8 weight items.
 * CalcUnpermuteBufferConfig fixes the baseline batch before deriving input buffers from remaining UB. The worst
 * case above fits at least two input buffers, so enforcing the minimum buffer count is safe.
 *
 * When enlarging the weight batch after fixing input buffers, reserve a 32B alignment block for each of
 * FP32 weights and optional conversion scratch. A 64B allowance covers up to 31B padding in each buffer.
 *
 * DeQuantMxFp8 replicates each E8M0 scale into two BF16 values with DIST_INTLV_B16, then into four FP32
 * values with DIST_INTLV_B32. BF16 scratch therefore needs scaleNum * 2 elements and FP32 scratch needs
 * scaleNum * 4 elements. Update these expansion factors if the scale scratch layout changes.
 */
constexpr int32_t MIN_UNPERMUTE_INPUT_BUFFER_COUNT = 2;
constexpr int32_t MAX_UNPERMUTE_INPUT_BUFFER_COUNT = 6;
constexpr int32_t UNPERMUTE_BASE_TOPK = 8;
constexpr int32_t UNPERMUTE_BASE_TOKENS_PER_BATCH = 1024;
constexpr int32_t UNPERMUTE_WEIGHT_ITEMS_PER_BATCH = UNPERMUTE_BASE_TOPK * UNPERMUTE_BASE_TOKENS_PER_BATCH;
constexpr uint32_t UNPERMUTE_WEIGHT_ALIGNMENT_RESERVE_BYTES = 64U;
constexpr uint32_t DEQUANT_BF16_SCALE_EXPANSION = 2U;
constexpr uint32_t DEQUANT_FP32_SCALE_EXPANSION = 4U;

/*
 * Route batch shared policy
 *
 * Dispatch and SendMask route batches align to ALIGN_256 items so their bit masks are naturally 32B aligned.
 * The two baseline values currently match but derive from independent UB budgets; equality is not required.
 */

/*
 * Dispatch buffer policy
 *
 * The receive route-batch baseline first selects dispatch buffers, then fixes their count to derive the final batch.
 * Brecv is the baseline route-item count and D is the dispatch buffer count:
 *   recvVariableBytes(Brecv, D) = Brecv / 8 + 2 * Brecv * sizeof(int32_t)
 *                                  + D * (tokenScaleBytes + 32)；
 *   recvFixedBytes = 32 + Align32(worldSize * moeExpertPerRank * 4) + worldSize * 32
 *                    + Align32(moeExpertPerRank * 4)；
 *   recvFixedBytes + recvVariableBytes(Brecv, D) <= availableUbBytes。
 *
 * The 12288 baseline is conservatively checked for k=8192, moeExpertNum<=2048, worldSize<=1024,
 * moeExpertPerRank<=1024 and D=6. Taking each tensor's independent upper bound gives:
 *   recvFixedBytes             <= 32 + 8192 + 32768 + 4096 = 45088B；
 *   route batch tensor         = 12288 / 8 + 2 * 12288 * 4 = 99840B；
 *   six dispatch slots <= 6 * (8192B token + 256B scale + 128B weight + 32B triple)
 *                               = 51648B；
 *   total 196576B, about 192KB; the supported platform's queried UB budget accommodates this layout.
 * Thus the baseline fits at least two buffers for every legal shape and six even in the worst case. Revalidate if
 * MAX_H, MAX_MOE_EXPERT_NUM, worldSize/moeExpertPerRank limits, DispatchBuffInit fixed tensor layout or
 * the maximum dispatch buffer count changes.
 *
 * CalcDispatchBufferConfig fixes the buffer count, enlarges the batch with remaining UB and rounds down to ALIGN_256.
 * Each route item uses a 1-bit mask and two int32 indices, hence:
 *   maxRouteItems = routeItemBudgetBytes * 8 / 65。
 * CopyGMToGMPerToken copyTmp, triple and event-ID slots correspond one-to-one and share a 2-6 buffer count.
 */
constexpr int32_t MIN_DISPATCH_BUFFER_COUNT = 2;
constexpr int32_t MAX_DISPATCH_BUFFER_COUNT = 6;
constexpr int32_t BASE_RECV_ROUTE_ITEMS_PER_BATCH = 12288;

/*
 * SendMask buffer policy
 *
 * The send route-batch baseline first selects mask buffers, then fixes their count to derive the final batch.
 * Bsend is the baseline route-item count and N is the mask buffer count:
 *   sendVariableBytes(Bsend, N) = 2 * Bsend * sizeof(int32_t) + N * (Bsend / 8 + 32)；
 *   sendFixedBytes = resetTensorBytes + 2048 + 2 * xOutTensorBytes + 2 * xInTensorBytes
 *                    + sendCntAccBytes；
 *   sendFixedBytes + sendVariableBytes(Bsend, N) <= availableUbBytes。
 *
 * The 12288 baseline is conservatively checked for worst-case k=8192, moeExpertNum=2048 and N=6:
 *   resetTensor                 <= 8KB；
 *   mxTempTensor                = 2KB；
 *   two xOutTensor buffers <= 2 * (8192B token + 256B scale + 128B weight) = 17152B;
 *   two xInTensor buffers = 2 * 8192 * sizeof(bfloat16_t) = 32KB;
 *   sendCntAccTensor            <= Align32(2048 * sizeof(int32_t)) = 8KB；
 *   two int32 route tensors = 2 * 12288 * sizeof(int32_t) = 96KB;
 *   six mask buffers = 6 * (12288 / 8 + 32) = 9408B;
 *   total 176064B, about 172KB; the supported platform's queried UB budget accommodates this layout.
 * Thus the baseline fits at least two buffers for every legal shape and six even in the worst case.
 * Revalidate this assumption if MAX_H, MAX_MOE_EXPERT_NUM, DISPATCH_RESET_BATCH, the Quant buffer layout
 * or the maximum mask buffer count changes.
 *
 * CalcTopkValidIndexBufferConfig fixes the buffer count, enlarges the batch with remaining UB and rounds down to ALIGN_256.
 * SendMaskCal manages its mask push ring with MTE3_V EVENT_ID0 through EVENT_ID5, using two to six buffers.
 */
constexpr int32_t MIN_SEND_MASK_BUFFER_COUNT = 2;
constexpr int32_t MAX_SEND_MASK_BUFFER_COUNT = 6;
constexpr int32_t BASE_SEND_ROUTE_ITEMS_PER_BATCH = 12288;

/*
 * Reset buffer policy
 *
 * ResetFlagList clears flags in batches of int32 elements. 2048 * sizeof(int32_t) = 8KB; if this core's flags
 * exceed that count, reuse the same zero UB in repeated GM writes to decouple reset UB from BS. If its UB budget
 * or element type changes, recalculate as targetResetUbBytes / sizeof(elementType).
 */
constexpr int32_t DISPATCH_RESET_BATCH = 2048;

// Each GMM2 M tile corresponds to a combine token group; synchronization slots must use the same granularity.
constexpr uint32_t COMBINE_TOKEN_GROUP_SIZE = 256U;

// Adaptive buffer configs written by host tiling and consumed by the kernel.
struct MegaFusedMoeUnpermuteBufferConfig {
    int32_t tokensPerBatch;
    int32_t inputBufferCount;
    uint32_t bf16SlotElementCount;
    uint32_t fp32SlotElementCount;
    uint32_t topKWeightsBufferBytes;
    uint32_t topKWeightsConversionBufferBytes;
};

struct MegaFusedMoeDispatchBufferConfig {
    int32_t routeItemsPerBatch;
    int32_t routeBatchCount;
    int32_t bufferCount;
    uint32_t copyBufferBytes;
};

struct MegaFusedMoeSendMaskBufferConfig {
    int32_t routeItemsPerBatch;
    int32_t routeBatchCount;
    int32_t bufferCount;
    uint32_t bufferBytes;
};

struct MegaFusedMoeTilingData {
    uint32_t moeExpertPerRank; // Local MoE experts participating in topK routing; matches weight1's expert count.
    uint32_t bs;
    uint32_t h;
    uint32_t hiddenDim;
    uint32_t epWorldSize;
    uint32_t blockNumPerEP;
    uint32_t maxOutputSize;
    uint32_t topK;
    uint32_t aicNum;
    uint32_t blockAivNum;
    int64_t combineQuantMode;
    float clampLimit;
    uint8_t groupedMatmulMode;
    int64_t topoType;
    uint32_t sharedExpertNum; // Dense-path shared experts, outside the topK/SendMask expert-ID space.

    // Fixed GMM2-to-Combine synchronization slot count reserved per MoE expert.
    uint64_t combineSyncSlotCountPerExpert;

    // Dispatch core partitioning does not affect UB layout; all AIV cores share one configuration for DispatchBuffInit.
    MegaFusedMoeDispatchBufferConfig dispatchBufferConfig;
    // SendMask partitions global expert IDs contiguously; the first remainder cores receive one extra expert.
    // Match SendAndQuantBuffInit's configuration choice and SendMaskCal's contiguous expert range.
    MegaFusedMoeSendMaskBufferConfig sendMaskConfigForCoreWithExtraExpert;
    MegaFusedMoeSendMaskBufferConfig sendMaskConfigForCoreWithoutExtraExpert;
    uint32_t sendMaskCoreCountWithExtraExpert;
    // Unpermute's TilingByCore produces full token chunks and at most one tail; precompute both configurations.
    // Match the kernel's UnpermuteBuffInit selection condition.
    MegaFusedMoeUnpermuteBufferConfig unpermuteConfigForFullTokenChunk;
    MegaFusedMoeUnpermuteBufferConfig unpermuteConfigForTailTokenChunk;
    uint32_t unpermuteFullTokenChunkCoreCount;
    // Append scheduling extensions to preserve existing field offsets.
    int32_t topkWeightsPrefetch;
    uint32_t maxTilesPerExpert; // Per-expert GMM1 status capacity, reserved for the full interleaved N bound.
    uint8_t actMode;            // Wire value of MegaFusedMoeImpl::MegaFusedMoeActMode.
    uint8_t actSubMode;         // Wire value of MegaFusedMoeImpl::MegaFusedMoeActSubMode.
    float activationAlpha;      // situ: linear_beta; swigluoai: alpha (default 1.702); swiglu/swiglustep: unused.
    float activationBeta;       // situ/swigluoai: beta (default 1.0); swiglu/swiglustep: unused.
    uint32_t mGroupsPerWave;    // Number of 256-row M groups consumed by each routed-expert wave.
    // MoE/shared experts use the same layout: true for one 2D tensor per expert, false for one stacked 3D tensor.
    bool isPerExpertWeightTensor;
    // Per-rank token upper bound shared by all ranks (num_max_tokens_per_rank attribute).
    // MTE retains the attr=0 fallback to bs; URMA requires an explicit nonzero upper bound.
    // Cross-rank windows and mask slots use this bound; bs describes only this rank's actual token count.
    uint32_t numMaxTokensPerRank;
    // URMA hierarchical topology; host workspace sizing and device channel mapping must use the same value.
    uint32_t rankNumPerServer;
    // Split-only fields; original payload geometry above remains unchanged.
    uint32_t splitAttentionRanks;
    uint32_t splitMoeRanks;
    uint32_t splitRank;
    uint32_t splitSequence;
    uint32_t splitLaunch;
    uint32_t splitDpSize;
    uint32_t splitDpStart;
    uint32_t weightLayerCount;
    // Explicit pair-plan fields; the legacy 17-value path leaves these at their safe defaults.
    uint32_t pairMode;
    uint32_t pairSourceCount;
    uint32_t pairDp[2];
    uint32_t pairSequence[2];
};
#endif
