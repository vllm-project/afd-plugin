// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "kernel_operator.h"
#include "afd_cam_v2_dispatch_send_graph_tiling.h"
#include "afd_native_pa_credit_device.hpp"
#include "afd_native_pa_device_round.hpp"
#include "afd_native_ffn_active_device.hpp"
#include "cam_v2_role_layout_device.hpp"
#include "cam_v2_graph_txn_ascendc.hpp"
#include <deep_ep/comm/barrier.hpp>
#include <deep_ep/impls/ep/dispatch.hpp>

namespace {
using namespace AfdCamV2DispatchSendGraphConfig;
using namespace afd::cam_v2::graph;

constexpr int64_t kNativeTimeoutCycles = 100000000000;
static_assert(sizeof(deep_ep::layout::EPSignals) == kNativeWorkspaceBytes);
static_assert(sizeof(deep_ep::layout::DeviceContext) == kNativeContextBytes);

constexpr int kSmallDispatchTokens = 512;
static_assert(kSmallDispatchTokens % kVecCores == 0);

template <int Ranks, class Spec, int BytesPerElement, int ScalePacks, int TokensPerAiv>
__aicore__ inline void RunNativeDispatchSendTile(
    GM_ADDR x, GM_ADDR sf, GM_ADDR topkIdx, GM_ADDR topkWeights, GM_ADDR recvBuffer,
    GM_ADDR nativeWorkspace, GM_ADDR deviceContext, GM_ADDR control, GM_ADDR metadataSendBuffer,
    GM_ADDR dstBufferSlotIdx, GM_ADDR dstGsgeIdx, const AfdCamV2DispatchSendGraphTilingData& args,
    uint64_t generation, int32_t numTokens)
{
    deep_ep::afd_dispatch_send_impl<Ranks, Spec::kExperts, Spec::kTopK, kExpertAlignment,
        false, false, kVecCores, Spec::kHidden * BytesPerElement, ScalePacks,
        kMaxTokensPerRank, kNativeUbBytes, kNativeTimeoutCycles, false, TokensPerAiv>(
        x, ScalePacks == 0 ? nullptr : reinterpret_cast<__gm__ deep_ep::sf_pack_t*>(sf),
        reinterpret_cast<__gm__ int64_t*>(topkIdx), reinterpret_cast<__gm__ float*>(topkWeights),
        reinterpret_cast<__gm__ uint8_t*>(metadataSendBuffer),
        reinterpret_cast<__gm__ int*>(dstBufferSlotIdx), reinterpret_cast<__gm__ int*>(dstGsgeIdx),
        recvBuffer, nativeWorkspace, deviceContext,
        reinterpret_cast<__gm__ deep_ep::afd::AfdDispatchControl*>(control), generation, args.modelLayer,
        0, 0, 0, 0, args.rank, numTokens,
        args.sfTokenStride, args.sfHiddenStride);
}

// DA path: reserve [g, g+1) from the issue domain, publish the txn cell, then
// run the full control path (skipping only data rows when N == 0).
template <int Ranks, class Spec, int BytesPerElement, int ScalePacks>
__aicore__ inline void RunDaDispatchSend(
    GM_ADDR x, GM_ADDR sf, GM_ADDR topkIdx, GM_ADDR topkWeights, GM_ADDR recvBuffer,
    GM_ADDR nativeWorkspace, GM_ADDR deviceContext, GM_ADDR control, GM_ADDR metadataSendBuffer,
    GM_ADDR dstBufferSlotIdx, GM_ADDR dstGsgeIdx, GM_ADDR issueDomain, GM_ADDR txnCell,
    GM_ADDR validTokens, const AfdCamV2DispatchSendGraphTilingData& args)
{
    auto* domain = reinterpret_cast<__gm__ CamV2IssueDomain*>(issueDomain);
    auto* cell = reinterpret_cast<__gm__ CamV2TxnCell*>(txnCell);
    auto* liveTokens = reinterpret_cast<__gm__ int32_t*>(validTokens);

    int32_t numTokens = 0;
    uint64_t generation = 0;
    bool overflow = false;

    if (AscendC::GetBlockIdx() == 0) {
        numTokens = AscendC::ReadGmByPassDCache(liveTokens);
        if (numTokens < 0 || numTokens > args.capacityTokens) {
            overflow = true;
            asc_store_dev(&cell->base_generation, 0ULL);
            asc_store_dev(&cell->phase, kCamV2TxnPhaseError);
            asc_store_dev(&cell->mode, kCamV2TxnModeDa);
            asc_store_dev(&cell->reserved_rounds, 0u);
            asc_store_dev(&cell->issued_round, 0u);
            asc_store_dev(&cell->valid_tokens, static_cast<uint32_t>(numTokens));
            asc_store_dev(&cell->error, kCamV2TxnErrTokenOverflow);
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        } else {
            generation = cam_v2_claim_range_dev(domain, 1);
            if (generation == 0) {
                overflow = true;
                asc_store_dev(&cell->phase, kCamV2TxnPhaseError);
                asc_store_dev(&cell->error, kCamV2TxnErrNotArmed);
                AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
            } else {
                asc_store_dev(&cell->base_generation, generation);
                asc_store_dev(&cell->phase, kCamV2TxnPhaseReady);
                asc_store_dev(&cell->mode, kCamV2TxnModeDa);
                asc_store_dev(&cell->reserved_rounds, 1u);
                asc_store_dev(&cell->issued_round, 0u);
                asc_store_dev(&cell->valid_tokens, static_cast<uint32_t>(numTokens));
                asc_store_dev(&cell->error, kCamV2TxnErrNone);
                AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
            }
        }
    }
    AscendC::SyncAll<true>();

    if (overflow) {
        return;
    }
    generation = AscendC::ReadGmByPassDCache(&cell->base_generation);
    numTokens = static_cast<int32_t>(AscendC::ReadGmByPassDCache(&cell->valid_tokens));

    if (numTokens == 0) {
        return;
    }
    if (numTokens <= kSmallDispatchTokens) {
        RunNativeDispatchSendTile<Ranks, Spec, BytesPerElement, ScalePacks, kSmallDispatchTokens / kVecCores>(
            x, sf, topkIdx, topkWeights, recvBuffer, nativeWorkspace, deviceContext, control,
            metadataSendBuffer, dstBufferSlotIdx, dstGsgeIdx, args, generation, numTokens);
    } else {
        RunNativeDispatchSendTile<Ranks, Spec, BytesPerElement, ScalePacks, (kMaxTokensPerRank + kVecCores - 1) / kVecCores>(
            x, sf, topkIdx, topkWeights, recvBuffer, nativeWorkspace, deviceContext, control,
            metadataSendBuffer, dstBufferSlotIdx, dstGsgeIdx, args, generation, numTokens);
    }
    AscendC::SyncAll<true>();
}

// PA path: validate credit/mask, reserve [b, b+R) with R = PaReservedRoundCount(rt).
template <int Ranks, class Spec, int BytesPerElement, int ScalePacks>
__aicore__ inline void RunPaDispatchSend(
    GM_ADDR x, GM_ADDR sf, GM_ADDR topkIdx, GM_ADDR topkWeights, GM_ADDR recvBuffer,
    GM_ADDR nativeWorkspace, GM_ADDR deviceContext, GM_ADDR control, GM_ADDR metadataSendBuffer,
    GM_ADDR dstBufferSlotIdx, GM_ADDR dstGsgeIdx, GM_ADDR issueDomain, GM_ADDR txnCell,
    GM_ADDR validTokens, const AfdCamV2DispatchSendGraphTilingData& args)
{
    using namespace deep_ep::afd;
    auto* domain = reinterpret_cast<__gm__ CamV2IssueDomain*>(issueDomain);
    auto* cell = reinterpret_cast<__gm__ CamV2TxnCell*>(txnCell);
    auto* liveTokens = reinterpret_cast<__gm__ int32_t*>(validTokens);

    const int32_t roundTokens = static_cast<int32_t>(args.paCommRoundTokens);
    const uint64_t reserved = static_cast<uint64_t>(AfdNativeCapacity::PaReservedRoundCount(roundTokens));

    int32_t numTokens = 0;
    uint64_t generation = 0;
    bool failed = false;

    if (AscendC::GetBlockIdx() == 0) {
        numTokens = AscendC::ReadGmByPassDCache(liveTokens);
        if (numTokens < 0 || numTokens > args.capacityTokens) {
            failed = true;
            asc_store_dev(&cell->base_generation, 0ULL);
            asc_store_dev(&cell->phase, kCamV2TxnPhaseError);
            asc_store_dev(&cell->mode, kCamV2TxnModePa);
            asc_store_dev(&cell->reserved_rounds, 0u);
            asc_store_dev(&cell->issued_round, 0u);
            asc_store_dev(&cell->valid_tokens, static_cast<uint32_t>(numTokens));
            asc_store_dev(&cell->error, kCamV2TxnErrTokenOverflow);
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        } else {
            const auto done = control + sizeof(AfdDispatchControl);
            auto* credit = pa_slot_credit(done);
            const uint64_t reservedGen = AscendC::ReadGmByPassDCache(&credit->reserved_generation);
            const uint64_t creditGen = AscendC::ReadGmByPassDCache(&credit->credit_generation);
            if (!can_reserve_pa_slot(reservedGen, creditGen, 1)) {
                failed = true;
                asc_store_dev(&cell->phase, kCamV2TxnPhaseError);
                asc_store_dev(&cell->error, kCamV2TxnErrNotArmed);
                AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
            } else {
                generation = cam_v2_claim_range_dev(domain, reserved);
                if (generation == 0 || !afd::cam_v2::graph::cam_v2_valid_pa_base_dev(generation, reserved)) {
                    failed = true;
                    asc_store_dev(&cell->phase, kCamV2TxnPhaseError);
                    asc_store_dev(&cell->error, kCamV2TxnErrGenExhausted);
                    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
                } else {
                    asc_store_dev(&cell->base_generation, generation);
                    asc_store_dev(&cell->phase, kCamV2TxnPhaseReady);
                    asc_store_dev(&cell->mode, kCamV2TxnModePa);
                    asc_store_dev(&cell->reserved_rounds, static_cast<uint32_t>(reserved));
                    asc_store_dev(&cell->issued_round, 0u);
                    asc_store_dev(&cell->valid_tokens, static_cast<uint32_t>(numTokens));
                    asc_store_dev(&cell->error, kCamV2TxnErrNone);
                    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
                }
            }
        }
    }
    AscendC::SyncAll<true>();

    if (failed) {
        return;
    }
    generation = AscendC::ReadGmByPassDCache(&cell->base_generation);
    numTokens = static_cast<int32_t>(AscendC::ReadGmByPassDCache(&cell->valid_tokens));

    if (numTokens == 0) {
        return;
    }
    if (numTokens <= kSmallDispatchTokens) {
        RunNativeDispatchSendTile<Ranks, Spec, BytesPerElement, ScalePacks, kSmallDispatchTokens / kVecCores>(
            x, sf, topkIdx, topkWeights, recvBuffer, nativeWorkspace, deviceContext, control,
            metadataSendBuffer, dstBufferSlotIdx, dstGsgeIdx, args, generation, numTokens);
    } else {
        RunNativeDispatchSendTile<Ranks, Spec, BytesPerElement, ScalePacks, (kMaxTokensPerRank + kVecCores - 1) / kVecCores>(
            x, sf, topkIdx, topkWeights, recvBuffer, nativeWorkspace, deviceContext, control,
            metadataSendBuffer, dstBufferSlotIdx, dstGsgeIdx, args, generation, numTokens);
    }
    AscendC::SyncAll<true>();
}

template <int Ranks, class Spec, int BytesPerElement, int ScalePacks>
__aicore__ inline void RunCamV2DispatchSendGraph(
    GM_ADDR x, GM_ADDR sf, GM_ADDR topkIdx, GM_ADDR topkWeights, GM_ADDR recvBuffer,
    GM_ADDR nativeWorkspace, GM_ADDR deviceContext, GM_ADDR control, GM_ADDR metadataSendBuffer,
    GM_ADDR dstBufferSlotIdx, GM_ADDR dstGsgeIdx, GM_ADDR issueDomain, GM_ADDR txnCell,
    GM_ADDR validTokens, const AfdCamV2DispatchSendGraphTilingData& args)
{
    if (!deep_ep::afd::role_format_matches(nativeWorkspace, ScalePacks != 0)) {
        deep_ep::afd::report_invalid_ffn_active(deviceContext);
        return;
    }
    if (args.paCommRoundTokens != 0) {
        RunPaDispatchSend<Ranks, Spec, BytesPerElement, ScalePacks>(x, sf, topkIdx, topkWeights, recvBuffer,
            nativeWorkspace, deviceContext, control, metadataSendBuffer, dstBufferSlotIdx, dstGsgeIdx,
            issueDomain, txnCell, validTokens, args);
        return;
    }
    RunDaDispatchSend<Ranks, Spec, BytesPerElement, ScalePacks>(x, sf, topkIdx, topkWeights, recvBuffer,
        nativeWorkspace, deviceContext, control, metadataSendBuffer, dstBufferSlotIdx, dstGsgeIdx,
        issueDomain, txnCell, validTokens, args);
}
}  // namespace

extern "C" __global__ __aicore__ void afd_cam_v2_dispatch_send_graph(
    GM_ADDR x, GM_ADDR sf, GM_ADDR topkIdx, GM_ADDR topkWeights, GM_ADDR recvBuffer,
    GM_ADDR nativeWorkspace, GM_ADDR deviceContext, GM_ADDR control, GM_ADDR issueDomain,
    GM_ADDR txnCell, GM_ADDR validTokens, GM_ADDR metadataSendBuffer,
    GM_ADDR dstBufferSlotIdx, GM_ADDR dstGsgeIdx, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(AfdCamV2DispatchSendGraphTilingData);
    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR <= 82", AfdCamV2DispatchSendGraphTilingData);
    GET_TILING_DATA_WITH_STRUCT(AfdCamV2DispatchSendGraphTilingData, tilingData, tiling);
    (void)workspace;
#define RUN_CAM_V2(key, world, model, bf, fp) \
    if (TILING_KEY_IS(bf)) { \
        RunCamV2DispatchSendGraph<world, AfdNativeCapacity::WireSpec<AfdNativeCapacity::model, world>, 2, 0>(x, sf, topkIdx, topkWeights, recvBuffer, nativeWorkspace, \
            deviceContext, control, metadataSendBuffer, dstBufferSlotIdx, dstGsgeIdx, issueDomain, txnCell, validTokens, tilingData); \
    } \
    if (TILING_KEY_IS(fp)) { \
        RunCamV2DispatchSendGraph<world, AfdNativeCapacity::WireSpec<AfdNativeCapacity::model, world>, 1, AfdNativeCapacity::model::kFp8ScalePacks>(x, sf, topkIdx, topkWeights, recvBuffer, nativeWorkspace, \
            deviceContext, control, metadataSendBuffer, dstBufferSlotIdx, dstGsgeIdx, issueDomain, txnCell, validTokens, tilingData); \
    }
    CAM_V2_WIRE_SPECS(RUN_CAM_V2)
#undef RUN_CAM_V2
}
