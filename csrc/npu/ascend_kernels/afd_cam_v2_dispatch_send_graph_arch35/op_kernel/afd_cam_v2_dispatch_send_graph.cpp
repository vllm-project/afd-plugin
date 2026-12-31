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
    uint64_t generation, uint64_t baseGeneration, uint64_t roundIndex, uint64_t batchTokens,
    uint64_t roundTokens, int32_t numTokens)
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
        baseGeneration, roundIndex, batchTokens, roundTokens, args.rank, numTokens,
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

    if (AscendC::GetBlockIdx() == 0) {
        // DS reuse guard: only an Empty cell with no sticky error may publish.
        const uint32_t phase = AscendC::ReadGmByPassDCache(&cell->phase);
        const uint32_t sticky = AscendC::ReadGmByPassDCache(&cell->error);
        numTokens = AscendC::ReadGmByPassDCache(liveTokens);
        if (phase != kCamV2TxnPhaseEmpty || sticky != kCamV2TxnErrNone) {
            // Keep the first error sticky. All AIVs read the same phase after SyncAll.
            if (sticky == kCamV2TxnErrNone) {
                asc_store_dev(&cell->error, kCamV2TxnErrInvalidRange);
            }
            asc_store_dev(&cell->phase, kCamV2TxnPhaseError);
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        } else if (numTokens < 0 || numTokens > args.capacityTokens || numTokens > kMaxTokensPerRank) {
            CamV2TxnCell snap = {};
            snap.base_generation = 0;
            snap.phase = kCamV2TxnPhaseError;
            snap.mode = kCamV2TxnModeDa;
            snap.reserved_rounds = 0;
            snap.issued_round = 0;
            snap.valid_tokens = static_cast<uint32_t>(numTokens);
            snap.error = kCamV2TxnErrTokenOverflow;
            cam_v2_publish_txn_cell(cell, snap);
        } else {
            generation = cam_v2_claim_range_dev(domain, 1);
            if (generation == 0) {
                CamV2TxnCell snap = {};
                snap.phase = kCamV2TxnPhaseError;
                snap.mode = kCamV2TxnModeDa;
                snap.error = kCamV2TxnErrNotArmed;
                cam_v2_publish_txn_cell(cell, snap);
            } else {
                CamV2TxnCell snap = {};
                snap.base_generation = generation;
                snap.phase = kCamV2TxnPhaseReady;
                snap.mode = kCamV2TxnModeDa;
                snap.reserved_rounds = 1;
                snap.issued_round = 0;
                snap.valid_tokens = static_cast<uint32_t>(numTokens);
                snap.error = kCamV2TxnErrNone;
                cam_v2_publish_txn_cell(cell, snap);
            }
        }
    }
    AscendC::SyncAll<true>();

    if (asc_load_dev(&cell->phase) != kCamV2TxnPhaseReady) {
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
            metadataSendBuffer, dstBufferSlotIdx, dstGsgeIdx, args, generation, 0, 0,
            static_cast<uint64_t>(numTokens), 0, numTokens);
    } else {
        RunNativeDispatchSendTile<Ranks, Spec, BytesPerElement, ScalePacks, (kMaxTokensPerRank + kVecCores - 1) / kVecCores>(
            x, sf, topkIdx, topkWeights, recvBuffer, nativeWorkspace, deviceContext, control,
            metadataSendBuffer, dstBufferSlotIdx, dstGsgeIdx, args, generation, 0, 0,
            static_cast<uint64_t>(numTokens), 0, numTokens);
    }
    AscendC::SyncAll<true>();
}

template <int Ranks>
__aicore__ inline bool WaitForPaRoundRelease(__gm__ deep_ep::afd::AfdPaDeviceRoundLedger* ledger,
    GM_ADDR deviceContext, uint64_t generation, int signalSlot)
{
    using namespace deep_ep;
    auto* status = layout::DeviceContext::get_error_status(
        *reinterpret_cast<__gm__ layout::DeviceContext*>(deviceContext));
    if (AscendC::GetBlockIdx() == 0) {
        bool exact = false;
        bool advanced = false;
        comm::scalar::timeout_while<kNativeTimeoutCycles>([&](const bool&) __aicore__ {
            exact = true;
            #pragma unroll
            for (int peer = 0; peer < deep_ep::afd::FfnCount<Ranks>(); ++peer) {
                const auto done = AscendC::ReadGmByPassDCache(&ledger->signals[signalSlot][peer % 4].sector[peer / 4].done);
                const auto consumed = AscendC::ReadGmByPassDCache(&ledger->signals[signalSlot][peer % 4].sector[peer / 4].consumed);
                exact = exact && done == generation && consumed == generation;
                advanced = advanced || done > generation || consumed > generation;
            }
            return exact || advanced;
        }, 0, status);
        AscendC::WriteGmByPassDCache(&ledger->admission, exact && !advanced ? generation : uint64_t{0});
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    AscendC::SyncAll<true>();
    return AscendC::ReadGmByPassDCache(&ledger->admission) == generation;
}

// PA path: validate ledger/mask, reserve [b, b+R) with R = PaReservedRoundCount(rt),
// publish the ledger, then drain rounds with exact per-round Done/Consumed waits.
template <int Ranks, class Spec, int BytesPerElement, int ScalePacks>
__aicore__ inline void RunPaDispatchSend(
    GM_ADDR x, GM_ADDR sf, GM_ADDR topkIdx, GM_ADDR topkWeights, GM_ADDR recvBuffer,
    GM_ADDR nativeWorkspace, GM_ADDR deviceContext, GM_ADDR control, GM_ADDR metadataSendBuffer,
    GM_ADDR dstBufferSlotIdx, GM_ADDR dstGsgeIdx, GM_ADDR issueDomain, GM_ADDR txnCell,
    GM_ADDR validTokens, const AfdCamV2DispatchSendGraphTilingData& args)
{
    using namespace deep_ep::afd;
    AscendC::InitSocState();
    constexpr int kPhysicalRoundStride = AfdNativeCapacity::kPaCommunicationRoundTokens;
    constexpr int kHiddenStrideBytes = Spec::kHidden * BytesPerElement;
    constexpr int64_t kMetadataStrideBytes = AfdNativeCapacity::kRouteMetadataBytes + ScalePacks * sizeof(int16_t);

    auto* domain = reinterpret_cast<__gm__ CamV2IssueDomain*>(issueDomain);
    auto* cell = reinterpret_cast<__gm__ CamV2TxnCell*>(txnCell);
    auto* liveTokens = reinterpret_cast<__gm__ int32_t*>(validTokens);
    auto* done = control + sizeof(AfdDispatchControl);
    auto* ledger = reinterpret_cast<__gm__ AfdPaDeviceRoundLedger*>(done + kAfdPaDeviceRoundLedgerOffset);
    auto* directory = pa_window_directory(nativeWorkspace);

    const int32_t roundTokens = static_cast<int32_t>(args.paCommRoundTokens);
    const uint64_t reserved = static_cast<uint64_t>(AfdNativeCapacity::PaReservedRoundCount(roundTokens));

    int32_t numTokens = 0;
    uint64_t generation = 0;

    if (AscendC::GetBlockIdx() == 0) {
        // DS reuse guard: only an Empty cell with no sticky error may publish.
        const uint32_t phase = AscendC::ReadGmByPassDCache(&cell->phase);
        const uint32_t sticky = AscendC::ReadGmByPassDCache(&cell->error);
        numTokens = AscendC::ReadGmByPassDCache(liveTokens);
        if (phase != kCamV2TxnPhaseEmpty || sticky != kCamV2TxnErrNone) {
            // Keep the first error sticky. All AIVs read the same phase after SyncAll.
            if (sticky == kCamV2TxnErrNone) {
                asc_store_dev(&cell->error, kCamV2TxnErrInvalidRange);
            }
            asc_store_dev(&cell->phase, kCamV2TxnPhaseError);
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        } else if (numTokens < 0 || numTokens > args.capacityTokens || numTokens > kMaxTokensPerRank) {
            CamV2TxnCell snap = {};
            snap.base_generation = 0;
            snap.phase = kCamV2TxnPhaseError;
            snap.mode = kCamV2TxnModePa;
            snap.reserved_rounds = 0;
            snap.issued_round = 0;
            snap.valid_tokens = static_cast<uint32_t>(numTokens);
            snap.error = kCamV2TxnErrTokenOverflow;
            cam_v2_publish_txn_cell(cell, snap);
        } else {
            const auto ownerMode = AscendC::ReadGmByPassDCache(&directory->pa_device_rounds);
            const auto members = AscendC::ReadGmByPassDCache(&directory->pa_member_mask);
            const bool roleValid = AfdNativeCapacity::ValidPaRoundTokens(roundTokens) &&
                ownerMode == kAfdPaDeviceRoundMode &&
                pa_slot_views_match<Ranks>(recvBuffer, done, deviceContext, args.rank, nativeWorkspace) &&
                AscendC::ReadGmByPassDCache(&ledger->mode) == kAfdPaDeviceRoundMode &&
                args.rank >= 0 && args.rank < deep_ep::afd::FfnStart<Ranks>() &&
                (members & (1u << args.rank)) != 0;
            if (!roleValid) {
                CamV2TxnCell snap = {};
                snap.phase = kCamV2TxnPhaseError;
                snap.mode = kCamV2TxnModePa;
                snap.error = kCamV2TxnErrInvalidRange;
                cam_v2_publish_txn_cell(cell, snap);
            } else if (numTokens == 0) {
                // Zero-token microbatch: publish a ready no-payload txn without
                // claiming a generation range or modifying the PA ledger.
                CamV2TxnCell snap = {};
                snap.base_generation = 0;
                snap.phase = kCamV2TxnPhaseReady;
                snap.mode = kCamV2TxnModePa;
                snap.reserved_rounds = 0;
                snap.issued_round = 0;
                snap.valid_tokens = 0;
                snap.error = kCamV2TxnErrNone;
                cam_v2_publish_txn_cell(cell, snap);
            } else {
                generation = cam_v2_claim_range_dev(domain, reserved);
                const auto prior = AscendC::ReadGmByPassDCache(&ledger->last_microbatch);
                const auto retired = AscendC::ReadGmByPassDCache(&ledger->retired_microbatch);
                const auto priorQuantum = AscendC::ReadGmByPassDCache(&ledger->a_round_tokens);
                const bool fresh = prior == retired && (prior == 0 ||
                    (priorQuantum <= static_cast<uint64_t>(kPhysicalRoundStride) &&
                     AfdNativeCapacity::ValidPaBaseGeneration(prior, static_cast<int32_t>(priorQuantum)) &&
                     generation > prior &&
                     generation - prior >= static_cast<uint64_t>(
                         AfdNativeCapacity::PaReservedRoundCount(static_cast<int32_t>(priorQuantum)))));
                if (!fresh) {
                    CamV2TxnCell snap = {};
                    snap.phase = kCamV2TxnPhaseError;
                    snap.mode = kCamV2TxnModePa;
                    snap.error = kCamV2TxnErrNotArmed;
                    cam_v2_publish_txn_cell(cell, snap);
                } else {
                    if (generation == 0 || !afd::cam_v2::graph::cam_v2_valid_pa_base_dev(generation, reserved)) {
                        CamV2TxnCell snap = {};
                        snap.phase = kCamV2TxnPhaseError;
                        snap.mode = kCamV2TxnModePa;
                        snap.error = kCamV2TxnErrGenExhausted;
                        cam_v2_publish_txn_cell(cell, snap);
                    } else {
                        CamV2TxnCell snap = {};
                        snap.base_generation = generation;
                        snap.phase = kCamV2TxnPhaseReady;
                        snap.mode = kCamV2TxnModePa;
                        snap.reserved_rounds = static_cast<uint32_t>(reserved);
                        snap.issued_round = 0;
                        snap.valid_tokens = static_cast<uint32_t>(numTokens);
                        snap.error = kCamV2TxnErrNone;
                        cam_v2_publish_txn_cell(cell, snap);
                    }
                }
            }
        }
    }
    AscendC::SyncAll<true>();

    if (asc_load_dev(&cell->phase) != kCamV2TxnPhaseReady) {
        return;
    }
    generation = AscendC::ReadGmByPassDCache(&cell->base_generation);
    numTokens = static_cast<int32_t>(AscendC::ReadGmByPassDCache(&cell->valid_tokens));

    if (numTokens == 0) {
        return;
    }

    const auto rounds = AfdNativeCapacity::PaRoundCount(numTokens, roundTokens);
    if (rounds == 0 || !AfdNativeCapacity::ValidPaBaseGeneration(generation, roundTokens)) {
        report_invalid_ffn_active(deviceContext);
        return;
    }

    if (AscendC::GetBlockIdx() == 0) {
        AscendC::WriteGmByPassDCache(&ledger->last_microbatch, generation);
        AscendC::WriteGmByPassDCache(&ledger->a_microbatch_tokens, static_cast<uint64_t>(numTokens));
        AscendC::WriteGmByPassDCache(&ledger->a_topk_addr, reinterpret_cast<uint64_t>(topkIdx));
        AscendC::WriteGmByPassDCache(&ledger->a_round_tokens, static_cast<uint64_t>(roundTokens));
        AscendC::WriteGmByPassDCache(&ledger->admission, generation);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    AscendC::SyncAll<true>();
    if (AscendC::ReadGmByPassDCache(&ledger->admission) != generation) {
        report_invalid_ffn_active(deviceContext);
        return;
    }

    for (int round = 0; round < rounds; ++round) {
        if (round != 0 && !WaitForPaRoundRelease<Ranks>(
                ledger, deviceContext, generation + round - 1, (round - 1) % kAfdPaDeviceSignalSlots)) {
            report_invalid_ffn_active(deviceContext);
            return;
        }
        const int begin = round * roundTokens;
        const int sliceTokens = deep_ep::math::min(numTokens - begin, roundTokens);
        const auto sfSlice = ScalePacks == 0 ? sf : sf + static_cast<int64_t>(begin) * args.sfTokenStride * 2;
        const auto topkSlice = topkIdx + static_cast<int64_t>(begin) * Spec::kTopK * sizeof(int64_t);
        const auto weightSlice = topkWeights + static_cast<int64_t>(begin) * Spec::kTopK * sizeof(float);
        const auto rows = x + static_cast<int64_t>(begin) * kHiddenStrideBytes;
        const auto metadata = metadataSendBuffer + static_cast<int64_t>(begin) * kMetadataStrideBytes;
        const auto slots = dstBufferSlotIdx + static_cast<int64_t>(begin) * Spec::kTopK * sizeof(int32_t);
        const auto sges = dstGsgeIdx + static_cast<int64_t>(begin) * Spec::kTopK * sizeof(int32_t);
        if (sliceTokens <= kSmallDispatchTokens) {
            RunNativeDispatchSendTile<Ranks, Spec, BytesPerElement, ScalePacks, kSmallDispatchTokens / kVecCores>(
                rows, sfSlice, topkSlice, weightSlice, recvBuffer, nativeWorkspace, deviceContext, control,
                metadata, slots, sges, args, generation + round, generation, round,
                static_cast<uint64_t>(numTokens), static_cast<uint64_t>(roundTokens), sliceTokens);
        } else {
            RunNativeDispatchSendTile<Ranks, Spec, BytesPerElement, ScalePacks, kPhysicalRoundStride / kVecCores>(
                rows, sfSlice, topkSlice, weightSlice, recvBuffer, nativeWorkspace, deviceContext, control,
                metadata, slots, sges, args, generation + round, generation, round,
                static_cast<uint64_t>(numTokens), static_cast<uint64_t>(roundTokens), sliceTokens);
        }
        AscendC::SyncAll<true>();
    }

    if (AscendC::GetBlockIdx() == 0) {
        AscendC::WriteGmByPassDCache(&ledger->sent_microbatch, generation);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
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
