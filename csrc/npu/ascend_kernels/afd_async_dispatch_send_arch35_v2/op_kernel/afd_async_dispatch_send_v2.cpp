// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "kernel_operator.h"
#include "afd_native_dispatch_send_tiling.h"
#include "afd_native_pa_credit_device.hpp"
#include "afd_native_pa_device_round.hpp"
#include "afd_native_ffn_active_device.hpp"
#include "cam_v2_role_layout_device.hpp"
#include <deep_ep/comm/barrier.hpp>
#include <deep_ep/impls/ep/dispatch.hpp>

namespace {
using namespace AfdNativeDispatchSendConfig;

constexpr int64_t kNativeTimeoutCycles = 100000000000;
static_assert(sizeof(deep_ep::layout::EPSignals) == kNativeWorkspaceBytes);
static_assert(sizeof(deep_ep::layout::DeviceContext) == kNativeContextBytes);

constexpr int kSmallDispatchTokens = 512;
static_assert(kSmallDispatchTokens % AfdNativeCapacity::kVectorCores == 0);
static_assert(kSmallDispatchTokens % AfdNativeCapacity::kSmallVectorCores == 0);

template <int Ranks, class Spec, int BytesPerElement, int ScalePacks, int TokensPerAiv>
__aicore__ inline void RunNativeDispatchSendTile(
    GM_ADDR x, GM_ADDR sf, GM_ADDR topkIdx, GM_ADDR topkWeights, GM_ADDR recvBuffer,
    GM_ADDR nativeWorkspace, GM_ADDR deviceContext, GM_ADDR control, GM_ADDR metadataSendBuffer,
    GM_ADDR dstBufferSlotIdx, GM_ADDR dstGsgeIdx, const AfdNativeDispatchSendTilingData& args,
    uint64_t baseGeneration = 0, uint64_t roundIndex = 0, uint64_t batchTokens = 0,
    uint64_t roundTokens = 0)
{
    deep_ep::afd_dispatch_send_impl<Ranks, Spec::kExperts, Spec::kTopK, kExpertAlignment,
        false, false, Spec::kCores, Spec::kHidden * BytesPerElement, ScalePacks,
        kMaxTokensPerRank, kNativeUbBytes, kNativeTimeoutCycles, false, TokensPerAiv>(
        x, ScalePacks == 0 ? nullptr : reinterpret_cast<__gm__ deep_ep::sf_pack_t*>(sf),
        reinterpret_cast<__gm__ int64_t*>(topkIdx), reinterpret_cast<__gm__ float*>(topkWeights),
        reinterpret_cast<__gm__ uint8_t*>(metadataSendBuffer),
        reinterpret_cast<__gm__ int*>(dstBufferSlotIdx), reinterpret_cast<__gm__ int*>(dstGsgeIdx),
        recvBuffer, nativeWorkspace, deviceContext,
        reinterpret_cast<__gm__ deep_ep::afd::AfdDispatchControl*>(control), args.generation, args.modelLayer,
        baseGeneration, roundIndex, batchTokens, roundTokens, args.rank, args.numTokens,
        args.sfTokenStride, args.sfHiddenStride);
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

template <int Ranks, class Spec, int BytesPerElement, int ScalePacks>
__aicore__ inline void RunPaDeviceDispatch(GM_ADDR x, GM_ADDR sf, GM_ADDR topkIdx, GM_ADDR topkWeights,
    GM_ADDR recvBuffer, GM_ADDR nativeWorkspace, GM_ADDR deviceContext, GM_ADDR control, GM_ADDR metadataSendBuffer,
    GM_ADDR dstBufferSlotIdx, GM_ADDR dstGsgeIdx, const AfdNativeDispatchSendTilingData& args)
{
    using namespace deep_ep::afd;
    AscendC::InitSocState();
    constexpr int kPhysicalRoundStride = AfdNativeCapacity::kPaCommunicationRoundTokens;
    constexpr int kHiddenStrideBytes = Spec::kHidden * BytesPerElement;
    constexpr int64_t kMetadataStrideBytes = AfdNativeCapacity::kRouteMetadataBytes + ScalePacks * sizeof(int16_t);
    auto* done = control + sizeof(AfdDispatchControl);
    auto* ledger = reinterpret_cast<__gm__ AfdPaDeviceRoundLedger*>(done + kAfdPaDeviceRoundLedgerOffset);
    auto* directory = pa_window_directory(nativeWorkspace);
    const auto ownerMode = AscendC::ReadGmByPassDCache(&directory->pa_device_rounds);
    const auto members = AscendC::ReadGmByPassDCache(&directory->pa_member_mask);
    if (!AfdNativeCapacity::ValidPaRoundTokens(args.paCommRoundTokens) || ownerMode != kAfdPaDeviceRoundMode ||
        !pa_slot_views_match<Ranks>(recvBuffer, done, deviceContext, args.rank, nativeWorkspace) ||
        AscendC::ReadGmByPassDCache(&ledger->mode) != kAfdPaDeviceRoundMode ||
        args.rank < 0 || args.rank >= deep_ep::afd::FfnStart<Ranks>() || (members & (1u << args.rank)) == 0) {
        report_invalid_ffn_active(deviceContext);
        return;
    }
    const auto roundTokens = static_cast<int32_t>(args.paCommRoundTokens);
    const auto rounds = AfdNativeCapacity::PaRoundCount(args.numTokens, roundTokens);
    if (rounds == 0 || !AfdNativeCapacity::ValidPaBaseGeneration(args.generation, roundTokens)) {
        report_invalid_ffn_active(deviceContext);
        return;
    }
    if (AscendC::GetBlockIdx() == 0) {
        const auto prior = AscendC::ReadGmByPassDCache(&ledger->last_microbatch);
        const auto retired = AscendC::ReadGmByPassDCache(&ledger->retired_microbatch);
        const auto priorQuantum = AscendC::ReadGmByPassDCache(&ledger->a_round_tokens);
        const bool fresh = prior == retired && (prior == 0 ||
            (priorQuantum <= static_cast<uint64_t>(kPhysicalRoundStride) &&
             AfdNativeCapacity::ValidPaBaseGeneration(prior, static_cast<int32_t>(priorQuantum)) &&
             args.generation > prior &&
             args.generation - prior >= static_cast<uint64_t>(
                 AfdNativeCapacity::PaReservedRoundCount(static_cast<int32_t>(priorQuantum)))));
        if (fresh) {
            AscendC::WriteGmByPassDCache(&ledger->last_microbatch, args.generation);
            AscendC::WriteGmByPassDCache(&ledger->a_microbatch_tokens, static_cast<uint64_t>(args.numTokens));
            AscendC::WriteGmByPassDCache(&ledger->a_topk_addr, reinterpret_cast<uint64_t>(topkIdx));
            AscendC::WriteGmByPassDCache(&ledger->a_round_tokens, static_cast<uint64_t>(roundTokens));
        }
        AscendC::WriteGmByPassDCache(&ledger->admission, fresh ? args.generation : uint64_t{0});
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    AscendC::SyncAll<true>();
    if (AscendC::ReadGmByPassDCache(&ledger->admission) != args.generation) {
        report_invalid_ffn_active(deviceContext);
        return;
    }

    for (int round = 0; round < rounds; ++round) {
        if (round != 0 && !WaitForPaRoundRelease<Ranks>(
                ledger, deviceContext, args.generation + round - 1, (round - 1) % kAfdPaDeviceSignalSlots)) {
            report_invalid_ffn_active(deviceContext);
            return;
        }
        const int begin = round * roundTokens;
        auto slice = args;
        slice.numTokens = deep_ep::math::min(args.numTokens - begin, roundTokens);
        slice.generation = args.generation + round;
        const auto sfSlice = ScalePacks == 0 ? sf : sf + static_cast<int64_t>(begin) * args.sfTokenStride * 2;
        const auto topkSlice = topkIdx + static_cast<int64_t>(begin) * Spec::kTopK * sizeof(int64_t);
        const auto weightSlice = topkWeights + static_cast<int64_t>(begin) * Spec::kTopK * sizeof(float);
        const auto rows = x + static_cast<int64_t>(begin) * kHiddenStrideBytes;
        const auto metadata = metadataSendBuffer + static_cast<int64_t>(begin) * kMetadataStrideBytes;
        const auto slots = dstBufferSlotIdx + static_cast<int64_t>(begin) * Spec::kTopK * sizeof(int32_t);
        const auto sges = dstGsgeIdx + static_cast<int64_t>(begin) * Spec::kTopK * sizeof(int32_t);
        if (slice.numTokens <= kSmallDispatchTokens) {
            RunNativeDispatchSendTile<Ranks, Spec, BytesPerElement, ScalePacks, kSmallDispatchTokens / Spec::kCores>(
                rows, sfSlice, topkSlice, weightSlice, recvBuffer, nativeWorkspace, deviceContext, control,
                metadata, slots, sges, slice, args.generation, round, args.numTokens, roundTokens);
        } else {
            constexpr int tileRows = AfdNativeCapacity::DispatchTileRows<Spec>(kPhysicalRoundStride);
            RunNativeDispatchSendTile<Ranks, Spec, BytesPerElement, ScalePacks, tileRows / Spec::kCores>(
                rows, sfSlice, topkSlice, weightSlice, recvBuffer, nativeWorkspace, deviceContext, control,
                metadata, slots, sges, slice, args.generation, round, args.numTokens, roundTokens);
        }
        // All AIVs observe DS drain and the Ready publisher before re-entering Native.
        AscendC::SyncAll<true>();
    }
    if (AscendC::GetBlockIdx() == 0) {
        AscendC::WriteGmByPassDCache(&ledger->sent_microbatch, args.generation);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
}

template <int Ranks, class Spec, int BytesPerElement, int ScalePacks>
__aicore__ inline void RunNativeDispatchSend(
    GM_ADDR x, GM_ADDR sf, GM_ADDR topkIdx, GM_ADDR topkWeights, GM_ADDR recvBuffer,
    GM_ADDR nativeWorkspace, GM_ADDR deviceContext, GM_ADDR control, GM_ADDR metadataSendBuffer,
    GM_ADDR dstBufferSlotIdx, GM_ADDR dstGsgeIdx, const AfdNativeDispatchSendTilingData& args)
{
    if (!deep_ep::afd::role_format_matches(nativeWorkspace, ScalePacks != 0)) {
        deep_ep::afd::report_invalid_ffn_active(deviceContext);
        return;
    }
    if (args.paCommRoundTokens != 0) {
        RunPaDeviceDispatch<Ranks, Spec, BytesPerElement, ScalePacks>(x, sf, topkIdx, topkWeights, recvBuffer,
            nativeWorkspace, deviceContext, control, metadataSendBuffer, dstBufferSlotIdx, dstGsgeIdx, args);
        return;
    }
    // 2A2F FP8 legacy and PA-device buffers can have the same byte extent.
    if (AscendC::ReadGmByPassDCache(
            &deep_ep::afd::pa_window_directory(nativeWorkspace)->pa_device_rounds) != 0) {
        deep_ep::afd::report_invalid_ffn_active(deviceContext);
        return;
    }
    if (args.usePaSlot != 0) {
        AscendC::InitSocState();
        const auto done = control + sizeof(deep_ep::afd::AfdDispatchControl);
        if (!deep_ep::afd::pa_slot_views_match<Ranks>(recvBuffer, done, deviceContext, args.rank, nativeWorkspace) ||
            !deep_ep::afd::admit_pa_slot<false, Ranks>(deep_ep::afd::pa_slot_credit(done), nullptr, args.generation)) {
            return;
        }
    }
    // Keep the full PA inbox geometry. Only the native local AIV tile is smaller
    // for short batches, so all lanes can write the same transport record format.
    if (args.numTokens <= kSmallDispatchTokens) {
        RunNativeDispatchSendTile<Ranks, Spec, BytesPerElement, ScalePacks, kSmallDispatchTokens / Spec::kCores>(
            x, sf, topkIdx, topkWeights, recvBuffer, nativeWorkspace, deviceContext, control,
            metadataSendBuffer, dstBufferSlotIdx, dstGsgeIdx, args);
    } else {
        constexpr int tileRows = AfdNativeCapacity::DispatchTileRows<Spec>(kMaxTokensPerRank);
        constexpr int rowsPerCore = (tileRows + Spec::kCores - 1) / Spec::kCores;
        RunNativeDispatchSendTile<Ranks, Spec, BytesPerElement, ScalePacks, rowsPerCore>(
            x, sf, topkIdx, topkWeights, recvBuffer, nativeWorkspace, deviceContext, control,
            metadataSendBuffer, dstBufferSlotIdx, dstGsgeIdx, args);
    }
}
}  // namespace

extern "C" __global__ __aicore__ void afd_async_dispatch_send_v2(
    GM_ADDR x, GM_ADDR sf, GM_ADDR topkIdx, GM_ADDR topkWeights, GM_ADDR recvBuffer,
    GM_ADDR nativeWorkspace, GM_ADDR deviceContext, GM_ADDR control, GM_ADDR metadataSendBuffer,
    GM_ADDR dstBufferSlotIdx, GM_ADDR dstGsgeIdx, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(AfdNativeDispatchSendTilingData);
    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR <= 82", AfdNativeDispatchSendTilingData);
    GET_TILING_DATA_WITH_STRUCT(AfdNativeDispatchSendTilingData, tilingData, tiling);
    (void)workspace;
#define RUN_CAM_V2(key, world, model, bf, fp) \
    if (TILING_KEY_IS(bf)) { \
        AfdNativeCapacity::RunAttentionTransport<AfdNativeCapacity::model, world>(AscendC::GetBlockNum(), \
            [&](auto spec) __aicore__ { \
                RunNativeDispatchSend<world, decltype(spec), 2, 0>(x, sf, topkIdx, topkWeights, recvBuffer, nativeWorkspace, \
                    deviceContext, control, metadataSendBuffer, dstBufferSlotIdx, dstGsgeIdx, tilingData); \
            }); \
    } \
    if (TILING_KEY_IS(fp)) { \
        AfdNativeCapacity::RunAttentionTransport<AfdNativeCapacity::model, world>(AscendC::GetBlockNum(), \
            [&](auto spec) __aicore__ { \
                RunNativeDispatchSend<world, decltype(spec), 1, AfdNativeCapacity::model::kFp8ScalePacks>(x, sf, topkIdx, topkWeights, recvBuffer, nativeWorkspace, \
                    deviceContext, control, metadataSendBuffer, dstBufferSlotIdx, dstGsgeIdx, tilingData); \
            }); \
    }
    CAM_V2_WIRE_SPECS(RUN_CAM_V2)
#undef RUN_CAM_V2
}
