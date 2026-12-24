// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "kernel_operator.h"
#include <type_traits>
#include "cam_v2_role_layout_device.hpp"
#include "afd_native_ffn_active_device.hpp"
#include "afd_native_da_dual.hpp"
#include "afd_native_combine_send_tiling.h"
#include "afd_native_ffn_piece_device.hpp"
#include "afd_native_return_protocol.hpp"
#include "afd_native_dispatch_protocol.hpp"
#include "afd_native_pa_credit.hpp"
#include "afd_native_pa_device_round.hpp"
#include <deep_ep/impls/ep/combine.hpp>

namespace {
using namespace AfdNativeCombineSendConfig;
constexpr int64_t kNativeTimeoutCycles = 100000000000;

static_assert(sizeof(deep_ep::layout::DeviceContext) == kNativeContextBytes, "Device context extent");
static_assert(sizeof(deep_ep::afd::AfdReturnControl) == kReturnControlBytes, "Return control extent");

struct PaReturnRound {
    int32_t tokenOffset;
    int32_t signalSlot;
};

template <int Ranks>
__aicore__ __forceinline__ PaReturnRound ReadPaReturnRound(__gm__ deep_ep::afd::AfdFfnActive* active,
    GM_ADDR returnControl, uint32_t sources, uint64_t generation)
{
    using namespace deep_ep::afd;
    using namespace AfdNativeCapacity;
    constexpr PaReturnRound kInvalidRound{0, -1};
    auto* ledger = reinterpret_cast<__gm__ AfdPaDeviceRoundLedger*>(
        returnControl + kAfdPaDeviceRoundLedgerOffset);
    const auto controlAddress = AscendC::ReadGmByPassDCache(&active->control_addr);
    if (AscendC::ReadGmByPassDCache(&ledger->mode) != kAfdPaDeviceRoundMode ||
        AscendC::ReadGmByPassDCache(&active->transport_slot) != 0 || controlAddress == 0) {
        return kInvalidRound;
    }
    // Scheduler froze a common base, round and quantum for all selected sources.
    auto* control = reinterpret_cast<__gm__ AfdDispatchControl*>(controlAddress);
    #pragma unroll
    for (int source = 0; source < Ranks / 2; ++source) {
        if ((sources & (1u << source)) != 0) {
            auto& ready = control->source[source].ready;
            if (AscendC::ReadGmByPassDCache(&ready.generation) != generation) {
                return kInvalidRound;
            }
            const auto base = AscendC::ReadGmByPassDCache(&ready.pa_base_generation);
            const auto index = AscendC::ReadGmByPassDCache(&ready.pa_round_index);
            const auto quantum = AscendC::ReadGmByPassDCache(&ready.pa_round_tokens);
            const auto total = AscendC::ReadGmByPassDCache(&ready.pa_microbatch_tokens);
            if (quantum > kPaCommunicationRoundTokens || total > kPaMaxMicrobatchTokens ||
                !ValidPaBaseGeneration(base, static_cast<int32_t>(quantum)) ||
                base != AscendC::ReadGmByPassDCache(&ledger->f_microbatch) ||
                quantum != AscendC::ReadGmByPassDCache(&ledger->f_round_tokens) ||
                generation < base || generation - base != index ||
                index >= static_cast<uint64_t>(PaRoundCount(static_cast<int32_t>(total), static_cast<int32_t>(quantum)))) {
                return kInvalidRound;
            }
            return {static_cast<int32_t>(index * quantum), static_cast<int32_t>(index % kAfdPaDeviceSignalSlots)};
        }
    }
    return kInvalidRound;
}

template <int Ranks, class Spec>
__aicore__ __forceinline__ void SendPaNative(GM_ADDR x, GM_ADDR weights, GM_ADDR recvSrcMetadata, GM_ADDR rankPrefix,
    GM_ADDR buffer, GM_ADDR sendBuffer, GM_ADDR nativeWorkspace, GM_ADDR deviceContext, GM_ADDR returnControl,
    int32_t rank, uint32_t sources, uint64_t generation, int32_t tokenOffset)
{
    using namespace deep_ep::afd;
    deep_ep::afd_combine_send_impl<Ranks, Spec::kFfn, Spec::kTopK, Spec::kHidden, kMaxTokensPerRank, Spec::kCores,
        kNativeTimeoutCycles, kNativeUbBytes, false, true, true, AfdNativeCapacity::kPaMaxMicrobatchTokens>(
        reinterpret_cast<__gm__ bfloat16_t*>(x), reinterpret_cast<__gm__ float*>(weights),
        reinterpret_cast<__gm__ int*>(recvSrcMetadata), reinterpret_cast<__gm__ int*>(rankPrefix),
        buffer, sendBuffer, nativeWorkspace, deviceContext,
        reinterpret_cast<__gm__ AfdReturnControl*>(returnControl), rank, sources, generation,
        false, nullptr, tokenOffset);
}

template <int Ranks>
__aicore__ __forceinline__ void PublishPaRoundReceipt(GM_ADDR returnControl, GM_ADDR deviceContext,
    int32_t rank, uint32_t sources, uint64_t generation, int32_t signalSlot)
{
    using namespace deep_ep::afd;
    if (AscendC::GetBlockIdx() != 0) {
        return;
    }
    auto* context = reinterpret_cast<__gm__ deep_ep::layout::DeviceContext*>(deviceContext);
    const auto registeredBase = AscendC::ReadGmByPassDCache(&context->scaleup_peer_ptrs[rank]);
    const auto offset = reinterpret_cast<uint64_t>(returnControl) - registeredBase + kAfdPaDeviceRoundLedgerOffset;
    const int32_t relativeF = rank - Ranks / 2;
    // This phase opts into one window with the same control offset on both roles.
    #pragma unroll
    for (int source = 0; source < Ranks / 2; ++source) {
        if ((sources & (1u << source)) != 0) {
            const auto peer = AscendC::ReadGmByPassDCache(&context->scaleup_peer_ptrs[source]);
            auto* ledger = reinterpret_cast<__gm__ AfdPaDeviceRoundLedger*>(peer + offset);
            AscendC::WriteGmByPassDCache(&ledger->signals[signalSlot][relativeF % 4].sector[relativeF / 4].consumed, generation);
        }
    }
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    #pragma unroll
    for (int source = 0; source < Ranks / 2; ++source) {
        if ((sources & (1u << source)) != 0) {
            const auto peer = AscendC::ReadGmByPassDCache(&context->scaleup_peer_ptrs[source]);
            auto* ledger = reinterpret_cast<__gm__ AfdPaDeviceRoundLedger*>(peer + offset);
            AscendC::WriteGmByPassDCache(&ledger->signals[signalSlot][relativeF % 4].sector[relativeF / 4].done, generation);
        }
    }
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}

template <int Ranks, class Spec>
__aicore__ __forceinline__ void RunCombinePiece(GM_ADDR x, GM_ADDR weights, GM_ADDR recvSrcMetadata,
    GM_ADDR rankPrefix, GM_ADDR buffer, GM_ADDR nativeWorkspace, GM_ADDR deviceContext,
    GM_ADDR returnControl, GM_ADDR sendBuffer, const AfdNativeCombineSendTilingData& tiling)
{
    using namespace deep_ep::afd;
    AscendC::InitSocState();
    auto* active = ffn_active(nativeWorkspace);
    auto* piece = ffn_piece(nativeWorkspace);
    uint64_t admission = kAfdFfnPieceRejected;
    if (AscendC::GetBlockIdx() == 0) {
        const auto phase = AscendC::ReadGmByPassDCache(&active->phase);
        if (tiling.expectedSources == kAfdPlanFrozenPa &&
            (phase == kAfdFfnEmpty || phase == kAfdFfnRetired)) {
            admission = kAfdFfnNoWork;
        } else if (match_ffn_piece<Ranks>(active, piece, kAfdFfnPieceMaterialized, rankPrefix, buffer, tiling.rows) &&
            AscendC::ReadGmByPassDCache(&piece->return_control_addr) == reinterpret_cast<uint64_t>(returnControl) &&
            AscendC::ReadGmByPassDCache(&piece->recv_metadata_addr) == reinterpret_cast<uint64_t>(recvSrcMetadata)) {
            admission = kAfdFfnPieceAdmitted;
        }
    }
    admission = broadcast_ffn_piece_admission(active, admission);
    if (admission == kAfdFfnNoWork) {
        return;
    }
    if (admission == kAfdFfnPieceRejected) {
        report_invalid_ffn_active(deviceContext);
        return;
    }

    const auto sources = AscendC::ReadGmByPassDCache(&piece->expected_sources);
    const auto generation = AscendC::ReadGmByPassDCache(&piece->generation);
    const bool final = AscendC::ReadGmByPassDCache(&piece->final_piece) != 0;
    if (tiling.paDeviceRound != 0) {
        const auto round = ReadPaReturnRound<Ranks>(active, returnControl, sources, generation);
        if (round.signalSlot < 0) {
            report_invalid_ffn_active(deviceContext);
            return;
        }
        SendPaNative<Ranks, Spec>(x, weights, recvSrcMetadata, rankPrefix, buffer, sendBuffer, nativeWorkspace, deviceContext,
            returnControl, tiling.rank, sources, generation, round.tokenOffset);
        if (final) {
            retire_ffn_window(nativeWorkspace, active, generation);
        }
        finish_ffn_piece<Ranks>(active, piece, final);
        if (final) {
            PublishPaRoundReceipt<Ranks>(returnControl, deviceContext, tiling.rank, sources, generation, round.signalSlot);
        }
        return;
    }
    deep_ep::afd_combine_send_impl<Ranks, Spec::kFfn, Spec::kTopK, Spec::kHidden, kMaxTokensPerRank, Spec::kCores,
        kNativeTimeoutCycles, kNativeUbBytes, false, true>(
        reinterpret_cast<__gm__ bfloat16_t*>(x), reinterpret_cast<__gm__ float*>(weights),
        reinterpret_cast<__gm__ int*>(recvSrcMetadata), reinterpret_cast<__gm__ int*>(rankPrefix),
        buffer, sendBuffer, nativeWorkspace, deviceContext,
        reinterpret_cast<__gm__ AfdReturnControl*>(returnControl), tiling.rank, sources, generation, final);
    if (final) {
        retire_ffn_window(nativeWorkspace, active, generation);
    }
    finish_ffn_piece<Ranks>(active, piece, final);
}

template <int Ranks, class Spec>
__aicore__ inline void RunNativeCombineSend(GM_ADDR x, GM_ADDR weights, GM_ADDR recvSrcMetadata, GM_ADDR rankPrefix,
    GM_ADDR buffer, GM_ADDR nativeWorkspace, GM_ADDR deviceContext, GM_ADDR returnControl, GM_ADDR sendBuffer,
    const AfdNativeCombineSendTilingData& tiling)
{
    if (tiling.expectedSources == deep_ep::afd::kAfdUseFrozenPiece ||
        tiling.expectedSources == deep_ep::afd::kAfdPlanFrozenPa) {
        RunCombinePiece<Ranks, Spec>(x, weights, recvSrcMetadata, rankPrefix, buffer, nativeWorkspace, deviceContext,
            returnControl, sendBuffer, tiling);
        return;
    }

    const bool da = tiling.expectedSources == deep_ep::afd::kAfdUseFrozenDa;
    const bool scheduled = tiling.expectedSources == deep_ep::afd::kAfdUseFrozenSources || da;
    auto* active = deep_ep::afd::ffn_active(nativeWorkspace);
    if (da) AscendC::InitSocState();
    if (da && AscendC::ReadGmByPassDCache(&active->transport_slot) == deep_ep::afd::kDaDualTransportTag) {
        using namespace deep_ep::afd;
        uint32_t members = 0;
        uint64_t epoch = 0;
        const auto stride = da_dual_stride(nativeWorkspace);
        const auto slot = AscendC::ReadGmByPassDCache(&da_dual(nativeWorkspace)->base_slot);
        constexpr auto return_offset = kAfdFfnWorkspaceBytes + sizeof(AfdDispatchControl);
        if (stride == 0 || !read_da_dual_active<Ranks>(active, kAfdFfnMaterialized, members, epoch) ||
            !valid_da_window_selection<Ranks>(nativeWorkspace, slot, members) ||
            AscendC::ReadGmByPassDCache(&active->da_rows_capacity) != tiling.rows ||
            AscendC::ReadGmByPassDCache(&active->da_rank_prefix_addr) != reinterpret_cast<uint64_t>(rankPrefix) ||
            AscendC::ReadGmByPassDCache(&active->da_metadata_addr) != reinterpret_cast<uint64_t>(recvSrcMetadata) ||
            returnControl != nativeWorkspace + return_offset || buffer != nativeWorkspace + kAfdPaNativePayloadOffset) {
            report_invalid_ffn_active(deviceContext);
            return;
        }
        const auto* ticket = da_dual(nativeWorkspace);
        const auto role = read_role_layout(nativeWorkspace);
        const auto send = [&](auto compact) __aicore__ {
            constexpr auto cap = decltype(compact)::value ? kDaWindowTokens : kMaxTokensPerRank;
            deep_ep::afd_combine_send_impl<Ranks, Spec::kFfn, Spec::kTopK, Spec::kHidden, cap, Spec::kCores,
                kNativeTimeoutCycles, kNativeUbBytes, false, true, decltype(compact)::value, cap, true>(
                reinterpret_cast<__gm__ bfloat16_t*>(x), reinterpret_cast<__gm__ float*>(weights),
                reinterpret_cast<__gm__ int*>(recvSrcMetadata), reinterpret_cast<__gm__ int*>(rankPrefix),
                buffer, sendBuffer, nativeWorkspace, deviceContext,
                reinterpret_cast<__gm__ AfdReturnControl*>(returnControl), tiling.rank, members, epoch, true,
                ticket->generations, 0, role.source_mask ? role.remote_stride : stride, slot);
        };
        if (role.source_mask) {
            send(std::true_type{});
        } else {
            send(std::false_type{});
        }
        if (AscendC::GetBlockIdx() == 0) {
            auto* history = reinterpret_cast<__gm__ AfdFfnDaHistory*>(nativeWorkspace + kAfdFfnDaHistoryOffset);
            #pragma unroll
            for (int member = 0; member < Ranks; ++member) {
                if ((members & (1u << member)) != 0) {
                    const auto seq = AscendC::ReadGmByPassDCache(da_dual(nativeWorkspace)->generations + member);
                    AscendC::WriteGmByPassDCache(&history->retired_generation[slot + member / (Ranks / 2)][member % (Ranks / 2)], seq);
                }
            }
        }
        publish_ffn_phase(active, kAfdFfnRetired);
        return;
    }
    auto sources = static_cast<uint32_t>(tiling.expectedSources);
    auto generation = tiling.generation;
    if (scheduled) {
        if (!da) AscendC::InitSocState();
        using namespace deep_ep::afd;
        constexpr auto kReturnOffset = kAfdFfnWorkspaceBytes + sizeof(AfdDispatchControl);
        const auto slot = AscendC::ReadGmByPassDCache(&active->transport_slot);
        const auto da_rows = AscendC::ReadGmByPassDCache(&active->da_rows_capacity);
        if (!read_ffn_active<Ranks>(active, kAfdFfnMaterialized, sources, generation) || slot >= kAfdPaWindowLimit ||
            (da ? da_rows == 0 || da_rows != tiling.rows ||
                    AscendC::ReadGmByPassDCache(&active->da_rank_prefix_addr) != reinterpret_cast<uint64_t>(rankPrefix) ||
                    AscendC::ReadGmByPassDCache(&active->da_metadata_addr) != reinterpret_cast<uint64_t>(recvSrcMetadata)
                : da_rows != 0) ||
            pa_window_index(nativeWorkspace, returnControl, kReturnOffset) != static_cast<int32_t>(slot) ||
            pa_window_index(nativeWorkspace, buffer, kAfdPaNativePayloadOffset) != static_cast<int32_t>(slot)) {
            report_invalid_ffn_active(deviceContext);
            return;
        }
    }
    if (tiling.paDeviceRound != 0) {
        using namespace deep_ep::afd;
        const auto round = ReadPaReturnRound<Ranks>(active, returnControl, sources, generation);
        if (round.signalSlot < 0) {
            report_invalid_ffn_active(deviceContext);
            return;
        }
        SendPaNative<Ranks, Spec>(x, weights, recvSrcMetadata, rankPrefix, buffer, sendBuffer, nativeWorkspace, deviceContext,
            returnControl, tiling.rank, sources, generation, round.tokenOffset);
        retire_ffn_window(nativeWorkspace, active, generation);
        publish_ffn_phase(active, kAfdFfnRetired);
        PublishPaRoundReceipt<Ranks>(returnControl, deviceContext, tiling.rank, sources, generation, round.signalSlot);
        return;
    }
    deep_ep::afd_combine_send_impl<Ranks, Spec::kFfn, Spec::kTopK, Spec::kHidden, kMaxTokensPerRank, Spec::kCores,
        kNativeTimeoutCycles, kNativeUbBytes, false, true>(
        reinterpret_cast<__gm__ bfloat16_t*>(x), reinterpret_cast<__gm__ float*>(weights),
        reinterpret_cast<__gm__ int*>(recvSrcMetadata), reinterpret_cast<__gm__ int*>(rankPrefix),
        buffer, sendBuffer, nativeWorkspace, deviceContext,
        reinterpret_cast<__gm__ deep_ep::afd::AfdReturnControl*>(returnControl),
        tiling.rank, sources, generation, true, da ? active->da_source_generations : nullptr);
    if (scheduled) {
        using namespace deep_ep::afd;
        if (da && AscendC::GetBlockIdx() == 0) {
            const auto slot = AscendC::ReadGmByPassDCache(&active->transport_slot);
            auto* history = reinterpret_cast<__gm__ AfdFfnDaHistory*>(nativeWorkspace + kAfdFfnDaHistoryOffset);
            #pragma unroll
            for (int source = 0; source < Ranks / 2; ++source) {
                if ((sources & (1u << source)) != 0) {
                    const auto member_epoch = AscendC::ReadGmByPassDCache(&active->da_source_generations[source]);
                    AscendC::WriteGmByPassDCache(&history->retired_generation[slot][source], member_epoch);
                }
            }
        }
        if (!da) {
            retire_ffn_window(nativeWorkspace, active, generation);
        }
        publish_ffn_phase(active, kAfdFfnRetired);
    }
}
}  // namespace

extern "C" __global__ __aicore__ void afd_async_combine_send_v2(GM_ADDR x, GM_ADDR weights, GM_ADDR recvSrcMetadata,
    GM_ADDR rankPrefix, GM_ADDR buffer, GM_ADDR nativeWorkspace, GM_ADDR deviceContext, GM_ADDR returnControl,
    GM_ADDR sendBuffer, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(AfdNativeCombineSendTilingData);
    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR <= 41", AfdNativeCombineSendTilingData);
    GET_TILING_DATA_WITH_STRUCT(AfdNativeCombineSendTilingData, tilingData, tiling);
    (void)workspace;
#define RUN_CAM_V2(key, world, model, bf, fp) \
    if (TILING_KEY_IS(key)) { \
        AfdNativeCapacity::RunTransport<AfdNativeCapacity::model, world>(AscendC::GetBlockNum(), \
            [&](auto spec) __aicore__ { \
                RunNativeCombineSend<AfdNativeCapacity::PrefixSlots(world), decltype(spec)>(x, weights, recvSrcMetadata, rankPrefix, buffer, nativeWorkspace, deviceContext, \
                    returnControl, sendBuffer, tilingData); \
            }); \
    }
    CAM_V2_WIRE_SPECS(RUN_CAM_V2)
#undef RUN_CAM_V2
}
