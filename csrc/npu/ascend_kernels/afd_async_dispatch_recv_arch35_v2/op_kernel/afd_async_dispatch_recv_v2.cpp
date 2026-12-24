// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "kernel_operator.h"
#include "afd_native_ffn_active_device.hpp"
#include "afd_native_da_dual.hpp"
#include "afd_native_dispatch_recv_prefix.hpp"
#include "afd_native_dispatch_recv_tiling.h"
#include "afd_native_ffn_piece_device.hpp"
#include "afd_native_pa_credit.hpp"
#include "afd_native_pa_device_round.hpp"
#include "afd_native_pa_piece_planner.hpp"
#include "cam_v2_mq_handoff_device.hpp"
#include <deep_ep/impls/ep/dispatch_copy_epilogue.hpp>

namespace {
constexpr int kExpertAlignment = AfdNativeCapacity::kExpertRowsAlignment;
constexpr int kSourceCapacity = AfdNativeDispatchRecvConfig::kMaxTokensPerRank;
constexpr int kNativeUbBytes = AfdNativeCapacity::kUbBytes;
constexpr int64_t kNativeTimeoutCycles = 100000000000;

static_assert(sizeof(deep_ep::layout::DeviceContext) == AfdNativeDispatchRecvConfig::kNativeContextBytes,
    "Device context extent must match host validation");
static_assert(sizeof(deep_ep::afd::AfdDispatchControl) == AfdNativeDispatchRecvConfig::kDispatchControlBytes,
    "Dispatch control extent must match host validation");

template <int Ranks, class Spec, int BytesPerElement, int ScalePacks, bool Sliced, bool DualDa = false, int Capacity = kSourceCapacity>
__aicore__ __forceinline__ void CopyDispatchPiece(GM_ADDR recvBuffer, GM_ADDR nativeWorkspace,
    GM_ADDR rankPrefix, GM_ADDR expertPrefix, GM_ADDR recvX, GM_ADDR recvSf,
    GM_ADDR recvTopkWeights, GM_ADDR recvSrcMetadata, int rank, const __gm__ int* sourceBegins, uint64_t stride = 0)
{
    deep_ep::dispatch_copy_epilogue_impl<Ranks, Spec::kFfn, Spec::kExperts, Spec::kTopK, kExpertAlignment,
        false, true, Spec::kCores, Spec::kHidden * BytesPerElement, ScalePacks,
        Capacity, kNativeUbBytes, kNativeTimeoutCycles, false, Sliced, DualDa>(recvBuffer, nativeWorkspace,
        nullptr, reinterpret_cast<__gm__ int*>(rankPrefix), reinterpret_cast<__gm__ int*>(expertPrefix),
        recvX, ScalePacks == 0 ? nullptr : reinterpret_cast<__gm__ deep_ep::sf_pack_t*>(recvSf),
        reinterpret_cast<__gm__ float*>(recvTopkWeights), reinterpret_cast<__gm__ int*>(recvSrcMetadata),
        rank, ScalePacks, ScalePacks == 0 ? 0 : 1, sourceBegins, stride, deep_ep::afd::read_role_layout(nativeWorkspace).source_mask);
}

template <int Ranks, class Spec>
__aicore__ __forceinline__ void WriteGmmGroupList(GM_ADDR expertPrefix, GM_ADDR groupList)
{
    auto* prefix = reinterpret_cast<__gm__ int32_t*>(expertPrefix);
    auto* output = reinterpret_cast<__gm__ int64_t*>(groupList);
    constexpr int32_t LocalExperts = Spec::kExperts / AfdNativeCapacity::ExpertPartitions<Ranks, Spec>();
    for (int32_t expert = AscendC::GetBlockIdx(); expert < LocalExperts; expert += Spec::kCores) {
        const auto end = AscendC::ReadGmByPassDCache(prefix + expert);
        const auto start = expert == 0 ? 0 : AscendC::ReadGmByPassDCache(prefix + expert - 1);
        const auto count = deep_ep::math::align(end, kExpertAlignment) - deep_ep::math::align(start, kExpertAlignment);
        AscendC::WriteGmByPassDCache(output + expert, static_cast<int64_t>(count));
    }
}

template <int Ranks, class Spec, int BytesPerElement, int ScalePacks>
__aicore__ __forceinline__ uint64_t PlanPaAtDrEntry(GM_ADDR recvBuffer, GM_ADDR nativeWorkspace,
    GM_ADDR control, GM_ADDR rankPrefix, GM_ADDR expertPrefix,
    const AfdNativeDispatchRecvTilingData& tiling)
{
    using namespace deep_ep::afd;
    if (AscendC::ReadGmByPassDCache(&pa_window_directory(nativeWorkspace)->pa_device_rounds) !=
        kAfdPaDeviceRoundMode || pa_window_index(nativeWorkspace, control, kAfdFfnWorkspaceBytes) != 0) {
        return kAfdFfnPieceRejected;
    }
    const auto phase = AscendC::ReadGmByPassDCache(&ffn_active(nativeWorkspace)->phase);
    if (phase == kAfdFfnEmpty || phase == kAfdFfnRetired) {
        return kAfdFfnNoWork;
    }
    // The owner places return control immediately after the matching input control.
    const auto controlAddress = reinterpret_cast<uint64_t>(control);
    if (controlAddress > UINT64_MAX - sizeof(AfdDispatchControl)) {
        return kAfdFfnPieceRejected;
    }
    auto* returnControl = reinterpret_cast<GM_ADDR>(controlAddress + sizeof(AfdDispatchControl));
    static_assert(sizeof(deep_ep::layout::EPSignals) == kAfdFfnWorkspaceBytes);
    AfdNativeFfnPiecePlanTilingData config{static_cast<uint32_t>(tiling.rank), tiling.rows};
    AfdNativeStage4::Plan result{};
    uint64_t generation = 0;
    uint32_t index = 0;
    uint32_t final = 0;
    if (pa_piece_planner::PlanPiece<Ranks, Spec::kHidden * BytesPerElement, ScalePacks * sizeof(int16_t), true, Spec>(
            recvBuffer, nativeWorkspace, control, returnControl, rankPrefix, expertPrefix,
            config, generation, index, final, result) != AfdNativeFfnPiecePlanConfig::kPlanned) {
        return kAfdFfnPieceRejected;
    }
    if (index != 0 || final == 0) {
        return kAfdFfnPieceAdmitted;
    }

    // The whole piece was produced in this same DR invocation. Recheck the live
    // source generations and prefix bounds while using the planner's own result.
    // Split pieces and caller-provided plans retain the complete validator.
    uint32_t mask = 0;
    uint64_t readyGeneration = 0;
    if (!read_ffn_active<Ranks>(ffn_active(nativeWorkspace), kAfdFfnPieceReady, mask, readyGeneration) ||
        readyGeneration != generation) {
        return kAfdFfnPieceRejected;
    }
    auto* inbox = reinterpret_cast<__gm__ AfdDispatchControl*>(control);
    auto* rankEnds = reinterpret_cast<__gm__ int32_t*>(rankPrefix);
    int32_t cumulative = 0;
    #pragma unroll
    for (int source = 0; source < Ranks; ++source) {
        if (source < Ranks / 2 && (mask & (1u << source)) != 0) {
            auto& member = inbox->source[source];
            const auto count = AscendC::ReadGmByPassDCache(&member.token_count.value);
            if (count > kSourceCapacity || AscendC::ReadGmByPassDCache(&member.ready.generation) != generation) {
                return kAfdFfnPieceRejected;
            }
            cumulative += static_cast<int32_t>(count);
        }
        if (AscendC::ReadGmByPassDCache(rankEnds + source) != cumulative) {
            return kAfdFfnPieceRejected;
        }
    }
    constexpr int LocalExperts = Spec::kExperts / AfdNativeCapacity::ExpertPartitions<Ranks, Spec>();
    auto* expertEnds = reinterpret_cast<__gm__ int32_t*>(expertPrefix);
    const auto expertEnd = AscendC::ReadGmByPassDCache(expertEnds + LocalExperts - 1);
    const bool bounded = static_cast<uint32_t>(cumulative) == result.records &&
        expertEnd >= 0 && static_cast<uint32_t>(expertEnd) <= tiling.rows &&
        static_cast<uint64_t>(deep_ep::math::align(expertEnd, kExpertAlignment)) == result.physical &&
        result.physical <= tiling.rows && result.records <= result.valid && result.valid <= result.physical &&
        result.valid <= static_cast<uint64_t>(result.records) * Spec::kTopK &&
        (result.records != 0 || result.physical == 0);
    return bounded ? kAfdFfnWholeRound : kAfdFfnPieceRejected;
}

template <int Ranks, class Spec, int BytesPerElement, int ScalePacks>
__aicore__ __forceinline__ void RunDispatchPiece(GM_ADDR recvBuffer, GM_ADDR nativeWorkspace,
    GM_ADDR rankPrefix, GM_ADDR expertPrefix, GM_ADDR deviceContext, GM_ADDR control,
    GM_ADDR groupList, GM_ADDR recvX, GM_ADDR recvSf, GM_ADDR recvTopkWeights, GM_ADDR recvSrcMetadata,
    const AfdNativeDispatchRecvTilingData& tiling)
{
    using namespace deep_ep::afd;
    auto* active = ffn_active(nativeWorkspace);
    auto* piece = ffn_piece(nativeWorkspace);
    uint64_t admission = kAfdFfnPieceRejected;
    if (AscendC::GetBlockIdx() == 0) {
        auto* handoff = cam_v2::handoff_at(nativeWorkspace);
        const bool reference = tiling.expectedSources == kAfdPlanFrozenPa &&
            AscendC::ReadGmByPassDCache(&handoff->magic) == cam_v2::kHandoffMagic;
        if (!reference || cam_v2::bind_selected_window<Ranks, Spec>(
                nativeWorkspace, control, false, tiling.rows, handoff)) {
            admission = tiling.expectedSources == kAfdPlanFrozenPa
                ? PlanPaAtDrEntry<Ranks, Spec, BytesPerElement, ScalePacks>(
                    recvBuffer, nativeWorkspace, control, rankPrefix, expertPrefix, tiling)
                : kAfdFfnPieceAdmitted;
        }
        if (admission == kAfdFfnPieceAdmitted) {
            admission = validate_ffn_piece_for_dr<Ranks, Spec::kExperts / AfdNativeCapacity::ExpertPartitions<Ranks, Spec>(), kSourceCapacity,
                Spec::kTopK, kExpertAlignment>(active, piece, recvBuffer, control, rankPrefix, expertPrefix, tiling.rows);
        }
    }
    admission = broadcast_ffn_piece_admission(active, admission);
    if (admission == kAfdFfnPieceRejected || admission == kAfdFfnNoWork) {
        if (tiling.expectedSources == kAfdPlanFrozenPa) {
            auto* counts = reinterpret_cast<__gm__ int64_t*>(groupList);
            constexpr int LocalExperts = Spec::kExperts / AfdNativeCapacity::ExpertPartitions<Ranks, Spec>();
            for (int expert = AscendC::GetBlockIdx(); expert < LocalExperts; expert += Spec::kCores) {
                AscendC::WriteGmByPassDCache(counts + expert, int64_t{0});
            }
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        }
        if (admission == kAfdFfnPieceRejected) {
            report_invalid_ffn_active(deviceContext);
        }
        return;
    }

    if (admission == kAfdFfnWholeRound) {
        CopyDispatchPiece<Ranks, Spec, BytesPerElement, ScalePacks, false>(recvBuffer, nativeWorkspace,
            rankPrefix, expertPrefix, recvX, recvSf, recvTopkWeights, recvSrcMetadata, tiling.rank, nullptr);
    } else {
        CopyDispatchPiece<Ranks, Spec, BytesPerElement, ScalePacks, true>(recvBuffer, nativeWorkspace,
            rankPrefix, expertPrefix, recvX, recvSf, recvTopkWeights, recvSrcMetadata, tiling.rank, piece->source_begin);
    }
    if (tiling.withGroupList != 0) {
        WriteGmmGroupList<Ranks, Spec>(expertPrefix, groupList);
    }
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    AscendC::SyncAll<true>();
    if (AscendC::GetBlockIdx() == 0) {
        AscendC::WriteGmByPassDCache(&piece->recv_metadata_addr, reinterpret_cast<uint64_t>(recvSrcMetadata));
    }
    publish_ffn_phase(active, kAfdFfnPieceMaterialized);
}

template <int Ranks, class Spec>
__aicore__ inline bool BuildFrozenDaPrefixes(__gm__ deep_ep::afd::AfdFfnActive* active,
    __gm__ deep_ep::afd::AfdDispatchControl* control, uint32_t sources, uint32_t rows,
    __gm__ int* rankEnds, __gm__ int* expertEnds)
{
    using namespace deep_ep::afd;
    constexpr int LocalExperts = Spec::kExperts / AfdNativeCapacity::ExpertPartitions<Ranks, Spec>();
    uint64_t admission = kAfdFfnPieceRejected;
    if (AscendC::GetBlockIdx() == 0) {
        bool matching = true;
        #pragma unroll
        for (int source = 0; source < Ranks / 2; ++source) {
            if ((sources & (1u << source)) != 0) {
                const auto epoch = AscendC::ReadGmByPassDCache(&active->da_source_generations[source]);
                matching = matching && epoch != 0 &&
                    AscendC::ReadGmByPassDCache(&control->source[source].ready.generation) == epoch;
            }
        }
        if (matching) {
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
            asc_vf_call<build_dispatch_prefixes<Ranks, LocalExperts, kExpertAlignment>>(
                dim3(64, 1, 1), control, sources, rankEnds, expertEnds);
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
            const auto end = AscendC::ReadGmByPassDCache(expertEnds + LocalExperts - 1);
            if (end >= 0 && static_cast<uint32_t>(deep_ep::math::align(end, kExpertAlignment)) <= rows) {
                admission = kAfdFfnPieceAdmitted;
            }
        }
    }
    return broadcast_ffn_piece_admission(active, admission) == kAfdFfnPieceAdmitted;
}

template <int Ranks, class Spec, int BytesPerElement, int ScalePacks>
__aicore__ inline void RunDualDaRecv(GM_ADDR buffer, GM_ADDR workspace, GM_ADDR rp, GM_ADDR ep,
    GM_ADDR context, GM_ADDR control_addr, GM_ADDR groupList, GM_ADDR x, GM_ADDR sf,
    GM_ADDR weights, GM_ADDR metadata,
    const AfdNativeDispatchRecvTilingData& tiling, bool reference)
{
    using namespace deep_ep::afd;
    auto* active = ffn_active(workspace);
    const auto stride = da_dual_stride(workspace);
    const auto role = read_role_layout(workspace);
    const auto capacity = role.version == kRoleLayoutVersion ? kDaWindowTokens : kSourceCapacity;
    auto* rank_ends = reinterpret_cast<__gm__ int*>(rp);
    auto* expert_ends = reinterpret_cast<__gm__ int*>(ep);
    uint64_t admission = kAfdFfnPieceRejected;
    if (AscendC::GetBlockIdx() == 0) {
        auto* handoff = cam_v2::handoff_at(workspace);
        uint32_t bound_records = 0;
        const bool bound = !reference ||
            cam_v2::bind_selected_window<Ranks, Spec>(workspace, control_addr, true, tiling.rows, handoff, &bound_records);
        const auto slot = AscendC::ReadGmByPassDCache(&da_dual(workspace)->base_slot);
        uint32_t members = 0;
        uint64_t generation = 0;
        const bool admitted = bound &&
            read_da_dual_active<Ranks>(active, kAfdFfnSelected, members, generation) && stride != 0 &&
            valid_da_window_selection<Ranks>(workspace, slot, members) &&
            AscendC::ReadGmByPassDCache(&active->da_rows_capacity) == tiling.rows &&
            AscendC::ReadGmByPassDCache(&active->control_addr) == reinterpret_cast<uint64_t>(control_addr) &&
            control_addr == workspace + kAfdFfnWorkspaceBytes && buffer == workspace + kAfdPaNativePayloadOffset;
        if (admitted) {
            auto* control = reinterpret_cast<__gm__ AfdDispatchControl*>(control_addr + slot * stride);
            auto* ticket = da_dual(workspace);
            bool valid = true;
            // For the reference handoff this core just checked the same frozen
            // members, ready epochs, model layer and token limits before publication.
            // Producers cannot reuse any member until the return is retired.
            int records = static_cast<int>(bound_records);
            if (!reference) {
                #pragma unroll
                for (int member = 0; member < Ranks; ++member) {
                    if ((members & (1u << member)) != 0) {
                        auto& source = da_dual_source<Ranks>(control, member, stride);
                        const auto epoch = AscendC::ReadGmByPassDCache(ticket->generations + member);
                        if (epoch == 0 || AscendC::ReadGmByPassDCache(&source.ready.generation) != epoch) {
                            valid = false;
                            continue;
                        }
                        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
                        const auto count = AscendC::ReadGmByPassDCache(&source.token_count.value);
                        if (count > capacity || AscendC::ReadGmByPassDCache(&source.ready.model_layer) !=
                            AscendC::ReadGmByPassDCache(&active->model_layer)) {
                            valid = false;
                            continue;
                        }
                        records += static_cast<int>(count);
                    }
                }
            }
            if (valid && records <= (role.source_mask ? Ranks : Ranks / 2) * capacity) {
                asc_vf_call<build_dual_da_group_counts<Ranks, Spec::kExperts / AfdNativeCapacity::ExpertPartitions<Ranks, Spec>(), kExpertAlignment>>(
                    dim3(64, 1, 1), control, members, rank_ends, expert_ends, stride,
                    tiling.withGroupList ? reinterpret_cast<__gm__ int64_t*>(groupList) : nullptr);
                asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
                asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
                AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
                const auto end = AscendC::ReadGmByPassDCache(expert_ends + Spec::kExperts / AfdNativeCapacity::ExpertPartitions<Ranks, Spec>() - 1);
                if (AscendC::ReadGmByPassDCache(rank_ends + Ranks - 1) == records && end >= 0 &&
                    static_cast<uint32_t>(deep_ep::math::align(end, kExpertAlignment)) <= tiling.rows) {
                    admission = kAfdFfnPieceAdmitted;
                }
            }
        }
    }
    if (broadcast_ffn_piece_admission(active, admission) != kAfdFfnPieceAdmitted) {
        report_invalid_ffn_active(context);
        return;
    }
    const auto slot = AscendC::ReadGmByPassDCache(&da_dual(workspace)->base_slot);
    buffer += slot * stride;
    if (role.source_mask) {
        CopyDispatchPiece<Ranks, Spec, BytesPerElement, ScalePacks, false, true, kDaWindowTokens>(buffer, workspace,
            rp, ep, x, sf, weights, metadata, tiling.rank, nullptr, stride);
    } else {
        CopyDispatchPiece<Ranks, Spec, BytesPerElement, ScalePacks, false, true>(buffer, workspace,
            rp, ep, x, sf, weights, metadata, tiling.rank, nullptr, stride);
    }
    if (AscendC::GetBlockIdx() == 0) {
        AscendC::WriteGmByPassDCache(&active->da_rank_prefix_addr, reinterpret_cast<uint64_t>(rp));
        AscendC::WriteGmByPassDCache(&active->da_metadata_addr, reinterpret_cast<uint64_t>(metadata));
    }
    publish_ffn_phase(active, kAfdFfnMaterialized);
}

template <int Ranks, class Spec, int BytesPerElement, int ScalePacks>
__aicore__ inline void RunNativeDispatchRecv(GM_ADDR recvBuffer, GM_ADDR nativeWorkspace,
    GM_ADDR rankPrefix, GM_ADDR expertPrefix, GM_ADDR deviceContext, GM_ADDR control,
    GM_ADDR groupList, GM_ADDR recvX, GM_ADDR recvSf, GM_ADDR recvTopkWeights, GM_ADDR recvSrcMetadata,
    const AfdNativeDispatchRecvTilingData& tilingData)
{
    AscendC::InitSocState();

    if (!deep_ep::afd::role_format_matches(nativeWorkspace, ScalePacks != 0)) {
        deep_ep::afd::report_invalid_ffn_active(deviceContext);
        return;
    }
    if (tilingData.expectedSources == deep_ep::afd::kAfdUseFrozenPiece ||
        tilingData.expectedSources == deep_ep::afd::kAfdPlanFrozenPa) {
        RunDispatchPiece<Ranks, Spec, BytesPerElement, ScalePacks>(recvBuffer, nativeWorkspace,
            rankPrefix, expertPrefix, deviceContext, control, groupList, recvX, recvSf, recvTopkWeights, recvSrcMetadata, tilingData);
        return;
    }

    auto* rankEnds = reinterpret_cast<__gm__ int*>(rankPrefix);
    auto* expertEnds = reinterpret_cast<__gm__ int*>(expertPrefix);
    const bool da = tilingData.expectedSources == deep_ep::afd::kAfdUseFrozenDa;
    const bool scheduled = tilingData.expectedSources == deep_ep::afd::kAfdUseFrozenSources || da;
    auto* active = deep_ep::afd::ffn_active(nativeWorkspace);
    const bool reference = da && AscendC::ReadGmByPassDCache(
        &cam_v2::handoff_at(nativeWorkspace)->magic) == cam_v2::kHandoffMagic;
    if (da && (reference ||
        AscendC::ReadGmByPassDCache(&active->transport_slot) == deep_ep::afd::kDaDualTransportTag)) {
        RunDualDaRecv<Ranks, Spec, BytesPerElement, ScalePacks>(recvBuffer, nativeWorkspace, rankPrefix, expertPrefix,
            deviceContext, control, groupList, recvX, recvSf, recvTopkWeights, recvSrcMetadata, tilingData, reference);
        return;
    }
    auto sources = static_cast<uint32_t>(tilingData.expectedSources);
    auto generation = tilingData.generation;
    if (scheduled) {
        using namespace deep_ep::afd;
        const auto slot = AscendC::ReadGmByPassDCache(&active->transport_slot);
        const auto da_rows = AscendC::ReadGmByPassDCache(&active->da_rows_capacity);
        if (!read_ffn_active<Ranks>(active, kAfdFfnSelected, sources, generation) || slot >= kAfdPaWindowLimit ||
            (da ? da_rows == 0 || da_rows != tilingData.rows : da_rows != 0) ||
            AscendC::ReadGmByPassDCache(&active->control_addr) != reinterpret_cast<uint64_t>(control) ||
            pa_window_index(nativeWorkspace, recvBuffer, kAfdPaNativePayloadOffset) != static_cast<int32_t>(slot)) {
            report_invalid_ffn_active(deviceContext);
            return;
        }
    }
    if (da) {
        if (!BuildFrozenDaPrefixes<Ranks, Spec>(active,
                reinterpret_cast<__gm__ deep_ep::afd::AfdDispatchControl*>(control), sources,
                tilingData.rows, rankEnds, expertEnds)) {
            deep_ep::afd::report_invalid_ffn_active(deviceContext);
            return;
        }
    } else if (generation != 0) {
        deep_ep::afd::wait_and_build_dispatch_prefixes<
            Ranks, Spec::kExperts / AfdNativeCapacity::ExpertPartitions<Ranks, Spec>(), kExpertAlignment, kNativeTimeoutCycles>(
            reinterpret_cast<const __gm__ deep_ep::afd::AfdDispatchControl*>(control),
            reinterpret_cast<__gm__ deep_ep::layout::DeviceContext*>(deviceContext),
            sources, generation, rankEnds, expertEnds);
    }

    // False selects Native's existing barrier-free DR instantiation.
    deep_ep::dispatch_copy_epilogue_impl<Ranks, Spec::kFfn, Spec::kExperts, Spec::kTopK, kExpertAlignment,
        false, true, Spec::kCores, Spec::kHidden * BytesPerElement, ScalePacks,
        kSourceCapacity, kNativeUbBytes, kNativeTimeoutCycles, false>(recvBuffer, nativeWorkspace,
        nullptr, rankEnds, expertEnds,
        recvX, ScalePacks == 0 ? nullptr : reinterpret_cast<__gm__ deep_ep::sf_pack_t*>(recvSf),
        reinterpret_cast<__gm__ float*>(recvTopkWeights), reinterpret_cast<__gm__ int*>(recvSrcMetadata),
        tilingData.rank, ScalePacks, ScalePacks == 0 ? 0 : 1);
    if (scheduled) {
        if (da && tilingData.withGroupList != 0) {
            WriteGmmGroupList<Ranks, Spec>(expertPrefix, groupList);
        }
        if (da && AscendC::GetBlockIdx() == 0) {
            AscendC::WriteGmByPassDCache(&active->da_rank_prefix_addr, reinterpret_cast<uint64_t>(rankPrefix));
            AscendC::WriteGmByPassDCache(&active->da_metadata_addr, reinterpret_cast<uint64_t>(recvSrcMetadata));
        }
        // The next kernel on this F stream observes completion of all AIVs.
        deep_ep::afd::publish_ffn_phase(active, deep_ep::afd::kAfdFfnMaterialized);
    }
}
}  // namespace

extern "C" __global__ __aicore__ void afd_async_dispatch_recv_v2(GM_ADDR recvBuffer, GM_ADDR nativeWorkspace,
    GM_ADDR rankPrefix, GM_ADDR expertPrefix, GM_ADDR deviceContext, GM_ADDR control, GM_ADDR groupList,
    GM_ADDR recvX, GM_ADDR recvSf,
    GM_ADDR recvTopkWeights, GM_ADDR recvSrcMetadata, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(AfdNativeDispatchRecvTilingData);
    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR <= 82", AfdNativeDispatchRecvTilingData);
    GET_TILING_DATA_WITH_STRUCT(AfdNativeDispatchRecvTilingData, tilingData, tiling);
    (void)workspace;
#define RUN_CAM_V2(key, world, model, bf, fp) \
    if (TILING_KEY_IS(bf)) { \
        AfdNativeCapacity::RunTransport<AfdNativeCapacity::model, world>(AscendC::GetBlockNum(), \
            [&](auto spec) __aicore__ { \
                RunNativeDispatchRecv<AfdNativeCapacity::PrefixSlots(world), decltype(spec), 2, 0>(recvBuffer, nativeWorkspace, rankPrefix, expertPrefix, \
                    deviceContext, control, groupList, recvX, recvSf, recvTopkWeights, recvSrcMetadata, tilingData); \
            }); \
    } \
    if (TILING_KEY_IS(fp)) { \
        AfdNativeCapacity::RunTransport<AfdNativeCapacity::model, world>(AscendC::GetBlockNum(), \
            [&](auto spec) __aicore__ { \
                RunNativeDispatchRecv<AfdNativeCapacity::PrefixSlots(world), decltype(spec), 1, AfdNativeCapacity::model::kFp8ScalePacks>(recvBuffer, nativeWorkspace, rankPrefix, expertPrefix, \
                    deviceContext, control, groupList, recvX, recvSf, recvTopkWeights, recvSrcMetadata, tilingData); \
            }); \
    }
    CAM_V2_WIRE_SPECS(RUN_CAM_V2)
#undef RUN_CAM_V2
}
