// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "afd_native_capacity.h"
#include "afd_native_da_dual.hpp"
#include "afd_native_dispatch_recv_prefix.hpp"
#include "afd_native_ffn_active.hpp"
#include "afd_native_pa_device_round.hpp"
#include "cam_v2_role_layout_device.hpp"
#include "cam_v2_pa_source_rounds_device.hpp"

namespace deep_ep::afd::cam_v2_admission {

enum PickResult : int64_t { kCapacity = -3, kMismatch = -2, kAlreadyActive = -1, kWaiting = 0, kSelectionMade = 1 };

__aicore__ inline bool ActiveInUse(uint64_t phase)
{
    return phase == kAfdFfnSelected || phase == kAfdFfnMaterialized || phase == kAfdFfnPieceReady ||
        phase == kAfdFfnPieceMaterialized || phase == kAfdFfnNextPiece;
}

__aicore__ inline void PublishSelection(__gm__ AfdFfnActive* active, GM_ADDR control, int32_t slot,
    uint64_t generation, uint64_t mask, uint64_t model_layer, uint64_t da_rows = 0)
{
    AscendC::WriteGmByPassDCache(&active->generation, generation);
    AscendC::WriteGmByPassDCache(&active->mask, mask);
    AscendC::WriteGmByPassDCache(&active->reserved, uint64_t{0});
    AscendC::WriteGmByPassDCache(&active->control_addr, reinterpret_cast<uint64_t>(control));
    AscendC::WriteGmByPassDCache(&active->transport_slot, static_cast<uint64_t>(slot));
    AscendC::WriteGmByPassDCache(&active->da_rows_capacity, da_rows);
    AscendC::WriteGmByPassDCache(&active->model_layer, model_layer);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    AscendC::WriteGmByPassDCache(&active->phase, static_cast<uint64_t>(kAfdFfnSelected));
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}

// Validate the whole DP before committing any source progress. Per-rank
// history survives another DP running at a different layer or round.
__aicore__ inline PickResult AdmitPaGroup(__gm__ AfdDispatchControl* control,
    __gm__ uint64_t* observation, __gm__ PaIndependentRounds* history,
    __gm__ AfdPaDeviceRoundLedger* ledger, uint32_t sources, uint32_t group, uint32_t width,
    uint32_t layers, uint64_t& generation, uint64_t& model_layer)
{
    if (!group || width > sources || !CompleteDpGroups(group, width)) return kMismatch;
    PaSourceRound rounds[kAfdMaxSources]{};
    uint32_t count = 0;
    PaSourceRound first{};
    for (uint32_t rank = 0; rank < sources; ++rank) {
        if (!(group & (1U << rank))) continue;
        auto& source = control->source[rank];
        auto& ready = source.ready;
        const auto epoch = AscendC::ReadGmByPassDCache(observation + rank);
        if (!epoch || epoch != AscendC::ReadGmByPassDCache(&ready.generation)) return kMismatch;
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        const PaSourceRound next{epoch, AscendC::ReadGmByPassDCache(&ready.pa_base_generation),
            AscendC::ReadGmByPassDCache(&ready.pa_round_index),
            AscendC::ReadGmByPassDCache(&ready.pa_microbatch_tokens),
            AscendC::ReadGmByPassDCache(&ready.pa_round_tokens),
            AscendC::ReadGmByPassDCache(&ready.model_layer)};
        if (!CanAdmitPaSourceRound(read_pa_source_round(&history->last_pick[rank]), next,
                AscendC::ReadGmByPassDCache(&source.token_count.value), layers)) return kMismatch;
        if (count && (next.generation != first.generation || next.base != first.base ||
            next.layer != first.layer || next.quantum != first.quantum || next.round != first.round ||
            AfdNativeCapacity::PaRoundCount(next.tokens, next.quantum) !=
                AfdNativeCapacity::PaRoundCount(first.tokens, first.quantum))) return kMismatch;
        if (!count) first = next;
        rounds[rank] = next;
        ++count;
    }
    if (count != width) return kMismatch;
    for (uint32_t rank = 0; rank < sources; ++rank) {
        if (!(group & (1U << rank))) continue;
        const auto& next = rounds[rank];
        auto* saved = &history->last_pick[rank];
        AscendC::WriteGmByPassDCache(&saved->generation, next.generation);
        AscendC::WriteGmByPassDCache(&saved->base, next.base);
        AscendC::WriteGmByPassDCache(&saved->round, next.round);
        AscendC::WriteGmByPassDCache(&saved->tokens, next.tokens);
        AscendC::WriteGmByPassDCache(&saved->quantum, next.quantum);
        AscendC::WriteGmByPassDCache(&saved->layer, next.layer);
        AscendC::WriteGmByPassDCache(&ledger->f_total_tokens[rank], next.tokens);
    }
    AscendC::WriteGmByPassDCache(&ledger->f_microbatch, first.base);
    AscendC::WriteGmByPassDCache(&ledger->f_round_tokens, first.quantum);
    generation = first.generation;
    model_layer = first.layer;
    return kSelectionMade;
}

__aicore__ inline PickResult SelectPaDevice(__gm__ AfdDispatchControl* control,
    __gm__ uint64_t* observation, __gm__ AfdFfnActive* active, __gm__ AfdPaWindowDirectory* directory,
    GM_ADDR workspace, uint32_t sources, uint32_t members, uint32_t layerCount,
    uint64_t& generation, uint64_t& mask, uint64_t& phase, uint64_t& modelLayer, uint32_t approved = 0)
{
    auto* bytes = reinterpret_cast<__gm__ uint8_t*>(control);
    auto* ledger = reinterpret_cast<__gm__ AfdPaDeviceRoundLedger*>(
        bytes + sizeof(AfdDispatchControl) + kAfdPaDeviceRoundLedgerOffset);
    const auto owner_members = AscendC::ReadGmByPassDCache(&directory->pa_member_mask);
    if (AscendC::ReadGmByPassDCache(&ledger->mode) != kAfdPaDeviceRoundMode ||
        owner_members == 0 || (owner_members & ~((1u << sources) - 1u)) != 0 || members != owner_members) {
        return kMismatch;
    }
    auto* independent = pa_independent_rounds(workspace);
    const auto width = read_role_layout(workspace).dp_width;
    if (width) {
        if ((approved & ~members) ||
            AscendC::ReadGmByPassDCache(&independent->enabled) != kPaIndependentRoundsMode ||
            AdmitPaGroup(control, observation, independent, ledger, sources, approved, width,
                layerCount, generation, modelLayer) != kSelectionMade) return kMismatch;
        mask = approved;
        phase = kAfdFfnSelected;
        AscendC::WriteGmByPassDCache(&directory->mode[0], kAfdWindowPa);
        PublishSelection(active, reinterpret_cast<GM_ADDR>(control), 0, generation, mask, modelLayer);
        return kSelectionMade;
    }
    if (AscendC::ReadGmByPassDCache(&independent->enabled) == kPaIndependentRoundsMode) {
        if (approved && ((approved & members) != approved || (approved & (approved - 1)))) return kMismatch;
        const auto picked = PickIndependentPaSource(control, observation, ledger, independent,
            sources, approved ? approved : members, layerCount, generation, mask, modelLayer);
        if (picked == PaSourcePick::Selected) {
            AscendC::WriteGmByPassDCache(&directory->mode[0], kAfdWindowPa);
            phase = kAfdFfnSelected;
            PublishSelection(active, reinterpret_cast<GM_ADDR>(control), 0, generation, mask, modelLayer);
            return kSelectionMade;
        }
        return picked == PaSourcePick::Waiting ? kWaiting : kMismatch;
    }
    const auto retired = AscendC::ReadGmByPassDCache(&directory->retired_generation[0]);
    const auto priorBatch = AscendC::ReadGmByPassDCache(&ledger->f_microbatch);
    const auto pending = AscendC::ReadGmByPassDCache(&ledger->f_next_sources);
    const bool continuation = pending != 0;
    const auto priorLayer = AscendC::ReadGmByPassDCache(&active->model_layer);
    const auto expected = continuation ? static_cast<uint32_t>(pending) : members;
    if (approved && approved != expected) return kMismatch;
    using namespace AfdNativeCapacity;
    const auto priorQuantum = AscendC::ReadGmByPassDCache(&ledger->f_round_tokens);
    if ((priorBatch != 0 && (priorQuantum == 0 || priorQuantum > kPaCommunicationRoundTokens ||
         !ValidPaBaseGeneration(priorBatch, static_cast<int32_t>(priorQuantum)))) ||
        (continuation && (priorBatch == 0 || retired < priorBatch ||
         retired - priorBatch + 1 >= static_cast<uint64_t>(PaReservedRoundCount(static_cast<int32_t>(priorQuantum))) ||
         (expected & ~members) != 0))) {
        return kMismatch;
    }

    uint64_t candidate = continuation ? retired + 1 : 0;
    bool waiting = false;
    for (uint32_t source = 0; source < sources; ++source) {
        if ((expected & (1u << source)) == 0) {
            continue;
        }
        const auto observed = AscendC::ReadGmByPassDCache(observation + source);
        if (observed <= retired) {
            waiting = true;
            continue;
        }
        if (candidate != 0 && candidate != observed) {
            return kMismatch;
        }
        candidate = observed;
    }
    if (waiting || candidate == 0) {
        return kWaiting;
    }

    uint64_t totals[kAfdMaxSources]{};
    uint64_t quantum = continuation ? priorQuantum : 0;
    uint32_t nextMembers = 0;
    bool first = true;
    for (uint32_t source = 0; source < sources; ++source) {
        if ((expected & (1u << source)) == 0) {
            continue;
        }
        auto& record = control->source[source];
        if (AscendC::ReadGmByPassDCache(&record.ready.generation) != candidate) {
            return kMismatch;
        }
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        const auto base = AscendC::ReadGmByPassDCache(&record.ready.pa_base_generation);
        const auto round = AscendC::ReadGmByPassDCache(&record.ready.pa_round_index);
        const auto total = AscendC::ReadGmByPassDCache(&record.ready.pa_microbatch_tokens);
        const auto sourceQuantum = AscendC::ReadGmByPassDCache(&record.ready.pa_round_tokens);
        const auto layer = AscendC::ReadGmByPassDCache(&record.ready.model_layer);
        if (sourceQuantum > kPaCommunicationRoundTokens || sourceQuantum == 0 ||
            !ValidPaBaseGeneration(base, static_cast<int32_t>(sourceQuantum)) ||
            (quantum != 0 && sourceQuantum != quantum) || candidate < base || candidate - base != round ||
            (!continuation && round != 0) || total > kPaMaxMicrobatchTokens ||
            round >= static_cast<uint64_t>(PaRoundCount(static_cast<int32_t>(total), static_cast<int32_t>(sourceQuantum))) ||
            (layerCount != 0 && layer >= layerCount) || (!first && layer != modelLayer) ||
            (continuation && (base != priorBatch || layer != priorLayer ||
             total != AscendC::ReadGmByPassDCache(&ledger->f_total_tokens[source])))) {
            return kMismatch;
        }
        quantum = sourceQuantum;
        const auto end = (round + 1) * quantum;
        const auto maxRecords = deep_ep::math::min(total - round * quantum, quantum);
        if (AscendC::ReadGmByPassDCache(&record.token_count.value) > maxRecords) {
            return kMismatch;
        }
        modelLayer = layer;
        first = false;
        totals[source] = total;
        if (total > end) {
            nextMembers |= 1u << source;
        }
    }

    if (!continuation) {
        const auto previousSpan = static_cast<uint64_t>(PaReservedRoundCount(static_cast<int32_t>(priorQuantum)));
        if (priorBatch != 0 && (candidate <= priorBatch || candidate - priorBatch < previousSpan)) {
            return kMismatch;
        }
        AscendC::WriteGmByPassDCache(&ledger->f_microbatch, candidate);
        AscendC::WriteGmByPassDCache(&ledger->f_round_tokens, quantum);
        for (uint32_t source = 0; source < sources; ++source) {
            AscendC::WriteGmByPassDCache(&ledger->f_total_tokens[source], totals[source]);
        }
    }
    AscendC::WriteGmByPassDCache(&ledger->f_next_sources, static_cast<uint64_t>(nextMembers));
    AscendC::WriteGmByPassDCache(&directory->mode[0], kAfdWindowPa);
    generation = candidate;
    mask = expected;
    phase = kAfdFfnSelected;
    PublishSelection(active, reinterpret_cast<GM_ADDR>(control), 0, generation, mask, modelLayer);
    return kSelectionMade;
}

template <int Ranks, class Spec>
__aicore__ inline PickResult SelectDualDa(__gm__ AfdDispatchControl* control, __gm__ uint64_t* observation,
    GM_ADDR workspace, __gm__ AfdFfnActive* active, uint32_t eligible, uint32_t qalloc,
    uint32_t layer_count, uint64_t& generation, uint64_t& mask, uint64_t& phase, uint64_t& model_layer,
    bool require_exact = false, uint32_t da_base_slot = 0, uint32_t* validated_records = nullptr)
{
    constexpr int Sources = Ranks / 2;
    const auto role = read_role_layout(workspace);
    const uint32_t maxPerSource = role.source_mask ? kDaWindowTokens : AfdNativeCapacity::kMaxTokensPerRank;
    const uint32_t maxRecords = (role.source_mask ? Ranks : Sources) * maxPerSource;
    constexpr int Alignment = 32;
    constexpr int LocalExperts = Spec::kExperts / AfdNativeCapacity::ExpertPartitions<Ranks, Spec>();
    phase = AscendC::ReadGmByPassDCache(&active->phase);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    generation = AscendC::ReadGmByPassDCache(&active->generation);
    mask = AscendC::ReadGmByPassDCache(&active->mask);
    if (ActiveInUse(phase)) return kAlreadyActive;
    if (phase != kAfdFfnEmpty && phase != kAfdFfnRetired) return kMismatch;
    const auto stride = da_dual_stride(workspace);
    if (!stride || !valid_da_window_selection<Ranks>(workspace, da_base_slot, eligible) ||
        reinterpret_cast<GM_ADDR>(control) != workspace + kAfdFfnWorkspaceBytes) return kMismatch;
    auto* slot_control = reinterpret_cast<__gm__ AfdDispatchControl*>(
        reinterpret_cast<GM_ADDR>(control) + da_base_slot * stride);
    auto* history = reinterpret_cast<__gm__ AfdFfnDaHistory*>(workspace + kAfdFfnDaHistoryOffset);
    auto* prefix = reinterpret_cast<__gm__ AfdFfnDaTrialPrefixes*>(workspace + kAfdFfnDaTrialOffset);
    // Each slot must independently contain complete DPs. An A rank in
    // another slot cannot satisfy a missing member, even at the same layer.
    if (role.dp_width && (role.dp_width > Sources || !require_exact ||
        !CompleteDpGroups(eligible & ((1u << Sources) - 1), role.dp_width) ||
        !CompleteDpGroups(eligible >> Sources, role.dp_width))) return kMismatch;
    uint64_t epochs[Ranks]{};
    uint32_t selected = 0, records = 0;
    uint64_t selected_generation = 0;
    bool deferred = false;
    for (int member = 0; member < Ranks; ++member) {
        const uint32_t bit = 1u << member;
        if ((eligible & bit) == 0) continue;
        auto& source = da_dual_source<Ranks>(slot_control, member, stride);
        const auto epoch = AscendC::ReadGmByPassDCache(&source.ready.generation);
        const auto retired = AscendC::ReadGmByPassDCache(&history->retired_generation[da_base_slot + member / Sources][member % Sources]);
        const bool verify_generation = require_exact || member < Sources;
        if (epoch <= retired || (verify_generation && epoch != AscendC::ReadGmByPassDCache(observation + member))) continue;
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        const auto layer = AscendC::ReadGmByPassDCache(&source.ready.model_layer);
        if (layer_count != 0 && layer >= layer_count) return kMismatch;
        if (selected != 0 && layer != model_layer) continue;
        const auto tokens = AscendC::ReadGmByPassDCache(&source.token_count.value);
        if (tokens > maxPerSource) return kMismatch;
        if (tokens + records > maxRecords) {
            deferred = true;
            continue;
        }
        if ((tokens + records) * AfdNativeCapacity::kTopK + LocalExperts * (Alignment - 1) > qalloc) {
            asc_vf_call<build_dual_da_prefixes<Ranks, LocalExperts, Alignment>>(
                dim3(64, 1, 1), slot_control, selected | bit, prefix->rank_prefix, prefix->expert_prefix, stride);
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
            const int end = AscendC::ReadGmByPassDCache(prefix->expert_prefix + LocalExperts - 1);
            if (end < 0 || static_cast<uint32_t>(deep_ep::math::align(end, Alignment)) > qalloc) {
                deferred = true;
                continue;
            }
        }
        if (role.dp_width && member % Sources % role.dp_width && epochs[member - 1] != epoch) return kMismatch;
        epochs[member] = epoch;
        records += tokens;
        selected |= bit;
        model_layer = layer;
        selected_generation = deep_ep::math::max(selected_generation, epoch);
    }
    if (require_exact && selected != eligible) return kMismatch;
    if (selected == 0) return deferred ? kCapacity : kWaiting;
    if (validated_records != nullptr) *validated_records = records;
    auto* members = da_dual(workspace);
    AscendC::WriteGmByPassDCache(&members->base_slot, static_cast<uint64_t>(da_base_slot));
    #pragma unroll
    for (int member = 0; member < Ranks; ++member) {
        AscendC::WriteGmByPassDCache(members->generations + member, epochs[member]);
        if ((selected & (1u << member)) != 0) {
            AscendC::WriteGmByPassDCache(&pa_window_directory(workspace)->mode[da_base_slot + member / Sources], kAfdWindowDa);
        }
    }
    generation = selected_generation;
    mask = selected;
    phase = kAfdFfnSelected;
    AscendC::WriteGmByPassDCache(&active->da_rank_prefix_addr, uint64_t{0});
    AscendC::WriteGmByPassDCache(&active->da_metadata_addr, uint64_t{0});
    PublishSelection(active, reinterpret_cast<GM_ADDR>(control), kDaDualTransportSlot, generation, mask, model_layer, qalloc);
    return kSelectionMade;
}

} // namespace deep_ep::afd::cam_v2_admission
