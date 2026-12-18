// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "kernel_operator.h"
#include "cam_v2_role_layout_device.hpp"
#include "cam_v2_pa_source_rounds_device.hpp"
#include "afd_native_da_dual.hpp"
#include "afd_native_ffn_active.hpp"
#include "afd_native_pa_window_device.hpp"
#include "afd_native_dispatch_recv_prefix.hpp"
#include "afd_native_capacity.h"
#include "afd_native_pa_device_round.hpp"
#include "afd_native_ffn_scheduler_tiling.h"

namespace {
using namespace deep_ep::afd;

enum PickWord { kGeneration, kSourceMask, kPhase, kResult, kModelLayer };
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

__aicore__ inline PickResult SelectPaDevice(__gm__ AfdDispatchControl* control,
    __gm__ uint64_t* observation, __gm__ AfdFfnActive* active, __gm__ AfdPaWindowDirectory* directory,
    GM_ADDR workspace, uint32_t sources, uint32_t members, uint32_t layerCount,
    uint64_t& generation, uint64_t& mask, uint64_t& phase, uint64_t& modelLayer)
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
    if (AscendC::ReadGmByPassDCache(&independent->enabled) == kPaIndependentRoundsMode) {
        const auto picked = PickIndependentPaSource(control, observation, ledger, independent,
            sources, members, layerCount, generation, mask, modelLayer);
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

__aicore__ inline PickResult Select(
    __gm__ AfdDispatchControl* control, __gm__ uint64_t* observation,
    GM_ADDR nativeWorkspace, __gm__ AfdFfnActive* active, uint32_t sources, uint32_t expectedSources,
    uint32_t layer_count, uint64_t& generation, uint64_t& mask, uint64_t& phase, uint64_t& model_layer)
{
    phase = AscendC::ReadGmByPassDCache(&active->phase);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    generation = AscendC::ReadGmByPassDCache(&active->generation);
    mask = AscendC::ReadGmByPassDCache(&active->mask);
    if (ActiveInUse(phase)) {
        return kAlreadyActive;
    }
    if (phase != kAfdFfnEmpty && phase != kAfdFfnRetired) {
        return kMismatch;
    }
    const auto slot = pa_window_index(nativeWorkspace, reinterpret_cast<GM_ADDR>(control), kAfdFfnWorkspaceBytes);
    if (slot < 0) {
        return kMismatch;
    }
    auto* directory = pa_window_directory(nativeWorkspace);
    if (AscendC::ReadGmByPassDCache(&directory->mode[slot]) == kAfdWindowDa) {
        return kMismatch;
    }
    const auto paDeviceRounds = AscendC::ReadGmByPassDCache(&directory->pa_device_rounds);
    if (paDeviceRounds != 0) {
        if (paDeviceRounds != kAfdPaDeviceRoundMode || slot != 0) {
            return kMismatch;
        }
        return SelectPaDevice(control, observation, active, directory, nativeWorkspace, sources, expectedSources,
            layer_count, generation, mask, phase, model_layer);
    }
    const auto slot_retired = AscendC::ReadGmByPassDCache(&directory->retired_generation[slot]);

    uint64_t candidate = 0;
    bool waiting = false;
    #pragma unroll
    for (int source = 0; source < deep_ep::afd::kLegacySources; ++source) {
        if (static_cast<uint32_t>(source) < sources && (expectedSources & (1u << source)) != 0) {
            const uint64_t seen = AscendC::ReadGmByPassDCache(observation + source);
            if (seen == 0) {
                waiting = true;
            } else {
                if (candidate != 0 && seen != candidate) {
                    return kMismatch;
                }
                candidate = seen;
            }
        }
    }
    if (waiting) {
        return kWaiting;
    }
    if (candidate == 0 || candidate <= slot_retired) {
        return kMismatch;
    }
    #pragma unroll
    for (int source = 0; source < deep_ep::afd::kLegacySources; ++source) {
        if (static_cast<uint32_t>(source) < sources && (expectedSources & (1u << source)) != 0 &&
            AscendC::ReadGmByPassDCache(&control->source[source].ready.generation) != candidate) {
            return kMismatch;
        }
    }
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();

    bool first = true;
    #pragma unroll
    for (uint32_t source = 0; source < deep_ep::afd::kLegacySources; ++source) {
        if (source >= sources || (expectedSources & (1u << source)) == 0) {
            continue;
        }
        const auto layer = AscendC::ReadGmByPassDCache(&control->source[source].ready.model_layer);
        if ((layer_count != 0 && layer >= layer_count) || (!first && layer != model_layer)) {
            return kMismatch;
        }
        model_layer = layer;
        first = false;
    }
    generation = candidate;
    mask = expectedSources;
    phase = kAfdFfnSelected;
    AscendC::WriteGmByPassDCache(&directory->mode[slot], kAfdWindowPa);
    PublishSelection(active, reinterpret_cast<GM_ADDR>(control), slot, generation, mask, model_layer);
    return kSelectionMade;
}

template <int Ranks>
__aicore__ inline bool DaRowsFit(const __gm__ AfdDispatchControl* control, GM_ADDR workspace, uint32_t mask,
    uint32_t record_bound, uint32_t qalloc)
{
    constexpr int kAlignment = 32;
    constexpr int kLocalExperts = AfdNativeCapacity::Flash::kExperts / FfnCount<Ranks>();
    if (record_bound * AfdNativeCapacity::kTopK + kLocalExperts * (kAlignment - 1) <= qalloc) {
        return true;
    }
    auto* prefixes = reinterpret_cast<__gm__ AfdFfnDaTrialPrefixes*>(workspace + kAfdFfnDaTrialOffset);
    asc_vf_call<build_dispatch_prefixes<Ranks, kLocalExperts, kAlignment>>(
        dim3(64, 1, 1), control, mask, prefixes->rank_prefix, prefixes->expert_prefix);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    const auto end = AscendC::ReadGmByPassDCache(&prefixes->expert_prefix[kLocalExperts - 1]);
    return end >= 0 && static_cast<uint32_t>(deep_ep::math::align(end, kAlignment)) <= qalloc;
}

template <int Ranks>
__aicore__ inline PickResult SelectDualDa(__gm__ AfdDispatchControl* control, __gm__ uint64_t* observation,
    GM_ADDR workspace, __gm__ AfdFfnActive* active, uint32_t eligible, uint32_t qalloc,
    uint32_t layer_count, uint64_t& generation, uint64_t& mask, uint64_t& phase, uint64_t& model_layer,
    uint32_t base_slot = 0)
{
    constexpr int Sources = Ranks / 2;
    const auto role = read_role_layout(workspace);
    const uint32_t MaxPerSource = role.source_mask ? kDaWindowTokens : AfdNativeCapacity::kMaxTokensPerRank;
    const uint32_t MaxRecords = (role.source_mask ? Ranks : Sources) * MaxPerSource;
    constexpr int Alignment = 32;
    constexpr int LocalExperts = AfdNativeCapacity::Flash::kExperts / FfnCount<Ranks>();
    phase = AscendC::ReadGmByPassDCache(&active->phase);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    generation = AscendC::ReadGmByPassDCache(&active->generation);
    mask = AscendC::ReadGmByPassDCache(&active->mask);
    if (ActiveInUse(phase)) return kAlreadyActive;
    if (phase != kAfdFfnEmpty && phase != kAfdFfnRetired) return kMismatch;
    const auto stride = da_dual_stride(workspace);
    if (stride == 0 || !valid_da_window_selection<Ranks>(workspace, base_slot, eligible) ||
        reinterpret_cast<GM_ADDR>(control) != workspace + kAfdFfnWorkspaceBytes) return kMismatch;
    auto* slot_control = reinterpret_cast<__gm__ AfdDispatchControl*>(
        reinterpret_cast<GM_ADDR>(control) + base_slot * stride);
    auto* history = reinterpret_cast<__gm__ AfdFfnDaHistory*>(workspace + kAfdFfnDaHistoryOffset);
    auto* prefix = reinterpret_cast<__gm__ AfdFfnDaTrialPrefixes*>(workspace + kAfdFfnDaTrialOffset);
    uint64_t epochs[Ranks]{};
    uint32_t selected = 0, records = 0;
    uint64_t selected_generation = 0;
    bool deferred = false;
    for (int member = 0; member < Ranks; ++member) {
        const uint32_t bit = 1u << member;
        if ((eligible & bit) == 0) continue;
        auto& source = da_dual_source<Ranks>(slot_control, member, stride);
        const auto epoch = AscendC::ReadGmByPassDCache(&source.ready.generation);
        const auto retired = AscendC::ReadGmByPassDCache(
            &history->retired_generation[base_slot + member / Sources][member % Sources]);
        if (epoch <= retired || (base_slot == 0 && member < Sources &&
            epoch != AscendC::ReadGmByPassDCache(observation + member))) continue;
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        const auto layer = AscendC::ReadGmByPassDCache(&source.ready.model_layer);
        if (layer_count != 0 && layer >= layer_count) return kMismatch;
        if (selected != 0 && layer != model_layer) continue;
        const auto tokens = AscendC::ReadGmByPassDCache(&source.token_count.value);
        if (tokens > MaxPerSource) return kMismatch;
        if (tokens + records > MaxRecords) {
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
        epochs[member] = epoch;
        records += tokens;
        selected |= bit;
        model_layer = layer;
        selected_generation = deep_ep::math::max(selected_generation, epoch);
    }
    if (selected == 0) return deferred ? kCapacity : kWaiting;
    auto* members = da_dual(workspace);
    AscendC::WriteGmByPassDCache(&members->base_slot, uint64_t{base_slot});
    #pragma unroll
    for (int member = 0; member < Ranks; ++member) {
        AscendC::WriteGmByPassDCache(members->generations + member, epochs[member]);
        if ((selected & (1u << member)) != 0) {
            AscendC::WriteGmByPassDCache(&pa_window_directory(workspace)->mode[base_slot + member / Sources], kAfdWindowDa);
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

template <int Ranks>
__aicore__ inline PickResult SelectDa(__gm__ AfdDispatchControl* control, __gm__ uint64_t* observation,
    GM_ADDR workspace, __gm__ AfdFfnActive* active, uint32_t eligible, uint32_t qalloc,
    uint32_t layer_count, uint64_t& generation, uint64_t& mask, uint64_t& phase, uint64_t& model_layer)
{
    constexpr int Sources = Ranks / 2;
    phase = AscendC::ReadGmByPassDCache(&active->phase);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    generation = AscendC::ReadGmByPassDCache(&active->generation);
    mask = AscendC::ReadGmByPassDCache(&active->mask);
    if (ActiveInUse(phase)) {
        return kAlreadyActive;
    }
    if (phase != kAfdFfnEmpty && phase != kAfdFfnRetired) {
        return kMismatch;
    }
    const auto slot = pa_window_index(workspace, reinterpret_cast<GM_ADDR>(control), kAfdFfnWorkspaceBytes);
    if (slot < 0) {
        return kMismatch;
    }
    auto* directory = pa_window_directory(workspace);
    if (AscendC::ReadGmByPassDCache(&directory->pa_device_rounds) != 0 ||
        AscendC::ReadGmByPassDCache(&directory->mode[slot]) == kAfdWindowPa) {
        return kMismatch;
    }
    auto* history = reinterpret_cast<__gm__ AfdFfnDaHistory*>(workspace + kAfdFfnDaHistoryOffset);
    uint64_t admitted_generation[Sources]{};
    uint32_t selected = 0;
    uint32_t records = 0;
    uint64_t result_generation = 0;
    bool capacity_deferral = false;
    for (int source = 0; source < Sources; ++source) {
        const uint32_t bit = 1u << source;
        if ((eligible & bit) == 0) {
            continue;
        }
        const auto observed = AscendC::ReadGmByPassDCache(observation + source);
        const auto retired = AscendC::ReadGmByPassDCache(&history->retired_generation[slot][source]);
        if (observed <= retired || AscendC::ReadGmByPassDCache(&control->source[source].ready.generation) != observed) {
            continue;
        }
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        const auto layer = AscendC::ReadGmByPassDCache(&control->source[source].ready.model_layer);
        if (layer_count != 0 && layer >= layer_count) {
            return kMismatch;
        }
        if (selected != 0 && layer != model_layer) {
            continue;
        }
        const auto count = AscendC::ReadGmByPassDCache(&control->source[source].token_count.value);
        if (count > static_cast<uint32_t>(AfdNativeCapacity::kMaxTokensPerRank)) {
            return kMismatch;
        }
        if (!DaRowsFit<Ranks>(control, workspace, selected | bit, records + count, qalloc)) {
            capacity_deferral = true;
            continue;
        }
        model_layer = layer;
        admitted_generation[source] = observed;
        result_generation = deep_ep::math::max(result_generation, observed);
        selected |= bit;
        records += count;
    }
    if (selected == 0) {
        return capacity_deferral ? kCapacity : kWaiting;
    }
    #pragma unroll
    for (int source = 0; source < Sources; ++source) {
        AscendC::WriteGmByPassDCache(&active->da_source_generations[source], admitted_generation[source]);
    }
    generation = result_generation;
    mask = selected;
    phase = kAfdFfnSelected;
    AscendC::WriteGmByPassDCache(&directory->mode[slot], kAfdWindowDa);
    AscendC::WriteGmByPassDCache(&active->da_rank_prefix_addr, uint64_t{0});
    AscendC::WriteGmByPassDCache(&active->da_metadata_addr, uint64_t{0});
    PublishSelection(active, reinterpret_cast<GM_ADDR>(control), slot, generation, mask, model_layer, qalloc);
    return kSelectionMade;
}
}  // namespace

extern "C" __global__ __aicore__ void afd_ffn_scheduler_v2(
    GM_ADDR control, GM_ADDR nativeWorkspace, GM_ADDR observation, GM_ADDR pick,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(AfdNativeFfnSchedulerTilingData);
    GET_TILING_DATA_WITH_STRUCT(AfdNativeFfnSchedulerTilingData, args, tiling);
    (void)workspace;

    AscendC::InitSocState();
    uint64_t generation = 0;
    uint64_t mask = 0;
    uint64_t phase = kAfdFfnEmpty;
    uint64_t model_layer = 0;
    auto* active = reinterpret_cast<__gm__ AfdFfnActive*>(nativeWorkspace + kAfdFfnActiveOffset);
    auto* result = reinterpret_cast<__gm__ uint64_t*>(pick);
    auto* counts = reinterpret_cast<__gm__ AfdDispatchControl*>(control);
    auto* ready = reinterpret_cast<__gm__ uint64_t*>(observation);
    // A mask containing only slot-zero members is valid for a dual-window
    // owner. Its transport layout is selected by the owner contract.
    const bool hasSecondWindowMembers = (args.expectedSources >> (args.physicalRanks / 2)) != 0;
    const auto role = args.daRowsCapacity != 0 ? read_role_layout(nativeWorkspace) : RoleLayout{};
    const bool roleDa = role.version == kRoleLayoutVersion;
    const bool roleDual = roleDa && role.window_count == 2;
    PickResult status;
    if (args.daRowsCapacity == 0) {
        status = Select(counts, ready, nativeWorkspace, active, args.physicalRanks / 2, args.expectedSources,
            args.modelLayerCount, generation, mask, phase, model_layer);
    } else if (roleDa && !roleDual) {
        status = kMismatch;
        if (role.window_count >= 1 && role.window_count <= kAfdPaWindowLimit &&
            (args.expectedSources >> (role.window_count * args.physicalRanks / 2)) == 0) {
            const auto sources = args.physicalRanks / 2;
            const auto prior = AscendC::ReadGmByPassDCache(&da_dual(nativeWorkspace)->base_slot);
            status = kWaiting;
            for (uint32_t i = 1; i <= role.window_count; ++i) {
                const uint32_t slot = (prior + i) % role.window_count;
                const uint32_t eligible = (args.expectedSources >> (slot * sources)) & ((1U << sources) - 1);
                if (!eligible) continue;
                const auto outcome = args.physicalRanks == 4
                    ? SelectDualDa<4>(counts, ready, nativeWorkspace, active, eligible,
                        args.daRowsCapacity, args.modelLayerCount, generation, mask, phase, model_layer, slot)
                    : SelectDualDa<8>(counts, ready, nativeWorkspace, active, eligible,
                        args.daRowsCapacity, args.modelLayerCount, generation, mask, phase, model_layer, slot);
                if (outcome != kWaiting && outcome != kCapacity) {
                    status = outcome;
                    break;
                }
                if (outcome == kCapacity) status = kCapacity;
            }
        }
    } else if (roleDual || hasSecondWindowMembers) {
        if (args.physicalRanks == 4) {
            status = SelectDualDa<4>(counts, ready, nativeWorkspace, active, args.expectedSources,
                args.daRowsCapacity, args.modelLayerCount, generation, mask, phase, model_layer);
        } else {
            status = SelectDualDa<8>(counts, ready, nativeWorkspace, active, args.expectedSources,
                args.daRowsCapacity, args.modelLayerCount, generation, mask, phase, model_layer);
        }
    } else if (args.physicalRanks == 4) {
        status = SelectDa<4>(counts, ready, nativeWorkspace, active, args.expectedSources, args.daRowsCapacity,
            args.modelLayerCount, generation, mask, phase, model_layer);
    } else {
        status = SelectDa<8>(counts, ready, nativeWorkspace, active, args.expectedSources, args.daRowsCapacity,
            args.modelLayerCount, generation, mask, phase, model_layer);
    }
    AscendC::WriteGmByPassDCache(result + kGeneration, generation);
    AscendC::WriteGmByPassDCache(result + kSourceMask, mask);
    AscendC::WriteGmByPassDCache(result + kPhase, phase);
    AscendC::WriteGmByPassDCache(result + kResult, static_cast<uint64_t>(status));
    if (args.modelLayerCount != 0) {
        const auto layer = status == kSelectionMade ? model_layer : static_cast<uint64_t>(-1);
        AscendC::WriteGmByPassDCache(result + kModelLayer, layer);
    }
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
