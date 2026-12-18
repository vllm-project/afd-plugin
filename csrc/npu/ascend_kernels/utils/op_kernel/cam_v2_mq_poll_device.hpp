// Poll logic derived from MegaFFN's cam_afd_ffn_poll_timestamp_v2.cpp.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "kernel_operator.h"
#include "afd_native_da_dual.hpp"
#include "afd_native_capacity.h"
#include "afd_native_pa_device_round.hpp"
#include "cam_v2_pa_source_rounds_device.hpp"
#include "cam_v2_role_layout_device.hpp"
#include "afd_native_pa_window_device.hpp"
#include "cam_v2_mq_poll_abi.h"
#include "cam_v2_mq_rows_device.hpp"


namespace cam_v2 {
using namespace deep_ep::afd;
namespace ac = AscendC;

__aicore__ inline void fence()
{
    ac::DataSyncBarrier<ac::MemDsbT::DDR>();
}

template <uint32_t kSources, uint32_t kExperts, uint32_t MaxRows>
__aicore__ inline bool scan(__gm__ AfdDispatchSource& source, uint64_t retired, bool pa,
    uint32_t lane, const PollArgs& cfg, __gm__ Observation* latest, __gm__ Observation* current,
    __gm__ uint64_t* rows, __gm__ uint32_t* result, uint32_t& count, uint64_t& controls)
{
    const uint64_t generation = ac::ReadGmByPassDCache(&source.ready.generation);
    if (generation <= retired) return true;
    fence();
    const uint64_t cycle_now = asc_debug_get_system_cycle();
    const uint64_t tokens = ac::ReadGmByPassDCache(&source.token_count.value);
    const uint64_t layer = ac::ReadGmByPassDCache(&source.ready.model_layer);
    const uint64_t pa_base = pa ? ac::ReadGmByPassDCache(&source.ready.pa_base_generation) : 0;
    const uint64_t pa_round = pa ? ac::ReadGmByPassDCache(&source.ready.pa_round_index) : 0;
    const uint64_t pa_tokens = pa ? ac::ReadGmByPassDCache(&source.ready.pa_microbatch_tokens) : 0;
    const uint64_t pa_quantum = pa ? ac::ReadGmByPassDCache(&source.ready.pa_round_tokens) : 0;
    if (tokens > (pa ? AfdNativeCapacity::kPaCommunicationRoundTokens : kDaWindowTokens) || layer >= cfg.layers) return false;

    // Reject an incompatible snapshot before the SIMT warp touches the output.
    if (count > MaxRows - kExperts) return false;
    const uint32_t begin = count;
    // count is private scratch until the final snapshot release. Leave the
    // previous lane's rows intact when a publication changes during the scan.
    asc_vf_call<compact_experts<kSources, kExperts>>(dim3(32, 1, 1), source.expert_counts.value,
        rows + begin * kInputWords, result, generation, layer, static_cast<uint32_t>(tokens), lane);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    fence();
    const auto added = ac::ReadGmByPassDCache(result);
    if (added > kExperts || added > MaxRows - begin) return false;
    count += added;
    if (ac::ReadGmByPassDCache(&source.ready.generation) != generation) {
        count = begin; // No row from an unstable publication is visible to AICPU.
        return true;
    }
    uint64_t cycle = cycle_now;
    if (ac::ReadGmByPassDCache(&latest->generation) == generation) {
        cycle = ac::ReadGmByPassDCache(&latest->cycle);
    } else {
        ac::WriteGmByPassDCache(&latest->cycle, cycle);
        fence();
        ac::WriteGmByPassDCache(&latest->generation, generation);
    }
    ac::WriteGmByPassDCache(&current->cycle, cycle);
    ac::WriteGmByPassDCache(&current->model_layer, layer);
    ac::WriteGmByPassDCache(&current->tokens, tokens);
    ac::WriteGmByPassDCache(&current->pa_base, pa_base);
    ac::WriteGmByPassDCache(&current->pa_round, pa_round);
    ac::WriteGmByPassDCache(&current->pa_tokens, pa_tokens);
    ac::WriteGmByPassDCache(&current->pa_quantum, pa_quantum);
    ac::WriteGmByPassDCache(&current->generation, generation);
    if (count == begin) controls |= uint64_t{1} << lane;
    return true;
}

template <int Ranks, class Spec, class Input>
__aicore__ inline void poll_windows(GM_ADDR pa_control, GM_ADDR pa_workspace,
    GM_ADDR da_control, GM_ADDR da_workspace, __gm__ Observation* latest,
    __gm__ Input* output, const PollArgs& cfg)
{
    constexpr uint32_t kSources = Ranks / 2;
    constexpr uint32_t kExperts = Spec::kExperts / AfdNativeCapacity::ExpertPartitions<Ranks, Spec>();
    static_assert(kSources * kExperts * (1 + kDaSlots) <= Input::capacity);
    constexpr uint32_t kLanes = (1 + kDaSlots) * kSources;
    auto* pa = reinterpret_cast<__gm__ AfdDispatchControl*>(pa_control);
    auto* da = reinterpret_cast<__gm__ AfdDispatchControl*>(da_control);
    auto* snapshot = output->snapshot;
    auto* rows = reinterpret_cast<__gm__ uint64_t*>(output->rows);
    auto* count_gm = &output->count;
    auto* current = output->observations;

    ac::WriteGmByPassDCache(snapshot + 2, 0U);
    ac::WriteGmByPassDCache(count_gm, 0U);
    for (uint32_t i = 0; i < kLanes; ++i)
        ac::WriteGmByPassDCache(&current[i].generation, uint64_t{0});
    fence();

    auto* pa_history = cfg.pa_mask ? pa_independent_rounds(pa_workspace) : nullptr;
    auto* pa_dir = pa_window_directory(pa_workspace);
    auto* da_history = reinterpret_cast<__gm__ AfdFfnDaHistory*>(da_workspace + kAfdFfnDaHistoryOffset);
    const auto da_stride = cfg.da_mask ? da_dual_stride(da_workspace) : 0;
    const auto da_slots = cfg.da_mask ? read_role_layout(da_workspace).window_count : 0;
    const bool independent = cfg.pa_mask && ac::ReadGmByPassDCache(&pa_history->enabled) == kPaIndependentRoundsMode;
    auto* pa_active = reinterpret_cast<__gm__ AfdFfnActive*>(pa_workspace + kAfdFfnActiveOffset);
    const bool resume_pa = cfg.pa_mask && AscendC::ReadGmByPassDCache(&pa_active->phase) == kAfdFfnNextPiece;
    if (resume_pa) {
        fence();
        ac::WriteGmByPassDCache(&current[0].generation, ac::ReadGmByPassDCache(&pa_active->generation));
        ac::WriteGmByPassDCache(&current[0].model_layer, ac::ReadGmByPassDCache(&pa_active->model_layer));
        ac::WriteGmByPassDCache(&current[0].pa_base, ac::ReadGmByPassDCache(&pa_active->mask));
    }
    auto* pa_ledger = reinterpret_cast<__gm__ AfdPaDeviceRoundLedger*>(
        reinterpret_cast<__gm__ uint8_t*>(pa) + sizeof(AfdDispatchControl) + kAfdPaDeviceRoundLedgerOffset);
    const auto next_sources = cfg.pa_mask ? ac::ReadGmByPassDCache(&pa_ledger->f_next_sources) : 0;
    const uint32_t pa_required = next_sources ? static_cast<uint32_t>(next_sources) : cfg.pa_mask;
    uint32_t count = 0;
    uint64_t controls = 0;
    bool valid = cfg.layers && cfg.layers <= AfdNativeCapacity::kMaxLayers && da_slots <= kDaSlots &&
        (!cfg.da_mask || (da_slots && da_stride && !(cfg.da_mask >> (da_slots * kSources))));
    for (uint32_t lane = 0; valid && lane < kLanes; ++lane) {
        const bool is_pa = lane < kSources;
        const auto member = is_pa ? lane : lane - kSources;
        const auto eligible = is_pa ? (!resume_pa && (cfg.pa_mask & (1U << member))) :
                                      (cfg.da_mask & (uint64_t{1} << member));
        if (!eligible) continue;
        if (is_pa) {
            const auto retired = independent ?
                ac::ReadGmByPassDCache(&pa_history->last_pick[member].generation) :
                ac::ReadGmByPassDCache(&pa_dir->retired_generation[0]);
            valid = scan<kSources, kExperts, Input::capacity>(pa->source[member], retired, true, lane, cfg, latest + lane, current + lane,
                         rows, count_gm, count, controls);
        } else {
            const auto retired = ac::ReadGmByPassDCache(
                &da_history->retired_generation[member / kSources][member % kSources]);
            valid = scan<kSources, kExperts, Input::capacity>(da_dual_source<Ranks>(da, member, da_stride), retired, false, lane, cfg, latest + lane,
                         current + lane, rows, count_gm, count, controls);
        }
    }

    ac::WriteGmByPassDCache(snapshot, kPollMagic);
    ac::WriteGmByPassDCache(snapshot + 1, kPollAbi);
    // Ready is released below, after the DDR fence. Only the reserved
    // words need clearing. Do not overwrite any live field twice before it.
    ac::WriteGmByPassDCache(snapshot + 7, 0U);
    for (uint32_t i = kHighControls + 1; i < kPollHeaderWords; ++i) ac::WriteGmByPassDCache(snapshot + i, 0U);
    ac::WriteGmByPassDCache(snapshot + 3, valid ? 0U : 1U);
    ac::WriteGmByPassDCache(snapshot + 4, pa_required);
    ac::WriteGmByPassDCache(snapshot + 5, static_cast<uint32_t>(independent));
    ac::WriteGmByPassDCache(snapshot + 6, static_cast<uint32_t>(resume_pa));
    ac::WriteGmByPassDCache(snapshot + kLowControls, valid ? static_cast<uint32_t>(controls) : 0U);
    ac::WriteGmByPassDCache(snapshot + kHighControls, valid ? static_cast<uint32_t>(controls >> 32) : 0U);
    ac::WriteGmByPassDCache(snapshot + 9, static_cast<uint32_t>(da_slots));
    ac::WriteGmByPassDCache(count_gm, valid ? count : 0U);
    fence();
    ac::WriteGmByPassDCache(snapshot + 2, 1U);
    fence();
}

}  // namespace cam_v2
