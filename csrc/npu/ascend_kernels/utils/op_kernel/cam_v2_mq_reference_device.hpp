// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#pragma once
#include <simt_api/asc_simt.h>
#include <c_api/asc_simd.h>
#include <deep_ep/common/simt.hpp>
#include "cam_v2_mq_poll_abi.h"
#include "cam_v2_role_layout.h"
#include "cam_v2_mq_handoff_device.hpp"

namespace cam_v2 {
namespace ac = AscendC;
using namespace __cce_simt;

// Flag large counts for exact admission. Even if every input row flags,
// neither a per-thread sum nor the warp reduction can overflow int32.
constexpr int kCheckDaCapacity = 1 << 16;
static_assert(kCheckDaCapacity <= INT32_MAX / (kMaxSources * kMaxRows));
static_assert(kMaxLanes <= 64);
static_assert((2 * kMaxLanes + 4) * sizeof(uint32_t) <= sizeof(MqScheduleOutput::entries));

// Emit selected rows in the original (window, expert) order. The scalar
// side checks the selected extent and publishes count only after this warp.
template <uint32_t Sources>
__simt_vf__ __aicore__ __launch_bounds__(32) void pack_departures(
    __gm__ MqScheduleInput* rows, __gm__ MqGmmInput* entries,
    uint32_t count, uint32_t selected_lo, uint32_t selected_hi, uint64_t layer, uint32_t phase)
{
    const int tid = static_cast<int>(threadIdx.x);
    int offset = 0;
    for (uint32_t start = 0; start < count; start += 32) {
        const uint32_t i = start + tid;
        uint32_t lane = 0;
        if (i < count) lane = static_cast<uint32_t>(asc_ldcg(&rows[i].instance_id)) - 1;
        const uint32_t word = lane < 32 ? selected_lo : selected_hi;
        const bool keep = i < count && (word & (1U << (lane % 32)));
        const int prefix = deep_ep::simt::warp_inclusive_sum(keep ? 1 : 0, tid);
        if (keep) {
            auto* dest = reinterpret_cast<__gm__ uint64_t*>(&entries[offset + prefix - 1]);
            asc_stcg(dest, asc_ldcg(&rows[i].id));
            asc_stcg(dest + 1, asc_ldcg(&rows[i].expert_id) | (layer << 16) |
                (asc_ldcg(&rows[i].tokens) << 32));
            asc_stcg(dest + 2, static_cast<uint64_t>(lane % Sources));
            asc_stcg(dest + 3, uint64_t{0});
            asc_stcg(dest + 4, uint64_t{0});
            asc_stcg(dest + 5, uint64_t{0});
            asc_stcg(dest + 6, static_cast<uint64_t>(lane + 1) | (static_cast<uint64_t>(phase) << 16));
        }
        offset += deep_ep::simt::exchange(prefix, 31);
    }
    asc_threadfence();
}

__aicore__ inline void complete_scheduler_warp()
{
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    handoff_fence();
}

// The unused output entries are private until count is published. One
// interval per lane suffices because records must be strictly ordered.
template <uint32_t Sources, uint32_t Experts, class Input>
__simt_vf__ __aicore__ __launch_bounds__(32) void verify_schedule_rows(
    __gm__ Input* poll, uint32_t count, uint32_t slots, __gm__ uint32_t* index)
{
    constexpr uint32_t lanes = Sources * (1 + kDaSlots);
    const int tid = static_cast<int>(threadIdx.x);
    auto* rows = poll->rows;
    int errors = 0;
    // A fully populated word is valid. Keep validation separate from both halves.
    uint32_t lo = 0, hi = 0;
    int da_rows = 0;
    for (uint32_t i = tid; i < count; i += 32) {
        const uint64_t id = asc_ldcg(&rows[i].instance_id);
        const uint64_t e = asc_ldcg(&rows[i].expert_id);
        if (!id || id > Sources * (1 + slots) || e >= Experts) {
            ++errors;
            continue;
        }
        const uint32_t lane = static_cast<uint32_t>(id - 1);
        auto* observation = &poll->observations[lane];
        const auto tokens = asc_ldcg(&rows[i].tokens);
        // Poll counts are bounded by the distinct tokens for this source.
        // Reject corrupt 64-bit counts before packing the 32-bit GMM field.
        if (!tokens || tokens > asc_ldcg(&observation->tokens) || tokens > UINT32_MAX ||
            asc_ldcg(&rows[i].id) != asc_ldcg(&observation->generation) ||
            asc_ldcg(&rows[i].layer_id) != asc_ldcg(&observation->model_layer) ||
            asc_ldcg(&rows[i].attn_rank) != lane % Sources ||
            asc_ldcg(&rows[i].phase) != (lane < Sources ? 1U : 2U)) ++errors;
        if (i) {
            const uint64_t prev = asc_ldcg(&rows[i - 1].instance_id);
            if (prev > id || (prev == id && asc_ldcg(&rows[i - 1].expert_id) >= e)) ++errors;
        }
        if (lane < 32) lo |= 1U << lane;
        else hi |= 1U << (lane - 32);
        // An out-of-policy count disables the shortcut. Keep the exact
        // capacity calculation for such rows and any tightly sized case.
        if (lane >= Sources) {
            da_rows += tokens <= deep_ep::afd::kDaWindowTokens ? static_cast<int>(tokens) : kCheckDaCapacity;
        }
    }
    const int invalid = deep_ep::simt::exchange(deep_ep::simt::warp_inclusive_sum(errors, tid), 31);
    if (!invalid) {
        // Unique boundary stores only after validating strict key ordering.
        for (uint32_t i = tid; i < count; i += 32) {
            const auto id = asc_ldcg(&rows[i].instance_id);
            const uint32_t base = 2 * (static_cast<uint32_t>(id) - 1);
            if (!i || asc_ldcg(&rows[i - 1].instance_id) != id) asc_stcg(index + base, i);
            if (i + 1 == count || asc_ldcg(&rows[i + 1].instance_id) != id) asc_stcg(index + base + 1, i + 1);
        }
    }
    const int summed = deep_ep::simt::warp_inclusive_sum(da_rows, tid);
    #pragma unroll
    for (int step = 1; step < 32; step *= 2) {
        lo |= deep_ep::simt::exchange(lo, tid ^ step);
        if constexpr (lanes > 32) hi |= deep_ep::simt::exchange(hi, tid ^ step);
    }
    if (tid == 31) {
        asc_stcg(index + lanes * 2, lo);
        asc_stcg(index + lanes * 2 + 2, hi);
        asc_stcg(index + lanes * 2 + 3, static_cast<uint32_t>(invalid));
        asc_stcg(index + lanes * 2 + 1, static_cast<uint32_t>(summed));
    }
    asc_threadfence();
}

template <int Ranks, class Spec>
class ReferenceScheduler {
    using Storage = ScheduleStorage<Ranks / 2, Spec::kFfn>;
    using Input = typename Storage::Input;
    using Output = typename Storage::Output;
    static constexpr uint32_t Sources = Ranks / 2;
    static constexpr uint32_t Experts = Spec::kExperts / AfdNativeCapacity::ExpertPartitions<Ranks, Spec>();
    static_assert(2 * Sources * Experts <= Output::capacity);
    static constexpr uint32_t Lanes = (1 + kDaSlots) * Sources;

public:
    __aicore__ inline void run(__gm__ Input* poll, GM_ADDR pa_workspace,
        GM_ADDR da_workspace, __gm__ Output* output, __gm__ uint64_t* pick,
        const PollArgs& cfg)
    {
        ac::WriteGmByPassDCache(&output->count, uint64_t{0});
        auto* snapshot = poll->snapshot;
        int64_t status = kBadSnapshot;
        SelectedWindow result{};
        uint64_t selected = 0;
        bool da = false;
        const uint32_t slots = ac::ReadGmByPassDCache(snapshot + 9);
        const uint32_t count = ac::ReadGmByPassDCache(&poll->count);
        if (ac::ReadGmByPassDCache(snapshot + 2) == 1 &&
            ac::ReadGmByPassDCache(snapshot) == kPollMagic &&
            ac::ReadGmByPassDCache(snapshot + 1) == kPollAbi &&
            !ac::ReadGmByPassDCache(snapshot + 3) &&
            slots <= kDaSlots && count <= Input::capacity && index(poll, count, slots, output)) {
            status = kIdle;
            if (cfg.da_mask) {
                da = true;
                status = select_da(poll, cfg.da_capacity, slots, da_workspace, result, selected);
            }
            if (status == kIdle && cfg.pa_mask) {
                da = false;
                status = select_pa(poll, pa_workspace, result, selected);
            }
        }
        if (status == kPicked) {
            // A snapshot may be replayed with a narrower caller mask. Validate
            // physical lanes (including the DA slot) before publishing anything.
            const uint64_t permitted = da ? cfg.da_mask << Sources : cfg.pa_mask;
            const uint64_t chosen = result.state == ContinuePa ? result.member_mask : selected;
            if ((chosen & ~static_cast<uint64_t>(permitted)) || result.model_layer >= cfg.layers) {
                write_pick(pick, {}, false, kBadSnapshot);
                return;
            }
            uint64_t out_count = 0;
            for (uint32_t lane = 0; lane < Lanes; ++lane) {
                if (selected & (uint64_t{1} << lane)) out_count += end_[lane] - start_[lane];
            }
            if (out_count > Output::capacity) {
                write_pick(pick, {}, false, kBadSnapshot);
                return;
            }
            if (out_count != 0) {
                asc_vf_call<pack_departures<Sources>>(dim3(32, 1, 1), poll->rows, output->entries,
                    count, static_cast<uint32_t>(selected), static_cast<uint32_t>(selected >> 32),
                    result.model_layer, da ? 2U : 1U);
                complete_scheduler_warp();
            }
            handoff_fence();
            ac::WriteGmByPassDCache(&output->count, out_count);
            auto* handoff = handoff_at(da ? da_workspace : pa_workspace);
            ac::WriteGmByPassDCache(&handoff->layer_limit, static_cast<uint64_t>(cfg.layers));
            ac::WriteGmByPassDCache(&handoff->da_rows, static_cast<uint64_t>(cfg.da_capacity));
            ac::WriteGmByPassDCache(&handoff->selected.generation, result.generation);
            ac::WriteGmByPassDCache(&handoff->selected.member_mask, result.member_mask);
            ac::WriteGmByPassDCache(&handoff->selected.model_layer, result.model_layer);
            ac::WriteGmByPassDCache(&handoff->selected.da_base_slot, result.da_base_slot);
            const auto lane_base = da ? (1 + result.da_base_slot) * Sources : 0;
            #pragma unroll
            for (uint32_t i = 0; i < Ranks; ++i) {
                const auto lane = lane_base + i;
                const uint64_t generation = lane < Lanes && (selected & (uint64_t{1} << lane))
                    ? ac::ReadGmByPassDCache(&poll->observations[lane].generation) : 0;
                ac::WriteGmByPassDCache(&handoff->selected.members[i], generation);
            }
            handoff_fence();
            ac::WriteGmByPassDCache(&handoff->selected.state, result.state);
            ac::WriteGmByPassDCache(&handoff->magic, kHandoffMagic);
        }
        write_pick(pick, result, da, status);
    }

private:
    __aicore__ inline bool index(__gm__ Input* poll, uint32_t count, uint32_t slots,
        __gm__ Output* output)
    {
        if (count == 0) return true;
        auto* scratch = reinterpret_cast<__gm__ uint32_t*>(output->entries);
        asc_vf_call<verify_schedule_rows<Sources, Experts, Input>>(dim3(32, 1, 1), poll, count, slots, scratch);
        complete_scheduler_warp();
        if (ac::ReadGmByPassDCache(scratch + Lanes * 2 + 3)) return false;
        uint64_t active = ac::ReadGmByPassDCache(scratch + Lanes * 2);
        if constexpr (Lanes > 32)
            active |= static_cast<uint64_t>(ac::ReadGmByPassDCache(scratch + Lanes * 2 + 2)) << 32;
        da_rows_ = ac::ReadGmByPassDCache(scratch + Lanes * 2 + 1);
        for (uint32_t lane = 0; lane < Lanes; ++lane) {
            if (!(active & (uint64_t{1} << lane))) continue;
            start_[lane] = ac::ReadGmByPassDCache(scratch + 2 * lane);
            end_[lane] = ac::ReadGmByPassDCache(scratch + 2 * lane + 1);
        }
        return true;
    }

    __aicore__ static inline uint32_t member_for(uint32_t lane, bool da, uint32_t base)
    {
        return da ? lane - (1 + base) * Sources : lane;
    }

    __aicore__ inline bool ready(__gm__ Input* poll, uint32_t lane) const
    {
        return ac::ReadGmByPassDCache(&poll->observations[lane].generation) &&
            (end_[lane] || (ac::ReadGmByPassDCache(poll->snapshot +
                (lane < 32 ? kLowControls : kHighControls)) & (1U << (lane % 32))));
    }

    __aicore__ static inline void add(__gm__ Input* poll, uint32_t lane,
        bool da, SelectedWindow& result, uint64_t& selected)
    {
        auto* obs = poll->observations + lane;
        const auto generation = ac::ReadGmByPassDCache(&obs->generation);
        const auto member = member_for(lane, da, result.da_base_slot);
        result.generation = result.generation < generation ? generation : result.generation;
        result.model_layer = ac::ReadGmByPassDCache(&obs->model_layer);
        result.member_mask |= uint64_t{1} << member;
        selected |= uint64_t{1} << lane;
    }

    // One lane per TP member. Never combine layers, generations, slots
    // or PA rounds to satisfy the readiness of a single Attention DP.
    __aicore__ inline bool group_ready(__gm__ Input* poll, uint32_t first, uint32_t width, bool pa) const
    {
        if (!ready(poll, first)) return false;
        auto* head = poll->observations + first;
        for (uint32_t i = 1; i < width; ++i) {
            auto* lane = head + i;
            if (!ready(poll, first + i) ||
                ac::ReadGmByPassDCache(&lane->generation) != ac::ReadGmByPassDCache(&head->generation) ||
                ac::ReadGmByPassDCache(&lane->model_layer) != ac::ReadGmByPassDCache(&head->model_layer))
                return false;
            if (pa && (ac::ReadGmByPassDCache(&lane->pa_base) != ac::ReadGmByPassDCache(&head->pa_base) ||
                ac::ReadGmByPassDCache(&lane->pa_round) != ac::ReadGmByPassDCache(&head->pa_round) ||
                ac::ReadGmByPassDCache(&lane->pa_quantum) != ac::ReadGmByPassDCache(&head->pa_quantum)))
                return false;
        }
        return true;
    }

    __aicore__ inline int64_t select_pa(__gm__ Input* poll, GM_ADDR workspace,
        SelectedWindow& result, uint64_t& selected)
    {
        const auto phase = ac::ReadGmByPassDCache(&deep_ep::afd::ffn_active(workspace)->phase);
        if (ac::ReadGmByPassDCache(poll->snapshot + 6)) {
            result.state = ContinuePa;
            result.generation = ac::ReadGmByPassDCache(&poll->observations[0].generation);
            result.member_mask = ac::ReadGmByPassDCache(&poll->observations[0].pa_base);
            result.model_layer = ac::ReadGmByPassDCache(&poll->observations[0].model_layer);
            auto* active = deep_ep::afd::ffn_active(workspace);
            return phase == deep_ep::afd::kAfdFfnNextPiece && result.generation && result.member_mask &&
                result.generation == ac::ReadGmByPassDCache(&active->generation) &&
                result.member_mask == ac::ReadGmByPassDCache(&active->mask) &&
                result.model_layer == ac::ReadGmByPassDCache(&active->model_layer)
                ? kPicked : kBadSnapshot;
        }
        if (phase != deep_ep::afd::kAfdFfnEmpty && phase != deep_ep::afd::kAfdFfnRetired) return kIdle;
        const auto mask = ac::ReadGmByPassDCache(poll->snapshot + 4);
        const bool independent = ac::ReadGmByPassDCache(poll->snapshot + 5) != 0;
        if (!mask || mask >= (1U << Sources)) return kBadSnapshot;
        const uint32_t width = deep_ep::afd::read_role_layout(workspace).dp_width;
        if (width) {
            if (width > Sources || !deep_ep::afd::CompleteDpGroups(mask, width)) return kBadSnapshot;
            const auto prior = ac::ReadGmByPassDCache(&deep_ep::afd::ffn_active(workspace)->mask);
            const auto groups = Sources / width;
            uint32_t start = 0;
            for (uint32_t g = 0; g < groups; ++g) {
                if (prior & (1U << (g * width))) start = g + 1;
            }
            for (uint32_t offset = 0; offset < groups; ++offset) {
                const auto first = ((start + offset) % groups) * width;
                if (!(mask & (1U << first)) || !group_ready(poll, first, width, true)) continue;
                for (uint32_t i = 0; i < width; ++i) add(poll, first + i, false, result, selected);
                result.state = Approved;
                return kPicked;
            }
            return kIdle;
        }
        for (uint32_t lane = 0; lane < Sources; ++lane) {
            if (!(mask & (1U << lane))) continue;
            if (!ready(poll, lane)) {
                if (independent) continue;
                return kIdle;
            }
            auto* obs = poll->observations + lane;
            if (selected && (ac::ReadGmByPassDCache(&obs->generation) != result.generation ||
                ac::ReadGmByPassDCache(&obs->model_layer) != result.model_layer)) return kIdle;
            add(poll, lane, false, result, selected);
            if (independent) break;
        }
        result.state = Approved;
        return selected ? kPicked : kIdle;
    }

    __aicore__ inline int64_t select_da(__gm__ Input* poll, uint32_t capacity, uint32_t slots,
        GM_ADDR workspace, SelectedWindow& result, uint64_t& selected)
    {
        const auto phase = ac::ReadGmByPassDCache(&deep_ep::afd::ffn_active(workspace)->phase);
        if (phase != deep_ep::afd::kAfdFfnEmpty && phase != deep_ep::afd::kAfdFfnRetired) return kIdle;
        if (!slots || !capacity) return kBadSnapshot;
        const uint32_t old_slot = ac::ReadGmByPassDCache(&deep_ep::afd::da_dual(workspace)->base_slot);
        // Each local expert contributes at most alignment - 1 rows of
        // padding. If the complete DA snapshot fits, every same-layer
        // subset fits. Tight capacities keep the exact ordered admission.
        const bool fits = da_rows_ < kCheckDaCapacity &&
            da_rows_ + Experts * (kExpertAlignment - 1) <= capacity;
        const auto role = deep_ep::afd::read_role_layout(workspace);
        const uint32_t width = role.dp_width ? role.dp_width : 1;
        if (width > Sources || !deep_ep::afd::CompleteDpGroups(role.source_mask, width)) return kBadSnapshot;
        uint32_t experts[Experts]{};
        uint32_t padded = 0;
        bool over_capacity = false;
        for (uint32_t offset = 0; offset < slots; ++offset) {
            const uint32_t slot = (old_slot + 1 + offset) % slots;
            if (selected && slots != 2) break;
            for (uint32_t source = 0; source + width <= Sources; source += width) {
                const uint32_t lane = (slot + 1) * Sources + source;
                if (!group_ready(poll, lane, width, false) || (selected &&
                    ac::ReadGmByPassDCache(&poll->observations[lane].model_layer) != result.model_layer)) continue;
                if (!fits) {
                    // Each lane's rows are contiguous. Account for repeated
                    // experts across the DP exactly, then roll back the whole
                    // group if it would overflow. No partial selection.
                    uint32_t candidate = padded;
                    for (uint32_t m = lane; m < lane + width; ++m) {
                        for (uint32_t i = start_[m]; i < end_[m]; ++i) {
                            auto* row = poll->rows + i;
                            const auto e = ac::ReadGmByPassDCache(&row->expert_id);
                            const auto n = ac::ReadGmByPassDCache(&row->tokens);
                            candidate += align_rows(experts[e] + n) - align_rows(experts[e]);
                            experts[e] += n;
                        }
                    }
                    if (candidate > capacity) {
                        for (uint32_t m = lane; m < lane + width; ++m) {
                            for (uint32_t i = start_[m]; i < end_[m]; ++i) {
                                auto* row = poll->rows + i;
                                experts[ac::ReadGmByPassDCache(&row->expert_id)] -= ac::ReadGmByPassDCache(&row->tokens);
                            }
                        }
                        over_capacity = true;
                        continue;
                    }
                    padded = candidate;
                }
                result.da_base_slot = slots == 2 ? 0 : slot;
                for (uint32_t i = 0; i < width; ++i) add(poll, lane + i, true, result, selected);
            }
        }
        result.state = Approved;
        return selected ? kPicked : (over_capacity ? kCapacity : kIdle);
    }

    __aicore__ static inline uint32_t align_rows(uint32_t rows)
    {
        return (rows + kExpertAlignment - 1) / kExpertAlignment * kExpertAlignment;
    }

    __aicore__ static inline void write_pick(__gm__ uint64_t* pick, const SelectedWindow& result,
        bool da, int64_t status)
    {
        ac::WriteGmByPassDCache(pick + kPickGeneration, result.generation);
        ac::WriteGmByPassDCache(pick + kPickMask, result.member_mask);
        ac::WriteGmByPassDCache(pick + kPickLayer, result.model_layer);
        ac::WriteGmByPassDCache(pick + kPickDa, static_cast<uint64_t>(da));
        handoff_fence();
        ac::WriteGmByPassDCache(pick + kPickStatus, static_cast<uint64_t>(status));
        handoff_fence();
    }

    uint32_t da_rows_{};
    uint32_t start_[Lanes]{};
    uint32_t end_[Lanes]{};
};

}  // namespace cam_v2
