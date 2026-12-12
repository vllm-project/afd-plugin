// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#pragma once
#include "cam_v2_mq_poll_abi.h"
#include "cam_v2_mq_handoff_device.hpp"

namespace cam_v2 {
namespace ac = AscendC;

template <int Ranks>
class ReferenceScheduler {
    static constexpr uint32_t Sources = Ranks / 2;
    static constexpr uint32_t Experts = 512 / Ranks;
    static constexpr uint32_t Lanes = (1 + kDaSlots) * Sources;

public:
    __aicore__ inline void run(__gm__ PollOutput* poll, GM_ADDR pa_workspace,
        GM_ADDR da_workspace, __gm__ MqScheduleOutput* output, __gm__ uint64_t* pick,
        const PollArgs& cfg)
    {
        ac::WriteGmByPassDCache(&output->count, uint64_t{0});
        auto* snapshot = poll->snapshot;
        int64_t status = kBadSnapshot;
        SelectedWindow result{};
        uint32_t selected = 0;
        bool da = false;
        const uint32_t slots = ac::ReadGmByPassDCache(snapshot + 9);
        const uint32_t count = ac::ReadGmByPassDCache(&poll->count);
        if (ac::ReadGmByPassDCache(snapshot + 2) == 1 &&
            ac::ReadGmByPassDCache(snapshot) == kPollMagic &&
            ac::ReadGmByPassDCache(snapshot + 1) == kPollAbi &&
            !ac::ReadGmByPassDCache(snapshot + 3) &&
            slots <= kDaSlots && count <= kMaxRows && index(poll, count, slots)) {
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
            uint64_t out_count = 0;
            for (uint32_t lane = 0; lane < Lanes; ++lane) {
                if (!(selected & (1U << lane))) continue;
                for (uint32_t i = start_[lane]; i < end_[lane]; ++i) {
                    auto* row = poll->rows + i;
                    if (out_count == kMaxDepartures) {
                        write_pick(pick, {}, false, kBadSnapshot);
                        return;
                    }
                    auto* dest = output->entries + out_count++;
                    auto* words = reinterpret_cast<__gm__ uint64_t*>(dest);
                    ac::WriteGmByPassDCache(words, ac::ReadGmByPassDCache(&row->id));
                    ac::WriteGmByPassDCache(words + 1,
                        ac::ReadGmByPassDCache(&row->expert_id) | (result.model_layer << 16) |
                        (ac::ReadGmByPassDCache(&row->tokens) << 32));
                    ac::WriteGmByPassDCache(words + 2, static_cast<uint64_t>(lane % Sources));
                    ac::WriteGmByPassDCache(words + 3, uint64_t{0});
                    ac::WriteGmByPassDCache(words + 4, uint64_t{0});
                    ac::WriteGmByPassDCache(words + 5, uint64_t{0});
                    ac::WriteGmByPassDCache(words + 6, static_cast<uint64_t>(lane + 1) |
                        (static_cast<uint64_t>(da ? 2 : 1) << 16));
                }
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
                const uint64_t generation = lane < Lanes && (selected & (1U << lane))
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
    __aicore__ inline bool index(__gm__ PollOutput* poll, uint32_t count, uint32_t slots)
    {
        uint32_t prior_lane = 0, prior_expert = 0;
        for (uint32_t i = 0; i < count; ++i) {
            auto* row = poll->rows + i;
            const auto id = ac::ReadGmByPassDCache(&row->instance_id);
            const auto expert = ac::ReadGmByPassDCache(&row->expert_id);
            if (!id || id > (1 + slots) * Sources || expert >= Experts) return false;
            const uint32_t lane = id - 1;
            if (i && (lane < prior_lane || (lane == prior_lane && expert <= prior_expert))) return false;
            if (!ac::ReadGmByPassDCache(&row->tokens) ||
                ac::ReadGmByPassDCache(&row->id) != ac::ReadGmByPassDCache(&poll->observations[lane].generation) ||
                ac::ReadGmByPassDCache(&row->layer_id) != ac::ReadGmByPassDCache(&poll->observations[lane].model_layer) ||
                ac::ReadGmByPassDCache(&row->attn_rank) != lane % Sources ||
                ac::ReadGmByPassDCache(&row->phase) != (lane < Sources ? 1U : 2U)) return false;
            if (end_[lane] == 0) start_[lane] = i;
            end_[lane] = i + 1;
            prior_lane = lane;
            prior_expert = expert;
        }
        return true;
    }

    __aicore__ static inline uint32_t member_for(uint32_t lane, bool da, uint32_t base)
    {
        return da ? lane - (1 + base) * Sources : lane;
    }

    __aicore__ inline bool ready(__gm__ PollOutput* poll, uint32_t lane) const
    {
        return ac::ReadGmByPassDCache(&poll->observations[lane].generation) &&
            (end_[lane] || (ac::ReadGmByPassDCache(poll->snapshot + 8) & (1U << lane)));
    }

    __aicore__ static inline void add(__gm__ PollOutput* poll, uint32_t lane,
        bool da, SelectedWindow& result, uint32_t& selected)
    {
        auto* obs = poll->observations + lane;
        const auto generation = ac::ReadGmByPassDCache(&obs->generation);
        const auto member = member_for(lane, da, result.da_base_slot);
        result.generation = result.generation < generation ? generation : result.generation;
        result.model_layer = ac::ReadGmByPassDCache(&obs->model_layer);
        result.member_mask |= uint64_t{1} << member;
        selected |= 1U << lane;
    }

    __aicore__ inline int64_t select_pa(__gm__ PollOutput* poll, GM_ADDR workspace,
        SelectedWindow& result, uint32_t& selected)
    {
        const auto phase = ac::ReadGmByPassDCache(&deep_ep::afd::ffn_active(workspace)->phase);
        if (ac::ReadGmByPassDCache(poll->snapshot + 6)) {
            result.state = ContinuePa;
            result.generation = ac::ReadGmByPassDCache(&poll->observations[0].generation);
            result.member_mask = ac::ReadGmByPassDCache(&poll->observations[0].pa_base);
            result.model_layer = ac::ReadGmByPassDCache(&poll->observations[0].model_layer);
            return phase == deep_ep::afd::kAfdFfnNextPiece && result.generation && result.member_mask
                ? kPicked : kBadSnapshot;
        }
        if (phase != deep_ep::afd::kAfdFfnEmpty && phase != deep_ep::afd::kAfdFfnRetired) return kIdle;
        const auto mask = ac::ReadGmByPassDCache(poll->snapshot + 4);
        const bool independent = ac::ReadGmByPassDCache(poll->snapshot + 5) != 0;
        if (!mask || mask >= (1U << Sources)) return kBadSnapshot;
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

    __aicore__ inline int64_t select_da(__gm__ PollOutput* poll, uint32_t capacity, uint32_t slots,
        GM_ADDR workspace, SelectedWindow& result, uint32_t& selected)
    {
        const auto phase = ac::ReadGmByPassDCache(&deep_ep::afd::ffn_active(workspace)->phase);
        if (phase != deep_ep::afd::kAfdFfnEmpty && phase != deep_ep::afd::kAfdFfnRetired) return kIdle;
        if (!slots || !capacity) return kBadSnapshot;
        const uint32_t old_slot = ac::ReadGmByPassDCache(&deep_ep::afd::da_dual(workspace)->base_slot);
        uint32_t experts[Experts]{};
        uint32_t padded = 0;
        bool over_capacity = false;
        for (uint32_t offset = 0; offset < slots; ++offset) {
            const uint32_t slot = (old_slot + 1 + offset) % slots;
            if (selected && slots != 2) break;
            for (uint32_t source = 0; source < Sources; ++source) {
                const uint32_t lane = (slot + 1) * Sources + source;
                if (!ready(poll, lane) || (selected &&
                    ac::ReadGmByPassDCache(&poll->observations[lane].model_layer) != result.model_layer)) continue;
                uint32_t extra = 0;
                for (uint32_t i = start_[lane]; i < end_[lane]; ++i) {
                    auto* row = poll->rows + i;
                    const auto e = ac::ReadGmByPassDCache(&row->expert_id);
                    const auto n = ac::ReadGmByPassDCache(&row->tokens);
                    extra += align_rows(experts[e] + n) - align_rows(experts[e]);
                }
                if (padded + extra > capacity) {
                    over_capacity = true;
                    continue;
                }
                for (uint32_t i = start_[lane]; i < end_[lane]; ++i) {
                    auto* row = poll->rows + i;
                    experts[ac::ReadGmByPassDCache(&row->expert_id)] += ac::ReadGmByPassDCache(&row->tokens);
                }
                padded += extra;
                result.da_base_slot = slots == 2 ? 0 : slot;
                add(poll, lane, true, result, selected);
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

    uint32_t start_[Lanes]{};
    uint32_t end_[Lanes]{};
};

}  // namespace cam_v2
