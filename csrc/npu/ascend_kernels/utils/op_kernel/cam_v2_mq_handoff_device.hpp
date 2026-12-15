// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#pragma once

#include "cam_v2_mq_handoff.h"
#include "cam_v2_admission_device.hpp"
#include "afd_native_ffn_active_device.hpp"

namespace cam_v2 {

__aicore__ inline void handoff_fence()
{
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}

__aicore__ inline __gm__ Handoff* handoff_at(GM_ADDR workspace)
{
    return reinterpret_cast<__gm__ Handoff*>(workspace + kHandoffOffset);
}

template <int kRanks, class Spec>
__aicore__ inline bool bind_selected_window(GM_ADDR workspace, GM_ADDR control,
    bool da, uint32_t rows, __gm__ Handoff* handoff, uint32_t* validated_records = nullptr)
{
    using namespace deep_ep::afd;
    using namespace deep_ep::afd::cam_v2_admission;
    auto* selected = &handoff->selected;
    const auto state = AscendC::ReadGmByPassDCache(&selected->state);
    if (state == SelectedByDevice) {
        return !da && AscendC::ReadGmByPassDCache(&ffn_active(workspace)->phase) == kAfdFfnNextPiece;
    }
    handoff_fence();
    auto* ctl = reinterpret_cast<__gm__ AfdDispatchControl*>(control);
    auto* active = ffn_active(workspace);
    const auto phase_now = AscendC::ReadGmByPassDCache(&active->phase);
    const auto layer_limit = AscendC::ReadGmByPassDCache(&handoff->layer_limit);
    if (!layer_limit || layer_limit > AfdNativeCapacity::kMaxLayers ||
        (da && AscendC::ReadGmByPassDCache(&handoff->da_rows) != rows)) return false;
    const auto layer = AscendC::ReadGmByPassDCache(&selected->model_layer);
    const auto expected_generation = AscendC::ReadGmByPassDCache(&selected->generation);
    const auto mask = AscendC::ReadGmByPassDCache(&selected->member_mask);
    if (!expected_generation || !mask || layer >= layer_limit ||
        ctl != reinterpret_cast<__gm__ AfdDispatchControl*>(workspace + kAfdFfnWorkspaceBytes)) return false;
    if (state == ContinuePa) {
        if (da || phase_now != kAfdFfnNextPiece ||
            AscendC::ReadGmByPassDCache(&active->generation) != expected_generation ||
            AscendC::ReadGmByPassDCache(&active->mask) != mask ||
            AscendC::ReadGmByPassDCache(&active->model_layer) != layer ||
            AscendC::ReadGmByPassDCache(&active->control_addr) != reinterpret_cast<uint64_t>(control)) return false;
    } else {
        constexpr uint32_t kSources = kRanks / 2;
        auto* directory = pa_window_directory(workspace);
        const auto role = read_role_layout(workspace);
        const uint64_t owner_mask = da ? role.source_mask | (role.source_mask << kSources) :
            AscendC::ReadGmByPassDCache(&directory->pa_member_mask);
        if (state != Approved || (phase_now != kAfdFfnEmpty && phase_now != kAfdFfnRetired) ||
            mask & ~owner_mask || (da && !role.source_mask)) return false;
        const auto stride = da ? da_dual_stride(workspace) : 0;
        const auto base_slot = AscendC::ReadGmByPassDCache(&selected->da_base_slot);
        if (da && (!stride || !valid_da_window_selection<kRanks>(workspace, base_slot, mask))) return false;
        auto* slot_ctl = reinterpret_cast<__gm__ AfdDispatchControl*>(
            reinterpret_cast<GM_ADDR>(ctl) + base_slot * stride);
        uint64_t maximum = 0;
        for (uint32_t member = 0; member < (da ? kRanks : kSources); ++member) {
            if (!(mask & (uint64_t{1} << member))) continue;
            auto& record = da ? da_dual_source<kRanks>(slot_ctl, member, stride) : ctl->source[member];
            const auto generation = AscendC::ReadGmByPassDCache(&selected->members[member]);
            if (!generation || AscendC::ReadGmByPassDCache(&record.ready.generation) != generation ||
                AscendC::ReadGmByPassDCache(&record.ready.model_layer) != layer) return false;
            if (maximum < generation) maximum = generation;
        }
        if (maximum != expected_generation) return false;
        uint64_t actual_generation = 0, actual_mask = 0, phase = 0, actual_layer = 0;
        const auto result = da ?
            SelectDualDa<kRanks, Spec>(ctl, selected->members, workspace, active, mask, rows,
                layer_limit, actual_generation, actual_mask, phase, actual_layer, true, base_slot, validated_records) :
            SelectPaDevice(ctl, selected->members, active, directory, workspace, kSources, owner_mask,
                layer_limit, actual_generation, actual_mask, phase, actual_layer, mask);
        if (result != kSelectionMade || actual_generation != expected_generation ||
            actual_mask != mask || actual_layer != layer) return false;
    }
    AscendC::WriteGmByPassDCache(&selected->state, static_cast<uint64_t>(SelectedByDevice));
    handoff_fence();
    return true;
}

}  // namespace cam_v2
