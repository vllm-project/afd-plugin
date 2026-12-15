// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "kernel_operator.h"
#include "cam_v2_mq_poll_device.hpp"

using CamV2MqTilingData = cam_v2::PollArgs;

extern "C" __global__ __aicore__ void cam_afd_ffn_poll_timestamp_v2(
    GM_ADDR pa_control, GM_ADDR pa_workspace, GM_ADDR da_control, GM_ADDR da_workspace, GM_ADDR timestamps, GM_ADDR poll,
    GM_ADDR workspace, GM_ADDR tiling)
{
    using namespace cam_v2;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(CamV2MqTilingData);
    GET_TILING_DATA_WITH_STRUCT(CamV2MqTilingData, cfg, tiling);
    (void)workspace;
    AscendC::InitSocState();
    auto* latest = reinterpret_cast<__gm__ Observation*>(timestamps);
    auto* result = reinterpret_cast<__gm__ PollOutput*>(poll);
    auto* role = cfg.pa_mask ? pa_workspace : da_workspace;
    const auto experts = deep_ep::afd::read_role_layout(role).routed_experts;
#define DISPATCH_LAYOUT(key, world, model, bf, fp) \
    if (cfg.ranks == AfdNativeCapacity::WireSpec<AfdNativeCapacity::model, world>::kLayoutId && (experts ? experts : AfdNativeCapacity::Flash::kExperts) == AfdNativeCapacity::model::kExperts) { \
        using Storage = ScheduleStorage<AfdNativeCapacity::SourceSlots(world), AfdNativeCapacity::FfnRanks(world)>; \
        auto* snapshot = reinterpret_cast<__gm__ Storage::Input*>(poll); \
        poll_windows<AfdNativeCapacity::PrefixSlots(world), AfdNativeCapacity::WireSpec<AfdNativeCapacity::model, world>>(pa_control, pa_workspace, da_control, da_workspace, latest, snapshot, cfg); \
        return; \
    }
    CAM_V2_WIRE_SPECS(DISPATCH_LAYOUT)
#undef DISPATCH_LAYOUT
    AscendC::WriteGmByPassDCache(result->snapshot + 2, 0U);
}
