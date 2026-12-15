// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "kernel_operator.h"
#include "cam_v2_mq_reference_device.hpp"

using CamV2MqTilingData = cam_v2::PollArgs;

extern "C" __global__ __aicore__ void cam_afd_ffn_reference_scheduler_v2(
    GM_ADDR pa_workspace, GM_ADDR da_workspace, GM_ADDR poll, GM_ADDR departures, GM_ADDR pick,
    GM_ADDR workspace, GM_ADDR tiling)
{
    using namespace cam_v2;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(CamV2MqTilingData);
    GET_TILING_DATA_WITH_STRUCT(CamV2MqTilingData, cfg, tiling);
    (void)workspace;
    AscendC::InitSocState();
    auto* output = reinterpret_cast<__gm__ MqScheduleOutput*>(departures);
    auto* result = reinterpret_cast<__gm__ uint64_t*>(pick);
    auto* role = cfg.pa_mask ? pa_workspace : da_workspace;
    const auto experts = deep_ep::afd::read_role_layout(role).routed_experts;
#define DISPATCH_LAYOUT(key, world, model, bf, fp) \
    if (cfg.ranks == AfdNativeCapacity::WireSpec<AfdNativeCapacity::model, world>::kLayoutId && (experts ? experts : AfdNativeCapacity::Flash::kExperts) == AfdNativeCapacity::model::kExperts) { \
        using Storage = ScheduleStorage<AfdNativeCapacity::SourceSlots(world), AfdNativeCapacity::FfnRanks(world)>; \
        auto* snapshot = reinterpret_cast<__gm__ Storage::Input*>(poll); \
        auto* records = reinterpret_cast<__gm__ Storage::Output*>(departures); \
        ReferenceScheduler<AfdNativeCapacity::PrefixSlots(world), AfdNativeCapacity::WireSpec<AfdNativeCapacity::model, world>>{}.run(snapshot, pa_workspace, da_workspace, records, result, cfg); \
        return; \
    }
    CAM_V2_WIRE_SPECS(DISPATCH_LAYOUT)
#undef DISPATCH_LAYOUT
    AscendC::WriteGmByPassDCache(&output->count, uint64_t{0});
    AscendC::WriteGmByPassDCache(result + kPickStatus, static_cast<uint64_t>(kBadSnapshot));
}
