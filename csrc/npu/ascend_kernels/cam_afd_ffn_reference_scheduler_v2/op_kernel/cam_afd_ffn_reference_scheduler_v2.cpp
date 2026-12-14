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
    auto* input = reinterpret_cast<__gm__ PollOutput*>(poll);
    auto* output = reinterpret_cast<__gm__ MqScheduleOutput*>(departures);
    auto* result = reinterpret_cast<__gm__ uint64_t*>(pick);
    if (cfg.ranks == 4) ReferenceScheduler<4>{}.run(input, pa_workspace, da_workspace, output, result, cfg);
    else ReferenceScheduler<8>{}.run(input, pa_workspace, da_workspace, output, result, cfg);
}
