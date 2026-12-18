// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "kernel_operator.h"
#include "afd_native_dispatch_protocol.hpp"
#include "afd_native_ffn_poll_tiling.h"

using deep_ep::afd::AfdDispatchControl;
using deep_ep::afd::kAfdMaxSources;

extern "C" __global__ __aicore__ void afd_ffn_poll_v2(
    GM_ADDR control, GM_ADDR observation, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(AfdNativeFfnPollTilingData);
    GET_TILING_DATA_WITH_STRUCT(AfdNativeFfnPollTilingData, args, tiling);
    (void)workspace;

    AscendC::InitSocState();
    const auto sources = args.physicalRanks / 2;
    auto* incoming = reinterpret_cast<__gm__ AfdDispatchControl*>(control);
    auto* observed = reinterpret_cast<__gm__ uint64_t*>(observation);
    #pragma unroll
    for (int source = 0; source < deep_ep::afd::kLegacySources; ++source) {
        const uint64_t generation = static_cast<uint32_t>(source) < sources
            ? AscendC::ReadGmByPassDCache(&incoming->source[source].ready.generation) : 0;
        AscendC::WriteGmByPassDCache(observed + source, generation);
    }
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
