// SPDX-License-Identifier: Apache-2.0
// Ascend 910B uses the combined HCCL context and an AICPU service task.
#pragma once
#include "kernel_operator.h"

#ifdef AFD_ARCH_A2
namespace AfdA2 {
using namespace AscendC;

__aicore__ inline GM_ADDR WindowIn(uint32_t rank)
{
    auto ctx = reinterpret_cast<__gm__ HcclCombineOpParam *>(GetHcclContext<HCCL_GROUP_ID_0>());
    if (ctx->multiFlag == 0U) {
        return (GM_ADDR)ctx->windowsIn[rank];
    }
    return (GM_ADDR)(rank == ctx->rankId ? ctx->data[rank].localInput.addr : ctx->data[rank].remoteInput.addr);
}

// All payloads use the original CAM MTE protocol. Complete the AICPU
// control task once per launch without introducing a group collective.
template <typename T>
__aicore__ inline void FinishControl(GM_ADDR tiling)
{
    if (GetBlockIdx() == 0) {
        Hccl<HCCL_SERVER_TYPE_AICPU> hccl;
        auto data = reinterpret_cast<__gm__ T *>(tiling);
        hccl.Init(GetHcclContext<HCCL_GROUP_ID_0>(), (__gm__ void *)&data->mc2InitTiling);
        hccl.SetCcTiling((__gm__ void *)&data->mc2CcTiling1);
        hccl.Finalize();
    }
}
} // namespace AfdA2
#endif
