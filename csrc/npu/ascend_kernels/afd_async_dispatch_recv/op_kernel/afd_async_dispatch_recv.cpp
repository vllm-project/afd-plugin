/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 * Description: AfdAsyncDispatchRecv kernel function definition file
 * Author: Yan Ming
 * Create: 2025-12-18
 * Note:
 * History:
 * 2025-12-18 create AfdAsyncDispatchRecv operator definition file
 */
#include "kernel_operator.h"
#include "afd_async_dispatch_recv.h"
#include "afd_async_dispatch_recv_tiling.h"

using namespace AscendC;
using namespace MoeDistributeDispatchImpl;
using namespace Cam;

extern "C" __global__ __aicore__ void afd_async_dispatch_recv(
    GM_ADDR x, GM_ADDR commArgs,
    GM_ADDR expandXOut, GM_ADDR dynamicScalesOut,
    GM_ADDR batchInfoOut, GM_ADDR epRecvCountRoutedOut,
    GM_ADDR workspaceGM, GM_ADDR tilingGM)
{
    REGISTER_TILING_DEFAULT(AfdAsyncDispatchRecvTilingData);
    TPipe pipe;
    int32_t isCamComm = 1;
    GET_TILING_DATA_WITH_STRUCT(AfdAsyncDispatchRecvTilingData, tilingData, tilingGM);
#ifdef AFD_ARCH_A2
    AfdA2::FinishControl<AfdAsyncDispatchRecvTilingData>(tilingGM);
#endif

    int dynamicQuant = tilingData.moeDistributeDispatchInfo.dynamicQuant;

    if (TILING_KEY_IS(100)) {
        if (dynamicQuant == 0) {
            AfdAsyncDispatchRecv<bfloat16_t, bfloat16_t, false> op;
            op.Init(x, expandXOut, dynamicScalesOut,
                batchInfoOut, epRecvCountRoutedOut,
                workspaceGM, &pipe, &tilingData, commArgs, isCamComm);
            op.Process();
        } else {
            AfdAsyncDispatchRecv<bfloat16_t, int8_t, true> op;
            op.Init(x, expandXOut, dynamicScalesOut,
                batchInfoOut, epRecvCountRoutedOut,
                workspaceGM, &pipe, &tilingData, commArgs, isCamComm);
            op.Process();
        }
    } else if (TILING_KEY_IS(101)) {
        if (dynamicQuant == 0) {
            AfdAsyncDispatchRecv<float16_t, float16_t, false> op;
            op.Init(x, expandXOut, dynamicScalesOut,
                batchInfoOut, epRecvCountRoutedOut,
                workspaceGM, &pipe, &tilingData, commArgs, isCamComm);
            op.Process();
        } else {
            AfdAsyncDispatchRecv<float16_t, int8_t, true> op;
            op.Init(x, expandXOut, dynamicScalesOut,
                batchInfoOut, epRecvCountRoutedOut,
                workspaceGM, &pipe, &tilingData, commArgs, isCamComm);
            op.Process();
        }
    }
}
