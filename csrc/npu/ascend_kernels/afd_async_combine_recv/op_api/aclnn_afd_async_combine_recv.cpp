// SPDX-License-Identifier: MIT
// Copyright (c) 2025 Huawei Technologies Co., Ltd. All rights reserved.

#include <string.h>
#include "graph/types.h"
#include "aclnn/opdev/platform.h"
#include "aclnn_afd_async_combine_recv.h"
#include "aclnnInner_afd_async_combine_recv.h"

namespace {
static constexpr int32_t NNOPBASE_HCCL_SERVER_TYPE_AICPU = 0;
static constexpr int32_t NNOPBASE_HCCL_SERVER_TYPE_MTE = 1;
static constexpr int32_t NNOPBASE_HCCL_SERVER_TYPE_END = 2;
} // namespace
extern "C" void __attribute__((weak)) NnopbaseSetHcclServerType(void *executor, int32_t sType);

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnAfdAsyncCombineRecvGetWorkspaceSize(
    const aclTensor *expandX,
    const aclTensor *expertIds,
    const aclTensor *expertScales,
    const aclTensor *commArgs,
    int64_t magic,
    int64_t batchSize,
    int64_t hiddenSize,
    int64_t topk,
    int64_t moeRankNum,
    int64_t attnRankNum,
    int64_t routeExpertNumPerMoe,
    int64_t attnRankId,
    int64_t worldSize,
    char *hcclGroupName,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor)
{
    return aclnnInnerAfdAsyncCombineRecvGetWorkspaceSize(expandX, expertIds, expertScales, commArgs,
        magic, batchSize, hiddenSize, topk, moeRankNum, attnRankNum, routeExpertNumPerMoe, attnRankId, worldSize,
        hcclGroupName, out, workspaceSize, executor);
}

aclnnStatus aclnnAfdAsyncCombineRecv(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream)
{
    if (NnopbaseSetHcclServerType) {
        // Match CAM A2E/E2A's HCCL context selection on Ascend 910B.
        const bool isA2 = op::GetCurrentPlatformInfo().GetSocVersion() == op::SocVersion::ASCEND910B;
        NnopbaseSetHcclServerType(executor, isA2 ? NNOPBASE_HCCL_SERVER_TYPE_AICPU
                                                 : NNOPBASE_HCCL_SERVER_TYPE_MTE);
    }
    return aclnnInnerAfdAsyncCombineRecv(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
