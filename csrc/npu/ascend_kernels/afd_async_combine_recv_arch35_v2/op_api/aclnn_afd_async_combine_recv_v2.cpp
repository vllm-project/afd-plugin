// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "aclnn_afd_async_combine_recv_v2.h"
#include "aclnnInner_afd_async_combine_recv_v2.h"

aclnnStatus aclnnAfdAsyncCombineRecvV2GetWorkspaceSize(
    const aclTensor* topkIdx, const aclTensor* buffer, const aclTensor* deviceContext, const aclTensor* returnControl,
    int64_t physicalRanks, int64_t rank, int64_t numTokens, int64_t expectedF, int64_t generation,
    int64_t retirePaSlot, int64_t paCommRoundTokens, const aclTensor* combinedX, const aclTensor* combinedWeights,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    return aclnnInnerAfdAsyncCombineRecvV2GetWorkspaceSize(
        topkIdx, buffer, deviceContext, returnControl, physicalRanks, rank, numTokens, expectedF, generation, retirePaSlot,
        paCommRoundTokens, combinedX, combinedWeights, workspaceSize, executor);
}

aclnnStatus aclnnAfdAsyncCombineRecvV2(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    return aclnnInnerAfdAsyncCombineRecvV2(workspace, workspaceSize, executor, stream);
}
