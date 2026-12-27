// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "aclnn_afd_cam_v2_combine_recv_graph.h"
#include "aclnnInner_afd_cam_v2_combine_recv_graph.h"

aclnnStatus aclnnAfdCamV2CombineRecvGraphGetWorkspaceSize(
    const aclTensor* topkIdx, const aclTensor* buffer, const aclTensor* deviceContext, const aclTensor* returnControl,
    const aclTensor* txnCell, int64_t physicalRanks, int64_t rank, int64_t capacityTokens, int64_t expectedF,
    int64_t retirePaSlot, int64_t paCommRoundTokens, const aclTensor* combinedX, const aclTensor* combinedWeights,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    return aclnnInnerAfdCamV2CombineRecvGraphGetWorkspaceSize(
        topkIdx, buffer, deviceContext, returnControl, txnCell, physicalRanks, rank, capacityTokens, expectedF,
        retirePaSlot, paCommRoundTokens, combinedX, combinedWeights, workspaceSize, executor);
}

aclnnStatus aclnnAfdCamV2CombineRecvGraph(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    return aclnnInnerAfdCamV2CombineRecvGraph(workspace, workspaceSize, executor, stream);
}
