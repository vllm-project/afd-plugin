// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "aclnn_afd_ffn_poll_v2.h"
#include "aclnnInner_afd_ffn_poll_v2.h"

aclnnStatus aclnnAfdFfnPollV2GetWorkspaceSize(
    const aclTensor* control,
    int64_t physicalRanks,
    const aclTensor* observation,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    return aclnnInnerAfdFfnPollV2GetWorkspaceSize(
        control, physicalRanks, observation, workspaceSize, executor);
}

aclnnStatus aclnnAfdFfnPollV2(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    return aclnnInnerAfdFfnPollV2(workspace, workspaceSize, executor, stream);
}
