// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "aclnn_afd_native_ffn_poll.h"
#include "aclnnInner_afd_native_ffn_poll.h"

aclnnStatus aclnnAfdNativeFfnPollGetWorkspaceSize(
    const aclTensor* control,
    int64_t physicalRanks,
    const aclTensor* observation,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    return aclnnInnerAfdNativeFfnPollGetWorkspaceSize(
        control, physicalRanks, observation, workspaceSize, executor);
}

aclnnStatus aclnnAfdNativeFfnPoll(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    return aclnnInnerAfdNativeFfnPoll(workspace, workspaceSize, executor, stream);
}
