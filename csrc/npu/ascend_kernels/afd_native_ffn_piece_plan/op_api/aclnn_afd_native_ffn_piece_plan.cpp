// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "aclnn_afd_native_ffn_piece_plan.h"
#include "aclnnInner_afd_native_ffn_piece_plan.h"

aclnnStatus aclnnAfdNativeFfnPiecePlanGetWorkspaceSize(const aclTensor* buffer, const aclTensor* nativeWorkspace,
    const aclTensor* control, const aclTensor* returnControl, int64_t physicalRanks, int64_t rank, int64_t qalloc,
    const aclTensor* rankPrefix, const aclTensor* expertPrefix, const aclTensor* plan,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    return aclnnInnerAfdNativeFfnPiecePlanGetWorkspaceSize(buffer, nativeWorkspace, control, returnControl,
        physicalRanks, rank, qalloc, rankPrefix, expertPrefix, plan, workspaceSize, executor);
}

aclnnStatus aclnnAfdNativeFfnPiecePlan(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
    aclrtStream stream)
{
    return aclnnInnerAfdNativeFfnPiecePlan(workspace, workspaceSize, executor, stream);
}
