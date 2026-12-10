// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "aclnn_afd_ffn_queue_audit_v2.h"
#include "aclnnInner_afd_ffn_queue_audit_v2.h"

aclnnStatus aclnnAfdFfnQueueAuditV2GetWorkspaceSize(
    const aclTensor* deviceContext,
    const aclTensor* report,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    return aclnnInnerAfdFfnQueueAuditV2GetWorkspaceSize(
        deviceContext, report, workspaceSize, executor);
}

aclnnStatus aclnnAfdFfnQueueAuditV2(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    return aclnnInnerAfdFfnQueueAuditV2(workspace, workspaceSize, executor, stream);
}
