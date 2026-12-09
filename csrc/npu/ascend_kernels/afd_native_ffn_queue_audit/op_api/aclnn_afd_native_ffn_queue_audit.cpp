// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "aclnn_afd_native_ffn_queue_audit.h"
#include "aclnnInner_afd_native_ffn_queue_audit.h"

aclnnStatus aclnnAfdNativeFfnQueueAuditGetWorkspaceSize(
    const aclTensor* deviceContext,
    const aclTensor* report,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    return aclnnInnerAfdNativeFfnQueueAuditGetWorkspaceSize(
        deviceContext, report, workspaceSize, executor);
}

aclnnStatus aclnnAfdNativeFfnQueueAudit(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    return aclnnInnerAfdNativeFfnQueueAudit(workspace, workspaceSize, executor, stream);
}
