// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#pragma once

#include "aclnn/acl_meta.h"

extern "C" {

__attribute__((visibility("default")))
aclnnStatus aclnnAfdNativeFfnQueueAuditGetWorkspaceSize(
    const aclTensor* deviceContext,
    const aclTensor* report,
    uint64_t* workspaceSize, aclOpExecutor** executor);

__attribute__((visibility("default")))
aclnnStatus aclnnAfdNativeFfnQueueAudit(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

}  // extern "C"
