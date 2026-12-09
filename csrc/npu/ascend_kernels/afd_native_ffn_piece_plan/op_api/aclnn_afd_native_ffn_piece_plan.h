// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#pragma once

#include "aclnn/acl_meta.h"

extern "C" {
__attribute__((visibility("default")))
aclnnStatus aclnnAfdNativeFfnPiecePlanGetWorkspaceSize(const aclTensor* buffer, const aclTensor* nativeWorkspace,
    const aclTensor* control, const aclTensor* returnControl, int64_t physicalRanks, int64_t rank, int64_t qalloc,
    const aclTensor* rankPrefix, const aclTensor* expertPrefix, const aclTensor* plan,
    uint64_t* workspaceSize, aclOpExecutor** executor);

__attribute__((visibility("default")))
aclnnStatus aclnnAfdNativeFfnPiecePlan(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
    aclrtStream stream);
}  // extern "C"
