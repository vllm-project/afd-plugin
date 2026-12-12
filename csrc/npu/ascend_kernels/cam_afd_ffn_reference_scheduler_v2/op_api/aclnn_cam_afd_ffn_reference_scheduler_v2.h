// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#pragma once
#include "aclnn/acl_meta.h"

extern "C" {
__attribute__((visibility("default")))
aclnnStatus aclnnCamAfdFfnReferenceSchedulerV2GetWorkspaceSize(
    const aclTensor* pa_workspace, const aclTensor* da_workspace, const aclTensor* poll, int64_t physical_ranks, int64_t pa_mask, int64_t da_mask, int64_t model_layers, int64_t da_capacity, const aclTensor* departures, const aclTensor* pick,
    uint64_t* workspace_size, aclOpExecutor** executor);
__attribute__((visibility("default")))
aclnnStatus aclnnCamAfdFfnReferenceSchedulerV2(
    void* workspace, uint64_t workspace_size, aclOpExecutor* executor, aclrtStream stream);
}
