// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "aclnn_cam_afd_ffn_reference_scheduler_v2.h"
#include "aclnnInner_cam_afd_ffn_reference_scheduler_v2.h"

aclnnStatus aclnnCamAfdFfnReferenceSchedulerV2GetWorkspaceSize(
    const aclTensor* pa_workspace, const aclTensor* da_workspace, const aclTensor* poll, int64_t physical_ranks, int64_t pa_mask, int64_t da_mask, int64_t model_layers, int64_t da_capacity, const aclTensor* departures, const aclTensor* pick,
    uint64_t* workspace_size, aclOpExecutor** executor)
{
    return aclnnInnerCamAfdFfnReferenceSchedulerV2GetWorkspaceSize(pa_workspace, da_workspace, poll, physical_ranks, pa_mask, da_mask, model_layers, da_capacity, departures, pick, workspace_size, executor);
}

aclnnStatus aclnnCamAfdFfnReferenceSchedulerV2(
    void* workspace, uint64_t workspace_size, aclOpExecutor* executor, aclrtStream stream)
{
    return aclnnInnerCamAfdFfnReferenceSchedulerV2(workspace, workspace_size, executor, stream);
}
