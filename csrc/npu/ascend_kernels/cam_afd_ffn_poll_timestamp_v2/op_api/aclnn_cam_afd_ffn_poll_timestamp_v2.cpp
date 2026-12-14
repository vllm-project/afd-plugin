// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "aclnn_cam_afd_ffn_poll_timestamp_v2.h"
#include "aclnnInner_cam_afd_ffn_poll_timestamp_v2.h"

aclnnStatus aclnnCamAfdFfnPollTimestampV2GetWorkspaceSize(
    const aclTensor* pa_control, const aclTensor* pa_workspace, const aclTensor* da_control, const aclTensor* da_workspace, const aclTensor* timestamps, int64_t physical_ranks, int64_t pa_mask, int64_t da_mask, int64_t model_layers, const aclTensor* poll,
    uint64_t* workspace_size, aclOpExecutor** executor)
{
    return aclnnInnerCamAfdFfnPollTimestampV2GetWorkspaceSize(pa_control, pa_workspace, da_control, da_workspace, timestamps, physical_ranks, pa_mask, da_mask, model_layers, poll, workspace_size, executor);
}

aclnnStatus aclnnCamAfdFfnPollTimestampV2(
    void* workspace, uint64_t workspace_size, aclOpExecutor* executor, aclrtStream stream)
{
    return aclnnInnerCamAfdFfnPollTimestampV2(workspace, workspace_size, executor, stream);
}
