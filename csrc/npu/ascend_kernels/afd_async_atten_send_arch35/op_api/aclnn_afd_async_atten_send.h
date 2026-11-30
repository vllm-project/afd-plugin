/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * Description: Expose the ACLNN interface for the AFD Mega operator.
 * Create: 2026-11-20
 * Note: MIT covers this split-development code; see the repository LICENSE.
 * History: 2026-11-30 distinguish MIT adaptations and normalize English comments.
 */

#pragma once
#include "aclnn/acl_meta.h"
#ifdef __cplusplus
extern "C" {
#endif
__attribute__((visibility("default")))
aclnnStatus aclnnAfdAsyncAttenSendGetWorkspaceSize(const aclTensor *context, const aclTensor *x, const aclTensor *topk_ids, const aclTensor *topk_weights, const aclIntArray *configuration, const aclIntArray *dp_ranks, const aclFloatArray *activation_parameters, int64_t layer_index, const aclTensor *snapshot_data, const aclTensor *snapshot_scales, const aclTensor *completion, uint64_t *workspaceSize, aclOpExecutor **executor);
__attribute__((visibility("default")))
aclnnStatus aclnnAfdAsyncAttenSend(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);
#ifdef __cplusplus
}
#endif
