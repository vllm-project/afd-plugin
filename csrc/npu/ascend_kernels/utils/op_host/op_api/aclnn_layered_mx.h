// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the AFD plugin project
#ifndef AFD_LAYERED_MX_OP_API_H
#define AFD_LAYERED_MX_OP_API_H

#include "aclnn/aclnn_base.h"

extern "C" {
__attribute__((visibility("default"))) aclnnStatus aclnnAfdMxGmmGetWorkspaceSize(
    const aclTensorList *x, const aclTensorList *weight, const aclTensorList *bias,
    const aclTensorList *weightScale, const aclTensor *xScale, const aclTensor *layerIndex,
    const aclTensor *groupList, int64_t splitItem, int64_t groupListType, bool transposeWeight,
    const aclTensorList *y, uint64_t *workspaceSize, aclOpExecutor **executor);
__attribute__((visibility("default"))) aclnnStatus aclnnAfdMxGmm(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);
__attribute__((visibility("default"))) aclnnStatus aclnnAfdMxGmmSwigluGetWorkspaceSize(
    const aclTensor *x, const aclTensorList *weight, const aclTensorList *weightScale,
    const aclTensor *xScale, const aclTensor *groupList, const aclTensor *layerIndex,
    int64_t dequantMode, int64_t quantMode, int64_t groupListType, bool transposeWeight,
    const aclIntArray *tuningConfig, aclTensor *y, aclTensor *yScale,
    uint64_t *workspaceSize, aclOpExecutor **executor);
__attribute__((visibility("default"))) aclnnStatus aclnnAfdMxGmmSwiglu(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);
}
#endif
