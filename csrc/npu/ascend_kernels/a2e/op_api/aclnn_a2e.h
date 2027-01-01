/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ACLNN_A2E_H_
#define ACLNN_A2E_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

// Legacy BF16 entry point (12 inputs, 5 outputs). Keep its symbol and
// parameter list unchanged so an older extension cannot call a newer
// operator library through a mismatched prototype.
__attribute__((visibility("default")))
aclnnStatus aclnnA2eGetWorkspaceSize(
    const aclTensor *x, const aclTensor *expertIds, const aclTensor *scales,
    int64_t batchSize, int64_t hiddenSize, int64_t topk,
    int64_t expertRankSize, int64_t attentionRankSize, int64_t rank,
    char *groupEp, int64_t aivNum, int64_t computeGate,
    const aclTensor *expandXOut, const aclTensor *simulateExpertIdsOut,
    const aclTensor *simulateExpertScalesOut, const aclTensor *attenBatchSize,
    const aclTensor *xActiveMaskOut,
    uint64_t *workspaceSize, aclOpExecutor **executor);

// MXFP8 entry point (14 inputs, 6 outputs). New symbol so a mixed install
// (new extension + old operator library) fails at lookup instead of calling
// the legacy symbol with the wrong prototype.
__attribute__((visibility("default")))
aclnnStatus aclnnA2eMxfp8GetWorkspaceSize(
    const aclTensor *x, const aclTensor *expertIds, const aclTensor *scales,
    const aclTensor *xScale, int64_t batchSize, int64_t hiddenSize, int64_t topk,
    int64_t expertRankSize, int64_t attentionRankSize, int64_t rank,
    char *groupEp, int64_t aivNum, int64_t computeGate, int64_t quantMode,
    const aclTensor *expandXOut, const aclTensor *simulateExpertIdsOut,
    const aclTensor *simulateExpertScalesOut, const aclTensor *attenBatchSize,
    const aclTensor *xActiveMaskOut, const aclTensor *xScaleOut,
    uint64_t *workspaceSize, aclOpExecutor **executor);

__attribute__((visibility("default")))
aclnnStatus aclnnA2e(void *workspace, uint64_t workspaceSize,
                    aclOpExecutor *executor, aclrtStream stream);

__attribute__((visibility("default")))
aclnnStatus aclnnA2eMxfp8(void *workspace, uint64_t workspaceSize,
                         aclOpExecutor *executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
