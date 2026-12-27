// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "aclnn_afd_cam_v2_dispatch_send_graph.h"
#include "aclnnInner_afd_cam_v2_dispatch_send_graph.h"

// Frozen ABI id for the Phase 3 CAM V2 Graph Replay operators. The Python
// binding exports this symbol so a wheel can prove it carries the graph-replay
// provider (issue-domain + txn-cell + live validTokens) rather than the
// generation/numTokens eager provider.
extern "C" __attribute__((visibility("default"))) uint64_t afdCamV2GraphReplayAbiId()
{
    return 0x43414d5632475231ULL;
}

aclnnStatus aclnnAfdCamV2DispatchSendGraphGetWorkspaceSize(
    const aclTensor* x, const aclTensor* sf, const aclTensor* topkIdx, const aclTensor* topkWeights,
    const aclTensor* recvBuffer, const aclTensor* nativeWorkspace, const aclTensor* deviceContext, const aclTensor* control,
    const aclTensor* issueDomain, const aclTensor* txnCell, const aclTensor* validTokens,
    int64_t physicalRanks, int64_t rank, int64_t capacityTokens, int64_t sfTokenStride, int64_t sfHiddenStride,
    int64_t usePaSlot, int64_t modelLayer, int64_t paCommRoundTokens,
    const aclTensor* metadataSendBuffer, const aclTensor* dstBufferSlotIdx, const aclTensor* dstGsgeIdx,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    return aclnnInnerAfdCamV2DispatchSendGraphGetWorkspaceSize(
        x, sf, topkIdx, topkWeights, recvBuffer, nativeWorkspace, deviceContext, control,
        issueDomain, txnCell, validTokens, physicalRanks, rank, capacityTokens, sfTokenStride, sfHiddenStride,
        usePaSlot, modelLayer, paCommRoundTokens, metadataSendBuffer, dstBufferSlotIdx, dstGsgeIdx,
        workspaceSize, executor);
}

aclnnStatus aclnnAfdCamV2DispatchSendGraph(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    return aclnnInnerAfdCamV2DispatchSendGraph(workspace, workspaceSize, executor, stream);
}
