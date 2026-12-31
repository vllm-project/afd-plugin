/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * Description: Define the CAM communication argument layout.
 * Create: 2026-01-05
 * Note: The structure layout must match the CANN toolkit communication ABI.
 * History: 2026-01-05 create comm args header file
 */

#ifndef AFD_ASYNC_COMM_ARGS_H
#define AFD_ASYNC_COMM_ARGS_H
#include <cstdint>

#define FORCE_INLINE_AICORE __attribute__((always_inline)) inline __aicore__
#include "kernel_operator.h"

namespace Cam {
constexpr int CAM_MAX_RANK_SIZE = 384; // Maximum number of NPU cards supported by the communication library

constexpr uint64_t NOTIFY_DISPATCH_BUFF_OFFSET = 204UL * 1024UL * 1024UL;
constexpr int64_t IPC_BUFF_MAX_SIZE = 100 * 1024 * 1024;
constexpr int64_t IPC_DATA_OFFSET = 2 * 1024 * 1024; // First 2MB as flag, then 100MB as data storage
constexpr int64_t PING_PONG_SIZE = 2;
constexpr int64_t UB_SINGLE_DMA_SIZE_MAX = 190 * 1024;
constexpr int64_t SMALL_DATA_SIZE = 1 * 1024 * 1024;
constexpr int64_t UB_SINGLE_PING_PONG_ADD_SIZE_MAX = UB_SINGLE_DMA_SIZE_MAX / 2;
constexpr int UB_ALIGN_SIZE = 32;
constexpr int64_t MAGIC_ALIGN_COUNT = UB_ALIGN_SIZE / sizeof(int32_t);

constexpr uint8_t COMM_NUM = 2; // Size of communication domain
constexpr uint8_t COMM_EP_IDX = 0;
constexpr uint8_t COMM_TP_IDX = 1;

constexpr int DFX_COUNT = 50;
constexpr int64_t WAIT_SUCCESS = 112233445566;
constexpr int64_t IPC_CHUNK_FLAG = 0; // Start offset for send recv, chunk flag region
constexpr int64_t MAX_WAIT_ROUND_UNIT =
    10 * 1000 * 1000; // Threshold for waiting to get Flag under normal conditions within the same SIO

constexpr static int32_t UB_HEAD_OFFSET = 96;
constexpr static int32_t UB_MID_OFFSET = UB_HEAD_OFFSET + UB_SINGLE_PING_PONG_ADD_SIZE_MAX + UB_ALIGN_SIZE;
constexpr static int64_t UB_FLAG_SIZE = 2 * 1024;
constexpr static int64_t MAX_CORE_NUM = 48;
constexpr static uint64_t STATE_WIN_OFFSET = 900 * 1024;
constexpr static int64_t COMPARE_ALIGN_SIZE = 256;

constexpr static int64_t UB_SINGLE_TOTAL_SIZE_MAX = 192 * 1024;

// Only poll after a failed receive scan. Reuse its UB buffer and fetch just
// the host-written word by DMA so a cached scalar load cannot hide a stop.
__aicore__ inline bool PushReceiveCancelled(GM_ADDR cancel, AscendC::LocalTensor<uint32_t> scratch)
{
    if (cancel == nullptr) {
        return false;
    }
    AscendC::GlobalTensor<uint32_t> word;
    word.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(cancel));
    AscendC::DataCopyPad(scratch, word, {1U, sizeof(uint32_t), 0U, 0U, 0U}, {false, 0U, 0U, 0U});
    auto read = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_S);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(read);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(read);
    bool cancelled = scratch.GetValue(0) != 0;
    auto reuse = GetTPipePtr()->FetchEventID(AscendC::HardEvent::S_MTE2);
    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(reuse);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(reuse);
    return cancelled;
}

// A per-launch, local workspace word. Only AIV0 samples cancellation; no
// core may leave a transaction while another is still headed for SyncAll.
// Each subsequent use follows a full-core rendezvous in the caller.
__aicore__ inline uint32_t BroadcastPushDecision(
    GM_ADDR workspace, AscendC::LocalTensor<uint32_t> scratch, uint32_t leaderValue)
{
    using namespace AscendC;
    GlobalTensor<uint32_t> slot;
    slot.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(workspace));
    if (GetBlockIdx() == 0) {
        scratch.SetValue(0, leaderValue);
        auto store = GetTPipePtr()->FetchEventID(HardEvent::S_MTE3);
        SetFlag<HardEvent::S_MTE3>(store);
        WaitFlag<HardEvent::S_MTE3>(store);
        DataCopyPad(slot, scratch, {1U, sizeof(uint32_t), 0U, 0U, 0U});
        PipeBarrier<PIPE_ALL>();
    }
    SyncAll<true>();
    DataCopyPad(scratch, slot, {1U, sizeof(uint32_t), 0U, 0U, 0U}, {false, 0U, 0U, 0U});
    PipeBarrier<PIPE_ALL>();
    return scratch.GetValue(0);
}

__aicore__ inline bool PushSendCancelled(
    GM_ADDR cancel, GM_ADDR workspace, AscendC::LocalTensor<uint32_t> scratch)
{
    if (cancel == nullptr) {
        return false;
    }
    const bool stop = AscendC::GetBlockIdx() == 0 && PushReceiveCancelled(cancel, scratch);
    return BroadcastPushDecision(workspace, scratch, stop) != 0;
}

enum Op : int {
    COPYONLY = -1,
    ADD = 0,
    MUL = 1,
    MAX = 2,
    MIN = 3
};

struct CommArgs {
    int rank = 0; // attr rank_id, global rank
    int localRank = -1;
    int rankSize = 0;       // global rank size
    int localRankSize = -1; // This parameter refers to the number of cards interconnected in fullmesh
    uint32_t extraFlag = 0; // 32 bit map, the specific meaning of each bit is above in this file
    int testFlag = 0;
    GM_ADDR peerMems[CAM_MAX_RANK_SIZE] = {}; // Buffer obtained from initialization
    /**
     * @param sendCountMatrix One-dimensional array with a size of rankSize*rankSize
     * eg: The value of sendCountMatrix[1] corresponds to the [0][1] of the two-dimensional array, indicating the number
     * of data that card 0 needs to send to card 1
     */
    int64_t sendCountMatrix[CAM_MAX_RANK_SIZE * CAM_MAX_RANK_SIZE] = {}; // for all2allvc
    int64_t sendCounts[CAM_MAX_RANK_SIZE] = {};                          // for all2allv
    int64_t sdispls[CAM_MAX_RANK_SIZE] = {};                             // for all2allv
    int64_t recvCounts[CAM_MAX_RANK_SIZE] = {};                          // for all2allv
    int64_t rdispls[CAM_MAX_RANK_SIZE] = {};                             // for all2allv
    int64_t batchSize;
    int64_t hiddenSize;
    int64_t topk;
    int64_t expertNumPerRank;
    int64_t dfx[DFX_COUNT] = {};
};
} // namespace Cam
#endif // AFD_ASYNC_COMM_ARGS_H
