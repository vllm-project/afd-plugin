// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#pragma once

#include "afd_native_cs_pause_abi.hpp"
#include "kernel_operator.h"

namespace deep_ep::afd {

__aicore__ __forceinline__ void ObserveCsPause(__gm__ void* workspace, uint64_t generation, uint64_t core,
    AfdCsPauseStage point, __gm__ uint8_t* sq, __gm__ uint8_t* wqe, uint64_t old_head, uint64_t new_head)
{
    auto* gate = reinterpret_cast<__gm__ AfdCsPause*>(
        reinterpret_cast<__gm__ uint8_t*>(workspace) + kAfdCsPauseOffset);
    if (AscendC::ReadGmByPassDCache(&gate->magic) != kAfdCsPauseMagic ||
        AscendC::ReadGmByPassDCache(&gate->generation) != generation ||
        AscendC::ReadGmByPassDCache(&gate->core) != core ||
        AscendC::ReadGmByPassDCache(&gate->stage) != point) {
        return;
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    const auto begin = static_cast<uint64_t>(AscendC::GetSystemCycle());
    const auto wqe_header = reinterpret_cast<__gm__ uint64_t*>(wqe);
    const auto before = AscendC::ReadGmByPassDCache(wqe_header);
    AscendC::WriteGmByPassDCache(&gate->entered_cycle, begin);
    AscendC::WriteGmByPassDCache(&gate->sq_address, reinterpret_cast<uint64_t>(sq));
    AscendC::WriteGmByPassDCache(&gate->wqe_address, reinterpret_cast<uint64_t>(wqe));
    AscendC::WriteGmByPassDCache(&gate->old_head, old_head);
    AscendC::WriteGmByPassDCache(&gate->new_head, new_head);
    AscendC::WriteGmByPassDCache(&gate->header_before, before);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    AscendC::WriteGmByPassDCache(&gate->entered, static_cast<uint64_t>(point));
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    bool released = false;
    while (!(released = AscendC::ReadGmByPassDCache(&gate->release) == generation) &&
           static_cast<uint64_t>(AscendC::GetSystemCycle()) - begin < kAfdCsPauseWaitCycles) {
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    const auto end = static_cast<uint64_t>(AscendC::GetSystemCycle());
    AscendC::WriteGmByPassDCache(&gate->exited_cycle, end);
    AscendC::WriteGmByPassDCache(&gate->timed_out, static_cast<uint64_t>(!released));
    AscendC::WriteGmByPassDCache(&gate->header_after, AscendC::ReadGmByPassDCache(wqe_header));
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    AscendC::WriteGmByPassDCache(&gate->exited, static_cast<uint64_t>(point));
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}

}  // namespace deep_ep::afd
