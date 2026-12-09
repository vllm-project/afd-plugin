// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "kernel_operator.h"
#include "afd_native_ffn_queue_audit_tiling.h"
#include <deep_ep/comm/handle.hpp>
#include <deep_ep/layout/common/context.hpp>

extern "C" __global__ __aicore__ void afd_native_ffn_queue_audit(
    GM_ADDR deviceContext, GM_ADDR report, GM_ADDR workspace, GM_ADDR tiling)
{
    using namespace deep_ep;
    using namespace AfdNativeFfnQueueAuditConfig;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(AfdNativeFfnQueueAuditTilingData);
    GET_TILING_DATA_WITH_STRUCT(AfdNativeFfnQueueAuditTilingData, args, tiling);
    (void)args;
    (void)workspace;
    static_assert(sizeof(layout::DeviceContext) == kContextBytes, "Native context extent changed");
    AscendC::InitSocState();
    const auto lane = AscendC::GetBlockIdx();
    auto* context = reinterpret_cast<__gm__ layout::DeviceContext*>(deviceContext);
    auto* output = reinterpret_cast<__gm__ uint64_t*>(report) + lane * kReportWords;
    __ubuf__ handle::HcommJettyInfo* info = 0;
    handle::HcommJetty jetty(info, nullptr, context->scaleup_jetties, static_cast<int>(lane),
                            layout::DeviceContext::get_error_status(*context));
    AscendC::WriteGmByPassDCache(output + 0, context->scaleup_jetties[lane]);
    AscendC::WriteGmByPassDCache(output + 1, info->sq_base_addr);
    AscendC::WriteGmByPassDCache(output + 2, info->sq_head_addr);
    AscendC::WriteGmByPassDCache(output + 3, info->completion_tail_addr);
    AscendC::WriteGmByPassDCache(output + 4, info->sq_doorbell_addr);
    AscendC::WriteGmByPassDCache(output + 5, info->cq_base_addr);
    AscendC::WriteGmByPassDCache(output + 6, info->cq_tail_addr);
    AscendC::WriteGmByPassDCache(output + 7, info->cq_doorbell_addr);
    AscendC::WriteGmByPassDCache(output + 8, info->packed_head);
    AscendC::WriteGmByPassDCache(output + 9, static_cast<uint64_t>(jetty.get_current_cq_tail()));
    AscendC::WriteGmByPassDCache(output + 10, static_cast<uint64_t>(info->num_wqebb_bytes));
    AscendC::WriteGmByPassDCache(output + 11, static_cast<uint64_t>(info->num_cqe_bytes));
    AscendC::WriteGmByPassDCache(output + 12, static_cast<uint64_t>(info->cq_depth));
    if (info->num_wqebb_bytes == handle::kNumWQEBBBytes && info->sq_base_addr != 0 &&
        info->sq_base_addr % handle::kNumWQEBBBytes == 0 && info->cq_base_addr != 0 &&
        info->num_cqe_bytes > 0 && info->cq_depth > 0) {
        const auto head = static_cast<uint32_t>(info->packed_head);
        const auto next = info->sq_base_addr + static_cast<uint64_t>(head & (handle::kSQDepth - 1)) * info->num_wqebb_bytes;
        auto* nextWqe = reinterpret_cast<__gm__ uint64_t*>(next);
        #pragma unroll
        for (int word = 0; word < 8; ++word) {
            AscendC::WriteGmByPassDCache(output + 13 + word, AscendC::ReadGmByPassDCache(nextWqe + word));
        }
    } else {
        for (int word = 0; word < 8; ++word) {
            AscendC::WriteGmByPassDCache(output + 13 + word, uint64_t{0});
        }
    }
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
