#pragma once

#include "async_common.hpp"
#include "../jit_kernels/async_attn_send.hpp"

namespace deep_gemm::mega_moe::async_attn_send {

static void send(split::Endpoint& ep, uint32_t slot, uint64_t tag) {
    if (tag != 0)
        ep.check_ticket(slot, tag);
    else
        DJ_HOST_ASSERT(ep.rank < split::kAttention && slot == 0);
    launch_async_attn_send(ep.width, ep.address(), slot, tag);
}

} // namespace deep_gemm::mega_moe::async_attn_send
