/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * Description: Validate Attention receive tickets and output tensors.
 * Create: 2026-12-22
 * Note: Adapted from DeepGEMM-Ascend. See mega_utils/LICENSE for the upstream MIT notice.
 * History: 2026-12-30 document AsyncMega source attribution.
 */

#pragma once

#include "async_common.hpp"
#include "../jit_kernels/async_attn_recv.hpp"

namespace deep_gemm::mega_moe::async_attn_recv {

static void recv(split::Endpoint& ep, uint32_t slot, uint64_t tag, const torch::Tensor& y) {
    ep.check_ticket(slot, tag);
    DJ_HOST_ASSERT(y.device() == ep.handle.buffer.device() && y.is_contiguous());
    DJ_HOST_ASSERT(y.scalar_type() == torch::kBFloat16 && y.dim() == 2);
    DJ_HOST_ASSERT(y.size(0) == split::rows(tag) && y.size(1) == ep.shape.hidden);
    const auto weights = ep.weights(ep.layers[split::layer(tag)]);
    launch_async_attn_recv(ep.shape, ep.width, ep.address(), slot, tag, weights, ep.clamp, y.data_ptr(), ep.early_reduce);
}

} // namespace deep_gemm::mega_moe::async_attn_recv
