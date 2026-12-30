/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * Description: Compile and launch Attention Recv with the selected shared expert weights.
 * Create: 2026-12-22
 * Note: Adapted from DeepGEMM-Ascend. See mega_utils/LICENSE for the upstream MIT notice.
 * History: 2026-12-30 document AsyncMega source attribution.
 */

#pragma once

#include <deep_gemm/layout/async_mega.hpp>
#include "../jit/jit.hpp"

namespace deep_gemm {

static std::string async_attn_recv_source(const mega_moe::split::Geometry& shape, uint32_t width, bool early_reduce) {
    return fmt::format(R"(
#define AFD_DG_GEOMETRY {}, {}, {}, {}
#define AFD_DG_EARLY_REDUCE {}
#include <deep_gemm/async_attn_recv.hpp>

static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::mega_moe::async_attn_recv::async_attn_recv_impl<{}>);
}}
)", shape.hidden, shape.intermediate, shape.experts, shape.topk,
    early_reduce ? 1 : 0, width);
}

static void launch_async_attn_recv(const mega_moe::split::Geometry& shape, uint32_t width, mega_moe::layout::SymBuffer sym, uint32_t slot, uint64_t tag, mega_moe::layout::Weights weights, float clamp, void* output, bool early_reduce) {
    const auto code = async_attn_recv_source(shape, width, early_reduce);
    if (runtime->get_dry_run()) {
        jit->compile_without_load("async_attn_recv", code);
        return;
    }
    const auto kernel = jit->compile("async_attn_recv", code);
    const auto stream = get_current_npu_stream();
    jit->launch(kernel, {.stream = stream, .num_blocks = kNumAICores}, sym, slot, tag, weights, clamp, output);
}

} // namespace deep_gemm
