/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * Description: Compile and launch the Attention Send kernel for the selected CP width.
 * Create: 2026-12-22
 * Note: Adapted from DeepGEMM-Ascend. See mega_utils/LICENSE for the upstream MIT notice.
 * History: 2026-12-30 document AsyncMega source attribution.
 */

#pragma once

#include <deep_gemm/layout/async_mega.hpp>
#include "../jit/jit.hpp"

namespace deep_gemm {

static std::string async_attn_send_source(const mega_moe::split::Geometry& shape, uint32_t width, bool bucket) {
    return fmt::format(R"(
#define AFD_DG_GEOMETRY {}, {}, {}, {}
#define AFD_DG_SEND_BUCKET {}
#include <deep_gemm/async_attn_send.hpp>

static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::mega_moe::async_attn_send::async_attn_send_impl<{}>);
}}
)", shape.hidden, shape.intermediate, shape.experts, shape.topk,
    bucket ? 1 : 0, width);
}

static void launch_async_attn_send(const mega_moe::split::Geometry& shape, uint32_t width, mega_moe::layout::SymBuffer sym, uint32_t slot, uint64_t tag, bool bucket) {
    const auto code = async_attn_send_source(shape, width, bucket);
    if (runtime->get_dry_run()) {
        jit->compile_without_load("async_attn_send", code);
        return;
    }
    const auto kernel = jit->compile("async_attn_send", code);
    const auto stream = get_current_npu_stream();
    jit->launch(kernel, {.stream = stream, .num_blocks = kNumAIVs}, sym, slot, tag);
}

} // namespace deep_gemm
