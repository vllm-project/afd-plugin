/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * Description: Specialize and launch MegaFFN for the CP width and Combine transport.
 * Create: 2026-12-22
 * Note: Adapted from DeepGEMM-Ascend. See mega_utils/LICENSE for the upstream MIT notice.
 * History: 2026-12-30 document AsyncMega source attribution.
 */

#pragma once

#include <deep_gemm/layout/async_mega.hpp>
#include "../jit/jit.hpp"

namespace deep_gemm {

static std::string async_mega_ffn_source(uint32_t width, bool urma, bool profile) {
    return fmt::format(R"(
#define AFD_DG_URMA_COMBINE {}
#define AFD_DG_FFN_PROFILE {}
#include <deep_gemm/async_mega_ffn.hpp>

static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::mega_moe::async_mega_ffn::async_mega_ffn_impl<{}>);
}}
)", urma ? 1 : 0, profile ? 1 : 0, width);
}

static void launch_async_mega_ffn(uint32_t width, mega_moe::layout::SymBuffer sym, int64_t* table, uint32_t layers,
                                  uint64_t step, float clamp, int32_t* receipt, uint32_t merge_limit,
                                  uint32_t interleaved, void* combine_channels, int64_t* profile) {
    const auto code = async_mega_ffn_source(width, combine_channels != nullptr, profile != nullptr);
    if (runtime->get_dry_run()) {
        jit->compile_without_load("async_mega_ffn", code);
        return;
    }
    const auto kernel = jit->compile("async_mega_ffn", code);
    const auto stream = get_current_npu_stream();
    jit->launch(kernel, {.stream = stream, .num_blocks = kNumAICores},
                sym, table, layers, step, clamp, receipt, merge_limit, interleaved, combine_channels, profile);
}

} // namespace deep_gemm
