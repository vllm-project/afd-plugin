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

static std::string async_mega_ffn_source(const mega_moe::split::Geometry& shape, uint32_t width, bool dispatch, bool combine, bool profile,
                                          bool mesh_urma, bool mesh_write, bool early_reduce) {
    DJ_HOST_ASSERT(!mesh_write || combine);
    DJ_HOST_ASSERT(!mesh_urma || dispatch);
    return fmt::format(R"(
#define AFD_DG_GEOMETRY {}, {}, {}, {}
#define AFD_DG_EARLY_REDUCE {}
#define AFD_DG_URMA_DISPATCH {}
#define AFD_DG_URMA_COMBINE {}
#define AFD_DG_URMA_MESH {}
#define AFD_DG_URMA_MESH_WRITE {}
#define AFD_DG_FFN_PROFILE {}
#include <deep_gemm/async_mega_ffn.hpp>

static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::mega_moe::async_mega_ffn::async_mega_ffn_impl<{}>);
}}
)", shape.hidden, shape.intermediate, shape.experts, shape.topk,
    early_reduce ? 1 : 0, dispatch ? 1 : 0, combine ? 1 : 0, mesh_urma ? 1 : 0, mesh_write ? 1 : 0, profile ? 1 : 0, width);
}

static void launch_async_mega_ffn(const mega_moe::split::Geometry& shape, uint32_t width, mega_moe::layout::SymBuffer sym, int64_t* table, uint32_t layers,
                                  uint64_t step, float clamp, int32_t* receipt, uint32_t merge_limit,
                                  uint32_t interleaved, void* channels, void* p1_channels, void* routes,
                                  void* write_routes, uint32_t mesh_aivs, uint32_t p1_aivs,
                                  uint32_t p1_readers, uint32_t mesh_writers, bool dispatch, bool combine,
                                  bool early_reduce, int64_t* profile) {
    DJ_HOST_ASSERT((channels != nullptr) == ((dispatch && mesh_aivs < kNumAICores) || combine));
    DJ_HOST_ASSERT((p1_channels != nullptr) == (p1_aivs + p1_readers != 0));
    DJ_HOST_ASSERT((write_routes != nullptr) == (mesh_writers != 0));
    DJ_HOST_ASSERT((!p1_readers || dispatch) && (!(mesh_writers || p1_aivs) || combine));
    DJ_HOST_ASSERT(mesh_aivs + p1_readers <= kNumAICores && mesh_writers + p1_aivs <= kNumAICores);
    DJ_HOST_ASSERT(!mesh_aivs || routes);
    const auto code = async_mega_ffn_source(shape, width, dispatch, combine, profile != nullptr,
                                            dispatch && mesh_aivs > 0, mesh_writers > 0, early_reduce);
    if (runtime->get_dry_run()) {
        jit->compile_without_load("async_mega_ffn", code);
        return;
    }
    const auto kernel = jit->compile("async_mega_ffn", code);
    const auto stream = get_current_npu_stream();
    jit->launch(kernel, {.stream = stream, .num_blocks = kNumAICores},
                sym, table, layers, step, clamp, receipt, merge_limit, interleaved, channels, p1_channels, routes,
                write_routes, mesh_aivs, p1_aivs, p1_readers, mesh_writers, profile);
}

} // namespace deep_gemm
