// DeepGEMM-Ascend fd5d22d, see LICENSE.

/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * Description: Register the AsyncMega operators, runtime controls and JIT bindings.
 * Create: 2026-12-22
 * Note: Adapted from DeepGEMM-Ascend. See SOURCE_NOTES.md for the upstream MIT notice.
 * History: 2026-12-30 document AsyncMega source attribution.
 */

// ### PATCH START: standalone MegaMoE extension and compile-only entry
#include <hccl/hccl.h>
#include <pybind11/pybind11.h>
#include <torch/python.h>
#include <deep_jit/python_api.hpp>
#include "apis/runtime.hpp"
#include "apis/async_mega.hpp"

aclrtStream deep_gemm::get_current_npu_stream() {
    return c10_npu::getCurrentNPUStream();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    deep_gemm::config::register_apis(m);
    m.attr("_mega_moe_block_n") = deep_gemm::mega_moe::layout::BLOCK_N;
    deep_gemm::mega_moe::split::register_apis(m);
    deep_jit::register_python_api(m, deep_gemm::jit);
}
// ### PATCH END: standalone MegaMoE extension and compile-only entry
