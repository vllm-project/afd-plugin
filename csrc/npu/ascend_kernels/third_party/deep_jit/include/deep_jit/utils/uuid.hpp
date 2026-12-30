/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * Description: Format unique identifiers with the fmt library bundled with Torch.
 * Create: 2026-12-22
 * Note: Adapted from DeepJIT. See third_party/deep_jit/LICENSE for the upstream MIT notice.
 * History: 2026-12-30 document AsyncMega source attribution.
 */

#pragma once

#include <chrono>
// ### PATCH START: use Torch's bundled fmt on GCC 12
#include <fmt/format.h>
// ### PATCH END: use Torch's bundled fmt on GCC 12
#include <random>
#include <string>
#include <thread>
#include <unistd.h>

namespace deep_jit {

// Process-unique id: pid + three random words. The generator is thread_local
// and seeded per thread so concurrent callers never collide.
inline std::string get_uuid() {
    thread_local std::mt19937 generator([]() {
        std::random_device rd;
        return static_cast<std::mt19937::result_type>(rd()) ^
            static_cast<std::mt19937::result_type>(std::chrono::steady_clock::now().time_since_epoch().count()) ^
            static_cast<std::mt19937::result_type>(std::hash<std::thread::id>{}(std::this_thread::get_id()));
    }());
    thread_local std::uniform_int_distribution<uint32_t> distribution;
// ### PATCH START: use Torch's bundled fmt on GCC 12
    return fmt::format("{}-{:08x}-{:08x}-{:08x}", ::getpid(), distribution(generator), distribution(generator), distribution(generator));
// ### PATCH END: use Torch's bundled fmt on GCC 12
}

}  // namespace deep_jit
