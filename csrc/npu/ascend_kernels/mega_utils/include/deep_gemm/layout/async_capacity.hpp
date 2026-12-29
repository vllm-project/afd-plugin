#pragma once
#include <cstdint>

namespace deep_gemm::mega_moe::split {
// build_sweep.sh supplies a larger limit in a separate host/device source tree.
constexpr uint32_t kCapacity = 4096;
// Zero selects fixed-count standalone launches. VA035 builds set the exact
// token ceiling separately from the rounded physical row capacity per slot.
constexpr uint32_t kMaxMbt = 0;
static_assert(kMaxMbt <= 2 * kCapacity);
constexpr bool kReturnOnIdle = kMaxMbt != 0;
} // namespace deep_gemm::mega_moe::split
