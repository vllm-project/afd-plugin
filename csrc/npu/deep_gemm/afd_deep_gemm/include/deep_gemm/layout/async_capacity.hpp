#pragma once
#include <cstdint>

namespace deep_gemm::mega_moe::split {
// build_sweep.sh supplies a larger limit in a separate host/device source tree.
constexpr uint32_t kCapacity = 4096;
// Fixed-count standalone launches must claim a real ticket or observe close.
// The continuous VA035 worker can replace an idle launch on the same stream.
constexpr bool kReturnOnIdle = false;
} // namespace deep_gemm::mega_moe::split
