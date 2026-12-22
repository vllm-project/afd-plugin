#pragma once
#include <cstdint>

namespace deep_gemm::mega_moe::split {
// build_sweep.sh supplies a larger limit in a separate host/device source tree.
constexpr uint32_t kCapacity = 4096;
} // namespace deep_gemm::mega_moe::split
