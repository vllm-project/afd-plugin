// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#include <cassert>
#include <cstdint>

#include "a2e/op_kernel/a2e_packet.h"

int main() {
    using namespace Moe;
    constexpr uint64_t kIpcDataOffset = 1024ULL * 1024;
    constexpr uint64_t kRankOffset = 1024;
    constexpr uint64_t kRankSize = 8;
    constexpr uint64_t kWindow64MiB = 64ULL * 1024 * 1024;
    constexpr uint64_t kHidden = 4096;
    constexpr uint64_t kTopk = 6;

    // 4A4F, H=4096, K=6: 8063 rows per sender fit both directions in 64 MiB.
    constexpr uint64_t kBatchBelow = 8063;
    assert(A2EMxfp8WindowBytes(
                      kBatchBelow, kHidden, kTopk, kRankSize, kIpcDataOffset, kRankOffset) == 35500896ULL);
    assert(A2EReturnWindowBytes(
                      kBatchBelow, kHidden, kRankSize, kIpcDataOffset, kRankOffset) == 67107840ULL);
    assert(A2EMxfp8WindowBytes(
                      kBatchBelow, kHidden, kTopk, kRankSize, kIpcDataOffset, kRankOffset) <= kWindow64MiB);
    assert(A2EReturnWindowBytes(
                      kBatchBelow, kHidden, kRankSize, kIpcDataOffset, kRankOffset) <= kWindow64MiB);

    // 8064 rows: the forward packet still fits, but the larger E2A BF16 return
    // crosses the 64 MiB window and must be rejected before the round trip.
    constexpr uint64_t kBatchAtLimit = 8064;
    assert(A2EMxfp8WindowBytes(
                      kBatchAtLimit, kHidden, kTopk, kRankSize, kIpcDataOffset, kRankOffset) == 35505184ULL);
    assert(A2EReturnWindowBytes(
                      kBatchAtLimit, kHidden, kRankSize, kIpcDataOffset, kRankOffset) == 67116032ULL);
    assert(A2EMxfp8WindowBytes(
                      kBatchAtLimit, kHidden, kTopk, kRankSize, kIpcDataOffset, kRankOffset) <= kWindow64MiB);
    assert(A2EReturnWindowBytes(
                      kBatchAtLimit, kHidden, kRankSize, kIpcDataOffset, kRankOffset) > kWindow64MiB);

    // 8128 rows: the same forward-fits / return-does-not split.
    constexpr uint64_t kBatchAbove = 8128;
    assert(A2EMxfp8WindowBytes(
                      kBatchAbove, kHidden, kTopk, kRankSize, kIpcDataOffset, kRankOffset) == 35778592ULL);
    assert(A2EReturnWindowBytes(
                      kBatchAbove, kHidden, kRankSize, kIpcDataOffset, kRankOffset) == 67640320ULL);
    assert(A2EMxfp8WindowBytes(
               kBatchAbove, kHidden, kTopk, kRankSize, kIpcDataOffset, kRankOffset) <= kWindow64MiB);
    assert(A2EReturnWindowBytes(
               kBatchAbove, kHidden, kRankSize, kIpcDataOffset, kRankOffset) > kWindow64MiB);

    return 0;
}
