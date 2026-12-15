// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#pragma once

#include <cstddef>
#include <cstdint>

namespace deep_ep {
namespace afd {

constexpr int kAfdMaxReturnSources = 4;
constexpr std::size_t kAfdReturnAlignment = 128;

// Preserve the first four Done offsets. A separate 32-byte sector
// within each 128-byte block holds each additional F completion.
struct alignas(32) AfdReturnSector {
    std::uint64_t generation;
};

struct alignas(kAfdReturnAlignment) AfdReturnSource {
    AfdReturnSector sector[4];
};
static_assert(sizeof(AfdReturnSector) == 32);

// Each A has one inbound control plane. FFN ordinal f is stored in
// source[f % 4].sector[f / 4]. This preserves the first four offsets
// and the size of the control plane. Every generation starts at zero.
//
// Each F publishes the transaction generation after its local AIVs have
// completed their sends, including a zero-token contribution for a selected
// A. An A waits for the exact generation from its selected F ranks before
// reading the Native combine buffer.
//
// Selected A ranks are the same as the frozen DispatchRecv source set.
// Selected F ranks must include every peer addressed by the same A
// transaction's unchanged top-k. Generations start at one, increase strictly,
// and are not reused. The owner keeps the single receive window and its
// completion plane live until the consumer finishes.
struct AfdReturnControl {
    AfdReturnSource source[kAfdMaxReturnSources];
};

static_assert(alignof(AfdReturnControl) == kAfdReturnAlignment, "Return control alignment");
static_assert(sizeof(AfdReturnControl) == 512, "Return control ABI size");

}  // namespace afd
}  // namespace deep_ep
