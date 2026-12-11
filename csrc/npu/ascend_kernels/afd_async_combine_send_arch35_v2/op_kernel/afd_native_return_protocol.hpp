// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#pragma once

#include <cstddef>
#include <cstdint>

namespace deep_ep {
namespace afd {

constexpr int kAfdMaxReturnSources = 4;
constexpr std::size_t kAfdReturnAlignment = 128;

struct alignas(kAfdReturnAlignment) AfdReturnSource {
    std::uint64_t generation;
};

// One inbound return control plane per A. Sources are indexed by the
// physical F rank minus the lower-half A rank count. The owner reserves
// the same aligned offset in the symmetric UB_MEM arena on every rank
// and initializes every generation to zero.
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
