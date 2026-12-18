// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#pragma once

#include <cstddef>
#include <cstdint>
#include "afd_native_capacity.h"

namespace deep_ep {
namespace afd {

constexpr uint64_t kAfdPaDeviceRoundMode = 0x5041524f554e4432ULL;
constexpr int kAfdPaDeviceSignalSlots = 2;
constexpr int kAfdPaDeviceMaxF = 4;
// Keep the legacy per-F Done (512 B) and local Credit (128 B) ABI intact.
constexpr std::size_t kAfdPaDeviceRoundLedgerOffset = 640;

struct alignas(32) AfdPaDeviceRoundSector {
    uint64_t done;
    uint64_t consumed;
};

// Same F-to-sector assignment as AfdReturnSource, including the old
// four-F offsets at sector zero. Every F has distinct Done and Consumed.
struct alignas(128) AfdPaDeviceRoundSignal {
    AfdPaDeviceRoundSector sector[4];
};
static_assert(sizeof(AfdPaDeviceRoundSector) == 32);
static_assert(kAfdPaDeviceMaxF * 4 >= AfdNativeCapacity::kMaxFfnRanks);

struct alignas(128) AfdPaDeviceRoundLedger {
    uint64_t mode;
    uint64_t last_microbatch;
    uint64_t retired_microbatch;
    uint64_t sent_microbatch;
    // F-local Scheduler state. Keep the continuation sources from round zero.
    uint64_t f_microbatch;
    uint64_t f_next_sources;
    uint64_t f_total_tokens[AfdNativeCapacity::kMaxSourceSlots];
    uint64_t admission;
    uint64_t a_microbatch_tokens;
    uint64_t a_topk_addr;
    uint64_t a_round_tokens;
    uint64_t f_round_tokens;
    AfdPaDeviceRoundSignal signals[kAfdPaDeviceSignalSlots][kAfdPaDeviceMaxF];
};

constexpr std::size_t kAfdPaDeviceReturnControlBytes =
    kAfdPaDeviceRoundLedgerOffset + sizeof(AfdPaDeviceRoundLedger);

static_assert(sizeof(AfdPaDeviceRoundSignal) == 128, "PA per-F signal ABI");
static_assert(offsetof(AfdPaDeviceRoundLedger, a_round_tokens) == 200, "A round quantum offset");
static_assert(offsetof(AfdPaDeviceRoundLedger, f_round_tokens) == 208, "F round quantum offset");
static_assert(offsetof(AfdPaDeviceRoundLedger, signals) == 256, "PA signal offset");
static_assert(sizeof(AfdPaDeviceRoundLedger) == 1280, "PA round ledger ABI");

}  // namespace afd
}  // namespace deep_ep
