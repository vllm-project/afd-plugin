// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#pragma once

#include "afd_native_capacity.h"
#include <cstddef>
#include <cstdint>

namespace deep_ep {
namespace afd {

constexpr int kAfdMinPhysicalRanks = 4;
constexpr int kAfdMaxPhysicalRanks = AfdNativeCapacity::kMaxMembers;
constexpr int kAfdMaxSources = AfdNativeCapacity::kMaxSourceSlots;
constexpr int kLegacySources = 4;
constexpr int kAfdMaxExpertsPerRank = 512;
constexpr int kAfdPeerTableOffset = 64;
// A slot after both queue and peer tables selects direct UB_MEM on a
// single-host mesh. The zero-initialized Layer 1 context retains CTP.
constexpr int kAfdTransportIndex = kAfdPeerTableOffset + kAfdMaxPhysicalRanks;
constexpr std::uint64_t kAfdMeshTransport = 1;
constexpr std::size_t kAfdControlAlignment = 128;

struct alignas(kAfdControlAlignment) AfdDispatchTokenCount {
    std::uint32_t value;
};

struct alignas(kAfdControlAlignment) AfdDispatchExpertCounts {
    std::uint32_t value[kAfdMaxExpertsPerRank];
};

struct alignas(kAfdControlAlignment) AfdDispatchReady {
    std::uint64_t generation;
    std::uint64_t model_layer;
    std::uint64_t pa_base_generation;
    std::uint64_t pa_round_index;
    std::uint64_t pa_microbatch_tokens;
    std::uint64_t pa_round_tokens;
};

struct AfdDispatchSource {
    AfdDispatchTokenCount token_count;
    AfdDispatchExpertCounts expert_counts;
    AfdDispatchReady ready;
};

// One inbound control plane per F, indexed by the physical lower-half A rank.
// The owner reserves it at the same aligned byte offset from the Native
// workspace barrier anchor on every rank. The complete plane must be inside
// the UB_MEM mapping for each A->F peer. The payload window remains Native's
// registered receive buffer indexed by physical sender rank.
//
// Initialize ready.generation to zero. The owner permits only one in-flight
// dispatch per A workspace and keeps its counts and payload live until the
// consuming F ranks release them. Generations increase strictly from one
// without wrapping. F waits for the exact 64-bit generations of its selected
// sources using a cache-bypass load, then orders reads of counts and payload
// after the successful observation. A valid arrival can have zero tokens.
// The expected-A mask is receiver-local. Native local histogram scratch
// starts zeroed and belongs exclusively to this DS launch until it retires.
//
// DeviceContext.scaleup_jetties[0..63] holds the actual AIV queues. A sender
// loads each upper-half F peer's metadata at kAfdPeerTableOffset plus the
// Native physical nonself index (peer if peer < self, else peer - 1).
// The table retains same-role holes, which DS never reads. The owner binds
// each peer descriptor and the UB_MEM mapping to the intended physical F.
struct AfdDispatchControl {
    AfdDispatchSource source[kAfdMaxSources];
};

static_assert(sizeof(AfdDispatchControl) == AfdNativeCapacity::kControlPlaneBytes);
static_assert(sizeof(AfdDispatchReady) == kAfdControlAlignment, "Ready ABI size");
static_assert(offsetof(AfdDispatchReady, generation) == 0, "Ready generation ABI offset");
static_assert(offsetof(AfdDispatchReady, pa_round_tokens) == 40, "Ready round quantum offset");
static_assert(alignof(AfdDispatchControl) == kAfdControlAlignment, "Control plane alignment");
static_assert(offsetof(AfdDispatchSource, expert_counts) % kAfdControlAlignment == 0, "Expert count alignment");
static_assert(offsetof(AfdDispatchSource, ready) % kAfdControlAlignment == 0, "Ready alignment");
static_assert(sizeof(AfdDispatchSource) % kAfdControlAlignment == 0, "Source row alignment");

}  // namespace afd
}  // namespace deep_ep
