// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "afd_native_capacity.h"
#include <cstddef>
#include <cstdint>

#include "cam_v2_selected_window.h"

namespace cam_v2 {
// Maximum backing sizes. The first (1 + da_slots) * sources observations
// are used. A 4A4F launch uses the exact MegaFFN lane and expert numbering.
constexpr uint32_t kMaxSources = AfdNativeCapacity::kMaxSourceSlots;
constexpr uint32_t kDaSlots = 3;
constexpr uint32_t kMaxLanes = (1 + kDaSlots) * kMaxSources;
constexpr uint32_t kMaxRows = (1 + kDaSlots) * AfdNativeCapacity::kMaxRoutedExperts;
constexpr uint32_t kMaxDepartures = 2 * AfdNativeCapacity::kMaxRoutedExperts;
constexpr uint32_t kExpertAlignment = AfdNativeCapacity::kExpertRowsAlignment;
constexpr uint32_t kPollHeaderWords = 16;
constexpr uint32_t kLowControls = 8;
constexpr uint32_t kHighControls = 10;
constexpr uint32_t kInputWords = 14;
constexpr uint32_t kPollMagic = 0x43535031U; // CSP1, existing CAM schedule Poll snapshot
constexpr uint32_t kPollAbi = 6;

struct PollArgs {
    uint32_t pa_mask;
    uint32_t layers;
    uint32_t ranks;
    uint32_t da_capacity;
    uint64_t da_mask; // one bit per active DA (window, source)
};

struct alignas(64) Observation {
    uint64_t generation;
    uint64_t cycle;
    uint64_t model_layer;
    uint64_t tokens;
    uint64_t pa_base;
    uint64_t pa_round;
    uint64_t pa_tokens;
    uint64_t pa_quantum;
};
static_assert(sizeof(Observation) == 64);

// The field order matches MegaFFN scheduler.h. Address fields remain zero on
// input. DR computes the GM addresses from the selected physical windows.
struct MqScheduleInput {
    uint64_t id, expert_id, layer_id, tokens, arrival_time, attn_rank, batch_id;
    uint64_t token_addr, scale_addr, output_addr, expert_counts_addr;
    uint64_t instance_id, phase, elapsed_ns;
};
struct MqGmmInput {
    uint64_t id;
    uint16_t expert_id, layer_id;
    uint32_t tokens;
    uint16_t attn_rank, batch_id;
    uint64_t token_addr, scale_addr, output_addr;
    uint16_t instance_id, phase;
};
template <uint32_t Limit>
struct DepartureBuffer {
    static constexpr uint32_t capacity = Limit;
    MqGmmInput entries[Limit];
    uint64_t count;
};
static_assert(sizeof(MqScheduleInput) == kInputWords * sizeof(uint64_t));
static_assert(offsetof(MqScheduleInput, instance_id) == 11 * sizeof(uint64_t));
static_assert(sizeof(MqGmmInput) == 56);
static_assert(offsetof(MqGmmInput, instance_id) == 48);
using MqScheduleOutput = DepartureBuffer<kMaxDepartures>;
static_assert(offsetof(MqScheduleOutput, count) == kMaxDepartures * sizeof(MqGmmInput));
template <uint32_t Limit>
struct alignas(64) PollBuffer {
    static constexpr uint32_t capacity = Limit;
    uint32_t snapshot[kPollHeaderWords];
    uint32_t count;
    uint32_t count_padding[kPollHeaderWords - 1];
    Observation observations[kMaxLanes];
    MqScheduleInput rows[Limit];
};

// More sources than FFNs can fill additional expert rows. Only extend
// private schedule tensors for new layouts. Balanced extents do not change.
using PollOutput = PollBuffer<kMaxRows>;
template <int Slots, int Partitions>
struct ScheduleStorage {
    static constexpr int factor = (Slots + Partitions - 1) / Partitions;
    using Input = PollBuffer<factor * kMaxRows>;
    using Output = DepartureBuffer<factor * kMaxDepartures>;
};
constexpr int ScheduleScale(int world)
{
    return 1 + (AfdNativeCapacity::SourceSlots(world) - 1) / AfdNativeCapacity::FfnRanks(world);
}
constexpr int64_t PollWords(int world)
{
    return (offsetof(PollOutput, rows) + ScheduleScale(world) * kMaxRows * sizeof(MqScheduleInput)) /
        sizeof(uint64_t);
}
constexpr int64_t DepartureWords(int world)
{
    return ScheduleScale(world) * kMaxDepartures * sizeof(MqGmmInput) / sizeof(uint64_t) + 1;
}
static_assert(offsetof(PollOutput, rows) % 64 == 0);
constexpr int64_t kPollWords = sizeof(PollOutput) / sizeof(uint64_t);
constexpr int64_t kTimestampWords = sizeof(Observation) * kMaxLanes / sizeof(uint64_t);
constexpr int64_t kDepartureWords = sizeof(MqScheduleOutput) / sizeof(uint64_t);
constexpr int64_t kPickWords = 5;
enum PickWord { kPickGeneration, kPickMask, kPickStatus, kPickLayer, kPickDa };
enum PickStatus : int64_t { kBadSnapshot = -2, kCapacity = -3, kIdle = 0, kPicked = 1 };
}  // namespace cam_v2
