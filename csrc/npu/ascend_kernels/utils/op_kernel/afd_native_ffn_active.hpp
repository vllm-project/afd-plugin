// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#pragma once

#include "afd_native_capacity.h"
#include <cstddef>
#include <cstdint>

namespace deep_ep {
namespace afd {

constexpr std::size_t kAfdFfnActiveOffset = 9 * 1024 * 1024;
constexpr std::size_t kAfdFfnWorkspaceBytes = 10 * 1024 * 1024;
constexpr std::size_t kAfdFfnLastNativeWorkspaceByte = 9073664;
constexpr std::size_t kAfdFfnActiveAlignment = 128;
constexpr int32_t kAfdUseFrozenSources = -1;
constexpr int32_t kAfdUseFrozenPiece = -2;
constexpr int32_t kAfdUseFrozenDa = -3;
constexpr int32_t kAfdPlanFrozenPa = -4;
constexpr int32_t kAfdFfnPieceSources = AfdNativeCapacity::kMaxSourceSlots;

enum AfdFfnPhase : uint64_t {
    kAfdFfnEmpty = 0,
    kAfdFfnSelected = 1,
    kAfdFfnMaterialized = 2,
    kAfdFfnRetired = 3,
    kAfdFfnPieceReady = 4,
    kAfdFfnPieceMaterialized = 5,
    kAfdFfnNextPiece = 6,
};

// One F-local execution slot. Zero the slot at owner creation. The producer
// publishes phase after its generation and mask. DR and CS consume the same
// frozen generation and mask and publish their own phase transitions.
struct alignas(kAfdFfnActiveAlignment) AfdFfnActive {
    uint64_t generation;
    uint64_t mask;
    uint64_t phase;
    uint64_t reserved;  // Next permitted piece index for a sliced PA transaction.
    uint64_t piece_admission;
    uint64_t control_addr;
    uint64_t transport_slot;
    uint64_t da_rows_capacity;
    uint64_t da_source_generations[kAfdFfnPieceSources];
    uint64_t da_rank_prefix_addr;
    uint64_t da_metadata_addr;
    uint64_t model_layer;
};

struct alignas(kAfdFfnActiveAlignment) AfdFfnPiece {
    uint64_t generation;
    uint64_t rank_prefix_addr;
    uint64_t expert_prefix_addr;
    uint64_t control_addr;
    uint64_t buffer_addr;
    uint64_t return_control_addr;
    uint64_t recv_metadata_addr;
    uint32_t expected_sources;
    uint32_t piece_index;
    uint32_t final_piece;
    uint32_t valid_rows;
    uint32_t physical_rows;
    uint32_t qalloc;
    int32_t source_begin[kAfdFfnPieceSources];
    int32_t source_count[kAfdFfnPieceSources];
    int32_t committed_end[kAfdFfnPieceSources];  // CS alone advances this after drain.
};

constexpr std::size_t kAfdFfnPieceOffset = kAfdFfnActiveOffset + sizeof(AfdFfnActive);
constexpr int32_t kAfdPaWindowLimit = 3;
constexpr uint64_t kAfdWindowPa = 1;
constexpr uint64_t kAfdWindowDa = 2;

struct alignas(kAfdFfnActiveAlignment) AfdPaWindowDirectory {
    uint64_t stride_bytes;
    uint64_t window_count;
    uint64_t retired_generation[kAfdPaWindowLimit];
    uint64_t mode[kAfdPaWindowLimit];
    uint64_t pa_device_rounds;
    uint64_t pa_member_mask;
};

constexpr std::size_t kAfdPaWindowDirectoryOffset = kAfdFfnPieceOffset + sizeof(AfdFfnPiece);

struct alignas(kAfdFfnActiveAlignment) AfdFfnDaHistory {
    uint64_t retired_generation[kAfdPaWindowLimit][kAfdFfnPieceSources];
};

constexpr std::size_t kAfdFfnDaHistoryOffset = kAfdPaWindowDirectoryOffset + sizeof(AfdPaWindowDirectory);
constexpr std::size_t kAfdFfnDaTrialOffset = kAfdFfnDaHistoryOffset + sizeof(AfdFfnDaHistory);
constexpr std::size_t kAfdFfnDaMaxExperts =
    AfdNativeCapacity::kMaxRoutedExperts / AfdNativeCapacity::kMinFfnRanks;

struct alignas(kAfdFfnActiveAlignment) AfdFfnDaTrialPrefixes {
    int32_t rank_prefix[AfdNativeCapacity::kMaxMembers];
    int32_t expert_prefix[kAfdFfnDaMaxExperts];
};

static_assert(sizeof(AfdFfnActive) == 2 * kAfdFfnActiveAlignment, "Active ABI size");
static_assert(sizeof(AfdFfnPiece) == 3 * kAfdFfnActiveAlignment, "Piece ABI size");
static_assert(offsetof(AfdFfnActive, phase) == 2 * sizeof(uint64_t), "Phase ABI offset");
static_assert(offsetof(AfdFfnPiece, source_begin) == 80, "Piece source begin ABI offset");
static_assert(kAfdFfnActiveOffset % alignof(AfdFfnActive) == 0, "Active offset alignment");
static_assert(kAfdFfnActiveOffset >= kAfdFfnLastNativeWorkspaceByte, "Active must not overlap Native signals");
static_assert(kAfdFfnPieceOffset + sizeof(AfdFfnPiece) <= kAfdFfnWorkspaceBytes, "Piece must fit the workspace");
static_assert(sizeof(AfdPaWindowDirectory) == kAfdFfnActiveAlignment, "Directory ABI size");
static_assert(kAfdPaWindowDirectoryOffset + sizeof(AfdPaWindowDirectory) <= kAfdFfnWorkspaceBytes,
    "PA directory must fit the reserved workspace");
static_assert(kAfdFfnDaTrialOffset + sizeof(AfdFfnDaTrialPrefixes) <= kAfdFfnWorkspaceBytes,
    "DA history and trial prefixes must fit the reserved workspace");

}  // namespace afd
}  // namespace deep_ep
