// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#pragma once

#include "afd_native_dispatch_protocol.hpp"
#include "afd_native_ffn_active_device.hpp"

namespace deep_ep::afd {

enum AfdFfnPieceAdmission : uint64_t {
    kAfdFfnPieceRejected = 0,
    kAfdFfnPieceAdmitted = 1,
    kAfdFfnWholeRound = 2,
    kAfdFfnNoWork = 3,
};

__aicore__ __forceinline__ __gm__ AfdFfnPiece* ffn_piece(GM_ADDR workspace)
{
    return reinterpret_cast<__gm__ AfdFfnPiece*>(workspace + kAfdFfnPieceOffset);
}

template <int Ranks>
__aicore__ __forceinline__ bool match_ffn_piece(__gm__ AfdFfnActive* active, __gm__ AfdFfnPiece* piece,
    uint64_t phase, GM_ADDR rank_prefix, GM_ADDR buffer, uint32_t rows)
{
    uint32_t sources = 0;
    uint64_t generation = 0;
    return read_ffn_active<Ranks>(active, phase, sources, generation) &&
        AscendC::ReadGmByPassDCache(&piece->generation) == generation &&
        AscendC::ReadGmByPassDCache(&piece->expected_sources) == sources &&
        AscendC::ReadGmByPassDCache(&piece->piece_index) == AscendC::ReadGmByPassDCache(&active->reserved) &&
        AscendC::ReadGmByPassDCache(&piece->rank_prefix_addr) == reinterpret_cast<uint64_t>(rank_prefix) &&
        AscendC::ReadGmByPassDCache(&piece->buffer_addr) == reinterpret_cast<uint64_t>(buffer) &&
        AscendC::ReadGmByPassDCache(&piece->qalloc) == rows &&
        AscendC::ReadGmByPassDCache(&piece->physical_rows) <= rows;
}

template <int Ranks, int LocalExperts, int Capacity, int TopK, int Alignment>
__aicore__ __forceinline__ uint64_t validate_ffn_piece_for_dr(
    __gm__ AfdFfnActive* active, __gm__ AfdFfnPiece* piece, GM_ADDR buffer, GM_ADDR control,
    GM_ADDR rank_prefix, GM_ADDR expert_prefix, uint32_t rows)
{
    if (!match_ffn_piece<Ranks>(active, piece, kAfdFfnPieceReady, rank_prefix, buffer, rows) ||
        AscendC::ReadGmByPassDCache(&piece->control_addr) != reinterpret_cast<uint64_t>(control) ||
        AscendC::ReadGmByPassDCache(&piece->expert_prefix_addr) != reinterpret_cast<uint64_t>(expert_prefix)) {
        return kAfdFfnPieceRejected;
    }
    const auto mask = AscendC::ReadGmByPassDCache(&piece->expected_sources);
    const auto generation = AscendC::ReadGmByPassDCache(&piece->generation);
    const auto index = AscendC::ReadGmByPassDCache(&piece->piece_index);
    const auto final = AscendC::ReadGmByPassDCache(&piece->final_piece);
    const auto* inbox = reinterpret_cast<__gm__ AfdDispatchControl*>(control);
    auto* rank_ends = reinterpret_cast<__gm__ int32_t*>(rank_prefix);
    auto* expert_ends = reinterpret_cast<__gm__ int32_t*>(expert_prefix);
    int32_t cumulative = 0;
    bool all_consumed = true;
    #pragma unroll
    for (int source = 0; source < Ranks; ++source) {
        if (source < Ranks / 2 && (mask & (1u << source)) != 0) {
            auto* src = const_cast<__gm__ AfdDispatchSource*>(&inbox->source[source]);
            if (AscendC::ReadGmByPassDCache(&src->ready.generation) != generation) {
                return kAfdFfnPieceRejected;
            }
            const auto total = AscendC::ReadGmByPassDCache(&src->token_count.value);
            const auto begin = AscendC::ReadGmByPassDCache(&piece->source_begin[source]);
            const auto count = AscendC::ReadGmByPassDCache(&piece->source_count[source]);
            const auto committed = index == 0 ? 0 : AscendC::ReadGmByPassDCache(&piece->committed_end[source]);
            if (total > Capacity || begin < 0 || count < 0 || begin != committed ||
                static_cast<uint32_t>(begin) > total || static_cast<uint32_t>(count) > total - begin) {
                return kAfdFfnPieceRejected;
            }
            cumulative += count;
            all_consumed &= (static_cast<uint32_t>(begin + count) == total);
        } else if (source < kAfdFfnPieceSources &&
                   (AscendC::ReadGmByPassDCache(&piece->source_begin[source]) != 0 ||
                    AscendC::ReadGmByPassDCache(&piece->source_count[source]) != 0)) {
            return kAfdFfnPieceRejected;
        }
        if (AscendC::ReadGmByPassDCache(rank_ends + source) != cumulative) {
            return kAfdFfnPieceRejected;
        }
    }
    const auto valid = AscendC::ReadGmByPassDCache(&piece->valid_rows);
    const auto physical = AscendC::ReadGmByPassDCache(&piece->physical_rows);
    const auto terminal = AscendC::ReadGmByPassDCache(expert_ends + LocalExperts - 1);
    if (terminal < 0 || static_cast<uint32_t>(terminal) > rows ||
        ((static_cast<uint32_t>(terminal) + Alignment - 1) & ~(Alignment - 1u)) != physical ||
        valid < static_cast<uint32_t>(cumulative) || valid > static_cast<uint32_t>(cumulative) * TopK ||
        physical < valid || final != static_cast<uint32_t>(all_consumed) ||
        (cumulative == 0 && (index != 0 || !all_consumed || physical != 0))) {
        return kAfdFfnPieceRejected;
    }
    return index == 0 && all_consumed ? kAfdFfnWholeRound : kAfdFfnPieceAdmitted;
}

__aicore__ __forceinline__ uint64_t broadcast_ffn_piece_admission(
    __gm__ AfdFfnActive* active, uint64_t leader_admission)
{
    if (AscendC::GetBlockIdx() == 0) {
        AscendC::WriteGmByPassDCache(&active->piece_admission, leader_admission);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    AscendC::SyncAll<true>();
    return AscendC::ReadGmByPassDCache(&active->piece_admission);
}

template <int Ranks>
__aicore__ __forceinline__ void finish_ffn_piece(
    __gm__ AfdFfnActive* active, __gm__ AfdFfnPiece* piece, bool final_piece)
{
    // Native CS has already drained and joined all sending AIVs.
    if (AscendC::GetBlockIdx() == 0 && !final_piece) {
        #pragma unroll
        for (int source = 0; source < Ranks / 2; ++source) {
            const auto end = AscendC::ReadGmByPassDCache(&piece->source_begin[source]) +
                AscendC::ReadGmByPassDCache(&piece->source_count[source]);
            AscendC::WriteGmByPassDCache(&piece->committed_end[source], end);
        }
        const auto index = AscendC::ReadGmByPassDCache(&piece->piece_index);
        AscendC::WriteGmByPassDCache(&active->reserved, static_cast<uint64_t>(index) + 1);
    }
    publish_ffn_phase(active, final_piece ? kAfdFfnRetired : kAfdFfnNextPiece);
}

}  // namespace deep_ep::afd
