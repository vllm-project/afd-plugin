// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#pragma once

#include "cam_v2_role_layout_device.hpp"

#include "kernel_operator.h"
#include "afd_native_capacity.h"
#include "afd_native_dispatch_recv_prefix.hpp"
#include "afd_native_ffn_piece_device.hpp"
#include "afd_native_pa_piece_plan_types.hpp"
#include "afd_native_pa_credit.hpp"
#include <deep_ep/impls/ep/dispatch_copy_epilogue.hpp>

#define AFD_NATIVE_STAGE4_FN __aicore__ __forceinline__
#include "afd_native_stage4_selector.hpp"
#undef AFD_NATIVE_STAGE4_FN

namespace deep_ep::afd::pa_piece_planner {
using namespace AfdNativeCapacity;
using namespace AfdNativeFfnPiecePlanConfig;
using namespace AfdNativeStage4;
using namespace deep_ep;
using namespace deep_ep::afd;

constexpr int kTopkBurstRecords = 128;
constexpr int kPackedTopkFields = 8;
static_assert(kPackedTopkFields * sizeof(int64_t) % 32 == 0);

template <int Ranks, class Spec>
struct Selection {
    static_assert(Spec::kTopK <= kPackedTopkFields);
    static constexpr int LocalExperts = Spec::kExperts / AfdNativeCapacity::ExpertPartitions<Ranks, Spec>();
    using Prefix = OrderedPrefix<LocalExperts, Spec::kTopK, kAlignment>;
    Histogram<LocalExperts> selected{};
    Plan plan{};
    uint32_t source_begin[Ranks / 2]{};
    uint32_t source_end[Ranks / 2]{};
    uint32_t generation_records = 0;
};

template <int Ranks, class Spec>
__aicore__ bool ReadSources(__gm__ AfdDispatchControl* control, __gm__ AfdFfnPiece* piece,
    uint32_t mask, uint64_t generation, uint32_t index, Selection<Ranks, Spec>& selection)
{
    for (int source = 0; source < Ranks / 2; ++source) {
        if ((mask & (1u << source)) != 0 &&
            AscendC::ReadGmByPassDCache(&control->source[source].ready.generation) != generation) {
            return false;
        }
    }
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    for (int source = 0; source < Ranks / 2; ++source) {
        if ((mask & (1u << source)) == 0) {
            continue;
        }
        auto& inbox = control->source[source];
        const auto end = AscendC::ReadGmByPassDCache(&inbox.token_count.value);
        const int32_t begin = index == 0 ? 0 : AscendC::ReadGmByPassDCache(&piece->committed_end[source]);
        if (end > kMaxTokensPerRank || begin < 0 || static_cast<uint32_t>(begin) > end) {
            return false;
        }
        selection.source_begin[source] = begin;
        selection.source_end[source] = end;
        selection.generation_records += end - begin;
    }
    return index == 0 || selection.generation_records != 0;
}

template <int Ranks, class Spec, int HiddenBytes, int ScaleBytes>
__aicore__ ResultStatus ScanPackedTopk(GM_ADDR input, uint32_t rank, Budget budget, bool validate_tail,
    Selection<Ranks, Spec>& selection, unsigned role_mask)
{
    using Prefix = typename Selection<Ranks, Spec>::Prefix;
    constexpr int LocalExperts = Selection<Ranks, Spec>::LocalExperts;
    constexpr int TopkBytes = Spec::kTopK * sizeof(int64_t);
    constexpr int UbRecordBytes = kPackedTopkFields * sizeof(int64_t);
    const int first_expert = (rank - Ranks / 2) * LocalExperts;
    const int end_expert = first_expert + LocalExperts;
    const auto token_layout = layout::TokenLayout(HiddenBytes, ScaleBytes, Spec::kTopK, true);
    const auto inbox = layout::BufferLayout(token_layout, Ranks, kMaxTokensPerRank,
        math::advance_ptr<void>(input, 0));
    const auto staged = reinterpret_cast<__ubuf__ int64_t*>(0);
    bool cut = false;
    ResultStatus result = kPlanned;

    // Read only the original-k sidecars, using the same strided MTE2 payload
    // layout and cache hint as Native's dispatch_copy_epilogue histogram pass.
    asc_set_copy_pad_val(static_cast<int32_t>(-1));
    for (int source = 0; source < Ranks / 2 && result == kPlanned && (!cut || validate_tail); ++source) {
        for (uint32_t cursor = selection.source_begin[source];
             cursor < selection.source_end[source] && result == kPlanned && (!cut || validate_tail);) {
            const auto count = math::min(uint32_t{kTopkBurstRecords}, selection.source_end[source] - cursor);
            const auto token = inbox.get_rank_buffer(role_source_ordinal(role_mask, source)).get_token_buffer(cursor);
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ int32_t*>(staged),
                reinterpret_cast<__gm__ int32_t*>(token.template get_topk_idx_ptr<__gm__ int64_t>()),
                count, TopkBytes, 0, (kPackedTopkFields - Spec::kTopK) * 2, true,
                static_cast<uint8_t>(LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
                token_layout.get_num_bytes(), UbRecordBytes);
            asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
            for (uint32_t row = 0; row < count && result == kPlanned && (!cut || validate_tail); ++row) {
                const auto read = [&](uint32_t slot, int32_t (&routes)[Spec::kTopK]) __aicore__ {
                    #pragma unroll
                    for (int k = 0; k < Spec::kTopK; ++k) {
                        const int64_t expert = staged[slot * kPackedTopkFields + k];
                        if (expert < -1 || expert >= Spec::kExperts) {
                            return false;
                        }
                        routes[k] = first_expert <= expert && expert < end_expert ?
                            static_cast<int32_t>(expert - first_expert) : -1;
                    }
                    return true;
                };
                if (!cut) {
                    const auto status = Prefix::extend_record(selection.plan, selection.selected, row, budget, read);
                    if (status == Status::Ok) {
                        continue;
                    }
                    if (status != Status::Limit) {
                        result = kInvalid;
                        break;
                    }
                    cut = true;
                    if (selection.plan.records == 0) {
                        result = kCapacity;
                        break;
                    }
                }
                // Configurations below K*L might pass the first piece and
                // still fail later. Preflight every remaining record before
                // the first piece publishes anything in those narrow cases.
                if (validate_tail) {
                    Plan single{};
                    Histogram<LocalExperts> one{};
                    const auto status = Prefix::extend_record(single, one, row, budget, read);
                    if (status != Status::Ok) {
                        result = status == Status::Limit ? kCapacity : kInvalid;
                    }
                }
            }
            cursor += count;
            // Reuse the metadata UB only after the scalar consumer finished.
            if (cursor < selection.source_end[source] && result == kPlanned && (!cut || validate_tail)) {
                asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
                asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);
            }
        }
        if (source + 1 < Ranks / 2 && result == kPlanned && (!cut || validate_tail)) {
            asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
            asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);
        }
    }
    asc_set_copy_pad_val(static_cast<int32_t>(0));
    return result;
}

template <int Ranks, class Spec>
__aicore__ void WritePiecePrefixes(const Selection<Ranks, Spec>& selection, __gm__ int* rank_prefix,
    __gm__ int* expert_prefix)
{
    uint32_t left = selection.plan.records;
    for (int rank = 0; rank < Ranks; ++rank) {
        if (rank < Ranks / 2) {
            left -= math::min(left, selection.source_end[rank] - selection.source_begin[rank]);
        }
        AscendC::WriteGmByPassDCache(rank_prefix + rank, static_cast<int>(selection.plan.records - left));
    }
    uint32_t start = 0;
    for (int expert = 0; expert < Selection<Ranks, Spec>::LocalExperts; ++expert) {
        const auto rows = selection.selected.counts[expert];
        AscendC::WriteGmByPassDCache(expert_prefix + expert, static_cast<int>(start + rows));
        start += math::align(rows, static_cast<uint32_t>(kAlignment));
    }
}

template <bool CheckedPaDeviceSlotZero>
__aicore__ __forceinline__ bool MatchPlanWindows(GM_ADDR workspace, GM_ADDR buffer, GM_ADDR return_control, uint64_t slot)
{
    constexpr auto kReturnOffset = kAfdFfnWorkspaceBytes + sizeof(AfdDispatchControl);
    if constexpr (CheckedPaDeviceSlotZero) {
        // The integrated PA DR has already looked up slot zero through its input control.
        const auto base = reinterpret_cast<uint64_t>(workspace);
        const auto payload = reinterpret_cast<uint64_t>(buffer);
        const auto returns = reinterpret_cast<uint64_t>(return_control);
        return base != 0 && slot == 0 && payload >= base && payload - base == kAfdPaNativePayloadOffset &&
            returns >= base && returns - base == kReturnOffset;
    } else {
        return slot < kAfdPaWindowLimit &&
            pa_window_index(workspace, buffer, kAfdPaNativePayloadOffset) == static_cast<int32_t>(slot) &&
            pa_window_index(workspace, return_control, kReturnOffset) == static_cast<int32_t>(slot);
    }
}

template <int Ranks, int HiddenBytes, int ScaleBytes, bool CheckedPaDeviceSlotZero = false, class Spec = Flash>
__aicore__ ResultStatus PlanPiece(GM_ADDR buffer, GM_ADDR workspace, GM_ADDR control, GM_ADDR return_control,
    GM_ADDR rank_prefix, GM_ADDR expert_prefix, const AfdNativeFfnPiecePlanTilingData& config,
    uint64_t& generation, uint32_t& index, uint32_t& final, Plan& result)
{
    using Prefix = typename Selection<Ranks, Spec>::Prefix;
    auto* active = ffn_active(workspace);
    auto* piece = ffn_piece(workspace);
    const auto phase = AscendC::ReadGmByPassDCache(&active->phase);
    if (phase != kAfdFfnSelected && phase != kAfdFfnNextPiece) {
        return kInactive;
    }
    uint32_t mask = 0;
    if (!read_ffn_active<Ranks>(active, phase, mask, generation) ||
        AscendC::ReadGmByPassDCache(&active->da_rows_capacity) != 0) {
        return kInvalid;
    }
    const auto frozen_control = AscendC::ReadGmByPassDCache(&active->control_addr);
    const auto slot = AscendC::ReadGmByPassDCache(&active->transport_slot);
    if (frozen_control != reinterpret_cast<uint64_t>(control) ||
        !MatchPlanWindows<CheckedPaDeviceSlotZero>(workspace, buffer, return_control, slot)) {
        return kInvalid;
    }
    const auto cursor = AscendC::ReadGmByPassDCache(&active->reserved);
    if ((phase == kAfdFfnSelected && cursor != 0) || (phase == kAfdFfnNextPiece && cursor == 0) ||
        cursor >= static_cast<uint64_t>(Ranks / 2) * kMaxTokensPerRank) {
        return kInvalid;
    }
    index = static_cast<uint32_t>(cursor);
    if (index != 0 && (AscendC::ReadGmByPassDCache(&piece->generation) != generation ||
        AscendC::ReadGmByPassDCache(&piece->expected_sources) != mask ||
        AscendC::ReadGmByPassDCache(&piece->piece_index) + uint64_t{1} != index ||
        AscendC::ReadGmByPassDCache(&piece->control_addr) != reinterpret_cast<uint64_t>(control) ||
        AscendC::ReadGmByPassDCache(&piece->buffer_addr) != reinterpret_cast<uint64_t>(buffer) ||
        AscendC::ReadGmByPassDCache(&piece->return_control_addr) != reinterpret_cast<uint64_t>(return_control) ||
        AscendC::ReadGmByPassDCache(&piece->qalloc) != config.qalloc)) {
        return kInvalid;
    }
    Selection<Ranks, Spec> selection{};
    auto* counts = reinterpret_cast<__gm__ AfdDispatchControl*>(control);
    if (!ReadSources(counts, piece, mask, generation, index, selection)) {
        return kInvalid;
    }
    const Budget budget{config.qalloc, config.qalloc};
    auto* rank_ends = reinterpret_cast<__gm__ int*>(rank_prefix);
    auto* expert_ends = reinterpret_cast<__gm__ int*>(expert_prefix);
    auto whole = Status::Limit;
    if (index == 0) {
        // Read each source count once during the ordinary aligned prefix scan.
        // The checked totals are scratch within the selected F owner, before admission.
        constexpr auto kWholeTotalsOffset = kAfdFfnActiveOffset + 3072;
        static_assert(kWholeTotalsOffset >= kAfdFfnDaTrialOffset + sizeof(AfdFfnDaTrialPrefixes));
        static_assert(kWholeTotalsOffset + 3 * sizeof(int) <= kAfdFfnActiveOffset + 4096);
        static_assert(kWholeTotalsOffset + 3 * sizeof(int) <= kAfdFfnWorkspaceBytes);
        constexpr int LocalExperts = Selection<Ranks, Spec>::LocalExperts;
        // The prefix warp masks the final partial tile. The native
        // epilogue still needs a multiple of a 32-byte GM copy block.
        static_assert(LocalExperts * sizeof(int32_t) % 32 == 0);
        auto* totals = reinterpret_cast<__gm__ int*>(workspace + kWholeTotalsOffset);
        asc_vf_call<build_checked_pa_prefixes<Ranks, LocalExperts, kAlignment, Spec::kTopK>>(
            dim3(64, 1, 1), counts, mask, rank_ends, expert_ends, totals);
        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        const auto valid = static_cast<uint32_t>(AscendC::ReadGmByPassDCache(totals));
        const auto physical = static_cast<uint32_t>(AscendC::ReadGmByPassDCache(totals + 1));
        if (AscendC::ReadGmByPassDCache(totals + 2) != 0) {
            return kInvalid;
        }
        if (valid <= budget.valid && physical <= budget.physical) {
            selection.plan.records = selection.generation_records;
            selection.plan.valid = valid;
            selection.plan.physical = physical;
            whole = Status::Ok;
        }
    }
    if (whole != Status::Ok) {
        if (whole != Status::Limit) {
            return kInvalid;
        }
        const auto status = ScanPackedTopk<Ranks, Spec, HiddenBytes, ScaleBytes>(buffer, config.rank, budget,
            index == 0 && config.qalloc < Spec::kTopK * kAlignment, selection, read_role_layout(workspace).source_mask);
        if (status != kPlanned) {
            return status;
        }
    }
    if (whole != Status::Ok) {
        WritePiecePrefixes(selection, rank_ends, expert_ends);
    }
    result = selection.plan;
    final = result.records == selection.generation_records;
    uint32_t left = result.records;
    for (int source = 0; source < kAfdFfnPieceSources; ++source) {
        int32_t begin = 0;
        int32_t used = 0;
        if (source < Ranks / 2) {
            begin = static_cast<int32_t>(selection.source_begin[source]);
            used = static_cast<int32_t>(math::min(left, selection.source_end[source] - selection.source_begin[source]));
            left -= static_cast<uint32_t>(used);
        }
        AscendC::WriteGmByPassDCache(&piece->source_begin[source], begin);
        AscendC::WriteGmByPassDCache(&piece->source_count[source], used);
    }
    AscendC::WriteGmByPassDCache(&piece->generation, generation);
    AscendC::WriteGmByPassDCache(&piece->rank_prefix_addr, reinterpret_cast<uint64_t>(rank_prefix));
    AscendC::WriteGmByPassDCache(&piece->expert_prefix_addr, reinterpret_cast<uint64_t>(expert_prefix));
    AscendC::WriteGmByPassDCache(&piece->control_addr, reinterpret_cast<uint64_t>(control));
    AscendC::WriteGmByPassDCache(&piece->buffer_addr, reinterpret_cast<uint64_t>(buffer));
    AscendC::WriteGmByPassDCache(&piece->return_control_addr, reinterpret_cast<uint64_t>(return_control));
    AscendC::WriteGmByPassDCache(&piece->recv_metadata_addr, uint64_t{0});
    AscendC::WriteGmByPassDCache(&piece->expected_sources, mask);
    AscendC::WriteGmByPassDCache(&piece->piece_index, index);
    AscendC::WriteGmByPassDCache(&piece->final_piece, final);
    AscendC::WriteGmByPassDCache(&piece->valid_rows, static_cast<uint32_t>(result.valid));
    AscendC::WriteGmByPassDCache(&piece->physical_rows, static_cast<uint32_t>(result.physical));
    AscendC::WriteGmByPassDCache(&piece->qalloc, config.qalloc);
    publish_ffn_phase(active, kAfdFfnPieceReady);
    return kPlanned;
}
}  // namespace deep_ep::afd::pa_piece_planner
