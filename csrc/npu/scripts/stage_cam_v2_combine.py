#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Stage the pinned Native AIV combine path with synchronous AFD completion."""

import argparse
import difflib
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

NATIVE_REVISION = "f5ea3045ba7f5c181b10f804f1eabd572db7b431"
NATIVE_ROOT = "deep_ep/include/"
COMBINE_SEND = "deep_ep/impls/ep/combine.hpp"
COMBINE_RECV = "deep_ep/impls/ep/combine_reduce_epilogue.hpp"
NATIVE_BLOBS = {
    COMBINE_SEND: "235072a7f46a162d6f75425d9c1f891d531ef793",
    COMBINE_RECV: "2328b121dd5a0436ba1c08b14642b708b5825783",
}
NATIVE_INCLUDE = re.compile(rb"^\s*#include\s*<(deep_ep/[^>]+)>", re.M)
MANIFEST_NAME = "native_ep_combine_sources.json"
DIFF_NAME = "native_ep_combine_source.diff"


class SourceEdits:
    def __init__(self, name: str, original: bytes) -> None:
        self.name = name
        self.original = original
        self.staged = original
        self.changes: list[tuple[str, bytes, bytes]] = []

    def replace(self, seam: str, old: bytes, new: bytes) -> None:
        if self.staged.count(old) != 1:
            raise RuntimeError(f"{self.name}: {seam!r} did not match exactly once")
        self.staged = self.staged.replace(old, new)
        self.changes.append((seam, old, new))

    def replace_block(self, seam: str, start: bytes, stop: bytes, new: bytes) -> None:
        """Replace a block of the pinned source, leaving the stop marker intact."""
        if self.staged.count(start) != 1 or self.staged.count(stop) != 1:
            raise RuntimeError(f"{self.name}: {seam!r} block markers were not unique")
        begin = self.staged.index(start)
        end = self.staged.index(stop, begin)
        self.replace(seam, self.staged[begin:end], new)

    def add_protocol_includes(self) -> None:
        self.replace(
            "include_owner_control_abi",
            b"#include <deep_ep/comm/barrier.hpp>\n",
            b"#include <deep_ep/comm/barrier.hpp>\n"
            b'#include "afd_native_dispatch_protocol.hpp"\n'
            b'#include "afd_native_return_protocol.hpp"\n',
        )

    def finish(self) -> tuple[bytes, list[str]]:
        restored = self.staged
        for seam, old, new in reversed(self.changes):
            if restored.count(new) != 1:
                raise RuntimeError(f"{self.name}: {seam!r} did not reverse uniquely")
            restored = restored.replace(new, old)
        if restored != self.original:
            raise RuntimeError(
                f"{self.name}: reversing AFD seams changed the pinned Native bytes"
            )
        return self.staged, [seam for seam, _, _ in self.changes]


def transform_send(original: bytes) -> tuple[bytes, list[str]]:
    edits = SourceEdits(COMBINE_SEND, original)
    edits.replace(
        "cs_partition_count",
        b"template <int kNumRanks, int kNumTopk, int kHidden, int "
        b"kNumMaxTokensPerRank, int kNumVecCores,",
        b"template <int kNumRanks, int kFfnRanks, int kNumTopk, int kHidden, "
        b"int kNumMaxTokensPerRank, int kNumVecCores,",
    )
    edits.add_protocol_includes()
    edits.replace(
        "diagnostic_cs_pause_include",
        b'#include "afd_native_return_protocol.hpp"\n',
        b'#include "afd_native_return_protocol.hpp"\n#include '
        b'"afd_native_cs_pause_device.hpp"\n',
    )
    edits.replace(
        "load_lower_half_peer_descriptors",
        b"    if (peer_idx < kNumRanks and peer_idx != rank_idx)\n"
        b"        handle::HcommPeerInfo::load_peer_info(peers + peer_idx, "
        b"static_cast<__gm__ const uint64_t*>(jetty_ptrs),\n"
        b"                              peer_idx < rank_idx ? peer_idx : peer_idx - 1, "
        b"error_status);\n",
        b"    if (peer_idx < kNumRanks / 2 && (peer_mask & (1u << peer_idx)))\n"
        b"        handle::HcommPeerInfo::load_peer_info(peers + peer_idx, "
        b"static_cast<__gm__ const uint64_t*>(jetty_ptrs),\n"
        b"            afd::kAfdPeerTableOffset + (peer_idx < rank_idx ? peer_idx : "
        b"peer_idx - 1), error_status);\n",
    )
    edits.replace(
        "aot_cs_callable_signature",
        b"__global__ __vector__ void combine_impl(__gm__ bfloat16_t* x, __gm__ float* "
        b"topk_weights, __gm__ int* src_metadata,\n"
        b"                                        __gm__ int* "
        b"psum_num_recv_tokens_per_rank, __gm__ uint8_t* combine_recv_buffer,\n"
        b"                                        __gm__ uint8_t* send_buffer, __gm__ "
        b"void* workspace, __gm__ void* device_context_ptr,\n"
        b"                                        const int rank_idx) {\n",
        b"__aicore__ __forceinline__ void afd_combine_send_impl(\n"
        b"    __gm__ bfloat16_t* x, __gm__ float* topk_weights, __gm__ int* "
        b"src_metadata,\n"
        b"    __gm__ int* psum_num_recv_tokens_per_rank, __gm__ uint8_t* "
        b"combine_recv_buffer,\n"
        b"    __gm__ uint8_t* send_buffer, __gm__ void* workspace, __gm__ void* "
        b"device_context_ptr,\n"
        b"    __gm__ afd::AfdReturnControl* return_control, const int rank_idx,\n"
        b"    const uint32_t expected_sources, const uint64_t generation, const bool "
        b"publish_done = true,\n"
        b"    const __gm__ uint64_t* per_source_generation = nullptr, const int "
        b"return_round_base = 0, const uint64_t da_window_stride = 0, "
        b"const uint64_t da_base_slot = 0) {\n",
    )
    edits.replace(
        "compact_pa_cs_template_and_round_base",
        b"          bool kDoBarrier = false, bool kHasTopkWeights = true>\n",
        b"          bool kDoBarrier = false, bool kHasTopkWeights = true,\n"
        b"          bool kPaDeviceReturn = false, int kReturnTokensPerRank = "
        b"kNumMaxTokensPerRank, bool kDaDual = false>\n",
    )
    edits.replace(
        "compact_pa_cs_wqe_template",
        b"          int kNumTokensPerTask, typename ub_layout_t, bool "
        b"kHasTopkWeights>\n",
        b"          int kNumTokensPerTask, typename ub_layout_t, bool "
        b"kHasTopkWeights,\n"
        b"          bool kPaDeviceReturn, int kReturnTokensPerRank, bool "
        b"kDaDual, int kFfnRanks>\n",
    )
    edits.replace(
        "compact_pa_cs_wqe_round_base",
        b"        const int stage_idx, const int rank_idx, const bool issue_wqe) {\n",
        b"        const int stage_idx, const int rank_idx, const bool issue_wqe, const "
        b"int return_round_base,\n"
        b"        const uint64_t da_window_stride, const uint64_t da_base_slot) {\n",
    )
    edits.replace(
        "compact_pa_cs_wqe_call",
        b"                                                 kNumVecCores, "
        b"kNumTokensPerTask, UBLayout, kHasTopkWeights>>(\n"
        b"            dim3(kNumTokensPerTask * warpSize, 1, 1),\n"
        b"            ub, src_metadata, x, send_buffer, combine_recv_buffer, "
        b"topk_weight_u32,\n"
        b"            combine_recv_buffer_offset, task, task_sqebb_idx, stage_idx, "
        b"rank_idx, issue_wqe\n",
        b"                                                 kNumVecCores, "
        b"kNumTokensPerTask, UBLayout, kHasTopkWeights,\n"
        b"                                                 kPaDeviceReturn, "
        b"kReturnTokensPerRank, kDaDual, kFfnRanks>>(\n"
        b"            dim3(kNumTokensPerTask * warpSize, 1, 1),\n"
        b"            ub, src_metadata, x, send_buffer, combine_recv_buffer, "
        b"topk_weight_u32,\n"
        b"            combine_recv_buffer_offset, task, task_sqebb_idx, stage_idx, "
        b"rank_idx, issue_wqe, return_round_base, da_window_stride, da_base_slot\n",
    )
    edits.replace(
        "compact_pa_cs_remote_return_slot",
        b"                const auto remote_offset =\n"
        b"                    (static_cast<int64_t>(slot_group_idx) * "
        b"kNumMaxTokensPerRank + src_token_idx) * ub_layout_t::kNumTokenBytes;\n",
        b"                // PA compacts the return groups even when its source and "
        b"return strides match.\n"
        b"                if constexpr (kPaDeviceReturn) {\n"
        b"                    EP_DEVICE_ASSERT(src_token_idx >= 0 && src_token_idx < "
        b"kNumMaxTokensPerRank);\n"
        b"                    EP_DEVICE_ASSERT(return_round_base >= 0 && "
        b"return_round_base < kReturnTokensPerRank &&\n"
        b"                                     src_token_idx < kReturnTokensPerRank - "
        b"return_round_base);\n"
        b"                }\n"
        b"                const auto return_group = kPaDeviceReturn ? "
        b"(kFfnRanks <= kNumTopk ? rank_idx - "
        b"(kNumRanks / 2) : master_topk_idx) : slot_group_idx;\n"
        b"                const auto remote_offset =\n"
        b"                    (static_cast<int64_t>(return_group) * "
        b"kReturnTokensPerRank +\n"
        b"                     src_token_idx + (kPaDeviceReturn ? return_round_base : "
        b"0)) * ub_layout_t::kNumTokenBytes;\n",
    )
    edits.replace(
        "bound_cs_role_and_membership",
        b"    EP_STATIC_ASSERT(kNumRanks <= kNumMaxEPRanks);\n"
        b"    EP_STATIC_ASSERT(kNumMaxTokensPerRank > 0);\n",
        b"    EP_STATIC_ASSERT(kNumRanks <= kNumMaxEPRanks);\n"
        b"    EP_STATIC_ASSERT(kNumMaxTokensPerRank > 0);\n"
        b"    EP_STATIC_ASSERT(kNumRanks >= afd::kAfdMinPhysicalRanks and kNumRanks <= "
        b"afd::kAfdMaxPhysicalRanks);\n"
        b"    EP_STATIC_ASSERT(not kDoBarrier);\n"
        b"    EP_DEVICE_ASSERT(rank_idx >= kNumRanks / 2 and rank_idx < "
        b"kNumRanks / 2 + kFfnRanks);\n"
        b"    EP_DEVICE_ASSERT(return_control != nullptr and generation != 0);\n"
        b"    EP_DEVICE_ASSERT((expected_sources >> (kNumRanks / 2)) == 0);\n",
    )
    edits.replace(
        "skip_interrank_cs_prologue",
        b"    comm::scalar::barrier<kNumRanks, kNumRanks, kNumTimeoutCycles, false>(\n"
        b"        signals.barrier_signals, *device_context, vec_core_idx, rank_idx);\n",
        b"    // Same-stream DR and compute produce the source metadata and input "
        b"before CS.\n",
    )
    edits.replace(
        "address_cs_relative_to_registration",
        b"    const auto combine_recv_buffer_offset = "
        b"reinterpret_cast<uint64_t>(combine_recv_buffer) - "
        b"reinterpret_cast<uint64_t>(workspace);\n"
        b"    auto& signals = *static_cast<__gm__ layout::EPSignals*>(workspace);\n",
        b"    const auto registered_base = "
        b"AscendC::ReadGmByPassDCache(device_context->scaleup_peer_ptrs + rank_idx);\n"
        b"    const auto combine_recv_buffer_offset = "
        b"reinterpret_cast<uint64_t>(combine_recv_buffer) - registered_base;\n"
        b"    (void)workspace;\n",
    )
    edits.replace(
        "guard_native_rank_prefix_for_frozen_sources",
        b"        const auto num_tokens = psum_num_recv_tokens_per_rank[src_rank_idx] "
        b"- recv_slot_idx;\n"
        b"        // apply a swizzle to vec-cores to ensure balanced jetty workload\n",
        b"""        const auto recv_slot_end = psum_num_recv_tokens_per_rank[src_rank_idx];
        const bool selected = src_rank_idx < kNumRanks / 2 and (expected_sources & (1u << src_rank_idx)) != 0;
        if (recv_slot_idx < 0 or recv_slot_end < recv_slot_idx or
            recv_slot_end - recv_slot_idx > kNumMaxTokensPerRank or
            (not selected and recv_slot_end != recv_slot_idx)) {
            record_error_and_trap(error_status, layout::kInvalidCommMetadata);
            return;
        }
        const auto num_tokens = recv_slot_end - recv_slot_idx;
        // apply a swizzle to vec-cores to ensure balanced jetty workload
""",  # noqa: E501
    )
    edits.replace(
        "drain_cs_and_publish_selected_done",
        b"        jetty.advance_sq(new_head - "
        b"static_cast<uint32_t>(ub->jetty_info.packed_head));\n"
        b"        jetty.ring_doorbell();\n"
        b"    }\n\n"
        b"    if constexpr (kDoBarrier)\n"
        b"        comm::scalar::barrier<\n"
        b"            kNumRanks, kNumRanks, kNumTimeoutCycles, true, false, true, "
        b"kNumVecCores, kNumVecCores>(\n"
        b"                signals.barrier_signals, *device_context, vec_core_idx, "
        b"rank_idx);\n",
        b"""        const auto old_head = static_cast<uint32_t>(ub->jetty_info.packed_head);
        const auto last_data = final_sqebb_idx - kNumWQEBBsPerToken;
        const auto wqe_addr = sq_base_addr + (last_data & (handle::kSQDepth - 1)) * handle::kNumWQEBBBytes;
        afd::ObserveCsPause(workspace, generation, vec_core_idx, afd::kAfdCsBeforeDoorbell,
                            sq_base_addr, wqe_addr, old_head, new_head);
        jetty.advance_sq(new_head - old_head);
        jetty.ring_doorbell();
        afd::ObserveCsPause(workspace, generation, vec_core_idx, afd::kAfdCsAfterDoorbell,
                            sq_base_addr, wqe_addr, old_head, new_head);
        jetty.template drain<kNumTimeoutCycles>();
        afd::ObserveCsPause(workspace, generation, vec_core_idx, afd::kAfdCsAfterDrain,
                            sq_base_addr, wqe_addr, old_head, new_head);
    }

    // Every piece drains before the next piece can reuse its local storage.
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    AscendC::SyncAll<true>();
    if (publish_done and vec_core_idx == 0) {
        const int relative_f = rank_idx - kNumRanks / 2;
        #pragma unroll
        for (int source_rank = 0; source_rank < kNumRanks / 2; ++source_rank) {
            if ((expected_sources & (1u << source_rank)) != 0) {
                const auto done_offset = reinterpret_cast<uint64_t>(&return_control->source[relative_f % 4].sector[relative_f / 4].generation)
                    - registered_base;
                auto* done = reinterpret_cast<__gm__ uint64_t*>(
                    AscendC::ReadGmByPassDCache(device_context->scaleup_peer_ptrs + source_rank) + done_offset);
                const auto member_generation = per_source_generation == nullptr ? generation :
                    AscendC::ReadGmByPassDCache(const_cast<__gm__ uint64_t*>(per_source_generation + source_rank));
                AscendC::WriteGmByPassDCache(done, member_generation);
            }
        }
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
""",  # noqa: E501
    )
    for seam, old, new in (
        (
            "dual_cs_peer_descriptor",
            b"&ub->peer_infos[task.rank_idx]",
            (
                b"&ub->peer_infos[kDaDual ? task.rank_idx % (kNumRanks / 2) : "
                b"task.rank_idx]"
            ),
        ),
        (
            "dual_cs_source_id",
            b"src_token_global_idx - task.rank_idx * kNumMaxTokensPerRank",
            (
                b"src_token_global_idx - (kDaDual ? task.rank_idx % (kNumRanks / 2) : "
                b"task.rank_idx) * kNumMaxTokensPerRank"
            ),
        ),
        (
            "dual_cs_remote_offset",
            b"peer_info_words[4] + combine_recv_buffer_offset + remote_offset;",
            (
                b"peer_info_words[4] + combine_recv_buffer_offset + remote_offset +\n"
                b"                    (kDaDual ? (da_base_slot + "
                b"task.rank_idx / (kNumRanks / 2)) * "
                b"da_window_stride : 0);"
            ),
        ),
        (
            "dual_cs_root_mask",
            b"(expected_sources >> (kNumRanks / 2)) == 0",
            (
                b"(uint64_t(expected_sources) >> "
                b"(kDaDual ? kNumRanks : kNumRanks / 2)) == 0"
            ),
        ),
        (
            "dual_cs_prefix_mask",
            b"src_rank_idx < kNumRanks / 2 and (expected_sources",
            b"(kDaDual or src_rank_idx < kNumRanks / 2) and (expected_sources",
        ),
        (
            "dual_cs_remote_count",
            b"if (src_rank_idx != rank_idx) {",
            b"if (kDaDual or src_rank_idx != rank_idx) {",
        ),
        (
            "dual_cs_wqe",
            b"const auto issue_wqe = task.rank_idx != rank_idx;",
            b"const auto issue_wqe = kDaDual or task.rank_idx != rank_idx;",
        ),
        (
            "dual_cs_scalar_local",
            b"const auto is_local = current_task.rank_idx == rank_idx;",
            b"const auto is_local = not kDaDual and current_task.rank_idx == rank_idx;",
        ),
        (
            "dual_cs_vector_local",
            b"const auto is_local = task.rank_idx == rank_idx;",
            b"const auto is_local = not kDaDual and task.rank_idx == rank_idx;",
        ),
        (
            "dual_cs_done_window",
            b"source_rank < kNumRanks / 2; ++source_rank)",
            b"source_rank < (kDaDual ? kNumRanks : kNumRanks / 2); ++source_rank)",
        ),
        (
            "dual_cs_done_address",
            b"device_context->scaleup_peer_ptrs + source_rank) + done_offset);",
            (
                b"device_context->scaleup_peer_ptrs + (kDaDual ? source_rank % "
                b"(kNumRanks / 2) : source_rank)) +\n"
                b"                    done_offset + (kDaDual ? (da_base_slot "
                b"+ source_rank / (kNumRanks / "
                b"2)) * da_window_stride : 0));"
            ),
        ),
        (
            "dual_cs_static_sq_bound",
            b"static_cast<int64_t>(kNumRanks - 1) *\n",
            b"static_cast<int64_t>(kDaDual ? kNumRanks : kNumRanks - 1) *\n",
        ),
    ):
        edits.replace(seam, old, new)
    edits.replace(
        "role_cs_peer_mask_arg",
        b"                        __gm__ layout::ErrorStatusSlot* error_status) {\n",
        b"                        __gm__ layout::ErrorStatusSlot* "
        b"error_status, uint32_t peer_mask) {\n",
    )
    edits.replace(
        "role_cs_load_selected_peers_only",
        b"            error_status);\n"
        b"        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);\n",
        b"            error_status, expected_sources | (kDaDual ? "
        b"expected_sources >> (kNumRanks / 2) : 0));\n"
        b"        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);\n",
    )
    if os.environ.get("AFD_CAM_V2_MESH") == "1":
        stage_mesh_send(edits)
    return edits.finish()


# Native interleaves tasks from multiple sources on one SQ. Mesh channels bind
# the local SQ/CQ and the remote transport descriptor to the same physical peer.
def stage_mesh_send(edits: SourceEdits) -> None:
    # ### PATCH START: peer-local CombineSend queues
    edits.replace(
        "mesh_cs_queue_storage",
        b"    handle::HcommJettyInfo jetty_info;\n",
        b"""    struct PeerQueue {
        handle::HcommJettyInfo info;
        uint32_t next_sqebb;
        uint32_t before_final_head;
        int issued_tasks;
    };
    PeerQueue queues[kNumRanks / 2];
""",
    )
    edits.replace(
        "mesh_cs_queue_ub_budget",
        b"static_cast<int>(sizeof(handle::HcommJettyInfo))",
        b"(kNumRanks / 2) * static_cast<int>(sizeof(PeerQueue))",
    )
    edits.replace_block(
        "mesh_cs_load_matching_channel",
        b"template <int kNumRanks>\n__simt_vf__",
        b"template <int kNumRanks, int kFfnRanks, int kNumTopk, int kHidden,",
        b"""template <int kNumSourceSlots, int kNumVecCores, typename ub_layout_t>
__simt_vf__ __aicore__ __launch_bounds__(kNumSourceSlots * warpSize)
void load_combine_peers(__ubuf__ ub_layout_t* ub, __gm__ const uint64_t* jetties, const int vec_core_idx,
                        __gm__ layout::ErrorStatusSlot* error_status, const uint32_t peer_mask) {
    const auto thread_idx = static_cast<int>(threadIdx.x);
    const auto peer = thread_idx / warpSize;
    const auto lane = thread_idx % warpSize;
    if ((peer_mask & (1u << peer)) == 0)
        return;
    const auto channel = peer * kNumVecCores + vec_core_idx;
    handle::HcommJettyInfo::load_jetty_info(&ub->queues[peer].info, jetties, channel, lane, error_status);
    if (lane == 0)
        handle::HcommPeerInfo::load_peer_info(ub->peer_infos + peer, jetties, channel, error_status);
}

""",  # noqa: E501
    )
    edits.replace_block(
        "mesh_cs_bound_physical_peers",
        b"    handle::HcommJetty jetty(&ub->jetty_info, nullptr,",
        b"    const auto remaining_tokens = ub->remaining_tokens;",
        b"""    constexpr int kNumSourceSlots = kNumRanks / 2;
    EP_STATIC_ASSERT(kNumVecCores == AfdNativeCapacity::kVectorCores);
    const uint32_t sources = expected_sources | (kDaDual ? expected_sources >> kNumSourceSlots : 0);
    const uint32_t physical_sources = sources & ((1u << kNumSourceSlots) - 1);
    if (vec_core_idx >= kNumVecCores or
        (uint64_t(physical_sources) >> (kNumMaxScaleupRanks / kNumVecCores)) != 0) {
        record_error_and_trap(error_status, layout::kInvalidCommMetadata);
        return;
    }
    Bitset<kNumRanks> active_ranks = {};
    uint32_t active_peers = 0;
    int num_total_tasks = 0;

""",  # noqa: E501
    )
    edits.replace_block(
        "mesh_cs_active_peers",
        b"        if (num_iters > 0)\n            active_ranks.set(src_rank_idx);",
        b"    // Stagger the round-robin peer order",
        b"""        if (num_iters > 0) {
            active_ranks.set(src_rank_idx);
            // DA windows share one physical channel but retain distinct task ranks.
            active_peers |= 1u << (src_rank_idx % kNumSourceSlots);
            num_total_tasks += math::ceil_div(num_iters, kNumTokensPerTask);
        }
    }

""",  # noqa: E501
    )
    edits.replace_block(
        "mesh_cs_initialize_active_queues",
        b"    const auto sq_base_addr = kNumRanks > 1 ?",
        b"    uint32_t fetched_sq_ends[kNumStages];",
        b"""    if (active_peers != 0) {
        asc_vf_call<load_combine_peers<kNumSourceSlots, kNumVecCores, UBLayout>>(
            dim3(kNumSourceSlots * warpSize, 1, 1), ub, device_context->scaleup_jetties, vec_core_idx,
            error_status, active_peers);
        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    }
    for (int peer = 0; peer < kNumSourceSlots; ++peer) {
        if ((active_peers & (1u << peer)) == 0)
            continue;
        auto* queue = &ub->queues[peer];
        queue->next_sqebb = static_cast<uint32_t>(queue->info.packed_head);
        queue->issued_tasks = 0;
        if (queue->next_sqebb % kSQEBBAlignment != 0)
            record_error_and_trap(error_status, layout::kSQAlignmentError);
        auto tasks = math::ceil_div(remaining_tokens[peer], kNumTokensPerTask);
        if constexpr (kDaDual)
            tasks += math::ceil_div(remaining_tokens[peer + kNumSourceSlots], kNumTokensPerTask);
        if (static_cast<int64_t>(tasks) * kNumWQEBBsPerTask + kSQEBBAlignment > handle::kSQDepth)
            record_error_and_trap(error_status, layout::kSQCapacityExceeded);
    }
    HiddenReducer reducer(&ub->hidden);
    CombineTask fetched_tasks[kNumStages];
""",  # noqa: E501
    )
    edits.replace(
        "mesh_cs_wqe_sq",
        b"ub->jetty_info.sq_base_addr +",
        b"ub->queues[task.rank_idx % (kNumRanks / 2)].info.sq_base_addr +",
    )
    edits.replace(
        "mesh_cs_task_head",
        b"        const auto task_sqebb_idx = next_remote_sqebb_idx;",
        b"        auto* queue = &ub->queues[task.rank_idx % kNumSourceSlots];\n"
        b"        const auto task_sqebb_idx = queue->next_sqebb;",
    )
    edits.replace(
        "mesh_cs_advance_task_head",
        b"            next_remote_sqebb_idx += task.num_tokens * kNumWQEBBsPerToken;\n"
        b"        fetched_sq_ends[stage_idx] = next_remote_sqebb_idx;",
        b"            queue->next_sqebb += task.num_tokens * kNumWQEBBsPerToken;\n"
        b"        fetched_sq_ends[stage_idx] = queue->next_sqebb;",
    )
    edits.replace(
        "mesh_cs_doorbell_counter",
        b"    int num_issued_remote_tasks = 0;\n    uint8_t stage_idx = 0;",
        b"    uint8_t stage_idx = 0;",
    )
    edits.replace(
        "mesh_cs_doorbell_queue",
        b"        if (not is_local and (++ num_issued_remote_tasks % kNumTasksPerDoorbell == 0)) {\n",  # noqa: E501
        b"""        const auto peer = current_task.rank_idx % kNumSourceSlots;
        auto* queue = &ub->queues[peer];
        if (not is_local and (++queue->issued_tasks % kNumTasksPerDoorbell == 0)) {
            handle::HcommJetty jetty(&queue->info, nullptr, nullptr, peer * kNumVecCores + vec_core_idx, error_status);
""",  # noqa: E501
    )
    edits.replace_block(
        "mesh_cs_final_nop_per_queue",
        b"    // Append a strong-order NOP requesting CQE;",
        b"        const auto new_head = math::align(final_sqebb_idx",
        b"""    // Post a strong-order NOP on every nonempty SQ before polling any CQ.
    for (int peer = 0; peer < kNumSourceSlots; ++peer) {
        if ((active_peers & (1u << peer)) == 0)
            continue;
        auto* queue = &ub->queues[peer];
        handle::HcommJetty jetty(&queue->info, nullptr, nullptr, peer * kNumVecCores + vec_core_idx, error_status);
        const auto sq_base_addr = reinterpret_cast<__gm__ uint8_t*>(queue->info.sq_base_addr);
        const auto final_sqebb_idx = queue->next_sqebb;
""",  # noqa: E501
    )
    edits.replace(
        "mesh_cs_capture_doorbell_head",
        b"        const auto old_head = static_cast<uint32_t>(ub->jetty_info.packed_head);\n",  # noqa: E501
        b"        const auto old_head = static_cast<uint32_t>(queue->info.packed_head);\n"  # noqa: E501
        b"        queue->before_final_head = old_head;\n",
    )
    edits.replace(
        "mesh_cs_drain_all_before_receipts",
        b"        jetty.template drain<kNumTimeoutCycles>();\n",
        b"""    }
    for (int peer = 0; peer < kNumSourceSlots; ++peer) {
        if ((active_peers & (1u << peer)) == 0)
            continue;
        auto* queue = &ub->queues[peer];
        handle::HcommJetty jetty(&queue->info, nullptr, nullptr, peer * kNumVecCores + vec_core_idx, error_status);
        const auto sq_base_addr = reinterpret_cast<__gm__ uint8_t*>(queue->info.sq_base_addr);
        const auto last_data = queue->next_sqebb - kNumWQEBBsPerToken;
        const auto wqe_addr = sq_base_addr + (last_data & (handle::kSQDepth - 1)) * handle::kNumWQEBBBytes;
        const auto old_head = queue->before_final_head;
        const auto new_head = static_cast<uint32_t>(queue->info.packed_head);
        jetty.template drain<kNumTimeoutCycles>();
""",  # noqa: E501
    )
    # ### PATCH END: peer-local CombineSend queues


def transform_recv(original: bytes) -> tuple[bytes, list[str]]:
    edits = SourceEdits(COMBINE_RECV, original)
    edits.add_protocol_includes()
    edits.replace(
        "decode_combine_geometry",
        b"template <bool kOutputFP32, int kNumRanks, int kNumExperts, int kNumTopk,",
        b"template <bool kOutputFP32, int kWireId, int kNumExperts, int kNumTopk,",
    )
    edits.replace(
        "aot_cr_callable_signature",
        b"__global__ __vector__ void combine_reduce_epilogue_impl(\n",
        b"__aicore__ __forceinline__ void afd_combine_recv_impl(\n",
    )
    edits.replace(
        "compact_pa_cr_template",
        b"          int kNumHiddenBytes = kHidden * "
        b"static_cast<int>(sizeof(bfloat16_t))>\n",
        b"          bool kPaDeviceReturn = false,\n"
        b"          int kNumHiddenBytes = kHidden * "
        b"static_cast<int>(sizeof(bfloat16_t))>\n",
    )
    edits.replace(
        "logical_expert_count",
        b"kNumExperts % kNumRanks == 0",
        b"kNumExperts % afd::FfnCount<kWireId>() == 0",
    )
    edits.replace(
        "logical_expert_for_rank_dedup",
        b"            if (expert_idx < 0)\n"
        b"                continue;\n"
        b"            const auto dst_rank_idx = expert_idx / "
        b"(kNumExperts / kNumRanks);\n",
        b"""            if (expert_idx == -1)
                continue;
            if (expert_idx < 0 or expert_idx >= kNumExperts) {
                record_error_and_trap(layout::DeviceContext::get_error_status(*device_context),
                    layout::kInvalidCommMetadata);
                return;
            }
            const auto dst_rank_idx = expert_idx / (kNumExperts / afd::FfnCount<kWireId>());
""",  # noqa: E501
    )
    edits.replace(
        "compact_pa_cr_address",
        b"            if constexpr (kNumRanks < kNumTopk) {\n"
        b"                const auto expert_idx = combined_topk_idx[token_idx * "
        b"kNumTopk + slot_idx];\n"
        b"                slot_group_idx = expert_idx / (kNumExperts / kNumRanks);\n"
        b"            }\n",
        b"""            if constexpr (kPaDeviceReturn ? afd::FfnCount<kWireId>() <= kNumTopk : kNumRanks < kNumTopk) {
                const auto expert_idx = combined_topk_idx[token_idx * kNumTopk + slot_idx];
                slot_group_idx = expert_idx / (kNumExperts / afd::FfnCount<kWireId>());
                if constexpr (!kPaDeviceReturn) slot_group_idx += afd::FfnStart<kWireId>();
            }
""",  # noqa: E501
    )
    edits.replace(
        "receiver_completion_arguments",
        b"    __gm__ void* workspace,\n"
        b"    __gm__ void* device_context_ptr,\n"
        b"    const int rank_idx,\n"
        b"    const int num_combined_tokens) {\n",
        b"    __gm__ void* workspace,\n"
        b"    __gm__ void* device_context_ptr,\n"
        b"    const __gm__ afd::AfdReturnControl* return_control,\n"
        b"    const int rank_idx,\n"
        b"    const int num_combined_tokens,\n"
        b"    const uint32_t expected_f_mask,\n"
        b"    const uint64_t generation) {\n"
        b"    constexpr int kNumRanks = AfdNativeCapacity::RankSpan(kWireId);\n",
    )
    edits.replace(
        "wait_for_selected_f_generations",
        b"    if constexpr (kDoBarrier)\n"
        b"        comm::scalar::barrier<\n"
        b"            kNumRanks, kNumRanks, kNumTimeoutCycles, true, false, true, "
        b"kNumVecCores, kNumVecCores>(\n"
        b"                static_cast<__gm__ "
        b"layout::EPSignals*>(workspace)->barrier_signals, *device_context, "
        b"vec_core_idx, rank_idx);\n",
        b"""    (void)workspace;
    EP_STATIC_ASSERT(AfdNativeCapacity::ValidWorld(kWireId));
    EP_STATIC_ASSERT(not kDoBarrier);
    EP_DEVICE_ASSERT(rank_idx >= 0 and rank_idx < afd::FfnStart<kWireId>());
    EP_DEVICE_ASSERT(return_control != nullptr and generation != 0);
    EP_DEVICE_ASSERT((expected_f_mask >> afd::FfnCount<kWireId>()) == 0);
    if (expected_f_mask != 0) {
        // For DA every consumer checks all selected F before reading any row.
        // Core zero participates even with zero tokens. PA has a separate ledger.
        if (kPaDeviceReturn or vec_core_idx == 0) {
            uint32_t remaining = expected_f_mask;
            const auto error_status = layout::DeviceContext::get_error_status(*device_context);
            comm::scalar::timeout_while<kNumTimeoutCycles>([&](const bool&) __aicore__ {
                #pragma unroll
                for (int relative_f = 0; relative_f < afd::FfnCount<kWireId>(); ++relative_f) {
                    const uint32_t bit = 1u << relative_f;
                    const auto* done = &return_control->source[relative_f % 4].sector[relative_f / 4].generation;
                    if ((remaining & bit) != 0 and
                        AscendC::ReadGmByPassDCache(const_cast<__gm__ uint64_t*>(done)) == generation)
                        remaining &= ~bit;
                }
                return remaining == 0;
            }, 0, error_status);
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        }
        if constexpr (not kPaDeviceReturn)
            AscendC::SyncAll<true>();
    }
""",  # noqa: E501
    )
    return edits.finish()


def stage_combine(source: Path, output: Path) -> None:
    if any((output / name).exists() for name in ("deep_ep", MANIFEST_NAME, DIFF_NAME)):
        raise FileExistsError("Stage Native CS/CR into a fresh include directory")

    todo = list(NATIVE_BLOBS)
    originals: dict[str, bytes] = {}
    while todo:
        name = todo.pop()
        if name in originals:
            continue
        originals[name] = subprocess.check_output(
            ["git", "-C", str(source), "show", f"{NATIVE_REVISION}:{NATIVE_ROOT}{name}"]
        )
        todo.extend(
            match.decode("ascii") for match in NATIVE_INCLUDE.findall(originals[name])
        )

    for name, pinned_blob in NATIVE_BLOBS.items():
        data = originals[name]
        actual_blob = hashlib.sha1(
            f"blob {len(data)}\x00".encode("ascii") + data
        ).hexdigest()
        if actual_blob != pinned_blob:
            raise RuntimeError(
                f"{name}: expected pinned blob {pinned_blob}, got {actual_blob}"
            )

    send, send_seams = transform_send(originals[COMBINE_SEND])
    recv, recv_seams = transform_recv(originals[COMBINE_RECV])
    staged = {COMBINE_SEND: send, COMBINE_RECV: recv}
    manifest = {}
    for name, before in sorted(originals.items()):
        after = staged.get(name, before)
        destination = output / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(after)
        manifest[name] = {
            "original_sha256": hashlib.sha256(before).hexdigest(),
            "staged_sha256": hashlib.sha256(after).hexdigest(),
        }

    with (output / DIFF_NAME).open("wb") as stream:
        for name, after in staged.items():
            stream.writelines(
                difflib.diff_bytes(
                    difflib.unified_diff,
                    originals[name].splitlines(keepends=True),
                    after.splitlines(keepends=True),
                    fromfile=f"a/{name}".encode(),
                    tofile=f"b/{name}".encode(),
                )
            )
    (output / MANIFEST_NAME).write_text(
        json.dumps(
            {
                "revision": NATIVE_REVISION,
                "blobs": NATIVE_BLOBS,
                "seams": {COMBINE_SEND: send_seams, COMBINE_RECV: recv_seams},
                "headers": manifest,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Repository containing the fixed Native Git object",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Fresh AFD CS/CR include directory"
    )
    options = parser.parse_args()
    stage_combine(options.source, options.output)
