#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Stage the pinned Native AIV combine path with synchronous AFD completion."""

import argparse
import difflib
import hashlib
import json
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
            b"(uint64_t(expected_sources) >> "
            b"(kDaDual ? kNumRanks : kNumRanks / 2)) == 0",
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
    # The scalar reducer can store into a peer's registered UB_MEM mapping.
    # Use the same compact slot for the weight sidecar and the hidden row.
    edits.replace(
        "mesh_cs_return_slot",
        b"struct CombineTask {\n",
        b"""template <int kNumRanks, int kNumTopk, int kFfnRanks, bool kPaDeviceReturn,
          int kReturnTokensPerRank, int kNumMaxTokensPerRank>
constexpr EP_INLINE int64_t mesh_return_slot(int rank, int source, int global_token,
                                             int master, int round_base) {
    const int group = kPaDeviceReturn ? (kFfnRanks <= kNumTopk ? rank - kNumRanks / 2 : master)
                                      : (kNumRanks < kNumTopk ? rank : master);
    const int token = global_token - (source % (kNumRanks / 2)) * kNumMaxTokensPerRank;
    return static_cast<int64_t>(group) * kReturnTokensPerRank + token +
           (kPaDeviceReturn ? round_base : 0);
}

struct CombineTask {
""",  # noqa: E501
    )
    edits.replace(
        "mesh_cs_window",
        b"    handle::HcommJetty jetty(&ub->jetty_info, nullptr,\n"
        b"                             kNumRanks > 1 ? device_context->scaleup_jetties : nullptr, vec_core_idx,\n"  # noqa: E501
        b"                             error_status);\n"
        b"    if constexpr (kNumRanks > 1) {\n",
        b"""    const bool direct = AscendC::ReadGmByPassDCache(
        device_context->scaleup_jetties + afd::kAfdTransportIndex) == afd::kAfdMeshTransport;
    const auto return_window = [&](int source) __aicore__ {
        if (!direct)
            return combine_recv_buffer;
        const int peer = source % (kNumRanks / 2);
        const auto delta = kDaDual ? (da_base_slot + source / (kNumRanks / 2)) * da_window_stride : 0;
        return reinterpret_cast<__gm__ uint8_t*>(
            AscendC::ReadGmByPassDCache(device_context->scaleup_peer_ptrs + peer) +
            combine_recv_buffer_offset + delta);
    };
    handle::HcommJetty jetty(&ub->jetty_info, nullptr,
                             direct ? nullptr : device_context->scaleup_jetties, vec_core_idx, error_status);
    if (!direct) {
""",  # noqa: E501
    )
    edits.replace(
        "mesh_cs_no_sq",
        b"    const auto sq_base_addr = kNumRanks > 1 ? reinterpret_cast<__gm__ uint8_t*>(ub->jetty_info.sq_base_addr) : nullptr;\n"  # noqa: E501
        b"    const auto sq_head = kNumRanks > 1 ? static_cast<uint32_t>(ub->jetty_info.packed_head) : 0;\n",  # noqa: E501
        b"""    const auto sq_base_addr = direct ? nullptr : reinterpret_cast<__gm__ uint8_t*>(ub->jetty_info.sq_base_addr);
    const auto sq_head = direct ? 0u : static_cast<uint32_t>(ub->jetty_info.packed_head);
""",  # noqa: E501
    )
    edits.replace(
        "mesh_cs_weight_address",
        b"""            const auto is_local = not kDaDual and task.rank_idx == rank_idx;
            const auto slot_group_idx = kNumRanks < kNumTopk ? rank_idx : master_topk_idx;
            const auto src_token_idx = src_token_global_idx - rank_idx * kNumMaxTokensPerRank;
            const auto local_slot_idx = static_cast<int64_t>(slot_group_idx) * kNumMaxTokensPerRank + src_token_idx;
""",  # noqa: E501
        b"""            const auto is_local = !issue_wqe;
            const auto local_slot_idx = mesh_return_slot<kNumRanks, kNumTopk, kFfnRanks,
                kPaDeviceReturn, kReturnTokensPerRank, kNumMaxTokensPerRank>(
                    rank_idx, task.rank_idx, src_token_global_idx, master_topk_idx, return_round_base);
""",  # noqa: E501
    )
    edits.replace(
        "mesh_cs_hidden_address",
        b"""            const auto src_token_idx = meta[kNumTopk] - rank_idx * kNumMaxTokensPerRank;
            const auto subslot_idx = kNumRanks < kNumTopk ? rank_idx : meta[kNumTopk + 1];
            const auto combine_slot_idx = subslot_idx * kNumMaxTokensPerRank + src_token_idx;
""",  # noqa: E501
        b"""            const auto combine_slot_idx = mesh_return_slot<kNumRanks, kNumTopk, kFfnRanks,
                kPaDeviceReturn, kReturnTokensPerRank, kNumMaxTokensPerRank>(
                    rank_idx, current_task.rank_idx, meta[kNumTopk], meta[kNumTopk + 1], return_round_base);
""",  # noqa: E501
    )
    for seam, old, new in (
        (
            "mesh_cs_skip_wqe",
            b"const auto issue_wqe = kDaDual or task.rank_idx != rank_idx;",
            b"const auto issue_wqe = !direct;",
        ),
        (
            "mesh_cs_weights",
            b"ub, src_metadata, x, send_buffer, combine_recv_buffer, topk_weight_u32,",
            b"ub, src_metadata, x, send_buffer, return_window(task.rank_idx), topk_weight_u32,",  # noqa: E501
        ),
        (
            "mesh_cs_reduce",
            b"const auto is_local = not kDaDual and current_task.rank_idx == rank_idx;",
            b"const auto is_local = direct;",
        ),
        (
            "mesh_cs_hidden",
            b"combine_recv_buffer + static_cast<int64_t>(combine_slot_idx) * kNumTokenBytes",  # noqa: E501
            b"return_window(current_task.rank_idx) + combine_slot_idx * kNumTokenBytes",
        ),
        (
            "mesh_cs_skip_drain",
            b"    if (num_remote_tasks > 0) {\n",
            b"    if (!direct and num_remote_tasks > 0) {\n",
        ),
    ):
        edits.replace(seam, old, new)
    return edits.finish()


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
