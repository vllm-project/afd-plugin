#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Stage the pinned Native AIV dispatch path with the synchronous AFD DS seams."""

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
NATIVE_DS = "deep_ep/impls/ep/dispatch.hpp"
NATIVE_DS_BLOB = "0f52d48571c5d101958faf6084354561afc6bea5"
NATIVE_INCLUDE = re.compile(rb"^\s*#include\s*<(deep_ep/[^>]+)>", re.M)
MANIFEST_NAME = "native_ep_ds_sources.json"
DIFF_NAME = "native_ep_ds_source.diff"


def read_native(source: Path, name: str) -> bytes:
    return subprocess.check_output(
        ["git", "-C", str(source), "show", f"{NATIVE_REVISION}:{NATIVE_ROOT}{name}"]
    )


def transform_dispatch(original: bytes) -> tuple[bytes, list[str]]:
    """Require one match per seam and reverse every edit back to exact Git bytes."""
    staged = original
    edits: list[tuple[str, bytes, bytes]] = []

    def replace(name: str, old: bytes, new: bytes) -> None:
        nonlocal staged
        if staged.count(old) != 1:
            raise RuntimeError(
                f"Pinned Native dispatch seam {name!r} did not match exactly once"
            )
        staged = staged.replace(old, new)
        edits.append((name, old, new))

    def replace_span(name: str, first: bytes, following: bytes, new: bytes) -> None:
        if staged.count(first) != 1 or staged.count(following) != 1:
            raise RuntimeError(
                f"Pinned Native dispatch span {name!r} has ambiguous anchors"
            )
        start = staged.index(first)
        end = staged.index(following)
        if start >= end:
            raise RuntimeError(
                f"Pinned Native dispatch span {name!r} has reversed anchors"
            )
        replace(name, staged[start:end], new)

    replace(
        "control_plane_include",
        b"#include <deep_ep/common/simt.hpp>\n",
        b"#include <deep_ep/common/simt.hpp>\n#include "
        b'"afd_native_dispatch_protocol.hpp"\n',
    )
    replace(
        "source_worker_signature",
        b"void simt_persistent_worker(\n"
        b"    const layout::EPWorkspaceLayout workspace_layout, const "
        b"layout::EPWorkspaceLayout host_workspace_layout,\n"
        b"    __ubuf__ ub_layout_t* ub_layout,\n"
        b"    __gm__ const uint8_t* x, __gm__ const uint8_t* metadata_send_buffer,\n"
        b"    __gm__ const layout::DeviceContext* device_context,\n"
        b"    __gm__ const int64_t* topk_idx,\n"
        b"    __gm__ int* cumulative_local_expert_recv_stats,\n"
        b"    __gm__ int* psum_num_recv_tokens_per_rank,\n"
        b"    __gm__ int* psum_num_recv_tokens_per_expert, __gm__ int* "
        b"num_unaligned_recv_tokens_per_expert,\n",
        b"void simt_persistent_worker(\n"
        b"    const layout::EPWorkspaceLayout workspace_layout,\n"
        b"    __ubuf__ ub_layout_t* ub_layout,\n"
        b"    __gm__ const uint8_t* x, __gm__ const uint8_t* metadata_send_buffer,\n"
        b"    __gm__ const layout::DeviceContext* device_context,\n"
        b"    __gm__ const int64_t* topk_idx,\n"
        b"    __gm__ afd::AfdDispatchControl* dispatch_control,\n",
    )
    replace(
        "validate_afd_route_before_narrowing",
        b"                if (group_lane_idx < kNumTopk)\n"
        b"                    dst_expert_idx = static_cast<int>(topk_idx[token_idx * "
        b"kNumTopk + group_lane_idx]);\n",
        b"""                if (group_lane_idx < kNumTopk) {
                    const int64_t expert_idx = topk_idx[token_idx * kNumTopk + group_lane_idx];
                    if (expert_idx != -1 and (expert_idx < 0 or expert_idx >= kNumExperts))
                        record_error_and_trap_simt(error_status, layout::kInvalidCommMetadata);
                    else
                        dst_expert_idx = static_cast<int>(expert_idx);
                }
""",  # noqa: E501
    )
    # Keep histogram indices in the model domain. Convert to a world rank
    # only at the peer lookup. AFD never enters the cached dispatch path.
    replace(
        "logical_expert_destination",
        b"auto dst_rank_idx = dst_expert_idx >= 0 ? dst_expert_idx / "
        b"kNumExpertsPerRank : -1;",
        b"auto dst_rank_idx = dst_expert_idx >= 0 ? "
        b"(kNumRanks - kNumExperts / kNumExpertsPerRank) + "
        b"dst_expert_idx / kNumExpertsPerRank : -1;",
    )
    replace(
        "split_aiv_and_peer_tables",
        b"    if (thread_idx < kNumRanks and thread_idx != rank_idx)\n"
        b"        handle::HcommPeerInfo::load_peer_info(ub_layout->peer_info + "
        b"thread_idx, device_context->scaleup_jetties,\n"
        b"                              thread_idx < rank_idx ? thread_idx : "
        b"thread_idx - 1, error_status);\n",
        b"    if (thread_idx >= (kNumRanks - kNumExperts / kNumExpertsPerRank) "
        b"and thread_idx < "
        b"kNumRanks)\n"
        b"        handle::HcommPeerInfo::load_peer_info(ub_layout->peer_info + "
        b"thread_idx, device_context->scaleup_jetties,\n"
        b"            afd::kAfdPeerTableOffset + (thread_idx < rank_idx ? thread_idx : "
        b"thread_idx - 1), error_status);\n",
    )
    replace_span(
        "source_token_counts",
        b"    if constexpr (not kCachedMode) {\n        // scatter rank counts to "
        b"remote ranks\n",
        b"    // Write SQEs\n",
        b"""    // Use the Native AIV that owns the completed prefix for each physical F.
    for (int peer_idx = vec_core_idx + thread_idx * kNumVecCores; peer_idx < kNumRanks; peer_idx += kNumVecCores * kNumThreads) {
        if (peer_idx < (kNumRanks - kNumExperts / kNumExpertsPerRank))
            continue;
        auto* count = layout::get_sym_ptr(
            workspace_layout.get_barrier_signals(), *device_context,
            &dispatch_control->source[rank_idx].token_count.value, peer_idx);
        asc_stcg(count, static_cast<uint32_t>(ub_layout->rank_psum[peer_idx]));
        asc_threadfence();
    }

""",  # noqa: E501
    )
    replace_span(
        "source_expert_counts",
        b"    if constexpr (kCachedMode)\n        return;\n\n    // Expert reduction: "
        b"wait for all vector cores",
        b"    // Expert reduction: wait for all ranks' arrival\n",
        b"""    // Preserve Native's per-AIV histogram and local reduction. Each A owns
    // its source row at F, so complete counts, including zero, overwrite it.
    if (vec_core_idx == 0 and thread_idx < kNumExperts) {
        const auto status = reduction::simt::wait_ready(
            workspace_layout.get_local_expert_histogram_ptr(thread_idx), kNumVecCores);
        const auto ffn_rank = thread_idx / kNumExpertsPerRank;
        const auto dst_rank_idx = (kNumRanks - kNumExperts / kNumExpertsPerRank) + ffn_rank;
        {
            const auto dst_expert_idx = thread_idx - ffn_rank * kNumExpertsPerRank;
            auto* count = layout::get_sym_ptr(
                workspace_layout.get_barrier_signals(), *device_context,
                &dispatch_control->source[rank_idx].expert_counts.value[dst_expert_idx], dst_rank_idx);
            asc_stcg(count, static_cast<uint32_t>(reduction::get_reduction_value(status)));
            asc_threadfence();
        }
        *workspace_layout.get_local_expert_histogram_ptr(thread_idx) = 0;
    }

""",  # noqa: E501
    )
    replace_span(
        "move_receiver_fold_out_of_ds",
        b"    // Expert reduction: wait for all ranks' arrival\n",
        b"}\n\ntemplate <int kNumRanks, int kNumExperts, int kNumTopk,\n",
        b"    // F computes the transaction-specific receiver prefixes after selected "
        b"A sources arrive.\n",
    )
    replace(
        "aot_callable_signature",
        b"__global__ __vector__ void dispatch_impl(\n"
        b"    __gm__ void* x, __gm__ sf_pack_t* sf,\n"
        b"    __gm__ int64_t* topk_idx, __gm__ float* topk_weights,\n"
        b"    __gm__ uint8_t* metadata_send_buffer,\n"
        b"    __gm__ int* cumulative_local_expert_recv_stats,\n"
        b"    __gm__ int* psum_num_recv_tokens_per_rank,\n"
        b"    __gm__ int* psum_num_recv_tokens_per_expert, __gm__ int* "
        b"num_unaligned_recv_tokens_per_expert,\n"
        b"    __gm__ int* dst_buffer_slot_idx, __gm__ int* dst_gsge_idx,\n"
        b"    __gm__ void* buffer, __gm__ void* workspace, __gm__ void* "
        b"host_workspace,\n"
        b"    __gm__ void* device_context_ptr,\n"
        b"    const int rank_idx,\n",
        b"__aicore__ __forceinline__ void afd_dispatch_send_impl(\n"
        b"    __gm__ void* x, __gm__ sf_pack_t* sf,\n"
        b"    __gm__ int64_t* topk_idx, __gm__ float* topk_weights,\n"
        b"    __gm__ uint8_t* metadata_send_buffer,\n"
        b"    __gm__ int* dst_buffer_slot_idx, __gm__ int* dst_gsge_idx,\n"
        b"    __gm__ void* buffer, __gm__ void* workspace,\n"
        b"    __gm__ void* device_context_ptr,\n"
        b"    __gm__ afd::AfdDispatchControl* dispatch_control,\n"
        b"    const uint64_t generation,\n"
        b"    const uint32_t model_layer,\n"
        b"    const uint64_t pa_base_generation, const uint64_t pa_round_index,\n"
        b"    const uint64_t pa_microbatch_tokens, const uint64_t pa_round_tokens,\n"
        b"    const int rank_idx,\n",
    )
    replace(
        "decode_dispatch_geometry",
        b"template <int kNumRanks, int kNumExperts, int kNumTopk,\n",
        b"template <int kWireId, int kNumExperts, int kNumTopk,\n",
    )
    replace(
        "dispatch_rank_span",
        b"    const int sf_hidden_stride) {\n",
        b"    const int sf_hidden_stride) {\n"
        b"    constexpr int kNumRanks = AfdNativeCapacity::RankSpan(kWireId);\n",
    )
    replace(
        "afd_scope_contract",
        b"    EP_STATIC_ASSERT(kNumRanks <= kNumMaxEPRanks);\n"
        b"    EP_STATIC_ASSERT(kNumExperts % kNumRanks == 0);\n",
        b"    EP_STATIC_ASSERT(kNumRanks <= kNumMaxEPRanks);\n"
        b"    EP_STATIC_ASSERT(kNumExperts < 512 and kNumExperts % "
        b"afd::FfnCount<kWireId>() == 0);\n"
        b"    EP_STATIC_ASSERT(AfdNativeCapacity::ValidWorld(kWireId));\n"
        b"    EP_STATIC_ASSERT(kNumExperts / afd::FfnCount<kWireId>() <= "
        b"afd::kAfdMaxExpertsPerRank);\n"
        b"    EP_STATIC_ASSERT(not kCachedMode and not kDoCPUSync and not "
        b"kDoBarrier);\n"
        b"    EP_DEVICE_ASSERT(0 <= rank_idx and rank_idx < "
        b"afd::FfnStart<kWireId>());\n"
        b"    EP_DEVICE_ASSERT(dispatch_control != nullptr and generation != 0);\n",
    )
    replace(
        "remove_host_workspace",
        b"    const auto host_workspace_layout = "
        b"layout::EPWorkspaceLayout(host_workspace);\n",
        b"    // AFD count publication uses the symmetric device control plane.\n",
    )
    replace_span(
        "skip_native_interrank_entry_barrier",
        b"    // Barrier before dispatch\n",
        b"    // Do notify, SQE writes and local copy pipeline using a SIMT persistent "
        b"worker\n",
        b"    // Independent A ranks do not rendezvous before posting this "
        b"dispatch.\n\n",
    )
    replace(
        "pass_device_control_to_worker",
        b"            workspace_layout, host_workspace_layout, ub_layout,\n"
        b"            static_cast<__gm__ const uint8_t*>(x), metadata_send_buffer,\n"
        b"            device_context,\n"
        b"            topk_idx, cumulative_local_expert_recv_stats,\n"
        b"            psum_num_recv_tokens_per_rank, psum_num_recv_tokens_per_expert, "
        b"num_unaligned_recv_tokens_per_expert,\n",
        b"            workspace_layout, ub_layout,\n"
        b"            static_cast<__gm__ const uint8_t*>(x), metadata_send_buffer,\n"
        b"            device_context,\n"
        b"            topk_idx, dispatch_control,\n",
    )
    replace(
        "drain_and_publish",
        b"        jetty.ring_doorbell();\n"
        b"    }\n"
        b"\n"
        b"    // benchmark only: wait for all urma traffic to measure URMA latency\n"
        b"    if constexpr (kDoBarrier)\n"
        b"        comm::scalar::barrier<\n"
        b"            kNumRanks, kNumRanks, kNumTimeoutCycles, true, true, true, "
        b"kNumVecCores, kNumJetties>(\n"
        b"                workspace_layout.get_barrier_signals(), *device_context, "
        b"vec_core_idx, rank_idx);\n",
        b"""        jetty.ring_doorbell();
        jetty.template drain<kNumTimeoutCycles>();
    }

    // One writer per target peer. Keep the local all-AIV completion fence.
    const bool publisher = vec_core_idx < afd::FfnCount<kWireId>();
    const int peer_idx = vec_core_idx + afd::FfnStart<kWireId>();
    // Only generation publishes Ready. Initialize other fields before the join
    // just like the per-peer counts. The same writer issues both stores.
    __gm__ uint64_t* release_word = nullptr;
    if (publisher) {
            auto* remote = layout::get_sym_ptr(
                workspace_layout.get_barrier_signals(), *device_context,
                &dispatch_control->source[rank_idx].ready, peer_idx);
            AscendC::WriteGmByPassDCache(&remote->model_layer, static_cast<uint64_t>(model_layer));
            if (pa_base_generation != 0) {
                AscendC::WriteGmByPassDCache(&remote->pa_base_generation, pa_base_generation);
                AscendC::WriteGmByPassDCache(&remote->pa_round_index, pa_round_index);
                AscendC::WriteGmByPassDCache(&remote->pa_microbatch_tokens, pa_microbatch_tokens);
                AscendC::WriteGmByPassDCache(&remote->pa_round_tokens, pa_round_tokens);
            }
            release_word = &remote->generation;
    }
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    AscendC::SyncAll<true>();
    if (publisher) {
        AscendC::WriteGmByPassDCache(release_word, generation);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
""",  # noqa: E501
    )

    replace(
        "local_expert_bound",
        b"math::min(kNumTopk, kNumExperts / kNumRanks) +\n"
        b"                         static_cast<int64_t>(kExpertAlignment "
        b"- 1) * (kNumExperts / kNumRanks)",
        b"math::min(kNumTopk, kNumExperts / afd::FfnCount<kWireId>()) +\n"
        b"                         static_cast<int64_t>(kExpertAlignment - 1) * "
        b"(kNumExperts / afd::FfnCount<kWireId>())",
    )
    replace(
        "share_aiv_token_bound_with_native_simt",
        b"                                   kNumVecCores, kNumThreads, "
        b"kNumSGEPairsPerSQE, kNumTimeoutCycles>>(\n",
        b"                                   kNumVecCores, kNumThreads, "
        b"kNumSGEPairsPerSQE, kNumTimeoutCycles,\n"
        b"                                   kNumExperts / afd::FfnCount<kWireId>(), "
        b"kNumMaxTokensPerVecCore>>(\n",
    )
    replace(
        "check_repartitioned_aiv_token_bound",
        b"    EP_DEVICE_ASSERT(0 <= num_tokens and num_tokens <= "
        b"kNumMaxTokensPerRank);\n",
        b"    EP_DEVICE_ASSERT(0 <= num_tokens and num_tokens <= kNumMaxTokensPerRank "
        b"and\n"
        b"                     num_tokens <= kNumMaxTokensPerVecCore * "
        b"kNumVecCores);\n",
    )

    replace(
        "role_dispatch_layout",
        b'#include "afd_native_dispatch_protocol.hpp"\n',
        b'#include "afd_native_dispatch_protocol.hpp"\n'
        b'#include "cam_v2_role_layout_device.hpp"\n',
    )
    replace(
        "role_dispatch_ready_destination",
        b"            auto* remote = layout::get_sym_ptr(\n"
        b"                workspace_layout.get_barrier_signals(), *device_context,\n"
        b"                &dispatch_control->source[rank_idx].ready, peer_idx);\n",
        b"            auto* symmetric_ready = layout::get_sym_ptr(\n"
        b"                workspace_layout.get_barrier_signals(), *device_context,\n"
        b"                &dispatch_control->source[rank_idx].ready, peer_idx);\n"
        b"            auto* remote = reinterpret_cast<decltype(symmetric_ready)>(\n"
        b"                reinterpret_cast<uint64_t>(symmetric_ready) + "
        b"remote_window_delta);\n",
    )
    replace(
        "role_dispatch_packed_source_lane",
        b"    ).get_rank_buffer(rank_idx);\n",
        b"    ).get_rank_buffer(afd::role_source_ordinal("
        b"role.source_mask, rank_idx));\n",
    )
    replace(
        "role_dispatch_read_peer_stride",
        b"    // Token and buffer layouts\n",
        b"""    const auto role = afd::read_role_layout(workspace);
    int64_t remote_window_delta = 0;
    if (role.version == afd::kRoleLayoutVersion) {
        const auto offset = reinterpret_cast<uint64_t>(buffer) -
            reinterpret_cast<uint64_t>(workspace);
        // Match a window start and reuse the peer's negotiated stride.
        // Fixed bounds avoid a 64-bit divide or a per-token slot calculation.
        uint32_t window = role.window_count;
        #pragma unroll
        for (uint32_t slot = 0; slot < afd::kDaWindowLimit; ++slot) {
            if (slot < role.window_count &&
                offset == afd::kRoleWindowHeader + slot * role.local_stride)
                window = slot;
        }
        EP_DEVICE_ASSERT((role.tokens_per_window == kNumMaxTokensPerRank ||
            role.tokens_per_window == afd::kDaWindowTokens) &&
                num_tokens <= role.tokens_per_window &&
            role.window_count <= afd::kDaWindowLimit && role.local_stride > 0 &&
                window < role.window_count &&
            (role.source_mask & (1u << rank_idx)));
        remote_window_delta = window * (static_cast<int64_t>(role.remote_stride) -
            static_cast<int64_t>(role.local_stride));
    }

    const auto wire_capacity = role.version == afd::kRoleLayoutVersion ?
        role.tokens_per_window : kNumMaxTokensPerRank;
    // Native projects this address onto remote memory before dereferencing it.
    auto* remote_control_view = reinterpret_cast<decltype(dispatch_control)>(
        reinterpret_cast<uint64_t>(dispatch_control) + remote_window_delta);

    // Token and buffer layouts
""",
    )
    replace(
        "role_dispatch_wire_capacity",
        b"        token_layout, kNumRanks, kNumMaxTokensPerRank,\n",
        b"        token_layout, kNumRanks, wire_capacity,\n",
    )
    replace(
        "role_dispatch_global_token",
        b"= rank_idx * kNumMaxTokensPerRank + token_idx;",
        b"= rank_idx * wire_capacity + token_idx;",
    )
    replace(
        "role_dispatch_remote_control_view",
        b"            topk_idx, dispatch_control,\n",
        b"            topk_idx, remote_control_view,\n",
    )
    replace(
        "role_dispatch_pass_remote_window_delta",
        b"            reinterpret_cast<uint64_t>(recv_buffer.base) - "
        b"reinterpret_cast<uint64_t>(workspace),\n",
        b"            reinterpret_cast<uint64_t>(recv_buffer.base) - "
        b"reinterpret_cast<uint64_t>(workspace) +\n"
        b"                remote_window_delta,\n",
    )

    if os.environ.get("AFD_CAM_V2_MESH") == "1":
        # Keep the global SGE indices and per-F contiguous ranges from Native.
        # Only physical SQ slots, completions and doorbells become peer-local.
        replace(
            "mesh_dispatch_queues",
            b"    handle::HcommJettyInfo jetty_info;\n",
            b"    handle::HcommJettyInfo jetty_info[kNumRanks];\n"
            b"    int peer_sqes[kNumRanks];\n",
        )
        replace_span(
            "mesh_save_peer_sqes_before_prefix",
            b"               "
            b" ub_layout->lsqe_base_idx[peer_rank_idx] = asc_atomic_add(\n",
            b"            }\n        }\n\n        // Reduce all"
            b" vector cores' expert histogram results.",
            b"""                const int sqes = math::ceil_div(
                    ub_layout->rank_histogram[peer_rank_idx], kNumSGEPairsPerSQE);
                ub_layout->peer_sqes[peer_rank_idx] = sqes;
                ub_layout->lsqe_base_idx[peer_rank_idx] = asc_atomic_add(&ub_layout->lsqe_counter, sqes);
""",  # noqa: E501
        )
        replace_span(
            "mesh_load_channel_per_ffn_and_aiv",
            b"    // Load descriptors while the scalar pipeline"
            b" copies local payloads.\n",
            b"    // Use the Native AIV that owns the completed"
            b" prefix for each physical F.\n",
            b"""    // A single channel supplies both the remote registration and local SQ/CQ.
    constexpr int kSourceSlots = kNumRanks - kNumExperts / kNumExpertsPerRank;
    EP_STATIC_ASSERT(kNumRanks - kSourceSlots <= kNumWarps);
    const int mesh_peer = kSourceSlots + warp_idx;
    if (mesh_peer < kNumRanks) {
        const int channel = (mesh_peer - kSourceSlots) * kNumVecCores + vec_core_idx;
        handle::HcommJettyInfo::load_jetty_info(ub_layout->jetty_info + mesh_peer,
            device_context->scaleup_jetties, channel, lane_idx, error_status);
        if (lane_idx == 0) {
            handle::HcommPeerInfo::load_peer_info(ub_layout->peer_info + mesh_peer,
                device_context->scaleup_jetties, channel, error_status);
            if (static_cast<uint64_t>(ub_layout->peer_sqes[mesh_peer]) * kNumWQEBBsPerSQESlot > handle::kSQDepth)
                record_error_and_trap_simt(error_status, layout::kSQCapacityExceeded);
        }
    }
    asc_syncthreads();
    if (mesh_peer < kNumRanks and lane_idx == 0 and
        static_cast<uint32_t>(ub_layout->jetty_info[mesh_peer].packed_head) % kSQEBBAlignment != 0)
        record_error_and_trap_simt(error_status, layout::kSQAlignmentError);

""",  # noqa: E501
        )
        replace(
            "mesh_rebase_peer_sqe",
            b"        const auto peer_info = ub_layout->peer_info +"
            b" sqe_dst_rank_idx;\n",
            b"""        if (sqe_dst_rank_idx < kSourceSlots or sqe_dst_rank_idx >= kNumRanks)
            record_error_and_trap_simt(error_status, layout::kInvalidCommMetadata);
        const int peer_sqe_idx = psqe_idx - ub_layout->lsqe_base_idx[sqe_dst_rank_idx];
        const int peer_sqes = ub_layout->peer_sqes[sqe_dst_rank_idx];
        if (peer_sqe_idx < 0 or peer_sqe_idx >= peer_sqes)
            record_error_and_trap_simt(error_status, layout::kInvalidCommMetadata);
        const auto jetty_info = ub_layout->jetty_info + sqe_dst_rank_idx;
        const auto peer_info = ub_layout->peer_info + sqe_dst_rank_idx;
""",  # noqa: E501
        )
        replace(
            "mesh_local_slot_head",
            b"            static_cast<uint32_t>(ub_layout->jetty_info.packed_head) +\n"
            b"            psqe_idx * kNumWQEBBsPerSQESlot;",
            b"            static_cast<uint32_t>(jetty_info->packed_head) +\n"
            b"            peer_sqe_idx * kNumWQEBBsPerSQESlot;",
        )
        replace(
            "mesh_last_write_per_peer",
            b"if (psqe_idx + 1 == num_sqes)",
            b"if (peer_sqe_idx + 1 == peer_sqes)",
        )
        replace(
            "mesh_peer_sq_base",
            b"ub_layout->jetty_info.sq_base_addr",
            b"jetty_info->sq_base_addr",
        )
        replace(
            "mesh_dispatch_bound",
            b"    handle::HcommJetty jetty(&ub_layout->jetty_info, nullptr, nullptr, "
            b"vec_core_idx, error_status);\n",
            b"""    EP_STATIC_ASSERT(kNumVecCores == 64);
    if constexpr (afd::FfnCount<kWireId>() * kNumVecCores > kNumMaxScaleupRanks) {
        record_error_and_trap(error_status, layout::kInvalidCommMetadata);
        return;
    }
""",
        )
        replace_span(
            "mesh_ring_then_drain_all_peers",
            b"    const auto num_sqes = ub_layout->lsqe_counter;\n  "
            b"  if (num_sqes > 0) {\n",
            b"    // One writer per target peer. Keep the local"
            b" all-AIV completion fence.\n",
            b"""    // Post all nonempty queues before polling any one of them.
    for (int peer = afd::FfnStart<kWireId>(); peer < kNumRanks; ++peer) {
        const int sqes = ub_layout->peer_sqes[peer];
        if (sqes == 0)
            continue;
        auto* info = ub_layout->jetty_info + peer;
        handle::HcommJetty jetty(info, nullptr, nullptr, vec_core_idx, error_status);
        jetty.advance_sq(sqes * kNumWQEBBsPerSQESlot);
        EP_DEVICE_ASSERT(static_cast<uint32_t>(info->packed_head) % kSQEBBAlignment == 0);
        jetty.ring_doorbell();
    }
    for (int peer = afd::FfnStart<kWireId>(); peer < kNumRanks; ++peer) {
        if (ub_layout->peer_sqes[peer] == 0)
            continue;
        handle::HcommJetty jetty(ub_layout->jetty_info + peer, nullptr, nullptr, vec_core_idx, error_status);
        jetty.template drain<kNumTimeoutCycles>();
    }

""",  # noqa: E501
        )

    restored = staged
    for name, old, new in reversed(edits):
        if restored.count(new) != 1:
            raise RuntimeError(
                f"AFD dispatch seam {name!r} cannot be reversed uniquely"
            )
        restored = restored.replace(new, old)
    if restored != original:
        raise RuntimeError(
            "Reverse DS transformation changed the original Native source"
        )
    return staged, [name for name, _, _ in edits]


def stage_dispatch(source: Path, output: Path) -> None:
    if any((output / name).exists() for name in ("deep_ep", MANIFEST_NAME, DIFF_NAME)):
        raise FileExistsError("Stage Native DS into a fresh include directory")

    todo = [NATIVE_DS]
    original_headers: dict[str, bytes] = {}
    while todo:
        name = todo.pop()
        if name in original_headers:
            continue
        original_headers[name] = read_native(source, name)
        todo.extend(
            match.decode("ascii")
            for match in NATIVE_INCLUDE.findall(original_headers[name])
        )

    original = original_headers[NATIVE_DS]
    blob = hashlib.sha1(
        f"blob {len(original)}\x00".encode("ascii") + original
    ).hexdigest()
    if blob != NATIVE_DS_BLOB:
        raise RuntimeError(
            f"Pinned Native dispatch blob did not match {NATIVE_DS_BLOB}"
        )
    dispatch, edits = transform_dispatch(original)

    metadata = {}
    for name, before in sorted(original_headers.items()):
        after = dispatch if name == NATIVE_DS else before
        destination = output / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(after)
        metadata[name] = {
            "original_sha256": hashlib.sha256(before).hexdigest(),
            "staged_sha256": hashlib.sha256(after).hexdigest(),
        }

    unified_diff = difflib.diff_bytes(
        difflib.unified_diff,
        original.splitlines(keepends=True),
        dispatch.splitlines(keepends=True),
        fromfile=f"a/{NATIVE_DS}".encode(),
        tofile=f"b/{NATIVE_DS}".encode(),
    )
    (output / DIFF_NAME).write_bytes(b"".join(unified_diff))
    (output / MANIFEST_NAME).write_text(
        json.dumps(
            {
                "revision": NATIVE_REVISION,
                "dispatch_blob": blob,
                "edits": edits,
                "headers": metadata,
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
        "--output", type=Path, required=True, help="Fresh AFD DS include directory"
    )
    options = parser.parse_args()
    stage_dispatch(options.source, options.output)
