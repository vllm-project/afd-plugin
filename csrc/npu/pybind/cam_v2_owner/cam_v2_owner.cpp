// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "cam_v2_owner.hpp"
#include "peer_plan.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <vector>

#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <acl/acl.h>
#include <hcomm/hcomm_res.h>

#include <deep_ep/common/math.hpp>
#include <deep_ep/layout/common/context.hpp>
#include <deep_ep/layout/ep/token.hpp>
#include <deep_ep/layout/ep/workspace.hpp>

#include "afd_native_capacity.h"
#include "cam_v2_role_layout.h"
#include "cam_v2_mq_handoff.h"
#include "cam_v2_pa_source_rounds.h"
#include "afd_native_pa_credit.hpp"
#include "afd_native_pa_device_round.hpp"
#include "afd_async_dispatch_recv_arch35_v2/op_kernel/afd_native_dispatch_recv_tiling.h"
#include "afd_async_dispatch_send_arch35_v2/op_kernel/afd_native_dispatch_protocol.hpp"
#include "afd_async_combine_send_arch35_v2/op_kernel/afd_native_return_protocol.hpp"
#include "utils/op_kernel/afd_native_ffn_active.hpp"
#include "utils/op_kernel/afd_native_cs_pause_abi.hpp"
#include "native_owner_symmetric.hpp"
#include "native_owner_topology_external.inc"

// B066 exports the user-ID-aware resolver without declaring it in acl_rt.h.
extern "C" aclError aclrtGetPhyDevIdByUserDevId(int32_t user_device_id, int32_t* physical_device_id);

namespace afd_plugin::cam_v2 {
namespace {
namespace py = pybind11;
using namespace deep_ep;
using namespace AfdNativeDispatchRecvConfig;
using AfdNativeCapacity::SourceSlots;
using AfdNativeCapacity::FfnRanks;

#include "native_owner_hcomm_types.inc"
#include "native_owner_topology.inc"

constexpr std::string_view kOwnerVersion = "afd5-v6";
constexpr int kMaxSessionLength = 32;
constexpr int kMaxTimeoutSeconds = 600;
constexpr int kMaxWindowCount = 3;
constexpr int kMaxExecutionGroups = 2;
constexpr int32_t kPaDeviceRoundsFlag = 1 << 8;
constexpr int32_t kDispatchFp8Flag = 1 << 9;
constexpr int32_t kRoleWindowContractFlag = 1 << 24;
constexpr int32_t kLogicalExpertsFlag = 1 << 26;
constexpr int32_t kModelContractShift = 27;
constexpr int32_t kPaIndependentSourcesContractFlag = 1 << 25;
static_assert(kMaxWindowCount == afd::kAfdPaWindowLimit);
constexpr std::size_t kControlOffset = sizeof(layout::EPSignals);
constexpr std::size_t kReturnControlOffset = kControlOffset + sizeof(afd::AfdDispatchControl);
constexpr std::size_t kCreditOffset = kReturnControlOffset + sizeof(afd::AfdReturnControl);
constexpr std::size_t kPaDeviceLedgerOffset = kReturnControlOffset + afd::kAfdPaDeviceRoundLedgerOffset;
constexpr std::size_t kBufferOffset = math::align<std::size_t>(
    kReturnControlOffset + sizeof(afd::AfdReturnControl), kNumAllocationAlignmentBytes);
static_assert(kControlOffset % alignof(afd::AfdDispatchControl) == 0);
static_assert(kReturnControlOffset % alignof(afd::AfdReturnControl) == 0);
static_assert(offsetof(layout::EPSignals, barrier_signals) == 0);
static_assert(afd::kAfdFfnActiveOffset + sizeof(afd::AfdFfnActive) <= kControlOffset);
static_assert(kOwnerPeerTableOffset + AfdNativeCapacity::kMaxSourceSlots + AfdNativeCapacity::kMaxFfnRanks - 1 <= kNumMaxScaleupRanks);
static_assert(kOwnerQueueCount == kVecCores);
static_assert(kReturnControlOffset + sizeof(afd::AfdReturnControl) <= kBufferOffset);
static_assert(kCreditOffset % alignof(afd::AfdPaSlotCredit) == 0);
static_assert(kCreditOffset + sizeof(afd::AfdPaSlotCredit) <= kBufferOffset,
    "Slot credit must use reserved arena bytes without shifting the Native payload");
static_assert(kPaDeviceLedgerOffset >= kCreditOffset + sizeof(afd::AfdPaSlotCredit));
static_assert(kPaDeviceLedgerOffset % alignof(afd::AfdPaDeviceRoundLedger) == 0);
static_assert(kReturnControlOffset + afd::kAfdPaDeviceReturnControlBytes <= kBufferOffset,
    "The PA round ledger must fit in the existing registration header");
static_assert(kBufferOffset == afd::kAfdPaNativePayloadOffset, "Credit address check must match Native owner");

struct PeerRecord {
    int32_t rank;
    int32_t ranks;
    int32_t layer;
    int32_t physical_device;
    // Keep the established descriptor layout and explicitly match the mode on both peers.
    int32_t execution_contract;
    uint32_t source_mask;
    uint32_t dp_width;
    int32_t local_jetty_count;
    int64_t arena_bytes;
    int64_t buffer_bytes;
    int64_t window_stride_bytes;
    char instance[sizeof(TopologyReport{}.instance)];
    char plane[sizeof(TopologyReport{}.plane)];
    char eid[33];
    PeerEndpoints endpoints;
};
static_assert(std::is_trivially_copyable_v<PeerRecord>);

constexpr int64_t get_buffer_bytes(int ranks, bool fp8,
    AfdNativeCapacity::Geometry model = AfdNativeCapacity::kFlash)
{
    const auto dispatch_bytes = layout::BufferLayout(
        layout::TokenLayout(model.hidden * (fp8 ? 1 : sizeof(int16_t)),
            fp8 ? model.scalePairs * sizeof(sf_pack_t) : 0, model.topK),
        ranks, kMaxTokensPerRank).get_num_bytes();
    // The forward window receives dispatch records on F. A can use its
    // corresponding region for Native BF16 return rows and their weight sidecar.
    const auto combine_bytes = layout::BufferLayout(
        layout::TokenLayout(model.hidden * sizeof(int16_t), 0, model.topK, false),
        std::min(ranks, model.topK), kMaxTokensPerRank).get_num_bytes();
    return std::max(dispatch_bytes, combine_bytes);
}

// A whole registered window is addressed by both the Torch and AOT artifacts.
// Keep the shared extent contract tied to the pinned Native layout arithmetic.
constexpr bool matches_native_layout(AfdNativeCapacity::Geometry model)
{
    for (int ranks : {4, 8}) {
        for (bool fp8 : {false, true}) {
            if (get_buffer_bytes(ranks, fp8, model) != AfdNativeCapacity::RegisteredPayloadBytes(ranks, fp8, model)) {
                return false;
            }
        }
    }
    return true;
}
static_assert(matches_native_layout(AfdNativeCapacity::kFlash));
static_assert(matches_native_layout(AfdNativeCapacity::kFlash41));

constexpr int64_t get_window_stride(int64_t payload_bytes)
{
    return static_cast<int64_t>(kBufferOffset) +
        math::align<int64_t>(payload_bytes, kNumAllocationAlignmentBytes);
}

static_assert(get_window_stride(get_buffer_bytes(8, false)) <= std::numeric_limits<int64_t>::max() / kMaxWindowCount);
static_assert(get_window_stride(get_buffer_bytes(8, false)) <=
    std::numeric_limits<std::ptrdiff_t>::max() / kMaxWindowCount);
static_assert(get_window_stride(AfdNativeCapacity::PaDevicePayloadBytes(8, 0, false)) <=
    std::numeric_limits<std::ptrdiff_t>::max());

int peer_count(int rank, int ranks, unsigned role_mask)
{
    return role_mask && rank >= SourceSlots(ranks) ? afd::CountRoleSources(role_mask) : FfnRanks(ranks);
}

int peer_at(int rank, int ranks, unsigned role_mask, int index)
{
    if (!role_mask || rank < SourceSlots(ranks)) {
        return (rank < SourceSlots(ranks) ? SourceSlots(ranks) : 0) + index;
    }
    for (int peer = 0; peer < SourceSlots(ranks); ++peer) {
        if (afd::RoleSourceOrdinal(role_mask, peer) == index) {
            return peer;
        }
    }
    TORCH_CHECK(false, "Invalid CAM V2 role peer index");
}

bool valid_session(std::string_view value)
{
    return !value.empty() && value.size() <= kMaxSessionLength &&
        value.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") == std::string_view::npos;
}

class PeerStore {
public:
    PeerStore(const py::object& store, const std::string& uid, int rank, int ranks, int timeout_seconds, unsigned role_mask)
        : store_(store), uid_(uid), rank_(rank), ranks_(ranks), timeout_seconds_(timeout_seconds), role_mask_(role_mask)
    {}

    void claim_session() const
    {
        TORCH_CHECK(store_.attr("add")(key("claim", rank_), 1).cast<int64_t>() == 1,
            "Native AFD session was already claimed by rank ", rank_);
    }

    void put(std::string_view phase, const py::bytes& value) const
    {
        store_.attr("set")(key(phase, rank_), value);
    }

    std::vector<std::string> get_peers(std::string_view phase) const
    {
        std::vector<std::string> keys;
        py::list pending;
        for (int index = 0; index < peer_count(rank_, ranks_, role_mask_); ++index) {
            keys.emplace_back(key(phase, peer_at(rank_, ranks_, role_mask_, index)));
            pending.append(keys.back());
        }
        const auto timeout = py::module_::import("datetime").attr("timedelta")(py::arg("seconds") = timeout_seconds_);
        store_.attr("wait")(pending, timeout);
        std::vector<std::string> values;
        values.reserve(keys.size());
        for (const auto& peer_key : keys)
            values.emplace_back(store_.attr("get")(peer_key).cast<std::string>());
        return values;
    }

private:
    std::string key(std::string_view phase, int rank) const
    {
        return uid_ + "/" + std::string(phase) + "/" + std::to_string(rank);
    }

    const py::object& store_;
    const std::string& uid_;
    int rank_;
    int ranks_;
    int timeout_seconds_;
    unsigned role_mask_;
};

struct ChannelConfig {
    HcommChannelConfig handle{};

    ~ChannelConfig()
    {
        if (handle != nullptr)
            (void)HcommChannelConfigDestroy(handle);
    }
};

struct RetirementFailure {
    const char* stage;
    int status;
};

class Transport {
    const int64_t buffer_bytes_;
    const int64_t window_stride_;
    const int window_count_;

public:
    Transport(int rank, int ranks, bool fp8, int timeout_seconds, std::string session_id, int window_count,
        int execution_groups, bool pa_device_rounds, int pa_member_mask, unsigned role_mask,
        bool pa_independent_sources, AfdNativeCapacity::Geometry model, unsigned dp_width)
        : buffer_bytes_(role_mask ? afd::RolePayloadBytes(ranks, rank < SourceSlots(ranks),
              pa_device_rounds, afd::CountRoleSources(role_mask), fp8, model) :
              (pa_device_rounds ? AfdNativeCapacity::PaDevicePayloadBytes(ranks, rank, fp8, model) :
              get_buffer_bytes(ranks, fp8, model))),
          window_stride_(get_window_stride(buffer_bytes_)), window_count_(window_count),
          num_bytes(window_stride_ * window_count_),
          num_scaleup_ranks(AfdNativeCapacity::RankSpan(ranks)), wire_layout_(ranks), buffer_uid(
              std::string(role_mask ? "afd5-role-v4" : kOwnerVersion) + "/" + session_id),
          rank_(rank), timeout_seconds_(timeout_seconds), fp8_(fp8),
          execution_groups_(execution_groups), pa_device_rounds_(pa_device_rounds), pa_member_mask_(pa_member_mask),
          role_mask_(role_mask), pa_independent_sources_(pa_independent_sources), dp_width_(dp_width), model_(model),
          num_scaleup_jetties(kOwnerQueueCount * (rank >= SourceSlots(ranks) ? execution_groups : 1))
    {
        if (role_mask) {
            const bool attention = rank < SourceSlots(ranks);
            const int sources = afd::CountRoleSources(role_mask);
            role_channels_ = role_channels(
                attention ? afd::RoleSourceOrdinal(role_mask, rank) : rank - SourceSlots(ranks),
                attention ? sources : FfnRanks(ranks), attention ? FfnRanks(ranks) : sources, attention);
            for (auto& channel : role_channels_) {
                channel.peer = peer_at(rank, ranks, role_mask, channel.peer);
            }
        }
    }

    void prepare(const PeerStore& store, bool use_huge1g_page)
    {
        ACL_CHECK(aclrtGetDevice(&device_index));
        ACL_CHECK(aclrtGetPhyDevIdByUserDevId(device_index, &physical_device));
        const auto resolver = py::module_::import("afd_plugin._cam_v2_topology");
        const auto raw = read_topology_json(physical_device);
        local_.rank = rank_;
        local_.ranks = wire_layout_;
        local_.layer = resolver.attr("network_layer")().cast<int>();
        store.put("layer", py::bytes(std::to_string(local_.layer)));
        for (const auto& layer : store.get_peers("layer"))
            TORCH_CHECK(layer == std::to_string(local_.layer), "CAM V2 network layer mismatch");
        local_.physical_device = physical_device;
        local_.source_mask = role_mask_ ? role_mask_ : static_cast<uint32_t>(pa_member_mask_);
        local_.dp_width = dp_width_;
        local_.execution_contract = execution_groups_ | kLogicalExpertsFlag |
            (model_.index << kModelContractShift);
        if (pa_device_rounds_) {
            local_.execution_contract |= kPaDeviceRoundsFlag;
        }
        if ((pa_device_rounds_ || role_mask_) && fp8_) {
            local_.execution_contract |= kDispatchFp8Flag;
        }
        if (role_mask_) {
            local_.execution_contract |= kRoleWindowContractFlag;
        }
        if (pa_independent_sources_) {
            local_.execution_contract |= kPaIndependentSourcesContractFlag;
        }
        local_.local_jetty_count = num_scaleup_jetties;
        local_.arena_bytes = num_bytes;
        local_.window_stride_bytes = window_stride_;
        local_.buffer_bytes = buffer_bytes_;
        if (local_.layer == 0) {
            discover_mesh(store, resolver, raw);
        } else {
            const auto topology = read_local_topology(raw, physical_device);
            std::memcpy(local_.instance, topology.instance.c_str(), topology.instance.size() + 1);
            std::memcpy(local_.plane, topology.plane.c_str(), topology.plane.size() + 1);
            std::memcpy(local_.eid, topology.eid.c_str(), topology.eid.size() + 1);
        }

        memory_ = std::make_unique<symmetric::SymmetricMemory>(num_bytes, use_huge1g_page);
        buffer = memory_->ptr;
        for (int slot = 0; pa_device_rounds_ && slot < window_count_; ++slot) {
            afd::AfdPaDeviceRoundLedger ledger{};
            ledger.mode = afd::kAfdPaDeviceRoundMode;
            ACL_CHECK(aclrtMemcpy(window_base(slot) + kPaDeviceLedgerOffset, sizeof(ledger), &ledger, sizeof(ledger),
                ACL_MEMCPY_HOST_TO_DEVICE));
            afd::PaIndependentRounds source_rounds{};
            source_rounds.enabled = (pa_independent_sources_ || dp_width_) ? afd::kPaIndependentRoundsMode : 0;
            ACL_CHECK(aclrtMemcpy(window_base(slot) + afd::kPaIndependentRoundsOffset, sizeof(source_rounds),
                &source_rounds, sizeof(source_rounds), ACL_MEMCPY_HOST_TO_DEVICE));
        }
        for (int group = 0; group < local_execution_count(); ++group) {
            afd::AfdPaWindowDirectory directory{};
            directory.stride_bytes = window_stride_;
            directory.pa_device_rounds = pa_device_rounds_ ? afd::kAfdPaDeviceRoundMode : 0;
            directory.pa_member_mask = pa_member_mask_;
            directory.window_count = local_execution_count() > 1 ? 1 : window_count_;
            auto* directory_dst = window_base(group) + afd::kAfdPaWindowDirectoryOffset;
            ACL_CHECK(aclrtMemcpy(directory_dst, sizeof(directory), &directory, sizeof(directory),
                ACL_MEMCPY_HOST_TO_DEVICE));
            auto* pause = window_base(group) + afd::kAfdCsPauseOffset;
            ACL_CHECK(aclrtMemset(pause, sizeof(afd::AfdCsPause), 0, sizeof(afd::AfdCsPause)));
        }
        TORCH_CHECK(reinterpret_cast<uintptr_t>(buffer) % kNumAllocationAlignmentBytes == 0,
            "Native allocation does not have the required alignment");
        if (rank_ >= SourceSlots(wire_layout_)) {
            auto* active = static_cast<uint8_t*>(buffer) + afd::kAfdFfnActiveOffset;
            constexpr auto active_bytes = sizeof(afd::AfdFfnActive);
            ACL_CHECK(aclrtMemset(active, active_bytes, 0, active_bytes));
            auto* handoff = static_cast<uint8_t*>(buffer) + ::cam_v2::kHandoffOffset;
            ACL_CHECK(aclrtMemset(handoff, sizeof(::cam_v2::Handoff), 0, sizeof(::cam_v2::Handoff)));
        }
        if (local_.layer == 0) {
            publish_mesh(store);
        } else {
            create_scaleup_endpoints(local_.eid, local_.endpoints);
            store.put("descriptor", py::bytes(reinterpret_cast<const char*>(&local_), sizeof(local_)));
        }
        const auto entries = read_peer_records(store.get_peers("descriptor"));
        if (role_mask_) {
            // This is the descriptor-verified stride of the opposite role.
            // All peers of that role have the same shape in this layout version.
            afd::RoleLayout role_layout{afd::kRoleLayoutVersion, role_mask_,
                static_cast<uint64_t>(window_stride_),
                static_cast<uint64_t>(validated_peers_.front().window_stride_bytes),
                static_cast<uint64_t>(window_count_),
                static_cast<uint64_t>(pa_device_rounds_ ? kMaxTokensPerRank : afd::kDaWindowTokens),
                static_cast<uint64_t>(fp8_), static_cast<uint64_t>(model_.experts), dp_width_};
            ACL_CHECK(aclrtMemcpy(window_base(0) + afd::kRoleLayoutOffset, sizeof(role_layout), &role_layout,
                sizeof(role_layout), ACL_MEMCPY_HOST_TO_DEVICE));
        }

        layout::DeviceContext registrations{};
        registrations.scaleup_peer_ptrs[rank_] = reinterpret_cast<uint64_t>(buffer);
        // No host callbacks are needed to create channels and wait for HCOMM.
        {
            const py::gil_scoped_release release;
            acquire_mem(entries, registrations);
            acquire_queues(entries);
            for (int group = 0; group < execution_groups_; ++group) {
                auto device_data = registrations;
                populate_device_queues(device_data, group);
                allocate_device_context(device_data, group);
            }
        }
    }

    void check_device() const
    {
        int32_t current = -1;
        ACL_CHECK(aclrtGetDevice(&current));
        TORCH_CHECK(current == device_index, "Select the owner NPU before accessing or closing native AFD");
    }

    std::optional<RetirementFailure> release_resources() noexcept
    {
        if (const int rc = release_channels(queue_channels_); rc != HCCL_SUCCESS)
            return RetirementFailure{"HcommChannelDestroy(UBC_CTP)", rc};
        if (const int rc = release_channels(mem_channels_); rc != HCCL_SUCCESS)
            return RetirementFailure{"HcommChannelDestroy(UB_MEM)", rc};
        for (size_t index = 0; index < scaleup_jetty_endpoints.size(); ++index) {
            if (auto failure = release_endpoint(scaleup_jetty_endpoints[index], scaleup_jetty_mem_handles[index]))
                return failure;
        }
        for (auto& link : mesh_) {
            if (auto failure = release_endpoint(link.memory, link.registration))
                return failure;
        }
        if (auto failure = release_endpoint(scaleup_mem_endpoint, scaleup_mem_handle))
            return failure;
        for (int group = 0; group < execution_groups_; ++group) {
            if (device_contexts_[group] != nullptr) {
                if (const int rc = aclrtFree(device_contexts_[group]); rc != ACL_SUCCESS)
                    return RetirementFailure{"aclrtFree(device_context)", rc};
                device_contexts_[group] = nullptr;
            }
            if (host_errors_[group] != nullptr) {
                if (mapped_errors_[group] != nullptr) {
                    if (const int rc = aclrtHostUnregister(host_errors_[group]); rc != ACL_SUCCESS)
                        return RetirementFailure{"aclrtHostUnregister(error_status)", rc};
                    mapped_errors_[group] = nullptr;
                }
                if (const int rc = aclrtFreeHost(host_errors_[group]); rc != ACL_SUCCESS)
                    return RetirementFailure{"aclrtFreeHost(error_status)", rc};
                host_errors_[group] = nullptr;
            }
        }
        if (memory_ != nullptr) {
            if (memory_->ptr != nullptr) {
                if (const int rc = aclrtFree(memory_->ptr); rc != ACL_SUCCESS)
                    return RetirementFailure{"aclrtFree(registered arena)", rc};
                memory_->ptr = nullptr;
            }
            memory_.reset();
            buffer = nullptr;
        }
        return std::nullopt;
    }

    py::dict audit() const
    {
        py::dict result;
        result["rank"] = rank_;
        result["physical_ranks"] = num_scaleup_ranks;
        result["wire_layout"] = wire_layout_;
        result["physical_device"] = physical_device;
        result["network_layer"] = local_.layer;
        result["layer_instance"] = local_.instance;
        result["layer_plane"] = local_.plane;
        result["local_eid"] = local_.eid;
        result["mem_listener_port"] = local_.endpoints.scaleup_mem.port;
        result["ctp_listener_port"] = local_.endpoints.scaleup.port;
        result["arena_bytes"] = num_bytes;
        result["window_count"] = window_count_;
        result["window_stride_bytes"] = window_stride_;
        result["workspace_bytes"] = kControlOffset;
        result["control_offset"] = kControlOffset;
        result["control_bytes"] = sizeof(afd::AfdDispatchControl);
        result["return_control_offset"] = kReturnControlOffset;
        result["return_control_bytes"] = return_control_bytes();
        result["credit_offset"] = kCreditOffset;
        result["credit_bytes"] = sizeof(afd::AfdPaSlotCredit);
        result["buffer_offset"] = kBufferOffset;
        result["capacity"] = role_mask_ && !pa_device_rounds_ ? afd::kDaWindowTokens : kMaxTokensPerRank;
        result["role_source_mask"] = role_mask_;
        result["hidden"] = model_.hidden;
        result["routed_experts"] = model_.experts;
        result["ffn_ranks"] = FfnRanks(wire_layout_);
        result["dp_width"] = dp_width_;
        result["top_k"] = model_.topK;
        result["logical_expert_ids"] = true;
        result["dispatch_fp8"] = fp8_;
        result["pa_independent_sources"] = pa_independent_sources_;
        result["buffer_bytes"] = buffer_bytes_;
        result["dispatch_buffer_bytes"] = pa_device_rounds_ || role_mask_
            ? expected_payload_bytes(SourceSlots(wire_layout_))
            : AfdNativeCapacity::DispatchBufferBytes(wire_layout_, fp8_);
        result["return_buffer_bytes"] = pa_device_rounds_ || role_mask_
            ? expected_payload_bytes(0)
            : AfdNativeCapacity::ReturnBufferBytes(wire_layout_);
        if (pa_device_rounds_) {
            result["pa_device_rounds"] = true;
            result["pa_member_mask"] = pa_member_mask_;
            result["pa_round_tokens"] = AfdNativeCapacity::kPaCommunicationRoundTokens;
            result["pa_max_microbatch_tokens"] = AfdNativeCapacity::kPaMaxMicrobatchTokens;
            result["pa_round_ledger_offset"] = kPaDeviceLedgerOffset;
        }
        result["peer_table_offset"] = kOwnerPeerTableOffset;
        result["ubmem_registered_peer_count"] = mem_channels_.size();
        result["ctp_ready_queue_count"] = queue_channels_.size();
        result["local_jetty_count"] = num_scaleup_jetties;
        result["ctp_endpoint_count"] = scaleup_jetty_endpoints.size();
        result["execution_groups"] = local_execution_count();
        py::list remote_peers;
        for (const auto& peer : validated_peers_) {
            py::dict record;
            record["rank"] = peer.rank;
            record["eid"] = peer.eid;
            record["local_eid"] = local_for(peer.rank).eid;
            record["local_plane"] = local_for(peer.rank).plane;
            record["local_mem_port"] = local_for(peer.rank).endpoints.scaleup_mem.port;
            record["local_ctp_port"] = local_for(peer.rank).endpoints.scaleup.port;
            record["physical_device"] = peer.physical_device;
            record["arena_bytes"] = peer.arena_bytes;
            record["window_count"] = window_count_;
            if (pa_device_rounds_ || role_mask_) {
                record["buffer_bytes"] = peer.buffer_bytes;
                record["window_stride_bytes"] = peer.window_stride_bytes;
            }
            record["local_jetty_count"] = peer.local_jetty_count;
            record["ubmem_listener_port"] = peer.endpoints.scaleup_mem.port;
            record["ctp_listener_port"] = peer.endpoints.scaleup.port;
            remote_peers.append(record);
        }
        result["opposite_role_peers"] = remote_peers;
        py::list queue_peers;
        for (int index = 0; index < num_scaleup_jetties; ++index) {
            if (role_mask_) {
                auto it = std::find_if(role_channels_.begin(), role_channels_.end(),
                    [index](const auto& c) { return c.lane == index; });
                queue_peers.append(it->peer);
            } else {
                queue_peers.append(queue_peer(index));
            }
        }
        result["local_queue_peer_plan"] = queue_peers;
        py::list channel_peers;
        for (int index = 0; index < static_cast<int>(queue_channels_.size()); ++index) {
            channel_peers.append(queue_peer(index));
        }
        if (role_mask_) {
            py::list lanes;
            for (const auto& channel : role_channels_) lanes.append(channel.lane);
            result["ctp_channel_lane_plan"] = lanes;
        }
        result["ctp_channel_peer_plan"] = channel_peers;
        return result;
    }

    // Diagnostics only. Probe even the auxiliary channel handles which
    // are absent from the hot device table. Copy identifiers back before
    // letting the temporary context or its registrations go out of scope.
    at::Tensor inspect_role_queues() const
    {
        TORCH_CHECK(role_mask_ && !role_channels_.empty(), "Expected a compact CAM role");
        std::vector<at::Tensor> reports;
        const auto device = c10::Device(c10::DeviceType::PrivateUse1, device_index);
        for (size_t begin = 0; begin < queue_channels_.size(); begin += kOwnerQueueCount) {
            layout::DeviceContext page{};
            page.error_status_addr = reinterpret_cast<uint64_t>(mapped_errors_[0]);
            const auto used = std::min<size_t>(kOwnerQueueCount, queue_channels_.size() - begin);
            for (int i = 0; i < kOwnerQueueCount; ++i)
                page.scaleup_jetties[i] = queue_channels_[begin + i % used];
            auto bytes = at::from_blob(&page, {static_cast<int64_t>(sizeof(page))}, at::kByte);
            auto report = inspect_queue_context(bytes.to(device)).cpu();
            reports.push_back(report.narrow(0, 0, used));
        }
        return at::cat(reports, 0);
    }

    int local_execution_count() const { return rank_ < SourceSlots(wire_layout_) ? 1 : execution_groups_; }
    bool is_audit_only_group(int group) const
    {
        return group == 1 && execution_groups_ > 1 && local_execution_count() == 1;
    }
    layout::DeviceContext* device_context(int group) const { return device_contexts_.at(group); }
    void* workspace(int group) const { return local_execution_count() > 1 ? window_base(group) : buffer; }
    uint8_t* window_base(int slot) const
    {
        TORCH_CHECK(slot >= 0 && slot < window_count_, "Native AFD slot out of range: ", slot,
            " with ", window_count_, " windows");
        return static_cast<uint8_t*>(buffer) + slot * window_stride_;
    }
    int64_t buffer_bytes() const { return buffer_bytes_; }
    std::size_t return_control_bytes() const
    {
        return pa_device_rounds_ ? afd::kAfdPaDeviceReturnControlBytes : sizeof(afd::AfdReturnControl);
    }
    layout::ErrorCode last_error() const
    {
        for (int group = 0; group < local_execution_count(); ++group) {
            const auto status = *static_cast<const volatile layout::ErrorCode*>(host_errors_[group]);
            if (status != layout::ErrorCode{}) {
                return status;
            }
        }
        return layout::ErrorCode{};
    }

    const int64_t num_bytes;
    // The HCOMM helper consumes a rank count. Extended CAM layout IDs
    // encode the source stride and FFN count and are never rank counts.
    const int num_scaleup_ranks;
    const int wire_layout_;
    const std::string buffer_uid;
    int32_t device_index = -1;
    int32_t physical_device = -1;

private:
    EndpointDesc scaleup_endpoint(std::string_view eid) const
    {
        EndpointDesc desc{};
        TORCH_CHECK(physical_device >= 0 && eid.size() == sizeof(desc.commAddr.eid),
            "Invalid physical device or scale-up EID for CAM V2");
        HCOMM_CHECK(EndpointDescInit(&desc, 1));
        desc.protocol = COMM_PROTOCOL_UBC_CTP;
        desc.commAddr.type = COMM_ADDR_TYPE_EID;
        std::memcpy(desc.commAddr.eid, eid.data(), eid.size());
        desc.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
        desc.loc.device.devPhyId = static_cast<uint32_t>(physical_device);
        return desc;
    }

    #include "native_owner_hcomm_members.inc"

    int queue_peer(int index) const
    {
        if (role_mask_) {
            return role_channels_.at(index).peer;
        }
        return lane_peer(rank_, wire_layout_, index % kOwnerQueueCount, index / kOwnerQueueCount);
    }

    int queue_ordinal(int index) const
    {
        return role_mask_ ? role_channels_.at(index).lane :
            lane_pair_ordinal(wire_layout_, index % kOwnerQueueCount);
    }

public:
    unsigned role_mask() const { return role_mask_; }

private:
    int64_t expected_payload_bytes(int peer) const
    {
        if (role_mask_) {
            return afd::RolePayloadBytes(wire_layout_, peer < SourceSlots(wire_layout_),
                pa_device_rounds_, afd::CountRoleSources(role_mask_), fp8_, model_);
        }
        return pa_device_rounds_ ? AfdNativeCapacity::PaDevicePayloadBytes(wire_layout_, peer, fp8_, model_) : buffer_bytes_;
    }

    std::vector<PeerEndpoints> read_peer_records(const std::vector<std::string>& bytes)
    {
        std::vector<PeerEndpoints> result(num_scaleup_ranks);
        // A mesh peer must not alias any local port, regardless of peer order.
        std::vector<std::string> raw_eids;
        if (mesh_.empty()) {
            raw_eids.emplace_back(from_hex(local_.eid));
        } else {
            for (const auto& link : mesh_) {
                if (link.remote_device >= 0)
                    raw_eids.emplace_back(from_hex(link.local.eid));
            }
        }
        result[rank_] = local_.endpoints;
        for (int index = 0; index < peer_count(rank_, wire_layout_, role_mask_); ++index) {
            const int peer = peer_at(rank_, wire_layout_, role_mask_, index);
            const auto& packed = bytes.at(index);
            const auto& here = local_for(peer);
            const size_t records = mesh_.empty() ? 1 : num_scaleup_ranks;
            TORCH_CHECK(packed.size() == records * sizeof(PeerRecord), "Invalid or failed Native AFD descriptor for rank ", peer);
            PeerRecord entry{};
            std::memcpy(&entry, packed.data() + (mesh_.empty() ? 0 : rank_ * sizeof(entry)), sizeof(entry));
            // Derive the remote geometry locally rather than accepting any extent announced by the peer.
            const auto expected_jetties = kOwnerQueueCount * (peer < SourceSlots(wire_layout_) ? 1 : execution_groups_);
            const auto peer_payload = expected_payload_bytes(peer);
            const auto peer_stride = get_window_stride(peer_payload);
            const auto peer_arena = peer_stride * window_count_;
            TORCH_CHECK(entry.rank == peer && entry.ranks == wire_layout_ && entry.layer == local_.layer &&
                entry.execution_contract == local_.execution_contract &&
                entry.source_mask == local_.source_mask && entry.dp_width == local_.dp_width &&
                entry.local_jetty_count == expected_jetties &&
                entry.arena_bytes == peer_arena && entry.buffer_bytes == peer_payload && entry.window_stride_bytes == peer_stride,
                "Native AFD peer rank, topology, or window geometry mismatch at rank ", peer);
            TORCH_CHECK(std::memcmp(entry.instance, here.instance, sizeof(entry.instance)) == 0 &&
                std::memcmp(entry.plane, here.plane, sizeof(entry.plane)) == 0,
                "Native AFD peer is outside the local network instance/plane at rank ", peer);
            TORCH_CHECK(entry.eid[32] == '\0', "Native AFD peer EID has invalid length at rank ", peer);
            if (!mesh_.empty()) {
                const auto& link = mesh_.at(peer);
                TORCH_CHECK(entry.physical_device == link.remote_device &&
                    link.remote_eid == entry.eid &&
                    entry.endpoints.scaleup.desc.loc.device.devPhyId == entry.physical_device &&
                    entry.endpoints.scaleup_mem.desc.loc.device.devPhyId == entry.physical_device,
                    "Mismatched CAM V2 mesh peer ", peer);
            }
            const auto eid = from_hex(std::string(entry.eid, 32));
            TORCH_CHECK(std::memcmp(entry.endpoints.scaleup.desc.commAddr.raws, eid.data(), eid.size()) == 0 &&
                std::memcmp(entry.endpoints.scaleup_mem.desc.commAddr.raws, eid.data(), eid.size()) == 0 &&
                entry.endpoints.scaleup.desc.protocol == COMM_PROTOCOL_UBC_CTP &&
                entry.endpoints.scaleup_mem.desc.protocol == COMM_PROTOCOL_UB_MEM &&
                entry.endpoints.scaleup.port != 0 && entry.endpoints.scaleup_mem.port != 0,
                "Native AFD peer endpoint identity mismatch at rank ", peer);
            TORCH_CHECK(std::find(raw_eids.begin(), raw_eids.end(), eid) == raw_eids.end(),
                "Native AFD expects distinct numeric scale-up EIDs");
            raw_eids.emplace_back(eid);
            result[peer] = entry.endpoints;
            validated_peers_.push_back(entry);
        }
        return result;
    }

    void complete_channel_desc(HcommChannelDesc& desc, const std::string& name, int peer, uint16_t port) const
    {
        EP_HOST_ASSERT(name.size() <= HCOMM_CHANNEL_NAME_MAX_LEN);
        desc.role = rank_ < peer ? HCOMM_SOCKET_ROLE_SERVER : HCOMM_SOCKET_ROLE_CLIENT;
        desc.port = port;
        desc.channelName = name.c_str();
    }

    std::string pair_name(int peer) const
    {
        return std::to_string(std::min(rank_, peer)) + "-" + std::to_string(std::max(rank_, peer));
    }

    struct MeshLink {
        PeerRecord local{};
        std::string remote_eid;
        int remote_device = -1;
        EndpointHandle memory = nullptr;
        HcommMemHandle registration = nullptr;
    };
    std::vector<MeshLink> mesh_;

    void discover_mesh(const PeerStore& store, const py::module_& resolver, const std::string& raw)
    {
        const auto json = py::module_::import("json");
        const auto report = py::make_tuple(physical_device, json.attr("loads")(raw));
        store.put("mesh", py::bytes(json.attr("dumps")(report).cast<std::string>()));
        py::list reports;
        for (const auto& value : store.get_peers("mesh"))
            reports.append(py::bytes(value));
        const auto routes = resolver.attr("mesh_routes")(raw, physical_device, reports).cast<py::list>();
        TORCH_CHECK(routes.size() == reports.size(), "Missing CAM V2 mesh routes");
        mesh_.resize(num_scaleup_ranks);
        for (size_t i = 0; i < routes.size(); ++i) {
            const int peer = peer_at(rank_, wire_layout_, role_mask_, i);
            auto& link = mesh_.at(peer);
            link.local = local_;
            const auto route = routes[i].cast<py::tuple>();
            const auto instance = route[0].cast<std::string>();
            const auto plane = route[1].cast<std::string>();
            const auto eid = route[2].cast<std::string>();
            TORCH_CHECK(instance.size() < sizeof(local_.instance) && plane.size() < sizeof(local_.plane) &&
                eid.size() == 32, "Invalid CAM V2 mesh address");
            std::memcpy(link.local.instance, instance.c_str(), instance.size() + 1);
            std::memcpy(link.local.plane, plane.c_str(), plane.size() + 1);
            std::memcpy(link.local.eid, eid.c_str(), eid.size() + 1);
            link.remote_eid = route[3].cast<std::string>();
            link.remote_device = route[4].cast<int>();
        }
    }

    void publish_mesh(const PeerStore& store)
    {
        const auto mem = registration();
        const int count = role_mask_ ? static_cast<int>(role_channels_.size()) : kOwnerQueueCount * execution_groups_;
        scaleup_jetty_endpoints.resize(count);
        scaleup_jetty_mem_handles.resize(count);
        for (int i = 0; i < count; ++i) {
            auto& link = mesh_.at(queue_peer(i));
            const auto desc = scaleup_endpoint(from_hex(link.local.eid));
            auto& endpoint = scaleup_jetty_endpoints[i];
            HCOMM_CHECK(HcommEndpointCreate(&desc, &endpoint));
            HCOMM_CHECK(HcommMemReg(endpoint, buffer_uid.c_str(), &mem, &scaleup_jetty_mem_handles[i]));
            if (!link.memory) {
                auto mem_desc = desc;
                mem_desc.protocol = COMM_PROTOCOL_UB_MEM;
                HCOMM_CHECK(HcommEndpointCreate(&mem_desc, &link.memory));
                HCOMM_CHECK(HcommMemReg(link.memory, buffer_uid.c_str(), &mem, &link.registration));
                link.local.endpoints.scaleup_mem = {mem_desc, get_listen_port(link.memory)};
                link.local.endpoints.scaleup = {desc, get_listen_port(endpoint)};
            }
        }
        // Each recipient reads its own record, indexed by transport rank.
        std::vector<PeerRecord> records(num_scaleup_ranks);
        for (int peer = 0; peer < num_scaleup_ranks; ++peer) {
            if (mesh_[peer].remote_device < 0) continue;
            TORCH_CHECK(mesh_[peer].memory != nullptr, "Missing mesh endpoint for peer ", peer);
            records[peer] = mesh_[peer].local;
        }
        // Legacy scalar audit fields describe the first opposite-role peer.
        local_ = records.at(peer_at(rank_, wire_layout_, role_mask_, 0));
        store.put("descriptor", py::bytes(reinterpret_cast<const char*>(records.data()),
            records.size() * sizeof(PeerRecord)));
    }

    const PeerRecord& local_for(int peer) const
    {
        return mesh_.empty() ? local_ : mesh_.at(peer).local;
    }

    void acquire_mem(const std::vector<PeerEndpoints>& entries, layout::DeviceContext& device_data)
    {
        const int count = static_cast<int>(validated_peers_.size());
        std::vector<HcommChannelDesc> descs(count);
        mem_names_.resize(count);
        mem_channels_.resize(count);
        for (int index = 0; index < count; ++index) {
            const int peer = validated_peers_[index].rank;
            mem_names_[index] = buffer_uid + "/ubmem/" + pair_name(peer);
            auto& desc = descs[index];
            HCOMM_CHECK(HcommChannelDescInit(&desc, 1));
            desc.remoteEndpoint = entries[peer].scaleup_mem.desc;
            desc.memHandles = mesh_.empty() ? &scaleup_mem_handle : &mesh_[peer].registration;
            desc.memHandleNum = 1;
            const auto& server = rank_ < peer ? local_for(peer).endpoints : entries[peer];
            complete_channel_desc(desc, mem_names_[index], peer, server.scaleup_mem.port);
            if (!mesh_.empty()) {
                HCOMM_CHECK(HcommChannelCreate(mesh_[peer].memory, CommEngine::COMM_ENGINE_AIV,
                    &desc, 1, &mem_channels_[index]));
            }
        }
        if (mesh_.empty()) {
            HCOMM_CHECK(HcommChannelCreate(scaleup_mem_endpoint, CommEngine::COMM_ENGINE_AIV,
                descs.data(), static_cast<uint32_t>(descs.size()), mem_channels_.data()));
        }
        wait_for_channels(mem_channels_, timeout_seconds_);
        for (int index = 0; index < count; ++index) {
            const auto& peer = validated_peers_.at(index);
            device_data.scaleup_peer_ptrs[peer.rank] =
                find_remote_registration(mem_channels_[index], static_cast<uint64_t>(peer.arena_bytes));
        }
    }

    void acquire_queues(const std::vector<PeerEndpoints>& entries)
    {
        ChannelConfig config;
        HCOMM_CHECK(HcommChannelConfigCreate(&config.handle));
        HCOMM_CHECK(HcommChannelConfigSetInt(config.handle, HCOMM_CHANNEL_CONFIG_TYPE_IS_SHARED_QUEUE, 1));
        const int count = role_mask_ ? static_cast<int>(role_channels_.size()) : kOwnerQueueCount * execution_groups_;
        queue_names_.resize(count);
        queue_channels_.resize(count);
        for (int index = 0; index < static_cast<int>(queue_channels_.size()); ++index) {
            const int lane = index % kOwnerQueueCount;
            const int group = index / kOwnerQueueCount;
            const int peer = queue_peer(index);
            const int ordinal = queue_ordinal(index);
            queue_names_[index] = buffer_uid + "/" + pair_name(peer) + "/" + std::to_string(ordinal) +
                (role_mask_ || group == 0 ? "" : "/f" + std::to_string(group));
            const int endpoint = !mesh_.empty() ? index :
                (role_mask_ ? ordinal : (local_execution_count() == 1 ? lane : index));
            auto desc = make_peer_desc(entries[peer].scaleup);
            desc.memHandles = &scaleup_jetty_mem_handles[endpoint];
            desc.memHandleNum = 1;
            const auto& server = rank_ < peer ? local_for(peer).endpoints : entries[peer];
            complete_channel_desc(desc, queue_names_[index], peer, server.scaleup.port);
            HCOMM_CHECK(HcommChannelCreateWithConfig(scaleup_jetty_endpoints[endpoint], CommEngine::COMM_ENGINE_AIV,
                &desc, 1, config.handle, queue_channels_.data() + index));
        }
        HCOMM_CHECK(HcommChannelConfigDestroy(config.handle));
        config.handle = nullptr;
        wait_for_channels(queue_channels_, timeout_seconds_);
    }

    void populate_device_queues(layout::DeviceContext& device_data, int group)
    {
        if (role_mask_) {
            // CLOS shares an SQ across channels in a lane. Mesh endpoints
            // have separate SQs. Publish exactly one sender per AIV and
            // one remote descriptor per peer for the WQE destination.
            for (size_t i = 0; i < role_channels_.size(); ++i) {
                const auto& entry = role_channels_[i];
                auto& queue = device_data.scaleup_jetties[entry.lane];
                auto& remote = device_data.scaleup_jetties[peer_table_index(rank_, entry.peer)];
                if (!queue) queue = queue_channels_[i];
                if (!remote) remote = queue_channels_[i];
            }
            return;
        }
        const auto offset = group * kOwnerQueueCount;
        for (int lane = 0; lane < kOwnerQueueCount; ++lane) {
            device_data.scaleup_jetties[lane] = queue_channels_[offset + lane];
            if (queue_ordinal(offset + lane) == 0) {
                const int peer = queue_peer(offset + lane);
                device_data.scaleup_jetties[peer_table_index(rank_, peer)] = queue_channels_[offset + lane];
            }
        }
    }

    void allocate_device_context(layout::DeviceContext& device_data, int group)
    {
        ACL_CHECK(aclrtMallocHost(&host_errors_[group], sizeof(layout::ErrorStatusSlot)));
        std::memset(host_errors_[group], 0, sizeof(layout::ErrorStatusSlot));
        ACL_CHECK(aclrtHostRegister(host_errors_[group], sizeof(layout::ErrorStatusSlot), ACL_HOST_REGISTER_MAPPED,
            &mapped_errors_[group]));
        device_data.error_status_addr = reinterpret_cast<uint64_t>(mapped_errors_[group]);
        auto& device_context = device_contexts_[group];
        ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&device_context), sizeof(layout::DeviceContext), ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMemcpy(device_context, sizeof(layout::DeviceContext), &device_data, sizeof(layout::DeviceContext),
            ACL_MEMCPY_HOST_TO_DEVICE));
    }

    static int release_channels(std::vector<ChannelHandle>& channels) noexcept
    {
        for (auto& channel : channels) {
            if (channel == ChannelHandle{})
                continue;
            if (const int rc = HcommChannelDestroy(&channel, 1); rc != HCCL_SUCCESS)
                return rc;
            channel = {};
        }
        return HCCL_SUCCESS;
    }

    static std::optional<RetirementFailure> release_endpoint(EndpointHandle& endpoint, HcommMemHandle& registration) noexcept
    {
        if (registration != nullptr) {
            if (const int rc = HcommMemUnreg(endpoint, registration); rc != HCCL_SUCCESS)
                return RetirementFailure{"HcommMemUnreg", rc};
            registration = nullptr;
        }
        if (endpoint != nullptr) {
            if (const int rc = HcommEndpointDestroy(endpoint); rc != HCCL_SUCCESS)
                return RetirementFailure{"HcommEndpointDestroy", rc};
            endpoint = nullptr;
        }
        return std::nullopt;
    }

    int rank_;
    int timeout_seconds_;
    const bool fp8_;
    const int execution_groups_;
    const bool pa_device_rounds_;
    const int pa_member_mask_;
    const unsigned role_mask_;
    const bool pa_independent_sources_;
    const unsigned dp_width_;
    std::vector<RoleChannel> role_channels_;
    const AfdNativeCapacity::Geometry model_;
    PeerRecord local_{};
    std::vector<PeerRecord> validated_peers_;
    void* buffer = nullptr;
    std::array<void*, kMaxExecutionGroups> host_errors_{};
    std::array<void*, kMaxExecutionGroups> mapped_errors_{};
    std::array<layout::DeviceContext*, kMaxExecutionGroups> device_contexts_{};
    const int num_scaleup_jetties;
    std::unique_ptr<symmetric::SymmetricMemory> memory_;
    EndpointHandle scaleup_mem_endpoint = nullptr;
    HcommMemHandle scaleup_mem_handle = nullptr;
    std::vector<EndpointHandle> scaleup_jetty_endpoints;
    std::vector<HcommMemHandle> scaleup_jetty_mem_handles;
    // HCOMM borrows these names until all associated channels are destroyed.
    std::vector<std::string> queue_names_;
    std::vector<std::string> mem_names_;
    std::vector<ChannelHandle> queue_channels_;
    std::vector<ChannelHandle> mem_channels_;
};

class CamV2Owner : public std::enable_shared_from_this<CamV2Owner> {
public:
    static std::shared_ptr<CamV2Owner> create(const py::object& store, const std::string& session_id,
        int rank, int physical_ranks, bool fp8, int timeout_seconds, bool use_huge1g_page, int window_count,
        int execution_groups, bool pa_device_rounds, int pa_member_mask, unsigned role_mask,
        bool pa_independent_sources, int64_t hidden, int64_t routed_experts, int64_t top_k, unsigned dp_width)
    {
        const auto model = AfdNativeCapacity::InputGeometry(hidden);
        TORCH_CHECK(hidden == model.hidden && routed_experts == model.experts && top_k == model.topK,
            "Unsupported CAM V2 transport dimensions (hidden, routed experts, top-k)");
        TORCH_CHECK(!model.index || role_mask, "Extended geometry requires compact role windows");
        TORCH_CHECK(AfdNativeCapacity::ValidWorld(physical_ranks) &&
            AfdNativeCapacity::WireKey(physical_ranks, model.index) &&
            (role_mask || physical_ranks == 4 || physical_ranks == 8) &&
            rank >= 0 && rank < AfdNativeCapacity::RankSpan(physical_ranks), "Invalid CAM V2 transport rank or expert partition");
        TORCH_CHECK(timeout_seconds > 0 && timeout_seconds <= kMaxTimeoutSeconds, "Invalid Native AFD owner timeout");
        TORCH_CHECK(window_count >= 1 && window_count <= kMaxWindowCount,
            "Native AFD window_count must be between 1 and ", kMaxWindowCount);
        TORCH_CHECK(execution_groups == 1 || (execution_groups == kMaxExecutionGroups && window_count == 2),
            "Two Native execution groups require two registered windows");
        const bool paired_pa = window_count == 2 && role_mask && dp_width == 1 && !fp8 && !pa_independent_sources;
        TORCH_CHECK(!pa_device_rounds ||
            ((window_count == 1 || paired_pa) && execution_groups == 1 &&
             kMaxTokensPerRank == AfdNativeCapacity::kPaCommunicationRoundTokens),
            "Native AFD PA device rounds require one window or paired BF16 compact windows and the 32K build");
        const auto attention_mask = (1 << (SourceSlots(physical_ranks))) - 1;
        TORCH_CHECK(pa_member_mask >= 0 && (pa_member_mask & ~attention_mask) == 0 &&
            (pa_device_rounds || pa_member_mask == 0), "Invalid static PA source membership");
        if (pa_device_rounds && pa_member_mask == 0) {
            pa_member_mask = attention_mask;
        }
        if (role_mask) {
            const auto sources = afd::CountRoleSources(role_mask);
            TORCH_CHECK((role_mask & ~static_cast<unsigned>(attention_mask)) == 0 &&
                sources > 0 &&
                execution_groups == 1 &&
                (rank >= SourceSlots(physical_ranks) || afd::RoleSourceOrdinal(role_mask, rank) >= 0) &&
                (!pa_device_rounds || role_mask == static_cast<unsigned>(pa_member_mask)),
                "Invalid CAM V2 compact role owner contract");
        }
        TORCH_CHECK(!dp_width || (role_mask && !pa_independent_sources &&
            dp_width <= static_cast<unsigned>(SourceSlots(physical_ranks)) && afd::CompleteDpGroups(role_mask, dp_width)),
            "CAM V2 role must contain whole Attention DPs");
        TORCH_CHECK(!pa_independent_sources ||
            (pa_device_rounds && role_mask && afd::CountRoleSources(role_mask) == 2),
            "Independent PA sources require a compact two-source PA role");
        TORCH_CHECK(valid_session(session_id), "Native AFD owner requires a unique ASCII session ID (1-32 characters)");
        auto owner = std::make_shared<CamV2Owner>(rank, physical_ranks, fp8, timeout_seconds, session_id,
            window_count, execution_groups, pa_device_rounds, pa_member_mask, role_mask, pa_independent_sources, model, dp_width);
        const auto mailbox = owner->peer_store(store);
        mailbox.claim_session();
        try {
            owner->transport_->prepare(mailbox, use_huge1g_page);
            // A failed Store::set may have published; retain the arena until pairwise quiescence.
            owner->advertised_ = true;
            mailbox.put("ready", py::bytes("ready"));
        } catch (...) {
            if (!owner->advertised_) {
                try {
                    mailbox.put("layer", py::bytes("aborted"));
                    mailbox.put("mesh", py::bytes("aborted"));
                    mailbox.put("descriptor", py::bytes("aborted"));
                    mailbox.put("ready", py::bytes("aborted"));
                    mailbox.put("quiesced", py::bytes("aborted"));
                } catch (...) {
                    // Keep the original setup exception for the caller.
                }
                owner->release_or_retain();
            }
            throw;
        }
        return owner;
    }

    CamV2Owner(int rank, int ranks, bool fp8, int timeout, const std::string& session_id, int window_count,
        int execution_groups, bool pa_device_rounds, int pa_member_mask, unsigned role_mask,
        bool pa_independent_sources, AfdNativeCapacity::Geometry model, unsigned dp_width)
        : rank_(rank), ranks_(ranks), timeout_(timeout),
          transport_(std::make_unique<Transport>(
              rank, ranks, fp8, timeout, session_id, window_count, execution_groups, pa_device_rounds,
              pa_member_mask, role_mask, pa_independent_sources, model, dp_width))
    {}

    ~CamV2Owner()
    {
        if (transport_ == nullptr)
            return;
        if (!advertised_) {
            release_or_retain();
            return;
        }
        retain_transport();
    }

    void wait_peer_ready(const py::object& store)
    {
        check_open();
        TORCH_CHECK(!quiescing_, "Native AFD owner is closing");
        for (const auto& state : peer_store(store).get_peers("ready"))
            TORCH_CHECK(state == "ready", "A Native AFD peer did not finish setup");
        check_open();
        TORCH_CHECK(!quiescing_, "Native AFD owner closed while waiting for peers");
        ready_ = true;
    }

    py::dict tensors(int slot)
    {
        check_open();
        TORCH_CHECK(ready_ && !quiescing_, "Native AFD tensors require ready peers and an active session");
        transport_->check_device();
        auto* window = transport_->window_base(slot);
        const aclrtStream current = c10_npu::getCurrentNPUStream(transport_->device_index);
        const int group = transport_->local_execution_count() > 1 ? slot : 0;
        auto& owner_stream = owner_streams_.at(group);
        TORCH_CHECK(!owner_stream || *owner_stream == current, "Each Native AFD execution group permits one NPU stream");
        owner_stream = current;
        py::dict tensors;
        // The registered base is carried by the device context. F execution
        // scratch remains private even when the two windows share a registration.
        tensors["workspace"] = tensor(transport_->workspace(group), kControlOffset);
        tensors["control"] = tensor(window + kControlOffset, sizeof(afd::AfdDispatchControl));
        tensors["return_control"] = tensor(window + kReturnControlOffset, transport_->return_control_bytes());
        tensors["slot_credit"] = tensor(window + kCreditOffset, sizeof(afd::AfdPaSlotCredit));
        tensors["buffer"] = tensor(window + kBufferOffset, transport_->buffer_bytes());
        tensors["device_context"] = tensor(transport_->device_context(group), sizeof(layout::DeviceContext));
        return tensors;
    }

    py::dict audit() const
    {
        check_open();
        TORCH_CHECK(!quiescing_, "Native AFD ready-channel audit is unavailable while closing");
        return transport_->audit();
    }

    at::Tensor audit_role_queues()
    {
        check_open();
        transport_->check_device();
        TORCH_CHECK(ready_ && !quiescing_ && owner_streams_[0] &&
            *owner_streams_[0] == c10_npu::getCurrentNPUStream(transport_->device_index),
            "Audit requires a live owner on its bound stream");
        return transport_->inspect_role_queues();
    }

    at::Tensor audit_auxiliary_attention_queues()
    {
        check_open();
        transport_->check_device();
        TORCH_CHECK(ready_ && !quiescing_ && transport_->is_audit_only_group(1),
            "The auxiliary queue descriptors are available only on A ranks in dual-execution mode");
        const auto current = c10_npu::getCurrentNPUStream(transport_->device_index);
        TORCH_CHECK(owner_streams_[0] && *owner_streams_[0] == current,
            "The queue observer must run on the bound A stream");
        return tensor(transport_->device_context(1), sizeof(layout::DeviceContext));
    }

    layout::ErrorCode last_error() const
    {
        check_open();
        TORCH_CHECK(!quiescing_, "Native AFD error status is unavailable while closing");
        return transport_->last_error();
    }

    void close(const py::object& store)
    {
        if (transport_ == nullptr)
            return;
        TORCH_CHECK(views_ == 0, "Release all Native AFD tensor views before close");
        TORCH_CHECK(!close_in_progress_, "A Native AFD close is already in progress");
        CloseGuard close_guard{close_in_progress_};
        transport_->check_device();
        if (!quiescing_) {
            for (const auto stream : owner_streams_) {
                if (stream)
                    ACL_CHECK(aclrtSynchronizeStreamWithTimeout(*stream, timeout_ * 1000));
            }
            quiescing_ = true;
        }
        const auto mailbox = peer_store(store);
        mailbox.put("quiesced", py::bytes("quiesced"));
        for (const auto& state : mailbox.get_peers("quiesced"))
            TORCH_CHECK(state == "quiesced" || state == "aborted", "Invalid Native AFD peer quiescence receipt");
        if (auto failure = transport_->release_resources()) {
            TORCH_CHECK(false, "Native AFD retirement failed at ", failure->stage, ", status ", failure->status,
                "; resources were retained for retry");
        }
        transport_.reset();
    }

private:
    struct CloseGuard {
        bool& running;
        explicit CloseGuard(bool& flag) : running(flag) { running = true; }
        ~CloseGuard() { running = false; }
    };

    PeerStore peer_store(const py::object& store) const
    {
        return PeerStore(store, transport_->buffer_uid, rank_, ranks_, timeout_, transport_->role_mask());
    }

    void check_open() const
    {
        TORCH_CHECK(transport_ != nullptr, "Native AFD owner has been closed");
    }

    at::Tensor tensor(void* ptr, int64_t bytes)
    {
        // Keep peer memory and the borrowed HCOMM strings live through every view.
        auto owner = shared_from_this();
        auto token = std::shared_ptr<void>(nullptr, [owner = std::move(owner)](void*) { --owner->views_; });
        ++views_;
        return at::from_blob(ptr, {bytes}, [token = std::move(token)](void*) {},
            at::TensorOptions().dtype(at::kByte).device(c10::Device(c10::DeviceType::PrivateUse1, transport_->device_index)));
    }

    void release_or_retain() noexcept
    {
        if (auto failure = transport_->release_resources()) {
            std::fprintf(stderr, "Native AFD rank %d teardown failed at %s, status %d\n",
                rank_, failure->stage, failure->status);
            retain_transport();
        } else {
            transport_.reset();
        }
    }

    void retain_transport() noexcept
    {
        // Without explicit quiescence proof, a remote queue may still target
        // this registration. Keep it alive until process/driver teardown.
        std::fprintf(stderr, "Native AFD rank %d retained transport resources without a completed close\n", rank_);
        (void)transport_.release();
    }

    int rank_;
    int ranks_;
    int timeout_;
    std::unique_ptr<Transport> transport_;
    std::array<std::optional<aclrtStream>, kMaxExecutionGroups> owner_streams_{};
    std::atomic<int> views_{0};
    bool advertised_ = false;
    bool ready_ = false;
    bool quiescing_ = false;
    bool close_in_progress_ = false;
};
}  // namespace

void bind_cam_v2_owner(pybind11::module_& module)
{
    namespace py = pybind11;
    py::class_<CamV2Owner, std::shared_ptr<CamV2Owner>>(module, "CamV2Owner")
        .def_static("create", &CamV2Owner::create, py::arg("store"), py::arg("session_id"), py::arg("rank"),
            py::arg("physical_ranks"), py::arg("fp8"), py::arg("timeout_secs") = 60, py::arg("use_huge1g_page") = false,
            py::arg("window_count") = 1, py::arg("execution_groups") = 1, py::arg("pa_device_rounds") = false,
            py::arg("pa_member_mask") = 0, py::arg("role_source_mask") = 0,
            py::arg("pa_independent_sources") = false,
            py::arg("hidden") = AfdNativeCapacity::kFlash.hidden,
            py::arg("routed_experts") = AfdNativeCapacity::kFlash.experts,
            py::arg("top_k") = AfdNativeCapacity::kFlash.topK, py::arg("dp_width") = 0)
        .def("wait_peer_ready", &CamV2Owner::wait_peer_ready)
        .def("tensors", &CamV2Owner::tensors, py::arg("slot") = 0)
        .def("audit", &CamV2Owner::audit)
        .def("audit_role_queues", &CamV2Owner::audit_role_queues)
        .def("audit_auxiliary_attention_queues", &CamV2Owner::audit_auxiliary_attention_queues)
        .def("last_error", &CamV2Owner::last_error)
        .def("close", &CamV2Owner::close);
}
}  // namespace afd_plugin::cam_v2
