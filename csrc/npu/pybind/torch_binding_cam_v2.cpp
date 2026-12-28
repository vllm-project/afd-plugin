// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include <algorithm>
#include <initializer_list>
#include <optional>
#include <string>
#include <tuple>

#include <ATen/MemoryOverlap.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>

#include "afd_native_capacity.h"
#include "cam_v2_role_layout.h"
#include "cam_v2_mq_poll_abi.h"
#include "afd_ffn_queue_audit_v2/op_kernel/afd_native_ffn_queue_audit_tiling.h"
#include "afd_async_dispatch_send_arch35_v2/op_kernel/afd_native_dispatch_protocol.hpp"
#include "afd_async_combine_send_arch35_v2/op_kernel/afd_native_return_protocol.hpp"
#include "afd_async_dispatch_recv_arch35_v2/op_kernel/afd_native_dispatch_recv_tiling.h"
#include "afd_native_pa_credit.hpp"
#include "afd_native_pa_device_round.hpp"
#include "cam_v2_owner/cam_v2_owner.hpp"
#include <limits>
#include "utils/op_kernel/afd_native_ffn_active.hpp"
#include "pytorch_extension/op_api_common.h"

namespace afd_plugin::cam_v2 {
using namespace acl_api;

struct OwnerByteView {
    const at::Tensor& tensor;
};

aclTensor* ConvertType(const OwnerByteView& view)
{
    // Owner tensors can be views of aclrtMalloc storage. Describe their ND
    // bytes directly without downcasting the generic StorageImpl to NPUStorageImpl.
    static const auto create_tensor = GET_OP_API_FUNC(aclCreateTensor);
    TORCH_CHECK(create_tensor != nullptr, "ACL tensor descriptor provider unavailable");
    auto* descriptor = create_tensor(view.tensor.sizes().data(), 1, ACL_UINT8,
        view.tensor.strides().data(), 0, ACL_FORMAT_ND, view.tensor.sizes().data(), 1, view.tensor.data_ptr());
    TORCH_CHECK(descriptor != nullptr, "Could not describe the Native owner byte view");
    return descriptor;
}

namespace {
using namespace AfdNativeDispatchRecvConfig;
using deep_ep::afd::kAfdUseFrozenPiece;
using deep_ep::afd::kAfdPlanFrozenPa;
using deep_ep::afd::kAfdUseFrozenDa;
using deep_ep::afd::kAfdUseFrozenSources;

bool valid_piece_rows(int64_t ranks, int64_t rows,
    AfdNativeCapacity::Geometry model = AfdNativeCapacity::kFlash)
{
    const int64_t padded = AfdNativeCapacity::SourceSlots(ranks) * kMaxTokensPerRank * model.topK + model.LocalExperts(ranks) * (kExpertAlignment - 1);
    const auto max_aligned = (padded + kExpertAlignment - 1) / kExpertAlignment * kExpertAlignment;
    return rows > 0 && rows <= max_aligned && rows % kExpertAlignment == 0;
}

void check_owner_views(c10::Device device, std::initializer_list<const at::Tensor*> views)
{
    TORCH_CHECK(device.type() == c10::DeviceType::PrivateUse1, "Expected an owner on NPU");
    for (const auto* view : views) {
        TORCH_CHECK(view->device() == device && view->dim() == 1 && view->is_contiguous() &&
            view->scalar_type() == at::kByte, "Expected a contiguous owner byte vector on the selected NPU");
    }
}

void check_local_credit(const at::Tensor& payload, uintptr_t return_control, const at::Tensor& credit)
{
    using namespace deep_ep::afd;
    constexpr auto kReturnOffset = kAfdFfnWorkspaceBytes + sizeof(AfdDispatchControl);
    check_owner_views(payload.device(), {&credit});
    const auto address = reinterpret_cast<uintptr_t>(payload.data_ptr());
    const auto credit_ptr = reinterpret_cast<uintptr_t>(credit.data_ptr());
    TORCH_CHECK(credit.numel() == sizeof(AfdPaSlotCredit) && credit_ptr % alignof(AfdPaSlotCredit) == 0 &&
        credit_ptr >= return_control && credit_ptr - return_control == sizeof(AfdReturnControl) &&
        address >= return_control && address - return_control == kAfdPaNativePayloadOffset - kReturnOffset,
        "Expected payload, return control and credit views from the same registered PA slot");
}

void check_dispatch_window(const at::Tensor& buffer, int64_t physical_ranks, bool fp8, bool allow_prefilled = false)
{
    const auto bytes = buffer.numel();
    const auto expected = AfdNativeCapacity::RegisteredPayloadBytes(physical_ranks, fp8);
    TORCH_CHECK(bytes == expected ||
        (allow_prefilled && bytes == AfdNativeCapacity::DispatchBufferBytes(physical_ranks, fp8)),
        "Native dispatch window extent does not match the compiled capacity ", kMaxTokensPerRank,
        ": got ", bytes, " bytes, expected registered window ", expected, " bytes");
}

void check_return_window(const at::Tensor& buffer, int64_t physical_ranks)
{
    const auto bytes = buffer.numel();
    TORCH_CHECK(AfdNativeCapacity::IsRegisteredPayloadBytes(bytes, physical_ranks),
        "Native return window extent does not match the compiled capacity ", kMaxTokensPerRank,
        ": got ", bytes, " bytes");
}

using DispatchRecvOutputs = std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>;

DispatchRecvOutputs dispatch_recv_impl(
    const at::Tensor& recv_buffer, const at::Tensor& native_workspace,
    const at::Tensor& rank_prefix, const at::Tensor& expert_prefix,
    const at::Tensor& device_context, const at::Tensor& control,
    int64_t physical_ranks, int64_t rank, int64_t rows, bool fp8, int64_t expected_sources, int64_t generation,
    const at::Tensor* group_list = nullptr)
{
    TORCH_CHECK(AfdNativeCapacity::ValidWorld(physical_ranks), "Invalid CAM V2 transport extent");
    TORCH_CHECK(rank >= AfdNativeCapacity::SourceSlots(physical_ranks) && rank < AfdNativeCapacity::RankSpan(physical_ranks), "Expected an FFN rank");
    const auto model = AfdNativeCapacity::PrefixGeometry(expert_prefix.numel(), physical_ranks);
    TORCH_CHECK(rank_prefix.dim() == 1 &&
        rank_prefix.numel() == AfdNativeCapacity::PrefixSlots(physical_ranks), "Invalid CAM V2 source prefix");
    TORCH_CHECK(AfdNativeCapacity::WireKey(physical_ranks, model.index) &&
        expert_prefix.numel() == model.LocalExperts(physical_ranks),
        "Unsupported CAM V2 local expert count");
    const auto device = recv_buffer.device();
    TORCH_CHECK(device.type() == c10::DeviceType::PrivateUse1, "Expected an NPU receive buffer");
    for (const auto* input : {&recv_buffer, &native_workspace, &rank_prefix, &expert_prefix, &device_context, &control}) {
        TORCH_CHECK(input->device() == device && input->dim() == 1 && input->is_contiguous(),
            "Expected contiguous NPU vectors on the same device");
        TORCH_CHECK(reinterpret_cast<uintptr_t>(input->data_ptr()) % kExpertAlignment == 0,
            "Expected aligned input storage");
    }
    TORCH_CHECK(recv_buffer.scalar_type() == at::kByte && native_workspace.scalar_type() == at::kByte &&
        rank_prefix.scalar_type() == at::kInt && expert_prefix.scalar_type() == at::kInt &&
        device_context.scalar_type() == at::kByte && control.scalar_type() == at::kByte,
        "Expected byte buffers, owner context and int32 Native prefixes");
    for (const auto* input : {&recv_buffer, &rank_prefix, &expert_prefix}) {
        TORCH_CHECK(at::get_overlap_status(native_workspace, *input) == at::MemOverlapStatus::No,
            "Native DR workspace must be disjoint from read-only inputs");
    }
    const int64_t dedup_capacity = AfdNativeCapacity::SourceSlots(physical_ranks) * kMaxTokensPerRank;
    const int64_t raw_capacity = dedup_capacity * model.topK;
    const int64_t padded_capacity = raw_capacity + model.LocalExperts(physical_ranks) * (kExpertAlignment - 1);
    const bool autoPlanPa = expected_sources == kAfdPlanFrozenPa;
    const bool bounded = expected_sources == kAfdUseFrozenPiece || expected_sources == kAfdUseFrozenDa || autoPlanPa;
    const bool frozen = expected_sources == kAfdUseFrozenSources || bounded;
    TORCH_CHECK(frozen ? generation == 0 :
        (expected_sources >= 0 && expected_sources < (1LL << (AfdNativeCapacity::SourceSlots(physical_ranks))) &&
            (generation != 0 || expected_sources == 0)), "Invalid DR generation or expected source mask");
    const bool paInput = (expected_sources == kAfdUseFrozenPiece || expected_sources == kAfdUseFrozenSources || autoPlanPa) &&
        (recv_buffer.numel() == AfdNativeCapacity::PaDevicePayloadBytes(physical_ranks, rank, fp8, model) ||
         (autoPlanPa && deep_ep::afd::IsRolePayloadBytes(recv_buffer.numel(), physical_ranks, false, true, fp8, model)));
    const bool compactDa = expected_sources == kAfdUseFrozenDa &&
        deep_ep::afd::IsRolePayloadBytes(recv_buffer.numel(), physical_ranks, false, false, fp8, model);
    TORCH_CHECK(!autoPlanPa || (paInput && group_list != nullptr),
        "Device PA DR requires the F input window and a group list");
    if (!paInput && !compactDa) {
        TORCH_CHECK(!model.index, "This transport shape requires compact role windows");
        check_dispatch_window(recv_buffer, physical_ranks, fp8, generation == 0 && expected_sources == 0);
    }
    TORCH_CHECK(bounded ? valid_piece_rows(physical_ranks, rows, model) : rows >= padded_capacity,
        "Invalid output capacity for the selected Native DR mode");
    if (group_list != nullptr) {
        TORCH_CHECK(bounded && group_list->device() == device &&
            group_list->scalar_type() == at::kLong &&
            group_list->is_contiguous() && group_list->dim() == 1 && group_list->numel() == model.LocalExperts(physical_ranks) &&
            reinterpret_cast<uintptr_t>(group_list->data_ptr()) % kExpertAlignment == 0,
            "Expected a contiguous int64 GMM group list on the receive device");
        for (const auto* input : {&recv_buffer, &native_workspace, &rank_prefix, &expert_prefix, &device_context, &control}) {
            TORCH_CHECK(at::get_overlap_status(*group_list, *input) == at::MemOverlapStatus::No,
                "GMM group list must be disjoint from Native DR inputs and workspace");
        }
    }
    const c10_npu::NPUGuard device_guard(device);
    const auto options = recv_buffer.options();
    auto recv_x = at::empty({rows, model.hidden}, options.dtype(fp8 ? at::kFloat8_e4m3fn : at::kBFloat16));
    auto recv_sf = at::empty({fp8 ? rows : 1, fp8 ? model.scalePairs : 1}, options.dtype(at::kShort));
    auto recv_weights = at::empty({rows}, options.dtype(at::kFloat));
    auto recv_metadata = at::empty({dedup_capacity, model.topK + 2}, options.dtype(at::kInt));
    const int64_t fp8_flag = fp8;
    const OwnerByteView inbox{recv_buffer}, scratch{native_workspace}, context_view{device_context}, control_view{control};
    const auto groups = group_list ? std::optional<at::Tensor>(*group_list) : std::nullopt;
    EXEC_NPU_CMD(aclnnAfdAsyncDispatchRecvV2, inbox, scratch, rank_prefix, expert_prefix,
        context_view, control_view, groups, physical_ranks, rank, rows, fp8_flag, expected_sources, generation,
        recv_x, recv_sf, recv_weights, recv_metadata);
    return {recv_x, recv_sf, recv_weights, recv_metadata};
}

DispatchRecvOutputs dispatch_recv(const at::Tensor& recv_buffer, const at::Tensor& native_workspace,
    const at::Tensor& rank_prefix, const at::Tensor& expert_prefix, int64_t physical_ranks, int64_t rank,
    int64_t rows, bool fp8)
{
    return dispatch_recv_impl(recv_buffer, native_workspace, rank_prefix, expert_prefix, recv_buffer, recv_buffer,
        physical_ranks, rank, rows, fp8, 0, 0);
}

DispatchRecvOutputs dispatch_recv_sync(const at::Tensor& recv_buffer, const at::Tensor& native_workspace,
    const at::Tensor& rank_prefix, const at::Tensor& expert_prefix, const at::Tensor& device_context,
    const at::Tensor& control, int64_t physical_ranks, int64_t rank, int64_t rows, bool fp8,
    int64_t expected_sources, int64_t generation)
{
    TORCH_CHECK(generation != 0 && expected_sources >= 0, "Live DR requires a nonzero generation and a source mask");
    return dispatch_recv_impl(recv_buffer, native_workspace, rank_prefix, expert_prefix, device_context, control,
        physical_ranks, rank, rows, fp8, expected_sources, generation);
}

DispatchRecvOutputs dispatch_recv_scheduled(const at::Tensor& recv_buffer, const at::Tensor& native_workspace,
    const at::Tensor& rank_prefix, const at::Tensor& expert_prefix, const at::Tensor& device_context,
    const at::Tensor& control, int64_t physical_ranks, int64_t rank, int64_t rows, bool fp8)
{
    return dispatch_recv_impl(recv_buffer, native_workspace, rank_prefix, expert_prefix, device_context, control,
        physical_ranks, rank, rows, fp8, kAfdUseFrozenSources, 0);
}

DispatchRecvOutputs dispatch_recv_piece(const at::Tensor& recv_buffer, const at::Tensor& native_workspace,
    const at::Tensor& rank_prefix, const at::Tensor& expert_prefix, const at::Tensor& device_context,
    const at::Tensor& control, int64_t physical_ranks, int64_t rank, int64_t rows, bool fp8)
{
    return dispatch_recv_impl(recv_buffer, native_workspace, rank_prefix, expert_prefix, device_context, control,
        physical_ranks, rank, rows, fp8, kAfdUseFrozenPiece, 0);
}

DispatchRecvOutputs dispatch_recv_da(const at::Tensor& recv_buffer, const at::Tensor& native_workspace,
    const at::Tensor& rank_prefix, const at::Tensor& expert_prefix, const at::Tensor& device_context,
    const at::Tensor& control, int64_t physical_ranks, int64_t rank, int64_t rows, bool fp8)
{
    return dispatch_recv_impl(recv_buffer, native_workspace, rank_prefix, expert_prefix, device_context, control,
        physical_ranks, rank, rows, fp8, kAfdUseFrozenDa, 0);
}

DispatchRecvOutputs dispatch_recv_piece_gmm(const at::Tensor& recv_buffer, const at::Tensor& native_workspace,
    const at::Tensor& rank_prefix, const at::Tensor& expert_prefix, const at::Tensor& device_context,
    const at::Tensor& control, const at::Tensor& group_list, int64_t physical_ranks, int64_t rank, int64_t rows, bool fp8)
{
    return dispatch_recv_impl(recv_buffer, native_workspace, rank_prefix, expert_prefix, device_context, control,
        physical_ranks, rank, rows, fp8, kAfdUseFrozenPiece, 0, &group_list);
}

DispatchRecvOutputs dispatch_recv_pa_subround(const at::Tensor& recv_buffer, const at::Tensor& native_workspace,
    const at::Tensor& rank_prefix, const at::Tensor& expert_prefix, const at::Tensor& device_context,
    const at::Tensor& control, const at::Tensor& group_list, int64_t physical_ranks, int64_t rank, int64_t rows, bool fp8)
{
    for (const auto* input : {&recv_buffer, &expert_prefix, &device_context, &control}) {
        TORCH_CHECK(at::get_overlap_status(rank_prefix, *input) == at::MemOverlapStatus::No,
            "PA rank prefix must have independent storage");
    }
    for (const auto* input : {&recv_buffer, &device_context, &control}) {
        TORCH_CHECK(at::get_overlap_status(expert_prefix, *input) == at::MemOverlapStatus::No,
            "PA expert prefix must have independent storage");
    }
    return dispatch_recv_impl(recv_buffer, native_workspace, rank_prefix, expert_prefix, device_context, control,
        physical_ranks, rank, rows, fp8, kAfdPlanFrozenPa, 0, &group_list);
}

at::Tensor ffn_poll(const at::Tensor& control, int64_t physical_ranks)
{
    TORCH_CHECK(physical_ranks == 4 || physical_ranks == 8, "Expected 4 or 8 physical ranks");
    const auto device = control.device();
    check_owner_views(device, {&control});
    TORCH_CHECK(control.numel() == kDispatchControlBytes, "Invalid dispatch control extent");
    const c10_npu::NPUGuard device_guard(device);
    auto observation = at::empty({4}, control.options().dtype(at::kLong));
    const OwnerByteView control_view{control};
    EXEC_NPU_CMD(aclnnAfdFfnPollV2, control_view, physical_ranks, observation);
    return observation;
}

void validate_mq_config(int64_t physical_ranks, int64_t pa_mask, int64_t da_mask, int64_t layers)
{
    TORCH_CHECK(AfdNativeCapacity::ValidWorld(physical_ranks), "Invalid CAM V2 transport extent");
    const auto sources = AfdNativeCapacity::SourceSlots(physical_ranks);
    TORCH_CHECK(pa_mask >= 0 && pa_mask < (1LL << sources) && da_mask >= 0 &&
        da_mask < (1LL << (::cam_v2::kDaSlots * sources)) && (pa_mask || da_mask) &&
        layers > 0 && layers <= AfdNativeCapacity::kMaxLayers, "Invalid CAM V2 MQ scheduler configuration");
}

void validate_mq_words(const at::Tensor& words, const at::Device& device, int64_t extent)
{
    TORCH_CHECK(words.device() == device && words.is_contiguous() && words.dim() == 1 &&
        words.scalar_type() == at::kLong && words.numel() == extent &&
        reinterpret_cast<uintptr_t>(words.data_ptr()) % 64 == 0, "Invalid CAM V2 MQ storage");
}

at::Tensor ffn_poll_timestamp(const at::Tensor& pa_control, const at::Tensor& pa_workspace,
    const at::Tensor& da_control, const at::Tensor& da_workspace, const at::Tensor& timestamps,
    int64_t physical_ranks, int64_t pa_mask, int64_t da_mask, int64_t layers)
{
    validate_mq_config(physical_ranks, pa_mask, da_mask, layers);
    const auto device = pa_control.device();
    check_owner_views(device, {&pa_control, &pa_workspace, &da_control, &da_workspace});
    validate_mq_words(timestamps, device, ::cam_v2::kTimestampWords);
    TORCH_CHECK(pa_control.numel() == kDispatchControlBytes && da_control.numel() == kDispatchControlBytes &&
        pa_workspace.numel() == deep_ep::afd::kAfdFfnWorkspaceBytes &&
        da_workspace.numel() == deep_ep::afd::kAfdFfnWorkspaceBytes, "Invalid CAM V2 Poll owner views");
    const c10_npu::NPUGuard guard(device);
    auto poll = at::empty({::cam_v2::PollWords(physical_ranks)}, timestamps.options());
    const OwnerByteView pa_control_view{pa_control}, pa_workspace_view{pa_workspace};
    const OwnerByteView da_control_view{da_control}, da_workspace_view{da_workspace};
    EXEC_NPU_CMD(aclnnCamAfdFfnPollTimestampV2, pa_control_view, pa_workspace_view,
        da_control_view, da_workspace_view, timestamps, physical_ranks, pa_mask, da_mask, layers, poll);
    return poll;
}

std::tuple<at::Tensor, at::Tensor> ffn_reference_scheduler(const at::Tensor& pa_workspace,
    const at::Tensor& da_workspace, const at::Tensor& poll, int64_t physical_ranks,
    int64_t pa_mask, int64_t da_mask, int64_t layers, int64_t da_capacity)
{
    validate_mq_config(physical_ranks, pa_mask, da_mask, layers);
    const auto device = pa_workspace.device();
    check_owner_views(device, {&pa_workspace, &da_workspace});
    validate_mq_words(poll, device, ::cam_v2::PollWords(physical_ranks));
    TORCH_CHECK(pa_workspace.numel() == deep_ep::afd::kAfdFfnWorkspaceBytes &&
        da_workspace.numel() == deep_ep::afd::kAfdFfnWorkspaceBytes &&
        (!da_mask || da_capacity > 0) && da_capacity <= INT32_MAX, "Invalid CAM V2 Scheduler owner views");
    const c10_npu::NPUGuard guard(device);
    auto departures = at::empty({::cam_v2::DepartureWords(physical_ranks)}, poll.options());
    auto pick = at::empty({::cam_v2::kPickWords}, poll.options());
    const OwnerByteView pa_view{pa_workspace}, da_view{da_workspace};
    EXEC_NPU_CMD(aclnnCamAfdFfnReferenceSchedulerV2, pa_view, da_view, poll, physical_ranks,
        pa_mask, da_mask, layers, da_capacity, departures, pick);
    return {departures, pick};
}

at::Tensor ffn_scheduler_impl(const at::Tensor& control, const at::Tensor& native_workspace,
    const at::Tensor& observation, int64_t physical_ranks, int64_t rank, int64_t expected_sources, int64_t da_rows,
    int64_t model_layers = 0)
{
    using deep_ep::afd::kAfdFfnWorkspaceBytes;
    TORCH_CHECK(physical_ranks == 4 || physical_ranks == 8, "Expected 4 or 8 physical ranks");
    const auto sources = AfdNativeCapacity::SourceSlots(physical_ranks);
    const auto mask_width = da_rows > 0 ? deep_ep::afd::kAfdPaWindowLimit * sources : sources;
    TORCH_CHECK(rank >= sources && rank < AfdNativeCapacity::RankSpan(physical_ranks) &&
        expected_sources > 0 && expected_sources < (1LL << mask_width), "Invalid F rank or A source mask");
    const auto device = control.device();
    check_owner_views(device, {&control, &native_workspace});
    TORCH_CHECK(control.numel() == kDispatchControlBytes && native_workspace.numel() == kAfdFfnWorkspaceBytes &&
        at::get_overlap_status(control, native_workspace) == at::MemOverlapStatus::No,
        "Expected disjoint Native workspace and dispatch control views");
    TORCH_CHECK(observation.device() == device && observation.dim() == 1 && observation.numel() == 4 &&
        observation.is_contiguous() && observation.scalar_type() == at::kLong, "Expected an NPU Ready observation");
    const c10_npu::NPUGuard device_guard(device);
    TORCH_CHECK(da_rows == 0 || valid_piece_rows(physical_ranks, da_rows), "Invalid DA physical row capacity");
    const OwnerByteView control_view{control}, scratch{native_workspace};
    if (model_layers != 0) {
        auto result = at::empty({observation.numel() + 1}, observation.options());
        EXEC_NPU_CMD(aclnnAfdFfnSchedulerLayeredV2, control_view, scratch, observation, physical_ranks, rank,
            expected_sources, da_rows, model_layers, result);
        return result;
    }
    auto pick = at::empty_like(observation);
    if (da_rows != 0) {
        EXEC_NPU_CMD(aclnnAfdFfnSchedulerDaV2, control_view, scratch, observation, physical_ranks, rank,
            expected_sources, da_rows, pick);
    } else {
        EXEC_NPU_CMD(aclnnAfdFfnSchedulerV2, control_view, scratch, observation, physical_ranks, rank,
            expected_sources, pick);
    }
    return pick;
}

at::Tensor ffn_scheduler(const at::Tensor& control, const at::Tensor& native_workspace,
    const at::Tensor& observation, int64_t physical_ranks, int64_t rank, int64_t expected_sources)
{
    return ffn_scheduler_impl(control, native_workspace, observation, physical_ranks, rank, expected_sources, 0);
}

at::Tensor ffn_scheduler_da(const at::Tensor& control, const at::Tensor& native_workspace,
    const at::Tensor& observation, int64_t physical_ranks, int64_t rank, int64_t eligible_sources, int64_t rows)
{
    TORCH_CHECK(rows > 0, "DA admission requires a positive physical row capacity");
    return ffn_scheduler_impl(control, native_workspace, observation, physical_ranks, rank, eligible_sources, rows);
}

std::tuple<at::Tensor, at::Tensor> ffn_scheduler_layered(const at::Tensor& control, const at::Tensor& native_workspace,
    const at::Tensor& observation, int64_t physical_ranks, int64_t rank, int64_t eligible_sources,
    int64_t rows, int64_t model_layers)
{
    TORCH_CHECK(model_layers > 0 && model_layers <= INT32_MAX, "Invalid Layered GMM model layer count");
    auto result = ffn_scheduler_impl(control, native_workspace, observation, physical_ranks, rank,
        eligible_sources, rows, model_layers);
    return {result.narrow(0, 0, observation.numel()), result.narrow(0, observation.numel(), 1)};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> ffn_piece_plan(const at::Tensor& buffer,
    const at::Tensor& native_workspace, const at::Tensor& control, const at::Tensor& return_control,
    int64_t physical_ranks, int64_t rank, int64_t qalloc)
{
    TORCH_CHECK(physical_ranks == 4 || physical_ranks == 8, "Expected 4 or 8 physical ranks");
    TORCH_CHECK(rank >= AfdNativeCapacity::SourceSlots(physical_ranks) && rank < AfdNativeCapacity::RankSpan(physical_ranks) && valid_piece_rows(physical_ranks, qalloc),
        "Invalid F rank or Native slice capacity");
    const auto device = buffer.device();
    check_owner_views(device, {&buffer, &native_workspace, &control, &return_control});
    if (return_control.numel() == deep_ep::afd::kAfdPaDeviceReturnControlBytes) {
        TORCH_CHECK(AfdNativeCapacity::IsPaDeviceFInputBytes(buffer.numel(), physical_ranks),
            "Expected the F role's PA device input window");
    } else {
        check_return_window(buffer, physical_ranks);
    }
    TORCH_CHECK(native_workspace.numel() == deep_ep::afd::kAfdFfnWorkspaceBytes &&
        control.numel() == kDispatchControlBytes &&
            (return_control.numel() == sizeof(deep_ep::afd::AfdReturnControl) ||
             return_control.numel() == deep_ep::afd::kAfdPaDeviceReturnControlBytes),
        "Invalid Native planning workspace or control extent");
    const c10_npu::NPUGuard guard(device);
    auto rank_prefix = at::empty({physical_ranks}, buffer.options().dtype(at::kInt));
    auto expert_prefix = at::empty({AfdNativeCapacity::kFlash.LocalExperts(physical_ranks)}, buffer.options().dtype(at::kInt));
    constexpr int64_t kPlanWords = 6;
    auto plan = at::empty({kPlanWords}, buffer.options().dtype(at::kLong));
    const OwnerByteView inbox{buffer}, scratch{native_workspace}, ready{control}, done{return_control};
    EXEC_NPU_CMD(aclnnAfdFfnPiecePlanV2, inbox, scratch, ready, done, physical_ranks, rank, qalloc,
        rank_prefix, expert_prefix, plan);
    return {rank_prefix, expert_prefix, plan};
}

std::tuple<at::Tensor, at::Tensor> dispatch_send_impl(
    const at::Tensor& x, const at::Tensor& sf, const at::Tensor& topk_idx, const at::Tensor& topk_weights,
    const at::Tensor& recv_buffer, const at::Tensor& native_workspace, const at::Tensor& device_context,
    const at::Tensor& control, int64_t physical_ranks, int64_t rank, int64_t num_tokens, int64_t generation,
    const at::Tensor* credit, std::optional<int64_t> model_layer = std::nullopt, int64_t pa_round_tokens = 0)
{
    TORCH_CHECK(x.dim() == 2, "CAM V2 expects a matrix");
    const auto model = AfdNativeCapacity::InputGeometry(x.size(1));
    const bool pa_device = pa_round_tokens != 0;
    TORCH_CHECK(!pa_device || (credit != nullptr && model_layer &&
        kMaxTokensPerRank == AfdNativeCapacity::kPaCommunicationRoundTokens &&
        AfdNativeCapacity::ValidPaRoundTokens(pa_round_tokens) &&
        AfdNativeCapacity::ValidPaBaseGeneration(static_cast<uint64_t>(generation),
            static_cast<int32_t>(pa_round_tokens))), "Invalid PA device round geometry or epoch");
    TORCH_CHECK(!model_layer || (*model_layer >= 0 && *model_layer <= INT32_MAX), "Invalid model layer");
    TORCH_CHECK(AfdNativeCapacity::ValidWorld(physical_ranks), "Invalid CAM V2 transport extent");
    TORCH_CHECK(rank >= 0 && rank < AfdNativeCapacity::SourceSlots(physical_ranks) && generation != 0, "Expected an A rank and generation");
    const auto capacity = pa_device ? AfdNativeCapacity::kPaMaxMicrobatchTokens : kMaxTokensPerRank;
    TORCH_CHECK(num_tokens >= 0 && num_tokens <= capacity, "Invalid logical token count");
    const auto device = x.device();
    TORCH_CHECK(device.type() == c10::DeviceType::PrivateUse1, "Expected an NPU activation");
    for (const auto* input : {&sf, &topk_idx, &topk_weights, &recv_buffer, &native_workspace, &device_context, &control}) {
        TORCH_CHECK(input->device() == device, "Expected all DS operands on the same NPU");
    }
    const bool fp8 = x.scalar_type() == at::kFloat8_e4m3fn;
    TORCH_CHECK(fp8 || x.scalar_type() == at::kBFloat16, "Expected Native BF16 or FP8 E4M3FN activation");
    TORCH_CHECK(x.dim() == 2 && x.size(0) >= std::max<int64_t>(1, num_tokens) && x.size(1) == model.hidden &&
            x.is_contiguous() && topk_idx.dim() == 2 && topk_idx.size(0) == x.size(0) && topk_idx.size(1) == model.topK &&
            topk_weights.sizes() == topk_idx.sizes() && topk_idx.scalar_type() == at::kLong &&
            topk_weights.scalar_type() == at::kFloat && topk_idx.is_contiguous() && topk_weights.is_contiguous(),
        "Invalid Native DS activation or route shape");
    TORCH_CHECK(sf.dim() == 2 && sf.scalar_type() == at::kShort &&
            (fp8 ? sf.size(0) == x.size(0) && sf.size(1) == model.scalePairs : sf.numel() == 1),
        "Expected packed Native SF or the BF16 dummy SF");
    for (const auto* tensor : {&recv_buffer, &native_workspace, &device_context, &control}) {
        TORCH_CHECK(tensor->dim() == 1 && tensor->is_contiguous() && tensor->scalar_type() == at::kByte,
            "Expected a contiguous owner byte vector");
    }
    if (pa_device) {
        TORCH_CHECK(recv_buffer.numel() == AfdNativeCapacity::PaDevicePayloadBytes(physical_ranks, rank, fp8, model),
            "Expected the A role's full PA return window");
    } else if (deep_ep::afd::IsRolePayloadBytes(recv_buffer.numel(), physical_ranks, true, false, false, model)) {
        TORCH_CHECK(num_tokens <= deep_ep::afd::kDaWindowTokens && credit == nullptr,
            "Compact DA DS requires at most 512 tokens in a DA window");
    } else {
        TORCH_CHECK(!model.index, "This transport shape requires compact role windows");
        check_dispatch_window(recv_buffer, physical_ranks, fp8);
    }
    if (credit != nullptr) {
        TORCH_CHECK(control.numel() == sizeof(deep_ep::afd::AfdDispatchControl), "Invalid PA dispatch control extent");
        const auto anchor = reinterpret_cast<uintptr_t>(native_workspace.data_ptr());
        const auto slot_control = reinterpret_cast<uintptr_t>(control.data_ptr());
        constexpr int64_t kWindowAlignment = 2 * 1024 * 1024;
        const auto bytes = recv_buffer.numel();
        const auto stride = deep_ep::afd::kAfdPaNativePayloadOffset +
            (bytes + kWindowAlignment - 1) / kWindowAlignment * kWindowAlignment;
        TORCH_CHECK(slot_control >= anchor && slot_control - anchor >= deep_ep::afd::kAfdFfnWorkspaceBytes &&
            (slot_control - anchor - deep_ep::afd::kAfdFfnWorkspaceBytes) % stride == 0 &&
            (slot_control - anchor - deep_ep::afd::kAfdFfnWorkspaceBytes) / stride < deep_ep::afd::kAfdPaWindowLimit,
            "Expected a registered PA slot within the Native workspace geometry");
        check_local_credit(recv_buffer, slot_control + control.numel(), *credit);
    }
    const c10_npu::NPUGuard device_guard(device);
    // Native sends the activation separately from one packed metadata record.
    const auto metadata_bytes = AfdNativeCapacity::DispatchMetadataBytes(fp8, model);
    const int64_t sf_token_stride = fp8 ? sf.stride(0) : 0;
    const int64_t sf_hidden_stride = fp8 ? sf.stride(1) : 0;
    auto metadata = at::empty({x.size(0), metadata_bytes}, x.options().dtype(at::kByte));
    auto dst_slot = at::empty({x.size(0), model.topK}, x.options().dtype(at::kInt));
    auto dst_gsge = at::empty_like(dst_slot);
    const OwnerByteView inbox{recv_buffer}, scratch{native_workspace}, context_view{device_context}, control_view{control};
    const int64_t use_pa_slot = credit != nullptr;
    const int64_t layer = model_layer.value_or(0);
    EXEC_NPU_CMD(aclnnAfdAsyncDispatchSendV2, x, sf, topk_idx, topk_weights, inbox, scratch,
        context_view, control_view, physical_ranks, rank, num_tokens, sf_token_stride, sf_hidden_stride,
        generation, use_pa_slot, layer, pa_round_tokens, metadata, dst_slot, dst_gsge);
    return {dst_slot, dst_gsge};
}

std::tuple<at::Tensor, at::Tensor> dispatch_send(
    const at::Tensor& x, const at::Tensor& sf, const at::Tensor& topk_idx, const at::Tensor& topk_weights,
    const at::Tensor& recv_buffer, const at::Tensor& native_workspace, const at::Tensor& device_context,
    const at::Tensor& control, int64_t physical_ranks, int64_t rank, int64_t num_tokens, int64_t generation)
{
    return dispatch_send_impl(x, sf, topk_idx, topk_weights, recv_buffer, native_workspace, device_context,
        control, physical_ranks, rank, num_tokens, generation, nullptr);
}

std::tuple<at::Tensor, at::Tensor> dispatch_send_reuse(
    const at::Tensor& x, const at::Tensor& sf, const at::Tensor& topk_idx, const at::Tensor& topk_weights,
    const at::Tensor& recv_buffer, const at::Tensor& native_workspace, const at::Tensor& device_context,
    const at::Tensor& control, const at::Tensor& slot_credit,
    int64_t physical_ranks, int64_t rank, int64_t num_tokens, int64_t generation)
{
    return dispatch_send_impl(x, sf, topk_idx, topk_weights, recv_buffer, native_workspace, device_context,
        control, physical_ranks, rank, num_tokens, generation, &slot_credit);
}

std::tuple<at::Tensor, at::Tensor> dispatch_send_layered(
    const at::Tensor& x, const at::Tensor& sf, const at::Tensor& topk_idx, const at::Tensor& topk_weights,
    const at::Tensor& recv_buffer, const at::Tensor& native_workspace, const at::Tensor& device_context,
    const at::Tensor& control, const std::optional<at::Tensor>& slot_credit,
    int64_t physical_ranks, int64_t rank, int64_t num_tokens, int64_t generation, int64_t model_layer)
{
    return dispatch_send_impl(x, sf, topk_idx, topk_weights, recv_buffer, native_workspace, device_context,
        control, physical_ranks, rank, num_tokens, generation, slot_credit ? &*slot_credit : nullptr, model_layer);
}

std::tuple<at::Tensor, at::Tensor> dispatch_send_pa_device(
    const at::Tensor& x, const at::Tensor& sf, const at::Tensor& topk_idx, const at::Tensor& topk_weights,
    const at::Tensor& recv_buffer, const at::Tensor& native_workspace, const at::Tensor& device_context,
    const at::Tensor& control, const std::optional<at::Tensor>& slot_credit,
    int64_t physical_ranks, int64_t rank, int64_t num_tokens, int64_t generation,
    int64_t model_layer, int64_t pa_comm_round_tokens)
{
    TORCH_CHECK(AfdNativeCapacity::ValidPaRoundTokens(pa_comm_round_tokens),
        "Expected PA communication round tokens in [1, ", AfdNativeCapacity::kPaCommunicationRoundTokens, "]");
    return dispatch_send_impl(x, sf, topk_idx, topk_weights, recv_buffer, native_workspace, device_context,
        control, physical_ranks, rank, num_tokens, generation, slot_credit ? &*slot_credit : nullptr,
        model_layer, pa_comm_round_tokens);
}

at::Tensor combine_send_impl(const at::Tensor& x, const at::Tensor& weights, const at::Tensor& src_metadata,
    const at::Tensor& rank_prefix, const at::Tensor& buffer, const at::Tensor& workspace,
    const at::Tensor& device_context, const at::Tensor& return_control, int64_t physical_ranks, int64_t rank,
    int64_t expected_sources, int64_t generation)
{
    TORCH_CHECK(x.dim() == 2, "CAM V2 expects a matrix");
    const auto model = AfdNativeCapacity::InputGeometry(x.size(1));
    TORCH_CHECK(AfdNativeCapacity::ValidWorld(physical_ranks), "Invalid CAM V2 transport extent");
    const auto sources = AfdNativeCapacity::SourceSlots(physical_ranks);
    const bool autoPlanPa = expected_sources == kAfdPlanFrozenPa;
    const bool bounded = expected_sources == kAfdUseFrozenPiece || expected_sources == kAfdUseFrozenDa || autoPlanPa;
    const bool frozen = expected_sources == kAfdUseFrozenSources || bounded;
    const bool valid_ticket = frozen ? generation == 0 :
        generation != 0 && expected_sources >= 0 && expected_sources < (1LL << sources);
    TORCH_CHECK(rank >= sources && rank < AfdNativeCapacity::RankSpan(physical_ranks) && valid_ticket, "Invalid CS rank, membership or generation");
    const auto device = x.device();
    check_owner_views(device, {&buffer, &workspace, &device_context, &return_control});
    if (return_control.numel() == deep_ep::afd::kAfdPaDeviceReturnControlBytes) {
        TORCH_CHECK((expected_sources == kAfdUseFrozenPiece || expected_sources == kAfdUseFrozenSources || autoPlanPa) &&
            (AfdNativeCapacity::IsPaDeviceFInputBytes(buffer.numel(), physical_ranks, model) ||
             deep_ep::afd::IsRoleInboxBytes(buffer.numel(), physical_ranks, true, model)),
            "Expected a frozen PA device transaction and the F role's input window");
    } else {
        TORCH_CHECK(!autoPlanPa, "Device PA CS requires the PA round ledger");
        if (expected_sources != kAfdUseFrozenDa ||
            !deep_ep::afd::IsRoleInboxBytes(buffer.numel(), physical_ranks, false, model)) {
            TORCH_CHECK(!model.index, "This transport shape requires compact role windows");
            check_return_window(buffer, physical_ranks);
        }
    }
    for (const auto* tensor : {&x, &weights, &src_metadata, &rank_prefix}) {
        TORCH_CHECK(tensor->device() == device && tensor->is_contiguous(),
            "Expected contiguous Native CS operands on the owner device");
    }
    TORCH_CHECK(x.dim() == 2 && x.size(1) == model.hidden && x.scalar_type() == at::kBFloat16 &&
        weights.dim() == 1 && weights.size(0) == x.size(0) && weights.scalar_type() == at::kFloat,
        "Expected preweighted BF16 expert rows and Native FP32 weight sidecar");
    TORCH_CHECK(!bounded || valid_piece_rows(physical_ranks, x.size(0), model),
        "Invalid input capacity for the Native CS slice");
    TORCH_CHECK(src_metadata.dim() == 2 && src_metadata.size(1) == model.topK + 2 &&
        src_metadata.size(0) >= sources * kMaxTokensPerRank && src_metadata.scalar_type() == at::kInt &&
        rank_prefix.dim() == 1 && rank_prefix.size(0) == AfdNativeCapacity::PrefixSlots(physical_ranks) && rank_prefix.scalar_type() == at::kInt,
        "Expected Native source metadata and rank prefix");
    const c10_npu::NPUGuard device_guard(device);
    auto send_buffer = at::empty({sources * kMaxTokensPerRank, AfdNativeCapacity::ReturnRecordBytes(model)},
        x.options().dtype(at::kByte));
    const OwnerByteView inbox{buffer}, scratch{workspace}, context_view{device_context}, done{return_control};
    EXEC_NPU_CMD(aclnnAfdAsyncCombineSendV2, x, weights, src_metadata, rank_prefix, inbox, scratch,
        context_view, done, physical_ranks, rank, expected_sources, generation, send_buffer);
    return send_buffer;
}

at::Tensor combine_send(const at::Tensor& x, const at::Tensor& weights, const at::Tensor& src_metadata,
    const at::Tensor& rank_prefix, const at::Tensor& buffer, const at::Tensor& workspace,
    const at::Tensor& device_context, const at::Tensor& return_control, int64_t physical_ranks, int64_t rank,
    int64_t expected_sources, int64_t generation)
{
    TORCH_CHECK(expected_sources >= 0, "Expected a source mask");
    return combine_send_impl(x, weights, src_metadata, rank_prefix, buffer, workspace, device_context, return_control,
        physical_ranks, rank, expected_sources, generation);
}

at::Tensor combine_send_scheduled(const at::Tensor& x, const at::Tensor& weights, const at::Tensor& src_metadata,
    const at::Tensor& rank_prefix, const at::Tensor& buffer, const at::Tensor& workspace,
    const at::Tensor& device_context, const at::Tensor& return_control, int64_t physical_ranks, int64_t rank)
{
    return combine_send_impl(x, weights, src_metadata, rank_prefix, buffer, workspace, device_context, return_control,
        physical_ranks, rank, kAfdUseFrozenSources, 0);
}

at::Tensor combine_send_piece(const at::Tensor& x, const at::Tensor& weights, const at::Tensor& src_metadata,
    const at::Tensor& rank_prefix, const at::Tensor& buffer, const at::Tensor& workspace,
    const at::Tensor& device_context, const at::Tensor& return_control, int64_t physical_ranks, int64_t rank)
{
    return combine_send_impl(x, weights, src_metadata, rank_prefix, buffer, workspace, device_context, return_control,
        physical_ranks, rank, kAfdUseFrozenPiece, 0);
}

at::Tensor combine_send_pa_subround(const at::Tensor& x, const at::Tensor& weights, const at::Tensor& src_metadata,
    const at::Tensor& rank_prefix, const at::Tensor& buffer, const at::Tensor& workspace,
    const at::Tensor& device_context, const at::Tensor& return_control, int64_t physical_ranks, int64_t rank)
{
    return combine_send_impl(x, weights, src_metadata, rank_prefix, buffer, workspace, device_context, return_control,
        physical_ranks, rank, kAfdPlanFrozenPa, 0);
}

at::Tensor combine_send_da(const at::Tensor& x, const at::Tensor& weights, const at::Tensor& src_metadata,
    const at::Tensor& rank_prefix, const at::Tensor& buffer, const at::Tensor& workspace,
    const at::Tensor& device_context, const at::Tensor& return_control, int64_t physical_ranks, int64_t rank)
{
    return combine_send_impl(x, weights, src_metadata, rank_prefix, buffer, workspace, device_context, return_control,
        physical_ranks, rank, kAfdUseFrozenDa, 0);
}

std::tuple<at::Tensor, at::Tensor> combine_recv_impl(const at::Tensor& topk_idx, const at::Tensor& buffer,
    const at::Tensor& device_context, const at::Tensor& return_control, int64_t physical_ranks, int64_t rank,
    int64_t num_tokens, int64_t expected_f, int64_t generation, const at::Tensor* credit, int64_t pa_round_tokens = 0)
{
    TORCH_CHECK(AfdNativeCapacity::ValidWorld(physical_ranks), "Invalid CAM V2 transport extent");
    const auto model = deep_ep::afd::ReturnGeometry(buffer.numel(), physical_ranks);
    const bool pa_device = pa_round_tokens != 0;
    const auto f = AfdNativeCapacity::FfnRanks(physical_ranks);
    TORCH_CHECK(rank >= 0 && rank < AfdNativeCapacity::SourceSlots(physical_ranks) && generation != 0 && expected_f >= 0 && expected_f < (1LL << f),
        "Invalid CR rank, membership or generation");
    const auto device = topk_idx.device();
    check_owner_views(device, {&buffer, &device_context, &return_control});
    if (pa_device) {
        TORCH_CHECK(credit != nullptr && kMaxTokensPerRank == AfdNativeCapacity::kPaCommunicationRoundTokens &&
            AfdNativeCapacity::ValidPaRoundTokens(pa_round_tokens) &&
            AfdNativeCapacity::ValidPaBaseGeneration(static_cast<uint64_t>(generation),
                static_cast<int32_t>(pa_round_tokens)) &&
            buffer.numel() == AfdNativeCapacity::PaDevicePayloadBytes(physical_ranks, rank, false, model),
            "Invalid PA device return geometry or epoch");
    } else if (deep_ep::afd::IsRolePayloadBytes(buffer.numel(), physical_ranks, true, false, false, model)) {
        TORCH_CHECK(num_tokens <= deep_ep::afd::kDaWindowTokens && credit == nullptr,
            "Compact DA CR requires at most 512 tokens in a DA window");
    } else {
        TORCH_CHECK(!model.index, "This transport shape requires compact role windows");
        check_return_window(buffer, physical_ranks);
    }
    if (credit != nullptr) {
        TORCH_CHECK(expected_f == (1LL << f) - 1 && return_control.numel() == (pa_device ? deep_ep::afd::kAfdPaDeviceReturnControlBytes :
                sizeof(deep_ep::afd::AfdReturnControl)),
            "PA slot retirement requires all F Done peers and a valid return control extent");
        check_local_credit(buffer, reinterpret_cast<uintptr_t>(return_control.data_ptr()), *credit);
    }
    const auto capacity = pa_device ? AfdNativeCapacity::kPaMaxMicrobatchTokens : kMaxTokensPerRank;
    TORCH_CHECK(num_tokens >= 0 && num_tokens <= capacity && topk_idx.dim() == 2 &&
        topk_idx.size(0) >= std::max<int64_t>(1, num_tokens) && topk_idx.size(1) == model.topK &&
        topk_idx.scalar_type() == at::kLong && topk_idx.is_contiguous(), "Expected the original Native route indices");
    const c10_npu::NPUGuard device_guard(device);
    auto x = at::empty({topk_idx.size(0), model.hidden}, topk_idx.options().dtype(at::kBFloat16));
    auto weights = at::empty({topk_idx.size(0), model.topK}, topk_idx.options().dtype(at::kFloat));
    const OwnerByteView inbox{buffer}, context_view{device_context}, done{return_control};
    const int64_t retire_pa_slot = credit != nullptr && !pa_device;
    EXEC_NPU_CMD(aclnnAfdAsyncCombineRecvV2, topk_idx, inbox, context_view, done, physical_ranks, rank,
        num_tokens, expected_f, generation, retire_pa_slot, pa_round_tokens, x, weights);
    return {x, weights};
}

std::tuple<at::Tensor, at::Tensor> combine_recv(const at::Tensor& topk_idx, const at::Tensor& buffer,
    const at::Tensor& device_context, const at::Tensor& return_control, int64_t physical_ranks, int64_t rank,
    int64_t num_tokens, int64_t expected_f, int64_t generation)
{
    return combine_recv_impl(topk_idx, buffer, device_context, return_control, physical_ranks, rank,
        num_tokens, expected_f, generation, nullptr);
}

std::tuple<at::Tensor, at::Tensor> combine_recv_reuse(const at::Tensor& topk_idx, const at::Tensor& buffer,
    const at::Tensor& device_context, const at::Tensor& return_control, const at::Tensor& slot_credit,
    int64_t physical_ranks, int64_t rank, int64_t num_tokens, int64_t expected_f, int64_t generation)
{
    return combine_recv_impl(topk_idx, buffer, device_context, return_control, physical_ranks, rank,
        num_tokens, expected_f, generation, &slot_credit);
}
std::tuple<at::Tensor, at::Tensor> combine_recv_pa_device(const at::Tensor& topk_idx, const at::Tensor& buffer,
    const at::Tensor& device_context, const at::Tensor& return_control, const at::Tensor& slot_credit,
    int64_t physical_ranks, int64_t rank, int64_t num_tokens, int64_t expected_f, int64_t generation,
    int64_t pa_comm_round_tokens)
{
    TORCH_CHECK(AfdNativeCapacity::ValidPaRoundTokens(pa_comm_round_tokens),
        "Expected PA communication round tokens in [1, ", AfdNativeCapacity::kPaCommunicationRoundTokens, "]");
    return combine_recv_impl(topk_idx, buffer, device_context, return_control, physical_ranks, rank,
        num_tokens, expected_f, generation, &slot_credit, pa_comm_round_tokens);
}

at::Tensor ffn_queue_audit(const at::Tensor& context)
{
    using namespace AfdNativeFfnQueueAuditConfig;
    const auto device = context.device();
    check_owner_views(device, {&context});
    TORCH_CHECK(context.numel() == AfdNativeFfnQueueAuditConfig::kContextBytes, "Invalid Native context extent");
    const c10_npu::NPUGuard device_guard(device);
    auto report = at::empty({kLanes, kReportWords}, context.options().dtype(at::kLong));
    const OwnerByteView bytes{context};
    EXEC_NPU_CMD(aclnnAfdFfnQueueAuditV2, bytes, report);
    return report;
}

enum class FrozenSourceMode : int64_t { Explicit, Scheduled, Prefill, Decode, ComputePiece };

int64_t select_v2_sources(int64_t mode, int64_t explicit_sources, int64_t generation)
{
    if (mode == static_cast<int64_t>(FrozenSourceMode::Explicit)) {
        TORCH_CHECK(explicit_sources >= 0, "Explicit AFD V2 sources must be a non-negative mask");
        return explicit_sources;
    }
    TORCH_CHECK(explicit_sources == 0 && generation == 0, "Frozen AFD V2 modes read membership and epoch from the owner");
    switch (static_cast<FrozenSourceMode>(mode)) {
        case FrozenSourceMode::Scheduled: return kAfdUseFrozenSources;
        case FrozenSourceMode::Prefill: return kAfdPlanFrozenPa;
        case FrozenSourceMode::Decode: return kAfdUseFrozenDa;
        case FrozenSourceMode::ComputePiece: return kAfdUseFrozenPiece;
        default: TORCH_CHECK(false, "Invalid AFD V2 source mode ", mode);
    }
}

std::tuple<at::Tensor, at::Tensor> dispatch_send_v2(
    const at::Tensor& x, const at::Tensor& sf, const at::Tensor& topk_idx, const at::Tensor& topk_weights,
    const at::Tensor& buffer, const at::Tensor& workspace, const at::Tensor& context, const at::Tensor& control,
    const std::optional<at::Tensor>& credit, int64_t ranks, int64_t rank, int64_t tokens, int64_t generation,
    int64_t layer, int64_t round_tokens)
{
    return dispatch_send_impl(x, sf, topk_idx, topk_weights, buffer, workspace, context, control,
        ranks, rank, tokens, generation, credit ? &*credit : nullptr, layer, round_tokens);
}

DispatchRecvOutputs dispatch_recv_v2(
    const at::Tensor& buffer, const at::Tensor& workspace, const at::Tensor& rank_prefix, const at::Tensor& expert_prefix,
    const at::Tensor& context, const at::Tensor& control, const std::optional<at::Tensor>& groups,
    int64_t ranks, int64_t rank, int64_t rows, bool fp8, int64_t mode, int64_t expected_sources, int64_t generation)
{
    const auto sources = select_v2_sources(mode, expected_sources, generation);
    if (sources == kAfdPlanFrozenPa) {
        TORCH_CHECK(groups, "AFD V2 PA dispatch receive requires a GMM group list");
        return dispatch_recv_pa_subround(buffer, workspace, rank_prefix, expert_prefix, context, control,
            *groups, ranks, rank, rows, fp8);
    }
    return dispatch_recv_impl(buffer, workspace, rank_prefix, expert_prefix, context, control,
        ranks, rank, rows, fp8, sources, generation, groups ? &*groups : nullptr);
}

at::Tensor combine_send_v2(
    const at::Tensor& x, const at::Tensor& weights, const at::Tensor& metadata, const at::Tensor& rank_prefix,
    const at::Tensor& buffer, const at::Tensor& workspace, const at::Tensor& context, const at::Tensor& return_control,
    int64_t ranks, int64_t rank, int64_t mode, int64_t expected_sources, int64_t generation)
{
    const auto sources = select_v2_sources(mode, expected_sources, generation);
    return combine_send_impl(x, weights, metadata, rank_prefix, buffer, workspace, context, return_control,
        ranks, rank, sources, generation);
}

std::tuple<at::Tensor, at::Tensor> combine_recv_v2(
    const at::Tensor& topk_idx, const at::Tensor& buffer, const at::Tensor& context,
    const at::Tensor& return_control, const std::optional<at::Tensor>& credit,
    int64_t ranks, int64_t rank, int64_t tokens, int64_t expected_f, int64_t generation, int64_t round_tokens)
{
    return combine_recv_impl(topk_idx, buffer, context, return_control, ranks, rank,
        tokens, expected_f, generation, credit ? &*credit : nullptr, round_tokens);
}

// Phase 3 CAM V2 Graph Replay operators. The token count and generation are
// NOT part of the tiling: DS reads the live NPU `valid_tokens` int32[1] and
// advances the issue-domain cursor on device, while CR reads the immutable
// txn-cell snapshot written by DS. A single captured graph can therefore be
// replayed with any 0 <= N <= capacity_tokens without re-tiling.
std::tuple<at::Tensor, at::Tensor, at::Tensor> dispatch_send_graph(
    const at::Tensor& x, const at::Tensor& sf, const at::Tensor& topk_idx, const at::Tensor& topk_weights,
    const at::Tensor& recv_buffer, const at::Tensor& native_workspace, const at::Tensor& device_context,
    const at::Tensor& control, const at::Tensor& issue_domain, const at::Tensor& txn_cell,
    const at::Tensor& valid_tokens, int64_t physical_ranks, int64_t rank, int64_t capacity_tokens,
    int64_t sf_token_stride, int64_t sf_hidden_stride, int64_t use_pa_slot, int64_t model_layer,
    int64_t pa_comm_round_tokens)
{
    TORCH_CHECK(x.dim() == 2, "CAM V2 graph DS expects a matrix");
    const auto model = AfdNativeCapacity::InputGeometry(x.size(1));
    TORCH_CHECK(AfdNativeCapacity::ValidWorld(physical_ranks), "Invalid CAM V2 transport extent");
    TORCH_CHECK(rank >= 0 && rank < AfdNativeCapacity::SourceSlots(physical_ranks), "Expected an A rank");
    const bool pa_device = pa_comm_round_tokens != 0;
    const auto capacity = pa_device ? AfdNativeCapacity::kPaMaxMicrobatchTokens : kMaxTokensPerRank;
    TORCH_CHECK(capacity_tokens >= 0 && capacity_tokens <= capacity, "Invalid graph DS token capacity");
    const auto device = x.device();
    TORCH_CHECK(device.type() == c10::DeviceType::PrivateUse1, "Expected an NPU activation");
    const bool fp8 = x.scalar_type() == at::kFloat8_e4m3fn;
    TORCH_CHECK(fp8 || x.scalar_type() == at::kBFloat16, "Expected Native BF16 or FP8 E4M3FN activation");
    TORCH_CHECK(x.size(0) >= std::max<int64_t>(1, capacity_tokens) && x.size(1) == model.hidden &&
        x.is_contiguous() && topk_idx.dim() == 2 && topk_idx.size(0) == x.size(0) &&
        topk_idx.size(1) == model.topK && topk_weights.sizes() == topk_idx.sizes() &&
        topk_idx.scalar_type() == at::kLong && topk_weights.scalar_type() == at::kFloat &&
        topk_idx.is_contiguous() && topk_weights.is_contiguous(),
        "Invalid graph DS activation or route shape");
    TORCH_CHECK(sf.dim() == 2 && sf.scalar_type() == at::kShort &&
        (fp8 ? sf.size(0) == x.size(0) && sf.size(1) == model.scalePairs : sf.numel() == 1),
        "Expected packed Native SF or the BF16 dummy SF");
    for (const auto* tensor : {&recv_buffer, &native_workspace, &device_context, &control, &issue_domain, &txn_cell}) {
        TORCH_CHECK(tensor->device() == device && tensor->dim() == 1 && tensor->is_contiguous() &&
            tensor->scalar_type() == at::kByte, "Expected a contiguous owner byte vector");
    }
    TORCH_CHECK(valid_tokens.device() == device && valid_tokens.dim() == 1 && valid_tokens.numel() == 1 &&
        valid_tokens.is_contiguous() && valid_tokens.scalar_type() == at::kInt,
        "Expected a live int32[1] validTokens cell");
    const c10_npu::NPUGuard device_guard(device);
    const auto metadata_bytes = AfdNativeCapacity::DispatchMetadataBytes(fp8, model);
    auto metadata = at::empty({x.size(0), metadata_bytes}, x.options().dtype(at::kByte));
    auto dst_slot = at::empty({x.size(0), model.topK}, x.options().dtype(at::kInt));
    auto dst_gsge = at::empty_like(dst_slot);
    const OwnerByteView inbox{recv_buffer}, scratch{native_workspace}, context_view{device_context},
        control_view{control}, domain_view{issue_domain}, cell_view{txn_cell};
    EXEC_NPU_CMD(aclnnAfdCamV2DispatchSendGraph, x, sf, topk_idx, topk_weights, inbox, scratch,
        context_view, control_view, domain_view, cell_view, valid_tokens, physical_ranks, rank, capacity_tokens,
        sf_token_stride, sf_hidden_stride, use_pa_slot, model_layer, pa_comm_round_tokens,
        metadata, dst_slot, dst_gsge);
    return {metadata, dst_slot, dst_gsge};
}

std::tuple<at::Tensor, at::Tensor> combine_recv_graph(
    const at::Tensor& topk_idx, const at::Tensor& buffer, const at::Tensor& device_context,
    const at::Tensor& return_control, const at::Tensor& txn_cell, int64_t physical_ranks, int64_t rank,
    int64_t capacity_tokens, int64_t expected_f, int64_t retire_pa_slot, int64_t pa_comm_round_tokens)
{
    TORCH_CHECK(AfdNativeCapacity::ValidWorld(physical_ranks), "Invalid CAM V2 transport extent");
    const auto model = deep_ep::afd::ReturnGeometry(buffer.numel(), physical_ranks);
    const auto f = AfdNativeCapacity::FfnRanks(physical_ranks);
    TORCH_CHECK(rank >= 0 && rank < AfdNativeCapacity::SourceSlots(physical_ranks) &&
        expected_f >= 0 && expected_f < (1LL << f), "Invalid CR rank or membership");
    const bool pa_device = pa_comm_round_tokens != 0;
    const auto capacity = pa_device ? AfdNativeCapacity::kPaMaxMicrobatchTokens : kMaxTokensPerRank;
    TORCH_CHECK(capacity_tokens >= 0 && capacity_tokens <= capacity, "Invalid graph CR token capacity");
    const auto device = topk_idx.device();
    check_owner_views(device, {&buffer, &device_context, &return_control, &txn_cell});
    const auto rows = capacity_tokens == 0 ? 1 : capacity_tokens;
    TORCH_CHECK(topk_idx.dim() == 2 && topk_idx.size(0) >= rows && topk_idx.size(1) == model.topK &&
        topk_idx.scalar_type() == at::kLong && topk_idx.is_contiguous(),
        "Expected the original Native route indices");
    const c10_npu::NPUGuard device_guard(device);
    auto x = at::empty({rows, model.hidden}, topk_idx.options().dtype(at::kBFloat16));
    auto weights = at::empty({rows, model.topK}, topk_idx.options().dtype(at::kFloat));
    const OwnerByteView inbox{buffer}, context_view{device_context}, done{return_control}, cell_view{txn_cell};
    EXEC_NPU_CMD(aclnnAfdCamV2CombineRecvGraph, topk_idx, inbox, context_view, done, cell_view,
        physical_ranks, rank, capacity_tokens, expected_f, retire_pa_slot, pa_comm_round_tokens, x, weights);
    return {x, weights};
}
}  // namespace

pybind11::dict resolve_v2_operator_providers()
{
    pybind11::dict providers;
    for (const auto* name : {"aclnnAfdAsyncDispatchSendV2", "aclnnAfdAsyncDispatchRecvV2",
                             "aclnnAfdAsyncCombineSendV2", "aclnnAfdAsyncCombineRecvV2"}) {
        for (const auto* suffix : {"", "GetWorkspaceSize"}) {
            const std::string symbol = std::string(name) + suffix;
            Dl_info provider{};
            const auto* address = GetOpApiFuncAddr(symbol.c_str());
            TORCH_CHECK(address && dladdr(address, &provider) && provider.dli_fname,
                "Unable to identify the AFD V2 provider for ", symbol);
            providers[pybind11::str(symbol)] = pybind11::str(provider.dli_fname);
        }
    }
    return providers;
}
at::Tensor inspect_queue_context(const at::Tensor& context)
{
    return ffn_queue_audit(context);
}

}  // namespace afd_plugin::cam_v2

TORCH_LIBRARY_FRAGMENT(afd_async_op_lib, ops)
{
    ops.def("afd_async_dispatch_send_arch35_v2(Tensor x, Tensor sf, Tensor topk_idx, Tensor topk_weights, "
        "Tensor(a!) buffer, Tensor(b!) workspace, Tensor(c!) context, Tensor(d!) control, Tensor(e!)? credit, "
        "int physical_ranks, int rank, int num_tokens, int generation, int model_layer, "
        "int pa_comm_round_tokens=0) -> (Tensor, Tensor)");
    ops.impl("afd_async_dispatch_send_arch35_v2", torch::kPrivateUse1, &afd_plugin::cam_v2::dispatch_send_v2);
    ops.def("afd_async_dispatch_recv_arch35_v2(Tensor buffer, Tensor(a!) workspace, Tensor(b!) rank_prefix, "
        "Tensor(c!) expert_prefix, Tensor(d!) context, Tensor control, Tensor(e!)? group_list, "
        "int physical_ranks, int rank, int rows, bool fp8, int mode, int expected_sources=0, int generation=0) "
        "-> (Tensor, Tensor, Tensor, Tensor)");
    ops.impl("afd_async_dispatch_recv_arch35_v2", torch::kPrivateUse1, &afd_plugin::cam_v2::dispatch_recv_v2);
    ops.def("afd_async_combine_send_arch35_v2(Tensor x, Tensor weights, Tensor metadata, Tensor rank_prefix, "
        "Tensor(a!) buffer, Tensor(b!) workspace, Tensor(c!) context, Tensor return_control, "
        "int physical_ranks, int rank, int mode, int expected_sources=0, int generation=0) -> Tensor");
    ops.impl("afd_async_combine_send_arch35_v2", torch::kPrivateUse1, &afd_plugin::cam_v2::combine_send_v2);
    ops.def("afd_async_combine_recv_arch35_v2(Tensor topk_idx, Tensor buffer, Tensor(a!) context, "
        "Tensor(b!) return_control, Tensor(c!)? credit, int physical_ranks, int rank, int num_tokens, "
        "int expected_f, int generation, int pa_comm_round_tokens=0) -> (Tensor, Tensor)");
    ops.impl("afd_async_combine_recv_arch35_v2", torch::kPrivateUse1, &afd_plugin::cam_v2::combine_recv_v2);
}

TORCH_LIBRARY_FRAGMENT(afd_ascend, ops)
{
    ops.def("afd_ffn_queue_audit_v2(Tensor context) -> Tensor");
    ops.impl("afd_ffn_queue_audit_v2", torch::kPrivateUse1, &afd_plugin::cam_v2::ffn_queue_audit);
    ops.def("afd_dispatch_recv_v2(Tensor recv_buffer, Tensor(a!) native_workspace, Tensor rank_prefix, "
        "Tensor expert_prefix, int physical_ranks, int rank, int rows, bool fp8) -> (Tensor, Tensor, Tensor, Tensor)");
    ops.impl("afd_dispatch_recv_v2", torch::kPrivateUse1, &afd_plugin::cam_v2::dispatch_recv);
    ops.def("afd_dispatch_recv_sync_v2(Tensor recv_buffer, Tensor(a!) native_workspace, "
        "Tensor(b!) rank_prefix, Tensor(c!) expert_prefix, Tensor device_context, Tensor control, "
        "int physical_ranks, int rank, int rows, bool fp8, int expected_sources, int generation) "
        "-> (Tensor, Tensor, Tensor, Tensor)");
    ops.impl("afd_dispatch_recv_sync_v2", torch::kPrivateUse1, &afd_plugin::cam_v2::dispatch_recv_sync);
    ops.def("afd_dispatch_send_v2(Tensor x, Tensor sf, Tensor topk_idx, Tensor topk_weights, "
        "Tensor(a!) recv_buffer, Tensor(b!) native_workspace, Tensor device_context, Tensor control, "
        "int physical_ranks, int rank, int num_tokens, int generation) -> (Tensor, Tensor)");
    ops.impl("afd_dispatch_send_v2", torch::kPrivateUse1, &afd_plugin::cam_v2::dispatch_send);
    ops.def("afd_combine_send_v2(Tensor x, Tensor weights, Tensor src_metadata, Tensor rank_prefix, "
        "Tensor(a!) buffer, Tensor workspace, Tensor device_context, Tensor return_control, "
        "int physical_ranks, int rank, int expected_sources, int generation) -> Tensor");
    ops.impl("afd_combine_send_v2", torch::kPrivateUse1, &afd_plugin::cam_v2::combine_send);
    ops.def("afd_combine_recv_v2(Tensor topk_idx, Tensor buffer, Tensor device_context, Tensor return_control, "
        "int physical_ranks, int rank, int num_tokens, int expected_f, int generation) -> (Tensor, Tensor)");
    ops.impl("afd_combine_recv_v2", torch::kPrivateUse1, &afd_plugin::cam_v2::combine_recv);
    ops.def("afd_dispatch_send_reuse_v2(Tensor x, Tensor sf, Tensor topk_idx, Tensor topk_weights, "
        "Tensor(a!) recv_buffer, Tensor(b!) native_workspace, Tensor device_context, Tensor control, "
        "Tensor(c!) credit, int physical_ranks, int rank, int num_tokens, int generation) -> (Tensor, Tensor)");
    ops.impl("afd_dispatch_send_reuse_v2", torch::kPrivateUse1, &afd_plugin::cam_v2::dispatch_send_reuse);
    ops.def("afd_dispatch_send_layered_v2(Tensor x, Tensor sf, Tensor topk_idx, Tensor topk_weights, "
        "Tensor(a!) recv_buffer, Tensor(b!) native_workspace, Tensor device_context, Tensor control, "
        "Tensor(c!)? credit, int physical_ranks, int rank, int num_tokens, int generation, int model_layer) "
        "-> (Tensor, Tensor)");
    ops.impl("afd_dispatch_send_layered_v2", torch::kPrivateUse1, &afd_plugin::cam_v2::dispatch_send_layered);
    ops.def("afd_dispatch_send_pa_device_v2(Tensor x, Tensor sf, Tensor topk_idx, Tensor topk_weights, "
        "Tensor(a!) recv_buffer, Tensor(b!) native_workspace, Tensor(c!) device_context, Tensor(d!) control, "
        "Tensor(e!)? slot_credit, int physical_ranks, int rank, int num_tokens, int generation, "
        "int model_layer, int pa_comm_round_tokens) -> (Tensor, Tensor)");
    ops.impl("afd_dispatch_send_pa_device_v2", torch::kPrivateUse1, &afd_plugin::cam_v2::dispatch_send_pa_device);
    ops.def("afd_combine_recv_pa_device_v2(Tensor topk_idx, Tensor buffer, Tensor(a!) device_context, "
        "Tensor(b!) return_control, Tensor(c!) slot_credit, int physical_ranks, int rank, int num_tokens, "
        "int expected_f, int generation, int pa_comm_round_tokens) -> (Tensor, Tensor)");
    ops.impl("afd_combine_recv_pa_device_v2", torch::kPrivateUse1, &afd_plugin::cam_v2::combine_recv_pa_device);
    ops.def("afd_combine_recv_reuse_v2(Tensor topk_idx, Tensor buffer, Tensor device_context, Tensor return_control, "
        "Tensor(a!) credit, int physical_ranks, int rank, int num_tokens, int expected_f, int generation) "
        "-> (Tensor, Tensor)");
    ops.impl("afd_combine_recv_reuse_v2", torch::kPrivateUse1, &afd_plugin::cam_v2::combine_recv_reuse);
    ops.def("cam_afd_ffn_poll_timestamp_v2(Tensor pa_control, Tensor pa_workspace, "
        "Tensor da_control, Tensor da_workspace, Tensor(a!) timestamps, int physical_ranks, "
        "int pa_mask, int da_mask, int model_layers) -> Tensor");
    ops.impl("cam_afd_ffn_poll_timestamp_v2", torch::kPrivateUse1, &afd_plugin::cam_v2::ffn_poll_timestamp);
    ops.def("cam_afd_ffn_reference_scheduler_v2(Tensor(a!) pa_workspace, Tensor(b!) da_workspace, "
        "Tensor poll, int physical_ranks, int pa_mask, int da_mask, int model_layers, int da_capacity) "
        "-> (Tensor, Tensor)");
    ops.impl("cam_afd_ffn_reference_scheduler_v2", torch::kPrivateUse1, &afd_plugin::cam_v2::ffn_reference_scheduler);
    ops.def("afd_ffn_poll_v2(Tensor control, int physical_ranks) -> Tensor");
    ops.impl("afd_ffn_poll_v2", torch::kPrivateUse1, &afd_plugin::cam_v2::ffn_poll);
    ops.def("afd_ffn_scheduler_v2(Tensor control, Tensor(a!) workspace, Tensor observation, "
        "int physical_ranks, int rank, int expected_sources) -> Tensor");
    ops.impl("afd_ffn_scheduler_v2", torch::kPrivateUse1, &afd_plugin::cam_v2::ffn_scheduler);
    ops.def("afd_ffn_scheduler_da_v2(Tensor control, Tensor(a!) workspace, Tensor observation, "
        "int physical_ranks, int rank, int eligible_sources, int rows) -> Tensor");
    ops.impl("afd_ffn_scheduler_da_v2", torch::kPrivateUse1, &afd_plugin::cam_v2::ffn_scheduler_da);
    ops.def("afd_ffn_scheduler_layered_v2(Tensor control, Tensor(a!) workspace, Tensor observation, "
        "int physical_ranks, int rank, int eligible_sources, int rows, int model_layers) -> (Tensor(b), Tensor(b))");
    ops.impl("afd_ffn_scheduler_layered_v2", torch::kPrivateUse1, &afd_plugin::cam_v2::ffn_scheduler_layered);
    ops.def("afd_ffn_piece_plan_v2(Tensor buffer, Tensor(a!) workspace, Tensor control, Tensor return_control, "
        "int physical_ranks, int rank, int qalloc) -> (Tensor, Tensor, Tensor)");
    ops.impl("afd_ffn_piece_plan_v2", torch::kPrivateUse1, &afd_plugin::cam_v2::ffn_piece_plan);
    ops.def("afd_dispatch_recv_scheduled_v2(Tensor recv_buffer, Tensor(a!) native_workspace, "
        "Tensor(b!) rank_prefix, Tensor(c!) expert_prefix, Tensor device_context, Tensor control, "
        "int physical_ranks, int rank, int rows, bool fp8) -> (Tensor, Tensor, Tensor, Tensor)");
    ops.impl("afd_dispatch_recv_scheduled_v2", torch::kPrivateUse1, &afd_plugin::cam_v2::dispatch_recv_scheduled);
    ops.def("afd_combine_send_scheduled_v2(Tensor x, Tensor weights, Tensor src_metadata, Tensor rank_prefix, "
        "Tensor(a!) buffer, Tensor(b!) workspace, Tensor device_context, Tensor return_control, "
        "int physical_ranks, int rank) -> Tensor");
    ops.impl("afd_combine_send_scheduled_v2", torch::kPrivateUse1, &afd_plugin::cam_v2::combine_send_scheduled);
    ops.def("afd_dispatch_recv_piece_v2(Tensor recv_buffer, Tensor(a!) native_workspace, "
        "Tensor rank_prefix, Tensor expert_prefix, Tensor device_context, Tensor control, "
        "int physical_ranks, int rank, int rows, bool fp8) -> (Tensor, Tensor, Tensor, Tensor)");
    ops.impl("afd_dispatch_recv_piece_v2", torch::kPrivateUse1, &afd_plugin::cam_v2::dispatch_recv_piece);
    ops.def("afd_dispatch_recv_piece_gmm_v2(Tensor recv_buffer, Tensor(a!) native_workspace, "
        "Tensor(b!) rank_prefix, Tensor(c!) expert_prefix, Tensor device_context, Tensor control, "
        "Tensor(d!) group_list, int physical_ranks, int rank, int rows, bool fp8) -> (Tensor, Tensor, Tensor, Tensor)");
    ops.impl("afd_dispatch_recv_piece_gmm_v2", torch::kPrivateUse1, &afd_plugin::cam_v2::dispatch_recv_piece_gmm);
    ops.def("afd_dispatch_recv_pa_subround_v2(Tensor recv_buffer, Tensor(a!) native_workspace, "
        "Tensor(b!) rank_prefix, Tensor(c!) expert_prefix, Tensor(e!) device_context, Tensor control, "
        "Tensor(d!) group_list, int physical_ranks, int rank, int rows, bool fp8) -> (Tensor, Tensor, Tensor, Tensor)");
    ops.impl("afd_dispatch_recv_pa_subround_v2", torch::kPrivateUse1, &afd_plugin::cam_v2::dispatch_recv_pa_subround);
    ops.def("afd_dispatch_recv_da_v2(Tensor recv_buffer, Tensor(a!) native_workspace, "
        "Tensor(b!) rank_prefix, Tensor(c!) expert_prefix, Tensor device_context, Tensor control, "
        "int physical_ranks, int rank, int rows, bool fp8) -> (Tensor, Tensor, Tensor, Tensor)");
    ops.impl("afd_dispatch_recv_da_v2", torch::kPrivateUse1, &afd_plugin::cam_v2::dispatch_recv_da);
    ops.def("afd_combine_send_piece_v2(Tensor x, Tensor weights, Tensor src_metadata, Tensor rank_prefix, "
        "Tensor(a!) buffer, Tensor(b!) workspace, Tensor device_context, Tensor return_control, "
        "int physical_ranks, int rank) -> Tensor");
    ops.impl("afd_combine_send_piece_v2", torch::kPrivateUse1, &afd_plugin::cam_v2::combine_send_piece);
    ops.def("afd_combine_send_pa_subround_v2(Tensor x, Tensor weights, Tensor src_metadata, Tensor rank_prefix, "
        "Tensor(a!) buffer, Tensor(b!) workspace, Tensor(c!) device_context, Tensor return_control, "
        "int physical_ranks, int rank) -> Tensor");
    ops.impl("afd_combine_send_pa_subround_v2", torch::kPrivateUse1, &afd_plugin::cam_v2::combine_send_pa_subround);
    ops.def("afd_combine_send_da_v2(Tensor x, Tensor weights, Tensor src_metadata, Tensor rank_prefix, "
        "Tensor(a!) buffer, Tensor(b!) workspace, Tensor device_context, Tensor return_control, "
        "int physical_ranks, int rank) -> Tensor");
    ops.impl("afd_combine_send_da_v2", torch::kPrivateUse1, &afd_plugin::cam_v2::combine_send_da);
}

TORCH_LIBRARY_FRAGMENT(afd_ascend, ops)
{
    ops.def("afd_cam_v2_dispatch_send_graph(Tensor x, Tensor sf, Tensor topk_idx, Tensor topk_weights, "
        "Tensor(a!) recv_buffer, Tensor(b!) native_workspace, Tensor(c!) device_context, Tensor(d!) control, "
        "Tensor(e!) issue_domain, Tensor(f!) txn_cell, Tensor valid_tokens, int physical_ranks, int rank, "
        "int capacity_tokens, int sf_token_stride, int sf_hidden_stride, int use_pa_slot=0, int model_layer=0, "
        "int pa_comm_round_tokens=0) -> (Tensor, Tensor, Tensor)");
    ops.impl("afd_cam_v2_dispatch_send_graph", torch::kPrivateUse1, &afd_plugin::cam_v2::dispatch_send_graph);
    ops.def("afd_cam_v2_combine_recv_graph(Tensor topk_idx, Tensor buffer, Tensor(a!) device_context, "
        "Tensor(b!) return_control, Tensor(c!) txn_cell, int physical_ranks, int rank, int capacity_tokens, "
        "int expected_f, int retire_pa_slot=0, int pa_comm_round_tokens=0) -> (Tensor, Tensor)");
    ops.impl("afd_cam_v2_combine_recv_graph", torch::kPrivateUse1, &afd_plugin::cam_v2::combine_recv_graph);
}
