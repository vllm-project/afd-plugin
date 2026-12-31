// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#include <cassert>
#include <iostream>
#include "cam_v2_role_layout.h"
#include "cam_v2_mq_poll_abi.h"

using namespace AfdNativeCapacity;
using namespace deep_ep::afd;
constexpr int64_t MiB = 1024*1024;
static_assert(kHidden==4096 && kTopK==6 && kFp8ScalePacks==64);
static_assert(kRouteMetadataBytes==96 && kReturnRecordBytes==8224);
constexpr auto fp8 = kHidden+DispatchMetadataBytes(true);
constexpr auto bf = kHidden*2+DispatchMetadataBytes(false);
static_assert(fp8==4320 && bf==8288);
static_assert(PaDevicePayloadBytes(8,4,true)==566231040 && PaDevicePayloadBytes(8,0,true)==1077936128);
static_assert(PaDevicePayloadBytes(8,0,true)==PaDevicePayloadBytes(8,0,false));
static_assert(RegisteredPayloadBytes(8,true)==1616904192);
static_assert(RoleWindowStride(RolePayloadBytes(8,true,true,2))==1040*MiB);
static_assert(RoleWindowStride(RolePayloadBytes(8,true,false,2))==30*MiB);
static_assert(RoleWindowStride(RolePayloadBytes(8,false,true,2))==530*MiB);
static_assert(RoleWindowStride(RolePayloadBytes(8,false,false,2))==22*MiB);
static_assert(RoleWindowStride(RolePayloadBytes(8,false,true,2,true))==282*MiB);
static_assert(RoleWindowStride(RolePayloadBytes(8,false,false,2,true))==18*MiB);
static_assert(sizeof(RoleLayout) == 128);
static_assert(sizeof(cam_v2::MqScheduleInput) == 112 && sizeof(cam_v2::MqGmmInput) == 56);
static_assert(sizeof(cam_v2::SelectedWindow) == 384);
static_assert(cam_v2::kMaxRows == 1536 && cam_v2::kMaxDepartures == 768);

static_assert(kFlash41.scalePairs == 80);
static_assert(ReturnRecordBytes(kFlash41) == 10272);
static_assert(DispatchMetadataBytes(true, kFlash41) == 256);
static_assert(kFlash41.LocalExperts(4) == 192 && kFlash41.LocalExperts(8) == 96);
static_assert(kFlash.LocalExperts(4) == 128 && kFlash.LocalExperts(8) == 64);
static_assert(Flash41::kExperts < kSimtThreads && Flash::kExperts < kSimtThreads);
static_assert(TransportCores(8, 56) == 32 && TransportCores(8, 64) == 64);
static_assert(TransportCores(4, 32) == 32 && TransportCores(4, 31) == 0);
static_assert(TransportCores(10, 56) == 0 && TransportCores(10, 64) == 64);
static_assert(TransportCores(LayoutId(8, 4), 56) == 0);
static_assert(TransportCores(LayoutId(16, 16), 64) == 64);

// 4+8 is a bounded Attention-only exception. FFN launches still need 64 AIVs.
constexpr int flash41Pd = LayoutId(4, 8);
static_assert(TransportCores(flash41Pd, 56) == 0);
static_assert(AttentionTransportCores(flash41Pd, Flash41::kIndex, 56, 512) == 32);
static_assert(AttentionTransportCores(flash41Pd, Flash41::kIndex, 32, 16384) == 32);
static_assert(AttentionTransportCores(flash41Pd, Flash41::kIndex, 63, 16385) == 0);
static_assert(AttentionTransportCores(flash41Pd, Flash41::kIndex, 31, 512) == 0);
static_assert(AttentionTransportCores(flash41Pd, Flash41::kIndex, 64, 32768) == 64);
static_assert(AttentionTransportCores(flash41Pd, Flash::kIndex, 56, 4096) == 0);
static_assert(AttentionTransportCores(LayoutId(8, 8), Flash41::kIndex, 56, 4096) == 0);
static_assert(DispatchTileRows<WireSpec<Flash41, flash41Pd, 32>>(32768) / 32 == 512);
static_assert(DispatchTileRows<WireSpec<Flash41, flash41Pd, 64>>(32768) / 64 == 512);
static_assert(DispatchTileRows<WireSpec<Flash41, 8, 32>>(32768) == 32768);

void check_rectangular_layout()
{
    static_assert(!ValidWorld((int64_t{1} << 32) + 4));
    static_assert(!ValidWorld(8 - (int64_t{1} << 32)));
    for (auto model : {kFlash, kFlash41}) {
        for (int f = kMinFfnRanks; f <= kMaxFfnRanks; ++f) {
            for (const int slots : {4, 8, 16}) {
                const int world = LayoutId(slots, f);
                const auto key = WireKey(world, model.index);
                assert((key != 0) == (model.experts % f == 0));
                if (!key) continue;
                const int local = model.LocalExperts(world);
                assert(PrefixSlots(world) == 2 * slots);
                assert(FfnRanks(world) == f && SourceSlots(world) == slots);
                for (int e = 0; e < model.experts; ++e) {
                    const auto owner = SourceSlots(world) + e / local;
                    assert(owner < RankSpan(world) && (owner - SourceSlots(world)) * local + e % local == e);
                }
                for (int count = 1; count <= slots; ++count) {
                    for (bool pa : {false, true}) {
                        for (bool quantized : {false, true}) {
                            auto tokens = pa ? kPaCommunicationRoundTokens : kDaWindowTokens;
                            auto inbox = RolePayloadBytes(world, false, pa, count, quantized, model);
                            auto reply = RolePayloadBytes(world, true, pa, count, quantized, model);
                            assert(inbox == int64_t{count} * tokens *
                                (model.hidden * (quantized ? 1 : 2) + DispatchMetadataBytes(quantized, model)));
                            assert(reply == int64_t{f < model.topK ? f : model.topK} * tokens * ReturnRecordBytes(model));
                            assert(ReturnGeometry(reply, world).index == model.index);
                            assert(IsRoleInboxBytes(inbox, world, pa, model));
                            assert(!IsRoleInboxBytes(inbox + 1, world, pa, model));
                        }
                    }
                }
                assert(cam_v2::PollWords(world) >= int64_t{4} * slots * local * cam_v2::kInputWords);
                assert(cam_v2::DepartureWords(world) >= int64_t{2} * slots * local * 7 + 1);
            }
        }
    }
    static_assert(LayoutId(4, 8) != LayoutId(8, 4));
    static_assert(!ValidWorld(LayoutId(12, 8)));
    for (uint32_t width = 1; width <= kMaxSourceSlots; ++width) {
        for (uint32_t mask = 0; mask < (1u << kMaxSourceSlots); ++mask) {
            bool ok = true;
            for (uint32_t rank = 0; rank < kMaxSourceSlots; ++rank) {
                if (!(mask & (1U << rank))) continue;
                for (uint32_t i = 0; i < width; ++i)
                    ok &= static_cast<bool>(mask & (1U << (rank / width * width + i)));
            }
            assert(CompleteDpGroups(mask, width) == ok);
        }
    }
}

int main()
{
    check_rectangular_layout();
    // The device dispatch must select the same width that tiling launched.
    for (int available : {32, 56, 63, 64}) {
        const int blocks = TransportCores(8, available);
        int selected = 0;
        RunTransport<Flash41, 8>(blocks, [&](auto spec) { selected = decltype(spec)::kCores; });
        assert(selected == (available < 64 ? 32 : 64));
        const int width = AttentionTransportCores(flash41Pd, Flash41::kIndex, available, 4096);
        int launches = 0;
        RunAttentionTransport<Flash41, flash41Pd>(width, [&](auto spec) {
            static_assert(decltype(spec)::kFfn == 8);
            assert(decltype(spec)::kCores == width);
            ++launches;
        });
        assert(launches == 1 && width == (available < 64 ? 32 : 64));
    }
    // Include non-contiguous sources. Check endpoints with different strides
    // and the last accessible byte, not just the nominal payload.
    for (int ranks : {4, 8}) {
        const int sources = ranks / 2;
        for (int mask = 1; mask < (1 << sources); ++mask) {
            const int count = __builtin_popcount(static_cast<unsigned>(mask));
            int ordinal = 0;
            for (int a = 0; a < sources; ++a) {
                const bool enabled = mask & (1 << a);
                assert(RoleSourceOrdinal(mask, a) == (enabled ? ordinal : -1));
                ordinal += enabled;
            }
            for (bool pa : {false, true}) {
                for (bool source : {false, true}) {
                  for (bool quantized : {false, true}) {
                    const auto wide = RolePayloadBytes(ranks, source, pa, count, quantized, kFlash41);
                    assert(wide == int64_t{pa ? 32768 : 512} *
                        (source ? sources * 10272 : count * (quantized ? 5376 : 10336)));
                    assert(!IsRolePayloadBytes(wide, ranks, source, pa, quantized, kFlash));
                    if (source) assert(ReturnGeometry(wide, ranks).index == kFlash41.index);
                    const auto bytes = RolePayloadBytes(ranks, source, pa, count, quantized);
                    const auto stride = RoleWindowStride(bytes);
                    const auto expected = int64_t{pa ? 32768 : 512} *
                        (source ? sources * 8224 : count * (quantized ? 4320 : 8288));
                    assert(IsRolePayloadBytes(bytes, ranks, source, pa, quantized));
                    if (!source) {
                        assert(!IsRolePayloadBytes(bytes, ranks, source, pa, !quantized));
                        assert(IsRoleInboxBytes(bytes, ranks, pa));
                        assert(!IsRoleInboxBytes(bytes - 1, ranks, pa));
                    }
                    assert(bytes == expected);
                    if (source) assert(ReturnGeometry(bytes, ranks).index == kFlash.index);
                    assert(stride == (12 + 2 * ((expected + 2*MiB - 1)/(2*MiB))) * MiB);
                    for (int windows = 1; windows <= (pa ? 1 : 3); ++windows) {
                        const auto last = (windows - 1) * stride + kRoleWindowHeader + bytes - 1;
                        assert(last < windows * stride);
                        assert(last >= (windows - 1) * stride);
                    }
                  }
                }
            }
        }
    }
    std::cout << "Role extents, compact source ordinals and Poll ABI passed on host\n";
}
