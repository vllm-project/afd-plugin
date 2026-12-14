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
static_assert(sizeof(cam_v2::SelectedWindow) == 128);
static_assert(cam_v2::kMaxRows == 1024 && cam_v2::kMaxDepartures == 512);

int main()
{
    // Include non-contiguous sources. Check endpoints with different strides
    // and the last accessible byte, not just the nominal payload.
    for (int ranks : {4, 8}) {
        const int sources = ranks / 2;
        for (int mask = 1; mask < (1 << sources); ++mask) {
            const int count = __builtin_popcount(static_cast<unsigned>(mask));
            if (count != sources && count != sources / 2) continue;
            int ordinal = 0;
            for (int a = 0; a < sources; ++a) {
                const bool enabled = mask & (1 << a);
                assert(RoleSourceOrdinal(mask, a) == (enabled ? ordinal : -1));
                ordinal += enabled;
            }
            for (bool pa : {false, true}) {
                for (bool source : {false, true}) {
                  for (bool quantized : {false, true}) {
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
