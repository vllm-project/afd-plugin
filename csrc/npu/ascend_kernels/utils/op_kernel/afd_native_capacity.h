// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#ifndef AFD_NATIVE_CAPACITY_H
#define AFD_NATIVE_CAPACITY_H

#include <cstdint>

#ifndef AFD_NATIVE_AFD_CAPACITY
#define AFD_NATIVE_AFD_CAPACITY 32768
#endif

#if defined(__CCE_IS_AICORE__)
#define AFD_NATIVE_PA_ROUND_FN __aicore__
#else
#define AFD_NATIVE_PA_ROUND_FN
#endif

namespace AfdNativeCapacity {
constexpr int32_t kMaxTokensPerRank = AFD_NATIVE_AFD_CAPACITY;
static_assert(kMaxTokensPerRank == 2048 || kMaxTokensPerRank == 32768, "Unsupported Native AFD capacity");

constexpr int32_t kPaCommunicationRoundTokens = 32768;
constexpr int32_t kPaMaxMicrobatchTokens = 32768;

AFD_NATIVE_PA_ROUND_FN constexpr bool ValidPaRoundTokens(int64_t roundTokens)
{
    return roundTokens > 0 && roundTokens <= kPaCommunicationRoundTokens;
}

AFD_NATIVE_PA_ROUND_FN constexpr int32_t PaRoundCount(int32_t tokens, int32_t roundTokens)
{
    return ValidPaRoundTokens(roundTokens) && tokens >= 0 && tokens <= kPaMaxMicrobatchTokens
        ? 1 + (tokens == 0 ? 0 : (tokens - 1) / roundTokens)
        : 0;
}

AFD_NATIVE_PA_ROUND_FN constexpr int32_t PaReservedRoundCount(int32_t roundTokens)
{
    return PaRoundCount(kPaMaxMicrobatchTokens, roundTokens);
}

AFD_NATIVE_PA_ROUND_FN constexpr bool ValidPaBaseGeneration(uint64_t generation, int32_t roundTokens)
{
    return ValidPaRoundTokens(roundTokens) && generation != 0 &&
        generation <= static_cast<uint64_t>(INT64_MAX) - (PaReservedRoundCount(roundTokens) - 1);
}

constexpr int32_t kHidden = 4096;
constexpr int32_t kTopK = 6;
constexpr int32_t kScaleGroupSize = 128;
constexpr int32_t kFp8ScalePacks = kHidden / kScaleGroupSize * sizeof(float) / sizeof(int16_t);
constexpr int64_t kRecordAlignment = 32;

constexpr int64_t AlignRecord(int64_t bytes)
{
    return (bytes + kRecordAlignment - 1) / kRecordAlignment * kRecordAlignment;
}

// These byte counts mirror the pinned Native TokenLayout and BufferLayout.
constexpr int64_t kRouteMetadataBytes =
    AlignRecord(AlignRecord(kTopK * sizeof(int64_t)) + kTopK * sizeof(float) + sizeof(int32_t));
constexpr int64_t kReturnRecordBytes = kHidden * sizeof(int16_t) + AlignRecord(kTopK * sizeof(float));

constexpr int64_t DispatchMetadataBytes(bool fp8)
{
    return kRouteMetadataBytes + (fp8 ? AlignRecord(kFp8ScalePacks * sizeof(int16_t)) : 0);
}

constexpr int64_t DispatchBufferBytes(int64_t physicalRanks, bool fp8)
{
    return physicalRanks * kMaxTokensPerRank *
        ((fp8 ? kHidden : kHidden * sizeof(int16_t)) + DispatchMetadataBytes(fp8));
}

constexpr int64_t ReturnBufferBytes(int64_t physicalRanks)
{
    return (physicalRanks < kTopK ? physicalRanks : kTopK) * kMaxTokensPerRank * kReturnRecordBytes;
}

constexpr int64_t PaDeviceReturnGroups(int64_t physicalRanks)
{
    return physicalRanks / 2 < kTopK ? physicalRanks / 2 : kTopK;
}

constexpr int64_t PaDevicePayloadBytes(int64_t physicalRanks, int64_t rank, bool fp8)
{
    return rank < physicalRanks / 2
        ? PaDeviceReturnGroups(physicalRanks) * kPaMaxMicrobatchTokens * kReturnRecordBytes
        : (physicalRanks / 2) * kPaCommunicationRoundTokens *
            ((fp8 ? kHidden : kHidden * sizeof(int16_t)) + DispatchMetadataBytes(fp8));
}

constexpr bool IsPaDeviceFInputBytes(int64_t bytes, int64_t physicalRanks)
{
    return bytes == PaDevicePayloadBytes(physicalRanks, physicalRanks / 2, false) ||
        bytes == PaDevicePayloadBytes(physicalRanks, physicalRanks / 2, true);
}

constexpr int64_t MaxBytes(int64_t dispatch, int64_t combine)
{
    return dispatch > combine ? dispatch : combine;
}

constexpr int64_t RegisteredPayloadBytes(int64_t physicalRanks, bool fp8)
{
    return MaxBytes(DispatchBufferBytes(physicalRanks, fp8), ReturnBufferBytes(physicalRanks));
}

constexpr bool IsRegisteredPayloadBytes(int64_t bytes, int64_t physicalRanks)
{
    return bytes == RegisteredPayloadBytes(physicalRanks, false) ||
        bytes == RegisteredPayloadBytes(physicalRanks, true);
}
}  // namespace AfdNativeCapacity

#undef AFD_NATIVE_PA_ROUND_FN

#endif  // AFD_NATIVE_CAPACITY_H
