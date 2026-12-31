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

// Each transport uses contiguous source slots followed by the actual FFN ranks.
// Model expert IDs never include the Attention ranks.
constexpr int32_t kSimtThreads = 512;
constexpr int32_t kMxBlock = 32;
constexpr int32_t kBytesPerScalePair = 2;
constexpr int32_t kExpertRowsAlignment = 32;
constexpr int32_t kVectorCores = 64;
constexpr int32_t kSmallVectorCores = 32;
constexpr int32_t kUbBytes = 221184;
constexpr int64_t kRecordAlignment = 32;

template <int H, int E, int K, int Index>
struct TransportSpec {
    static_assert(E > 0 && E < kSimtThreads && E % 4 == 0);
    static_assert(H > 0 && H % (kMxBlock * kBytesPerScalePair) == 0);
    static_assert(K > 0 && K <= 8 && K <= E);
    static constexpr int kFfn = 0; // Legacy balanced specializations.
    static constexpr int kHidden = H;
    static constexpr int kExperts = E;
    static constexpr int kTopK = K;
    static constexpr int kFp8ScalePacks = H / (kMxBlock * kBytesPerScalePair);
    static constexpr unsigned kIndex = Index;
};
using Flash = TransportSpec<4096, 256, 6, 0>;
using Flash41 = TransportSpec<5120, 384, 6, 1>;
// The two routes currently use the same top-k metadata layout. A new K
// requires a matching packing variant, not silent reuse of this layout.
static_assert(Flash::kTopK == Flash41::kTopK);
constexpr int32_t kTopK = Flash::kTopK;
constexpr int32_t kHidden = Flash::kHidden;
constexpr int32_t kFp8ScalePacks = Flash::kFp8ScalePacks;
constexpr int32_t kMaxRoutedExperts =
    Flash::kExperts > Flash41::kExperts ? Flash::kExperts : Flash41::kExperts;
constexpr int32_t kMinFfnRanks = 1;
constexpr int32_t kMaxLayers = 64;

// The private layout identifier travels through the existing rank-extent
// field. Old 2/4-slot layouts are untagged. For wider layouts the high
// byte describes the slot count and the low byte the FFN partition count.
// A descriptor is never a rank, loop bound or allocation size.
constexpr int kSourceSlots = 4;
constexpr int kMaxSourceSlots = 16;
constexpr int kMaxFfnRanks = 16;
constexpr int kLayoutShift = 8;
constexpr int kLayoutMask = (1 << kLayoutShift) - 1;
constexpr int kMaxMembers = 2 * kMaxSourceSlots;
constexpr int kDispatchSourceBytes = 2304;
constexpr int kControlPlaneBytes = kMaxSourceSlots * kDispatchSourceBytes;
constexpr int LayoutId(int slots, int partitions)
{
    return slots <= kSourceSlots ? slots + partitions : (slots << kLayoutShift) | partitions;
}

constexpr int SourceSlots(int world)
{
    return world == 4 ? 2 : (world > kLayoutMask ? world >> kLayoutShift : kSourceSlots);
}

constexpr int FfnRanks(int world)
{
    return world > kLayoutMask ? world & kLayoutMask : world - SourceSlots(world);
}

constexpr int RankSpan(int world)
{
    return SourceSlots(world) + FfnRanks(world);
}

constexpr int PrefixSlots(int world)
{
    return 2 * SourceSlots(world);
}

constexpr bool ValidLayout(int world, int slots, int ffn)
{
    return (slots == 2 || slots == 4 || slots == 8 || slots == 16) &&
        ffn >= kMinFfnRanks && ffn <= kMaxFfnRanks && world == LayoutId(slots, ffn) &&
        (Flash::kExperts % ffn == 0 || Flash41::kExperts % ffn == 0);
}

constexpr bool ValidWorld(int64_t world)
{
    return world >= 4 && world <= LayoutId(kMaxSourceSlots, kMaxFfnRanks) &&
        ValidLayout(world, SourceSlots(world), FfnRanks(world));
}

// All AIVs in one transport kernel must be resident at its global barriers.
// Use a power of two dividing both the 512 and 32768 row dispatch tiles.
// Wider layouts retain the 64 AIV queue and per-core capacity bounds.
constexpr bool HasSmallCoreVariant(int world)
{
    return RankSpan(world) <= 2 * kSourceSlots;
}

constexpr int TransportCores(int world, int available)
{
    return available >= kVectorCores ? kVectorCores :
        (available >= kSmallVectorCores && HasSmallCoreVariant(world) ? kSmallVectorCores : 0);
}

// 950PR 957c has 56 AIVs. Keep the existing per-core dispatch bound
// (32768 / 64) and the physical inbox size. Only DS and CR use this
// specialization. There are four role-local sources and eight FFN peers.
constexpr int kFlash41PdLayout = LayoutId(4, 8);
constexpr int kPdSmallRows = kPaCommunicationRoundTokens / kVectorCores * kSmallVectorCores;

constexpr int AttentionTransportCores(int world, unsigned model, int available, int64_t rows)
{
    return world == kFlash41PdLayout && model == Flash41::kIndex &&
        available >= kSmallVectorCores && available < kVectorCores && rows >= 0 && rows <= kPdSmallRows
        ? kSmallVectorCores : TransportCores(world, available);
}

template <class Model, int World, int Cores = kVectorCores>
struct WireSpec : Model {
    static constexpr int kCores = Cores;
    static constexpr bool kHasSmallCoreVariant = HasSmallCoreVariant(World);
    static constexpr int kLayoutId = World;
    static constexpr int kFfn = FfnRanks(World);
    static constexpr int kMembers = PrefixSlots(World);
    static_assert(ValidWorld(World) && Model::kExperts % kFfn == 0);
};

#if defined(__CCE_IS_AICORE__) || __cplusplus >= 201703L
template <class Model, int World, class Run>
AFD_NATIVE_PA_ROUND_FN inline void RunTransport(int cores, Run run)
{
    if constexpr (WireSpec<Model, World>::kHasSmallCoreVariant) {
        if (cores == kSmallVectorCores) {
            run(WireSpec<Model, World, kSmallVectorCores>{});
            return;
        }
    }
    run(WireSpec<Model, World>{});
}

template <class Model, int World, class Run>
AFD_NATIVE_PA_ROUND_FN inline void RunAttentionTransport(int cores, Run run)
{
    if constexpr (World == kFlash41PdLayout && Model::kIndex == Flash41::kIndex) {
        if (cores == kSmallVectorCores) {
            run(WireSpec<Model, World, kSmallVectorCores>{});
            return;
        }
    }
    RunTransport<Model, World>(cores, run);
}

template <class Spec>
AFD_NATIVE_PA_ROUND_FN constexpr int DispatchTileRows(int capacity)
{
    return Spec::kLayoutId == kFlash41PdLayout && Spec::kIndex == Flash41::kIndex &&
        Spec::kCores == kSmallVectorCores && capacity > kPdSmallRows ? kPdSmallRows : capacity;
}
#endif

// One catalog for both tiling and device specializations. Entries are
// (CS/CR key, wire extent, model, BF16 DS/DR key, FP8 DS/DR key). Preserve keys 1..4 for old binaries.
#define CAM_V2_WIRE_SPECS(X) \
    X(1, 4, Flash, 1, 2) X(2, 8, Flash, 3, 4) X(3, 4, Flash41, 5, 6) X(4, 8, Flash41, 7, 8) \
    X(5, 6, Flash, 9, 10) X(6, 6, Flash41, 11, 12) X(7, 7, Flash41, 13, 14) X(8, 10, Flash41, 15, 16) \
    X(9, 12, Flash, 17, 18) X(10, 12, Flash41, 19, 20) X(11, 16, Flash41, 21, 22) \
    X(12, 20, Flash, 23, 24) X(13, 20, Flash41, 25, 26) \
    X(14, 5, Flash, 27, 28) X(15, 5, Flash41, 29, 30) \
    X(16, AfdNativeCapacity::LayoutId(8, 1), Flash, 31, 32) \
    X(17, AfdNativeCapacity::LayoutId(8, 2), Flash, 33, 34) \
    X(18, AfdNativeCapacity::LayoutId(8, 4), Flash, 35, 36) \
    X(19, AfdNativeCapacity::LayoutId(8, 8), Flash, 37, 38) \
    X(20, AfdNativeCapacity::LayoutId(8, 16), Flash, 39, 40) \
    X(21, AfdNativeCapacity::LayoutId(8, 1), Flash41, 41, 42) \
    X(22, AfdNativeCapacity::LayoutId(8, 2), Flash41, 43, 44) \
    X(23, AfdNativeCapacity::LayoutId(8, 3), Flash41, 45, 46) \
    X(24, AfdNativeCapacity::LayoutId(8, 4), Flash41, 47, 48) \
    X(25, AfdNativeCapacity::LayoutId(8, 6), Flash41, 49, 50) \
    X(26, AfdNativeCapacity::LayoutId(8, 8), Flash41, 51, 52) \
    X(27, AfdNativeCapacity::LayoutId(8, 12), Flash41, 53, 54) \
    X(28, AfdNativeCapacity::LayoutId(8, 16), Flash41, 55, 56) \
    X(29, AfdNativeCapacity::LayoutId(16, 1), Flash, 57, 58) \
    X(30, AfdNativeCapacity::LayoutId(16, 2), Flash, 59, 60) \
    X(31, AfdNativeCapacity::LayoutId(16, 4), Flash, 61, 62) \
    X(32, AfdNativeCapacity::LayoutId(16, 8), Flash, 63, 64) \
    X(33, AfdNativeCapacity::LayoutId(16, 16), Flash, 65, 66) \
    X(34, AfdNativeCapacity::LayoutId(16, 1), Flash41, 67, 68) \
    X(35, AfdNativeCapacity::LayoutId(16, 2), Flash41, 69, 70) \
    X(36, AfdNativeCapacity::LayoutId(16, 3), Flash41, 71, 72) \
    X(37, AfdNativeCapacity::LayoutId(16, 4), Flash41, 73, 74) \
    X(38, AfdNativeCapacity::LayoutId(16, 6), Flash41, 75, 76) \
    X(39, AfdNativeCapacity::LayoutId(16, 8), Flash41, 77, 78) \
    X(40, AfdNativeCapacity::LayoutId(16, 12), Flash41, 79, 80) \
    X(41, AfdNativeCapacity::LayoutId(16, 16), Flash41, 81, 82)

inline uint32_t WireKey(int world, unsigned model)
{
#define AFD_MATCH_WIRE(key, extent, spec, bf16, fp8) if (world == extent && model == spec::kIndex) return key;
    CAM_V2_WIRE_SPECS(AFD_MATCH_WIRE)
#undef AFD_MATCH_WIRE
    return 0;
}

template <int Members, class Spec>
AFD_NATIVE_PA_ROUND_FN constexpr int ExpertPartitions()
{
    return Spec::kFfn ? Spec::kFfn : Members / 2;
}

struct Geometry {
    int32_t hidden;
    int32_t experts;
    int32_t topK;
    int32_t scalePairs;
    unsigned index;
    constexpr int64_t LocalExperts(int64_t ranks) const { return experts / FfnRanks(ranks); }
};

template <class Spec>
constexpr Geometry geometry()
{
    return {Spec::kHidden, Spec::kExperts, Spec::kTopK, Spec::kFp8ScalePacks, Spec::kIndex};
}

constexpr auto kFlash = geometry<Flash>();
constexpr auto kFlash41 = geometry<Flash41>();

// These selectors are used with exact tensor-shape and window validation.
// The entries differ in both H and E, so no extra public op attribute is needed.
constexpr Geometry InputGeometry(int64_t hidden)
{
    return hidden == kFlash41.hidden ? kFlash41 : kFlash;
}

constexpr Geometry PrefixGeometry(int64_t local_experts, int64_t ranks)
{
    return local_experts == kFlash41.LocalExperts(ranks) ? kFlash41 : kFlash;
}

constexpr int64_t AlignRecord(int64_t bytes)
{
    return (bytes + kRecordAlignment - 1) / kRecordAlignment * kRecordAlignment;
}

// These byte counts mirror the pinned Native TokenLayout and BufferLayout.
constexpr int64_t kRouteMetadataBytes =
    AlignRecord(AlignRecord(kTopK * sizeof(int64_t)) + kTopK * sizeof(float) + sizeof(int32_t));
constexpr int64_t ReturnRecordBytes(Geometry model)
{
    return model.hidden * sizeof(int16_t) + AlignRecord(model.topK * sizeof(float));
}
constexpr int64_t kReturnRecordBytes = ReturnRecordBytes(kFlash);

constexpr int64_t DispatchMetadataBytes(bool fp8, Geometry model = kFlash)
{
    return kRouteMetadataBytes + (fp8 ? AlignRecord(model.scalePairs * sizeof(int16_t)) : 0);
}

constexpr int64_t DispatchBufferBytes(int64_t physicalRanks, bool fp8, Geometry model = kFlash)
{
    return physicalRanks * kMaxTokensPerRank *
        ((fp8 ? model.hidden : model.hidden * sizeof(int16_t)) + DispatchMetadataBytes(fp8, model));
}

constexpr int64_t ReturnBufferBytes(int64_t physicalRanks, Geometry model = kFlash)
{
    return (physicalRanks < model.topK ? physicalRanks : model.topK) * kMaxTokensPerRank * ReturnRecordBytes(model);
}

constexpr int64_t PaDeviceReturnGroups(int64_t physicalRanks, Geometry model = kFlash)
{
    return FfnRanks(physicalRanks) < model.topK ? FfnRanks(physicalRanks) : model.topK;
}

constexpr int64_t PaDevicePayloadBytes(int64_t physicalRanks, int64_t rank, bool fp8, Geometry model = kFlash)
{
    return rank < SourceSlots(physicalRanks)
        ? PaDeviceReturnGroups(physicalRanks, model) * kPaMaxMicrobatchTokens * ReturnRecordBytes(model)
        : SourceSlots(physicalRanks) * kPaCommunicationRoundTokens *
            ((fp8 ? model.hidden : model.hidden * sizeof(int16_t)) + DispatchMetadataBytes(fp8, model));
}

constexpr bool IsPaDeviceFInputBytes(int64_t bytes, int64_t physicalRanks, Geometry model = kFlash)
{
    return bytes == PaDevicePayloadBytes(physicalRanks, SourceSlots(physicalRanks), false, model) ||
        bytes == PaDevicePayloadBytes(physicalRanks, SourceSlots(physicalRanks), true, model);
}

constexpr int64_t MaxBytes(int64_t dispatch, int64_t combine)
{
    return dispatch > combine ? dispatch : combine;
}

constexpr int64_t RegisteredPayloadBytes(int64_t physicalRanks, bool fp8, Geometry model = kFlash)
{
    return MaxBytes(DispatchBufferBytes(physicalRanks, fp8, model), ReturnBufferBytes(physicalRanks, model));
}

constexpr bool IsRegisteredPayloadBytes(int64_t bytes, int64_t physicalRanks, Geometry model = kFlash)
{
    return bytes == RegisteredPayloadBytes(physicalRanks, false, model) ||
        bytes == RegisteredPayloadBytes(physicalRanks, true, model);
}
}  // namespace AfdNativeCapacity

namespace deep_ep::afd {
template <int Ranks>
AFD_NATIVE_PA_ROUND_FN constexpr int FfnCount()
{
    static_assert(AfdNativeCapacity::ValidWorld(Ranks), "Invalid CAM V2 wire extent");
    constexpr int partitions = AfdNativeCapacity::FfnRanks(Ranks);
    return partitions;
}

template <int Ranks>
AFD_NATIVE_PA_ROUND_FN constexpr int FfnStart()
{
    constexpr int first = AfdNativeCapacity::SourceSlots(Ranks);
    return first;
}
} // namespace deep_ep::afd

#undef AFD_NATIVE_PA_ROUND_FN

#endif  // AFD_NATIVE_CAPACITY_H
