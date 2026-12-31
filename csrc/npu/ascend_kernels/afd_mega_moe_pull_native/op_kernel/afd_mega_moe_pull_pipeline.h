/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * Modifications Copyright contributors to the AFD plugin project.
 */
#ifndef AFD_MEGA_MOE_PULL_PIPELINE_H
#define AFD_MEGA_MOE_PULL_PIPELINE_H

// Port of MC2 arch22/a2_a3_copy_helpers.hpp and W4A8 block epilogues.
// AFD changes: frozen source routes, layer descriptors, direct A return windows,
// and the existing BF16 rounding before routed_scale. No all-to-all prologue.
namespace AfdNativeMega {
__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }

// MC2's signed high nibble and low nibble minus eight; bias compensates the latter.
__aicore__ inline void Msd(LocalTensor<int8_t> q, LocalTensor<half> work,
                           LocalTensor<int4b_t> packed, uint32_t n) {
    auto high = work, lowBits = work[n], low = work[2 * n];
    auto mask = work[3 * n].ReinterpretCast<int16_t>();
    Duplicate(mask, static_cast<int16_t>(0x0f0f), 128);
    Cast(high, q, RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_V>();
    Muls(high, high, static_cast<half>(0.0625f), n);
    PipeBarrier<PIPE_V>();
    Cast(packed, high, RoundMode::CAST_FLOOR, n);
    And(lowBits.ReinterpretCast<int16_t>(), q.ReinterpretCast<int16_t>(), mask,
        128, n / 256, {1, 1, 1, 8, 8, 0});
    PipeBarrier<PIPE_V>();
    Cast(low, lowBits.ReinterpretCast<int8_t>(), RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_V>();
    Adds(low, low, static_cast<half>(-8), n);
    PipeBarrier<PIPE_V>();
    Cast(packed[n], low, RoundMode::CAST_NONE, n);
}

__aicore__ inline void FetchRow(LocalTensor<int8_t> input, GlobalTensor<int8_t> remote,
                               uint32_t hidden, uint32_t stage) {
    WaitFlag<HardEvent::V_MTE2>(stage);
    WaitFlag<HardEvent::MTE3_MTE2>(stage);
    DataCopyPad(input, remote, {1U, hidden + uint32_t(sizeof(float)), 0U, 0U, 0U}, {false, 0U, 0U, 0U});
    SetFlag<HardEvent::MTE2_V>(stage);
}

template <class Plan>
__aicore__ inline void PullAndPrepare(GM_ADDR scratch, const Cam::NativeMegaWorkspace &w,
    const Cam::AfdMegaMoePullNativeTilingData &t, const ReceiveRound &round, Resource &resource,
    uint64_t inboxStride) {
    using Element = typename Plan::Element;
    const uint32_t h = t.config[1], experts = t.config[6], tp = t.config[9];
    const auto shape = PullShape(t);
    Cam::Pull::Layout layout{};
    Cam::Pull::MakeLayout(shape, layout);
    const uint32_t metadataBytes = 8 * Cam::Pull::MetadataWords(tp, experts);
    auto meta = resource.ubBuf.GetBufferByByte<int64_t>(0);
    GlobalTensor<int64_t> batch;
    batch.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(scratch + w.batch));
    DataCopyPad(meta, batch, {1U, metadataBytes, 0U, 0U, 0U}, {false, 0U, 0U, 0U});
    Fence<HardEvent::MTE2_S>();
    uint32_t ub = Cam::Pull::Align(metadataBytes);
    LocalTensor<int8_t> input[2];
    LocalTensor<Element> packed[2];
    for (uint32_t b = 0; b < 2; ++b) {
        input[b] = resource.ubBuf.GetBufferByByte<int8_t>(ub);
        ub += h + Cam::Pull::ROW_PADDING;
        packed[b] = resource.ubBuf.GetBufferByByte<Element>(ub);
        ub += h;
        SetFlag<HardEvent::V_MTE2>(b);
        SetFlag<HardEvent::MTE3_MTE2>(b);
        SetFlag<HardEvent::MTE3_V>(b);
        SetFlag<HardEvent::MTE3_S>(b);
    }
    auto work = resource.ubBuf.GetBufferByByte<half>(ub);
    GlobalTensor<int8_t> out;
    GlobalTensor<float> scales;
    GlobalTensor<uint64_t> routes;
    out.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(scratch + w.a1));
    scales.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scratch + w.scale1));
    // The old INT8 staging allocation now holds the per-row return address cache.
    routes.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(scratch + w.x));
    uint64_t block = 0;
    uint32_t active = 0;
    for (uint32_t e = 0; e < experts; ++e) {
        const uint32_t rows = round.Rows(e), id = GetBlockIdx();
        const uint32_t perCore = rows / t.aivNum, tail = rows % t.aivNum;
        const uint32_t first = round.begin[e] + id * perCore + Min(id, tail);
        const uint32_t count = perCore + (id < tail);
        for (uint32_t s = 0; s < tp; ++s) {
            const uint32_t index = 5 + tp + s * experts + e;
            const uint64_t sourceRows = meta.GetValue(index);
            const uint64_t prefix = meta.GetValue(5 + s);
            // Even an empty slice may precede this round's offset in the source window.
            meta.SetValue(5 + s, prefix + sourceRows);
            block += sourceRows;
            if (!rows) continue;
            const auto slice = Cam::Pull::Intersect(block - sourceRows, sourceRows, round.offset + first, count);
            if (slice.count) {
                GlobalTensor<int8_t> remote;
                const auto window = Cam::Pull::Window(round.source + s, t.config[7]);
                // Only return stores target A in recovery. Input DMA reads F-local storage.
                const auto inputWindow = inboxStride ? Cam::Pull::Window(t.config[7], t.config[7]) : window;
                const auto publication = Cam::Pull::PublicationOffset(layout, inboxStride, round.source + s);
                remote.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(
                    inputWindow + publication + (layout.payload - layout.header)));
                FetchRow(input[0], remote[(prefix + slice.skip) * layout.rowStride], h, 0);
                for (uint32_t r = 0; r < slice.count; ++r) {
                    const uint32_t stage = r % 2;
                    if (r + 1 < slice.count)
                        FetchRow(input[1 - stage], remote[(prefix + slice.skip + r + 1) * layout.rowStride], h, 1 - stage);
                    WaitFlag<HardEvent::MTE2_V>(stage);
                    WaitFlag<HardEvent::MTE3_V>(stage);
                    if constexpr (Plan::kPackedInt4) Msd(input[stage], work, packed[stage], h);
                    SetFlag<HardEvent::V_MTE2>(stage);
                    SetFlag<HardEvent::V_MTE3>(stage);
                    WaitFlag<HardEvent::V_MTE3>(stage);
                    const uint32_t row = first + slice.local + r;
                    if constexpr (Plan::kPackedInt4)
                        DataCopy(out[uint64_t(row) * h], packed[stage].template ReinterpretCast<int8_t>(), h);
                    else DataCopy(out[uint64_t(row) * h], input[stage], h);
                    SetFlag<HardEvent::MTE3_V>(stage);
                    DataCopyPad(scales[row], input[stage][h].ReinterpretCast<float>(), {1U, 4U, 0U, 0U, 0U});
                    auto address = input[stage][h + 32].ReinterpretCast<uint64_t>();
                    // The next source may reuse this scalar address before its DMA drains.
                    WaitFlag<HardEvent::MTE3_S>(stage);
                    address.SetValue(0, reinterpret_cast<uint64_t>(window + layout.returned) +
                        (prefix + slice.skip + r) * h * sizeof(bfloat16_t));
                    Fence<HardEvent::S_MTE3>();
                    DataCopyPad(routes[row], address, {1U, 8U, 0U, 0U, 0U});
                    SetFlag<HardEvent::MTE3_S>(stage);
                    SetFlag<HardEvent::MTE3_MTE2>(stage);
                }
            }
        }
        if (!rows) continue;
        SyncAll<true>();
        CrossCoreSetFlag<2, PIPE_MTE3>(active++ / FLAG_SETS);
    }
    for (uint32_t b = 0; b < 2; ++b) {
        WaitFlag<HardEvent::V_MTE2>(b);
        WaitFlag<HardEvent::MTE3_MTE2>(b);
        WaitFlag<HardEvent::MTE3_V>(b);
        WaitFlag<HardEvent::MTE3_S>(b);
    }
}

// The current MC2 epilogue's bounded column tiles also support I > UB capacity.
// For a multi-tile row, pass one reduces a global maximum and pass two quantizes.
template <class Plan>
class Activation {
public:
    using Element = typename Plan::Element;
    using Raw = typename Plan::OutputElement;
    static constexpr uint32_t TILE = 3072, SCALE_BATCH = 256;
    __aicore__ Activation(Resource &resource, uint32_t intermediate, float limit)
        : i_(intermediate), limit_(limit) {
        uint32_t ub = 0;
        for (uint32_t b = 0; b < 2; ++b) {
            raw_[b] = resource.ubBuf.GetBufferByByte<Raw>(ub); ub += 8 * TILE;
            bias_[b] = resource.ubBuf.GetBufferByByte<float>(ub); ub += 8 * TILE;
            packed_[b] = resource.ubBuf.GetBufferByByte<Element>(ub); ub += TILE;
            SetFlag<HardEvent::V_MTE2>(b);
            SetFlag<HardEvent::MTE3_V>(b);
        }
        gate_ = resource.ubBuf.GetBufferByByte<float>(ub); ub += 4 * TILE;
        up_ = resource.ubBuf.GetBufferByByte<float>(ub); ub += 4 * TILE;
        value_ = resource.ubBuf.GetBufferByByte<float>(ub); ub += 4 * TILE;
        quant_ = resource.ubBuf.GetBufferByByte<int8_t>(ub); ub += TILE;
        // Msd reuses gate/up/value after the activation has been quantized.
        msdWork_ = gate_.ReinterpretCast<half>();
        maximum_ = resource.ubBuf.GetBufferByByte<float>(ub); ub += 32;
        scales_ = resource.ubBuf.GetBufferByByte<float>(ROUTE_UB);
        for (uint32_t b = 0; b < 2; ++b) {
            scaleOut_[b] = resource.ubBuf.GetBufferByByte<float>(ub); ub += SCALE_BATCH * 4;
            SetFlag<HardEvent::MTE3_S>(b);
        }
    }
    __aicore__ void LoadScales(GlobalTensor<float> source, uint32_t rows) {
        if (rows) DataCopyPad(scales_, source, {1U, 4 * rows, 0U, 0U, 0U}, {false, 0U, 0U, 0U});
        Fence<HardEvent::MTE2_S>();
    }
    __aicore__ void Row(GlobalTensor<Raw> raw, GlobalTensor<float> bias,
                       GlobalTensor<int8_t> out, LocalTensor<float> scaleOut,
                       uint32_t scaleIndex) {
        const float scale = scales_.GetValue(scaleIndex);
        Duplicate(maximum_, 0.0f, 8);
        PipeBarrier<PIPE_V>();
        Fetch(raw, bias, 0, 0);
        for (uint32_t col = 0, stage = 0; col < i_; col += TILE, stage ^= 1) {
            const auto length = Min(TILE, i_ - col);
            if (col + TILE < i_) Fetch(raw, bias, col + TILE, stage ^ 1);
            Evaluate(stage, length, scale);
            Abs(gate_, value_, length);
            PipeBarrier<PIPE_V>();
            ReduceMax<float>(up_, gate_, up_, length, false);
            PipeBarrier<PIPE_V>();
            Max(maximum_, maximum_, up_, 1);
            PipeBarrier<PIPE_V>();
        }
        Fence<HardEvent::V_S>();
        const float absMax = maximum_.GetValue(0);
        const float quantScale = Plan::kPackedInt4 ? absMax / 127.0f : absMax * (1.0f / 127.0f);
        scaleOut.SetValue(scaleIndex, quantScale);
        const float multiplier = Plan::kPackedInt4 ? (absMax > 0 ? 1.0f / quantScale : 0.0f) : quantScale;
        Fence<HardEvent::S_V>();
        if (i_ <= TILE) {
            Quantize(out, 0, i_, 0, multiplier);
        } else {
            Fetch(raw, bias, 0, 0);
            for (uint32_t col = 0, stage = 0; col < i_; col += TILE, stage ^= 1) {
                const auto length = Min(TILE, i_ - col);
                if (col + TILE < i_) Fetch(raw, bias, col + TILE, stage ^ 1);
                Evaluate(stage, length, scale);
                Quantize(out, col, length, stage, multiplier);
            }
        }
    }
    __aicore__ LocalTensor<float> BeginScale(uint32_t stage) {
        WaitFlag<HardEvent::MTE3_S>(stage);
        return scaleOut_[stage];
    }
    __aicore__ void EndScale(GlobalTensor<float> output, uint32_t stage, uint32_t count) {
        Fence<HardEvent::S_MTE3>();
        if (count) DataCopyPad(output, scaleOut_[stage], {1U, 4 * count, 0U, 0U, 0U});
        SetFlag<HardEvent::MTE3_S>(stage);
    }
    __aicore__ void Finalize() {
        for (uint32_t b = 0; b < 2; ++b) {
            WaitFlag<HardEvent::V_MTE2>(b);
            WaitFlag<HardEvent::MTE3_V>(b);
            WaitFlag<HardEvent::MTE3_S>(b);
        }
    }
private:
    __aicore__ void Fetch(GlobalTensor<Raw> raw, GlobalTensor<float> bias, uint32_t col, uint32_t b) {
        WaitFlag<HardEvent::V_MTE2>(b);
        const uint32_t n = Min(TILE, i_ - col);
        for (uint32_t part = 0; part < 2 * Plan::kRows; ++part)
            DataCopy(raw_[b][part * TILE], raw[part * i_ + col], n);
        DataCopy(bias_[b], bias[col], n);
        DataCopy(bias_[b][TILE], bias[i_ + col], n);
        SetFlag<HardEvent::MTE2_V>(b);
    }
    __aicore__ void Evaluate(uint32_t b, uint32_t n, float scale) {
        WaitFlag<HardEvent::MTE2_V>(b);
        Cast(gate_, raw_[b], RoundMode::CAST_NONE, n);
        if constexpr (Plan::kPackedInt4) {
            Cast(value_, raw_[b][2 * TILE], RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
            Muls(gate_, gate_, 16.0f, n);
            PipeBarrier<PIPE_V>();
            Add(gate_, gate_, value_, n);
            PipeBarrier<PIPE_V>();
            Cast(up_, raw_[b][TILE], RoundMode::CAST_NONE, n);
            Cast(value_, raw_[b][3 * TILE], RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
            Muls(up_, up_, 16.0f, n);
            PipeBarrier<PIPE_V>();
            Add(up_, up_, value_, n);
            PipeBarrier<PIPE_V>();
            Add(gate_, gate_, bias_[b], n);
            Add(up_, up_, bias_[b][TILE], n);
        } else {
            Cast(up_, raw_[b][TILE], RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
            Mul(gate_, gate_, bias_[b], n);
            Mul(up_, up_, bias_[b][TILE], n);
        }
        SetFlag<HardEvent::V_MTE2>(b);
        PipeBarrier<PIPE_V>();
        Muls(gate_, gate_, scale, n);
        Muls(up_, up_, scale, n);
        PipeBarrier<PIPE_V>();
        // Match Layered: only W4A8 applies the model limit.
        if constexpr (Plan::kPackedInt4) ClampSwiGLUInputs(gate_, up_, limit_, n);
        Muls(value_, gate_, -1.0f, n);
        PipeBarrier<PIPE_V>();
        Exp(value_, value_, n);
        PipeBarrier<PIPE_V>();
        Adds(value_, value_, 1.0f, n);
        PipeBarrier<PIPE_V>();
        Div(value_, gate_, value_, n);
        PipeBarrier<PIPE_V>();
        Mul(value_, value_, up_, n);
        PipeBarrier<PIPE_V>();
    }
    __aicore__ void Quantize(GlobalTensor<int8_t> out, uint32_t col, uint32_t n,
                             uint32_t b, float multiplier) {
        if constexpr (Plan::kPackedInt4) {
            Muls(gate_, value_, multiplier, n);
            PipeBarrier<PIPE_V>();
            auto fp16 = gate_.ReinterpretCast<half>();
            Cast(fp16, gate_, RoundMode::CAST_RINT, n);
            PipeBarrier<PIPE_V>();
            Cast(quant_, fp16, RoundMode::CAST_RINT, n);
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE3_V>(b);
            Msd(quant_, msdWork_, packed_[b], n);
            SetFlag<HardEvent::V_MTE3>(b);
            WaitFlag<HardEvent::V_MTE3>(b);
            DataCopy(out[col / 2], packed_[b].template ReinterpretCast<int8_t>(), n / 2);
            DataCopy(out[i_ / 2 + col / 2], packed_[b][n].template ReinterpretCast<int8_t>(), n / 2);
        } else {
            Duplicate(gate_, multiplier, n);
            PipeBarrier<PIPE_V>();
            Div(gate_, value_, gate_, n);
            PipeBarrier<PIPE_V>();
            auto integer = gate_.template ReinterpretCast<int32_t>();
            Cast(integer, gate_, RoundMode::CAST_RINT, n);
            PipeBarrier<PIPE_V>();
            SetDeqScale(half(1.0f));
            auto fp16 = up_.template ReinterpretCast<half>();
            Cast(fp16, integer, RoundMode::CAST_ROUND, n);
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE3_V>(b);
            Cast(packed_[b], fp16, RoundMode::CAST_TRUNC, n);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(b);
            WaitFlag<HardEvent::V_MTE3>(b);
            DataCopy(out[col], packed_[b], n);
        }
        SetFlag<HardEvent::MTE3_V>(b);
    }
    uint32_t i_;
    float limit_;
    LocalTensor<Raw> raw_[2];
    LocalTensor<half> msdWork_;
    LocalTensor<Element> packed_[2];
    LocalTensor<int8_t> quant_;
    LocalTensor<float> bias_[2], gate_, up_, value_, maximum_, scales_, scaleOut_[2];
};

template <class Plan>
__aicore__ inline void ActivateNative(GM_ADDR scratch, const Cam::NativeMegaWorkspace &w,
    const Cam::AfdMegaMoePullNativeTilingData &t, const ReceiveRound &round, GM_ADDR biases,
    int64_t layer, Resource &resource) {
    const uint32_t i = t.config[2], experts = t.config[6], id = GetBlockIdx();
    // Adapt the selected layer to MC2's one-tensor list and int32 expert counts.
    auto metadata = resource.ubBuf.GetBufferByByte<uint64_t>(0);
    metadata.SetValue(0, 8);
    metadata.SetValue(1, reinterpret_cast<uint64_t>(GetLayerTensorAddr<float>(layer, t.config[13], biases)));
    GM_ADDR descriptor = scratch + w.flags + id * 64;
    GlobalTensor<uint64_t> desc;
    desc.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(descriptor));
    Fence<HardEvent::S_MTE3>();
    DataCopy(desc, metadata, 4);
    GlobalTensor<int32_t> counts;
    counts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(scratch + w.tileCounts));
    if (id == 0) {
        auto localCounts = resource.ubBuf.GetBufferByByte<int32_t>(64);
        for (uint32_t e = 0; e < experts; ++e) localCounts.SetValue(e, round.Rows(e));
        Fence<HardEvent::S_MTE3>();
        DataCopyPad(counts, localCounts, {1U, 4 * experts, 0U, 0U, 0U});
    }
    Fence<HardEvent::MTE3_S>();
    Load(descriptor);
    GlobalTensor<half> raw;
    GlobalTensor<float> s1, s2;
    GlobalTensor<int8_t> out;
    raw.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(scratch + w.c1));
    s1.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scratch + w.scale1));
    s2.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scratch + w.scale2));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(scratch + w.a2));
    typename Plan::NativeActivation activation(resource, 2 * i);
    uint32_t begin = 0;
    for (uint32_t index = 0; index < round.activeCount; ++index) {
        if (!SyncExpert(index, round.activeCount)) continue;
        const uint32_t e = round.Expert(index);
        CrossCoreWaitFlag<2>(GMM1_READY);
        SyncAll<true>();
        if (begin == 0) {
            for (uint32_t j = 0; j < experts; j += 16) Load(scratch + w.tileCounts + 4 * j);
        }
        const uint32_t rows = round.begin[e + 1] - begin;
        if (rows) activation(raw[4ULL * begin * i], Catlass::MatrixCoord{rows, 2 * i},
            s1[begin], reinterpret_cast<__gm__ float *>(descriptor), out[uint64_t(begin) * i],
            counts, begin, s2[begin], experts, 1, 0, 1, resource, t.aivNum, t.swigluLimit,
#if defined(AFD_CANN_CATLASS_92)
            static_cast<uint32_t>(Catlass::Epilogue::GatedActivationMode::SWIGLU),
            Catlass::Epilogue::SwigluOaiActivation::DEFAULT_ALPHA,
            Catlass::Epilogue::SituActivation::DEFAULT_BETA,
#endif
            2 * i);
        SyncAll<true>();
        CrossCoreSetFlag<2, PIPE_MTE3>(ACT_READY);
        begin = round.begin[e + 1];
    }
    activation.Finalize();
}

template <class Plan>
__aicore__ inline void Activate(GM_ADDR scratch, const Cam::NativeMegaWorkspace &w,
    const Cam::AfdMegaMoePullNativeTilingData &t, const ReceiveRound &round, GM_ADDR biases,
    int64_t layer, Resource &resource) {
    if constexpr (Plan::kPackedInt4) {
        if (t.config[2] <= Activation<Plan>::TILE) {
            ActivateNative<Plan>(scratch, w, t, round, biases, layer, resource);
            return;
        }
    }
    const uint32_t i = t.config[2], experts = t.config[6], id = GetBlockIdx();
    GlobalTensor<typename Plan::OutputElement> raw;
    GlobalTensor<float> bias, s1, s2;
    GlobalTensor<int8_t> out;
    raw.SetGlobalBuffer(reinterpret_cast<__gm__ typename Plan::OutputElement *>(scratch + w.c1));
    bias.SetGlobalBuffer(GetLayerTensorAddr<float>(layer, t.config[13], biases));
    s1.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scratch + w.scale1));
    s2.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scratch + w.scale2));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(scratch + w.a2));
    Activation<Plan> activation(resource, i, t.swigluLimit);
    uint32_t groupBegin = 0, expert = 0, group = 0;
    for (uint32_t index = 0; index < round.activeCount; ++index) {
        if (!SyncExpert(index, round.activeCount)) continue;
        const uint32_t e = round.Expert(index);
        CrossCoreWaitFlag<2>(GMM1_READY);
        SyncAll<true>();
        const uint32_t rows = round.begin[e + 1] - groupBegin;
        const uint32_t each = rows / t.aivNum, tail = rows % t.aivNum;
        const uint32_t first = groupBegin + id * each + Min(id, tail);
        const uint32_t count = each + (id < tail);
        // Bound UB usage even when one expert consumes the entire receive capacity.
        for (uint32_t offset = 0; offset < count; offset += Activation<Plan>::SCALE_BATCH) {
            const uint32_t length = Min(Activation<Plan>::SCALE_BATCH, count - offset);
            const uint32_t stage = group++ % 2;
            auto scaleOut = activation.BeginScale(stage);
            activation.LoadScales(s1[first + offset], length);
            for (uint32_t r = 0; r < length; ++r) {
                const uint32_t row = first + offset + r;
                while (expert < e && row >= round.begin[expert + 1]) ++expert;
                activation.Row(raw[2ULL * Plan::kRows * row * i], bias[2ULL * expert * i],
                               out[uint64_t(row) * i], scaleOut, r);
            }
            activation.EndScale(s2[first + offset], stage, length);
        }
        SyncAll<true>();
        CrossCoreSetFlag<2, PIPE_MTE3>(ACT_READY);
        groupBegin = round.begin[e + 1];
    }
    activation.Finalize();
}

template <class Plan>
class Output {
public:
    using Raw = typename Plan::OutputElement;
    using Scale = typename Plan::OutputScale;
    static constexpr uint32_t ROWS = 16, COLS = CUBE_N, ELEMENTS = ROWS * COLS;
    __aicore__ Output(Resource &resource, GM_ADDR routeBase, uint32_t rows, GM_ADDR staged) : totalRows_(rows) {
        uint32_t ub = 0;
        for (uint32_t b = 0; b < 2; ++b) {
            hi_[b] = resource.ubBuf.GetBufferByByte<Raw>(ub); ub += sizeof(Raw) * ELEMENTS;
            if constexpr (Plan::kPackedInt4) {
                lo_[b] = resource.ubBuf.GetBufferByByte<half>(ub); ub += 2 * ELEMENTS;
            }
            bias_[b] = resource.ubBuf.GetBufferByByte<float>(ub); ub += 4 * COLS;
            y_[b] = resource.ubBuf.GetBufferByByte<bfloat16_t>(ub); ub += 2 * ELEMENTS;
            scale_[b] = resource.ubBuf.GetBufferByByte<float>(ub); ub += 4 * ROWS;
            scaleRow_[b] = UINT32_MAX;
            SetFlag<HardEvent::V_MTE2>(b);
            SetFlag<HardEvent::V_MTE2>(b + 2);
            SetFlag<HardEvent::MTE3_V>(b);
        }
        value_ = resource.ubBuf.GetBufferByByte<float>(ub); ub += 4 * ELEMENTS;
        temp_ = resource.ubBuf.GetBufferByByte<float>(ub);
        routes_ = resource.ubBuf.GetBufferByByte<uint64_t>(ROUTE_UB);
        routeGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(routeBase));
        staged_ = reinterpret_cast<uint64_t>(staged);
    }
    __aicore__ void Tile(GlobalTensor<Raw> raw, GlobalTensor<Scale> bias, GlobalTensor<float> scale,
                         uint32_t row, uint32_t rows, uint32_t col, uint32_t hidden, float routedScale) {
        const uint32_t b = stage_;
        WaitFlag<HardEvent::V_MTE2>(b);
        DataCopyPad(hi_[b], raw[uint64_t(Plan::kRows) * row * hidden + col],
            {uint16_t(rows), COLS * uint32_t(sizeof(Raw)),
             (Plan::kRows * hidden - COLS) * uint32_t(sizeof(Raw)), 0U, 0U},
            {false, 0U, 0U, 0U});
        if constexpr (Plan::kPackedInt4) {
            DataCopyPad(lo_[b], raw[(2ULL * row + 1) * hidden + col],
                {uint16_t(rows), COLS * 2, (2 * hidden - COLS) * 2, 0U, 0U}, {false, 0U, 0U, 0U});
            DataCopy(bias_[b], bias[col], COLS);
        } else {
            DataCopy(bias_[b].template ReinterpretCast<bfloat16_t>(), bias[col], COLS);
        }
        SetFlag<HardEvent::MTE2_V>(b);
        WaitFlag<HardEvent::V_MTE2>(b + 2);
        if (scaleRow_[b] != row || scaleRows_[b] != rows) {
            DataCopyPad(scale_[b], scale[row], {1U, 4 * rows, 0U, 0U, 0U}, {false, 0U, 0U, 0U});
            scaleRow_[b] = row;
            scaleRows_[b] = rows;
        }
        if (row < routeBegin_ || row + rows > routeBegin_ + routeCount_) {
            routeBegin_ = row;
            routeCount_ = Min(Cam::NATIVE_METADATA_ROWS, totalRows_ - row);
            DataCopyPad(routes_, routeGm_[row], {1U, 8 * routeCount_, 0U, 0U, 0U},
                        {false, 0U, 0U, 0U});
        }
        Fence<HardEvent::MTE2_S>();
        WaitFlag<HardEvent::MTE2_V>(b);
        const uint32_t length = rows * COLS;
        Cast(value_, hi_[b], RoundMode::CAST_NONE, length);
        if constexpr (Plan::kPackedInt4) {
            Cast(temp_, lo_[b], RoundMode::CAST_NONE, length);
            PipeBarrier<PIPE_V>();
            Muls(value_, value_, 16.0f, length);
            PipeBarrier<PIPE_V>();
            Add(value_, value_, temp_, length);
            PipeBarrier<PIPE_V>();
            for (uint32_t r = 0; r < rows; ++r) Add(value_[r * COLS], value_[r * COLS], bias_[b], COLS);
        } else {
            Cast(temp_, bias_[b].template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, COLS);
            PipeBarrier<PIPE_V>();
            for (uint32_t r = 0; r < rows; ++r) Mul(value_[r * COLS], value_[r * COLS], temp_, COLS);
        }
        SetFlag<HardEvent::V_MTE2>(b);
        PipeBarrier<PIPE_V>();
        for (uint32_t r = 0; r < rows; ++r) Muls(value_[r * COLS], value_[r * COLS], scale_[b].GetValue(r), COLS);
        SetFlag<HardEvent::V_MTE2>(b + 2);
        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::MTE3_V>(b);
        Cast(y_[b], value_, RoundMode::CAST_RINT, length);
        if (routedScale != 1.0f) {
            PipeBarrier<PIPE_V>();
            Cast(value_, y_[b], RoundMode::CAST_NONE, length);
            PipeBarrier<PIPE_V>();
            Muls(value_, value_, routedScale, length);
            PipeBarrier<PIPE_V>();
            Cast(y_[b], value_, RoundMode::CAST_RINT, length);
        }
        SetFlag<HardEvent::V_MTE3>(b);
        WaitFlag<HardEvent::V_MTE3>(b);
        for (uint32_t r = 0; r < rows;) {
            const uint64_t address = staged_ + uint64_t(row + r) * hidden * sizeof(bfloat16_t);
            uint32_t contiguous = 1;
            while (r + contiguous < rows) ++contiguous;
            GlobalTensor<bfloat16_t> remote;
            remote.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(address));
            DataCopyPad(remote[col], y_[b][r * COLS],
                {uint16_t(contiguous), COLS * 2, 0U, (hidden - COLS) * 2, 0U});
            r += contiguous;
        }
        SetFlag<HardEvent::MTE3_V>(b);
        stage_ ^= 1;
    }
    __aicore__ void DrainLocal() {
        // Observe every local MTE3 write; keep tokens seeded for next expert/finalize.
        for (uint32_t b=0;b<2;++b) {
            WaitFlag<HardEvent::MTE3_V>(b);
            SetFlag<HardEvent::MTE3_V>(b);
        }
    }
    __aicore__ void Finalize() {
        for (uint32_t b = 0; b < 2; ++b) {
            WaitFlag<HardEvent::V_MTE2>(b);
            WaitFlag<HardEvent::V_MTE2>(b + 2);
            WaitFlag<HardEvent::MTE3_V>(b);
        }
    }
private:
    uint32_t stage_ = 0, scaleRow_[2], scaleRows_[2];
    uint64_t staged_;
    uint32_t totalRows_, routeBegin_ = 0, routeCount_ = 0;
    LocalTensor<Raw> hi_[2];
    LocalTensor<half> lo_[2];
    LocalTensor<float> bias_[2], scale_[2], value_, temp_;
    LocalTensor<bfloat16_t> y_[2];
    LocalTensor<uint64_t> routes_;
    GlobalTensor<uint64_t> routeGm_;
};


// Independent UB and events keep TX in flight while subsequent output is produced.
class ExpertRowTx {
public:
    static constexpr uint32_t BATCH=1, META_ROWS=256, PUMP_ROWS=1, READY_ROWS=512;
    static constexpr uint32_t QUEUE_UB=84*1024, TX_UB=96*1024, EVENT_BASE=4;
    __aicore__ ExpertRowTx(Resource &resource, GM_ADDR routeBase, GM_ADDR staged,
                         uint32_t hidden, uint32_t cores) : h_(hidden),cores_(cores) {
        local_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(staged));
        routeGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(routeBase));
        queue_=resource.ubBuf.GetBufferByByte<uint32_t>(QUEUE_UB);
        for (uint32_t b=0;b<2;++b) {
            value_[b]=resource.ubBuf.GetBufferByByte<bfloat16_t>(TX_UB+b*BATCH*h_*2);
            SetFlag<HardEvent::MTE3_MTE2>(b+EVENT_BASE);
        }
        routes_=resource.ubBuf.GetBufferByByte<uint64_t>(TX_UB+2*BATCH*h_*2);
    }
    __aicore__ void Enqueue(uint32_t base,uint32_t rows,uint32_t expert) {
        const uint32_t id=GetBlockIdx(),per=rows/cores_,rem=rows%cores_;
        const uint32_t count=per+(id<rem);
        if (!count) return;
        queue_.SetValue(2*tail_,base+id*per+Min(id,rem));
        queue_.SetValue(2*tail_+1,count);
        ++tail_;
    }
    __aicore__ void Send(uint32_t base,uint32_t rows,uint32_t expert) {
        Enqueue(base,rows,expert);
        Pump(0x7fffffff);
    }
    __aicore__ void Pump(uint32_t quota) {
        while (quota && head_<tail_) {
            if (loaded_!=head_) {
                first_=queue_.GetValue(2*head_);count_=queue_.GetValue(2*head_+1);
                cursor_=0;cacheBegin_=UINT32_MAX;cacheEnd_=0;loaded_=head_;
            }
            if (cursor_==count_) {++head_;continue;}
            if (cursor_<cacheBegin_ || cursor_>=cacheEnd_) {
                cacheBegin_=cursor_;cacheEnd_=cursor_+Min(META_ROWS,count_-cursor_);
                DataCopyPad(routes_,routeGm_[first_+cursor_],{1U,8*(cacheEnd_-cursor_),0U,0U,0U},{false,0U,0U,0U});
                Fence<HardEvent::MTE2_S>();
            }
            uint32_t n=1;
            const uint32_t limit=Min(BATCH,Min(quota,Min(count_-cursor_,cacheEnd_-cursor_)));
            const uint64_t address=routes_.GetValue(cursor_-cacheBegin_);
            // Never merge across a destination discontinuity or metadata-window boundary.
            while (n<limit && routes_.GetValue(cursor_-cacheBegin_+n)==address+uint64_t(n)*h_*2) ++n;
            const uint32_t b=stage_++%2;
            WaitSlot(b);
            DataCopyPad(value_[b],local_[uint64_t(first_+cursor_)*h_],{1U,2*h_*n,0U,0U,0U},{false,0U,0U,0U});
            SetFlag<HardEvent::MTE2_MTE3>(b+EVENT_BASE);
            WaitFlag<HardEvent::MTE2_MTE3>(b+EVENT_BASE);
            GlobalTensor<bfloat16_t> remote;
            remote.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(address));
            DataCopyPad(remote,value_[b],{1U,2*h_*n,0U,0U,0U});
            SetFlag<HardEvent::MTE3_MTE2>(b+EVENT_BASE);
            cursor_+=n;quota-=n;
        }
    }
    __aicore__ void Drain() {
        Pump(0x7fffffff);
        for (uint32_t b=0;b<2;++b) {WaitSlot(b);SetFlag<HardEvent::MTE3_MTE2>(b+EVENT_BASE);}
    }
    __aicore__ void Finalize() {
        Pump(0x7fffffff);
        for (uint32_t b=0;b<2;++b) WaitSlot(b);
    }
private:
    __aicore__ void WaitSlot(uint32_t b) {WaitFlag<HardEvent::MTE3_MTE2>(b+EVENT_BASE);}
    uint32_t h_,cores_,stage_=0,head_=0,tail_=0,loaded_=UINT32_MAX;
    uint32_t first_=0,count_=0,cursor_=0,cacheBegin_=0,cacheEnd_=0;
    LocalTensor<bfloat16_t> value_[2];
    LocalTensor<uint64_t> routes_;
    LocalTensor<uint32_t> queue_;
    GlobalTensor<bfloat16_t> local_;
    GlobalTensor<uint64_t> routeGm_;
};

template <class Plan>
__aicore__ inline void Combine(GM_ADDR scratch, const Cam::NativeMegaWorkspace &w,
    const Cam::AfdMegaMoePullNativeTilingData &t, const ReceiveRound &round, GM_ADDR biases,
    int64_t layer, Resource &resource) {
    const uint32_t h = t.config[1];
    GlobalTensor<typename Plan::OutputElement> raw;
    GlobalTensor<typename Plan::OutputScale> bias;
    GlobalTensor<float> scales;
    raw.SetGlobalBuffer(reinterpret_cast<__gm__ typename Plan::OutputElement *>(scratch + w.c2));
    bias.SetGlobalBuffer(GetLayerTensorAddr<typename Plan::OutputScale>(layer, t.config[13], biases));
    scales.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scratch + w.scale2));
    Output<Plan> output(resource, scratch + w.x, round.total, scratch + w.output);
    ExpertRowTx rowTx(resource, scratch + w.x, scratch + w.output, h, t.aivNum);
    typename Plan::Scheduler scheduler;
    uint32_t startCore = 0, sync = 0, groupBegin = 0;
    for (uint32_t index = 0; index < round.activeCount; ++index) {
        const uint32_t e = round.Expert(index);
        scheduler.Update(Coord{Plan::kRows * round.Rows(e), h, uint32_t(t.config[2])},
                         Catlass::MatrixCoord{CUBE_M, CUBE_N});
        const auto jobs = scheduler.GetCoreLoops();
        const auto first = (get_block_idx() + t.aicNum - startCore) % t.aicNum;
        for (uint32_t job = first; job < jobs; job += t.aicNum) {
            const auto coord = scheduler.GetBlockCoord(job);
            const auto actual = scheduler.GetActualBlockShape(coord);
            for (; sync <= index; ++sync) CrossCoreWaitFlag<2>(sync / FLAG_SETS);
            // Each paired AIV handles bounded groups of logical output rows.
            constexpr uint32_t physicalRows = Plan::kRows * Output<Plan>::ROWS;
            const uint32_t blocks = (actual.m() + physicalRows - 1) / physicalRows;
            const uint32_t half = blocks / 2;
            const uint32_t begin = get_subblockid() == 0 ? 0 : half;
            const uint32_t end = get_subblockid() == 0 ? half : blocks;
            for (uint32_t b = begin; b < end; ++b) {
                const uint32_t rows = Min(physicalRows, actual.m() - b * physicalRows) / Plan::kRows;
                const uint32_t row = round.begin[e] + coord.m() * (CUBE_M / Plan::kRows) + b * Output<Plan>::ROWS;
                output.Tile(raw, bias[e * h], scales, row, rows, coord.n() * CUBE_N, h, t.routedScale);
                rowTx.Pump(ExpertRowTx::PUMP_ROWS);
            }
        }
        const uint32_t groupRows=round.begin[e+1]-groupBegin;
        if (groupRows>=ExpertRowTx::READY_ROWS || index+1==round.activeCount) {
            output.DrainLocal();
            SyncAll<true>();
            rowTx.Enqueue(groupBegin,groupRows,e);
            rowTx.Pump(ExpertRowTx::PUMP_ROWS);
            groupBegin=round.begin[e+1];
        }
        startCore = (startCore + jobs) % t.aicNum;
    }
    for (; sync < round.activeCount; ++sync) CrossCoreWaitFlag<2>(sync / FLAG_SETS);
    output.Finalize();
    rowTx.Finalize();

}
} // namespace AfdNativeMega
#endif
