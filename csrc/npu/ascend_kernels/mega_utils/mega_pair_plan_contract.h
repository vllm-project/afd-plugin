/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * Description: Shared host-side validation for single-source and explicit pair plans.
 * Create: 2026-12-24
 * Note: Used by the python binding and host tiling; device execution is added separately.
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "mega_sequence_limit.h"

namespace MegaPairPlan {

constexpr std::size_t kLegacyConfigSize = 17U;
constexpr std::size_t kExplicitConfigSize = 22U;
constexpr uint32_t kMaxSources = 2U;

// The legacy 17-value interface selects one DP dynamically.  An explicit
// single-source plan carries the same source in slot 0 and leaves slot 1 at
// these sentinels so an unused slot can never alias DP 0 or sequence 0.
constexpr int64_t kInvalidDp = -1;
constexpr int64_t kInvalidSequence = 0;

enum class Error : uint32_t {
    None = 0U,
    ConfigSize,
    Geometry,
    SourceCount,
    DpIndex,
    DuplicateDp,
    Sequence,
    UnusedSource,
    CapacityOverflow,
    ExplicitPlanUnsupported,
};

struct Source {
    int64_t dp = kInvalidDp;
    int64_t sequence = kInvalidSequence;
};

struct Plan {
    bool explicit_plan = false;
    uint32_t source_count = 0U;
    uint32_t batch_sources = 1U;
    Source sources[kMaxSources]{};
    uint32_t attention_ranks = 0U;
    uint32_t moe_ranks = 0U;
    uint32_t local_experts = 0U;
    uint32_t capacity = 0U;
    uint32_t dp_width = 0U;
    uint32_t dp_count = 0U;
    uint64_t max_output = 0U;
};

inline const char *ErrorName(Error error)
{
    switch (error) {
        case Error::None:
            return "ok";
        case Error::ConfigSize:
            return "configuration must contain 17 or 22 values";
        case Error::Geometry:
            return "invalid split geometry";
        case Error::SourceCount:
            return "explicit plan source_count must be 1 or 2";
        case Error::DpIndex:
            return "source DP index is outside the attention DP range";
        case Error::DuplicateDp:
            return "explicit plan selects the same DP twice";
        case Error::Sequence:
            return "source sequence is outside the split sequence ring";
        case Error::UnusedSource:
            return "unused source slot must use the invalid DP/sequence sentinel";
        case Error::CapacityOverflow:
            return "pair plan output capacity exceeds the tiling range";
        case Error::ExplicitPlanUnsupported:
            return "explicit 22-value pair plans are disabled until device protocol support lands";
    }
    return "unknown pair plan error";
}

inline bool ValidGeometry(const int64_t *config)
{
    if (config[0] < 1 || config[0] > 768 || config[1] < 1 || config[1] > 768 ||
        config[0] + config[1] > 768 ||
        config[2] < config[1] || config[2] > 2048 ||
        (config[0] + config[1]) * (config[2] / config[1]) > 16384 ||
        config[2] % config[1] != 0 || config[2] / config[1] > 1024 ||
        config[3] < 1 || config[3] >= (int64_t{1} << 24) ||
        config[4] < 1024 || config[4] > 8192 || config[4] % 64 != 0 ||
        config[5] < 512 || config[5] > 8192 || config[5] % 256 != 0 ||
        config[6] < 1 || config[6] > 32 || config[6] > config[2] ||
        (config[7] != 3 && config[7] != 4) ||
        (config[8] != 0 && config[8] != 3 && config[8] != 4) ||
        (config[9] != 0 && config[9] != 1) ||
        config[11] < 1 || config[0] % config[11] != 0 ||
        config[12] < 0 || config[12] > 4 ||
        config[13] < 0 || config[13] > config[3] ||
        config[14] < 1 || config[14] > AfdAsync::SPLIT_SEQUENCE_MAX ||
        config[15] < 0 || config[15] > 3 ||
        config[16] < 0 || config[16] > 1) {
        return false;
    }
    return true;
}

inline Error Parse(const int64_t *config, std::size_t size, Plan &plan)
{
    if (config == nullptr || (size != kLegacyConfigSize && size != kExplicitConfigSize)) {
        return Error::ConfigSize;
    }
    if (!ValidGeometry(config)) {
        return Error::Geometry;
    }

    plan = Plan{};
    plan.attention_ranks = static_cast<uint32_t>(config[0]);
    plan.moe_ranks = static_cast<uint32_t>(config[1]);
    plan.local_experts = static_cast<uint32_t>(config[2] / config[1]);
    plan.capacity = static_cast<uint32_t>(config[3]);
    plan.dp_width = static_cast<uint32_t>(config[11]);
    plan.dp_count = plan.attention_ranks / plan.dp_width;
    plan.explicit_plan = size == kExplicitConfigSize;

    if (!plan.explicit_plan) {
        plan.batch_sources = 1U;
    } else {
        const int64_t source_count = config[17];
        if (source_count != 1 && source_count != 2) {
            return Error::SourceCount;
        }
        plan.source_count = static_cast<uint32_t>(source_count);
        plan.batch_sources = plan.source_count;
        for (uint32_t index = 0; index < kMaxSources; ++index) {
            const std::size_t base = 18U + static_cast<std::size_t>(index) * 2U;
            plan.sources[index].dp = config[base];
            plan.sources[index].sequence = config[base + 1U];
        }

        const Source &first = plan.sources[0];
        if (first.dp < 0 || first.dp >= static_cast<int64_t>(plan.dp_count)) {
            return Error::DpIndex;
        }
        if (first.sequence < 1 || first.sequence > AfdAsync::SPLIT_SEQUENCE_MAX) {
            return Error::Sequence;
        }
        if (plan.source_count == 1U) {
            const Source &unused = plan.sources[1];
            if (unused.dp != kInvalidDp || unused.sequence != kInvalidSequence) {
                return Error::UnusedSource;
            }
        } else {
            const Source &second = plan.sources[1];
            if (second.dp < 0 || second.dp >= static_cast<int64_t>(plan.dp_count)) {
                return Error::DpIndex;
            }
            if (second.sequence < 1 || second.sequence > AfdAsync::SPLIT_SEQUENCE_MAX) {
                return Error::Sequence;
            }
            if (second.dp == first.dp) {
                return Error::DuplicateDp;
            }
        }
    }

    const uint64_t expert_width =
        std::min<uint64_t>(static_cast<uint64_t>(config[6]), static_cast<uint64_t>(plan.local_experts));
    const uint64_t source_factor = plan.explicit_plan ? static_cast<uint64_t>(plan.batch_sources) : 1U;
    const uint64_t output = static_cast<uint64_t>(plan.capacity) * source_factor *
                            static_cast<uint64_t>(plan.dp_width) * expert_width;
    if (output > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return Error::CapacityOverflow;
    }
    plan.max_output = output;
    return Error::None;
}

inline uint32_t MemberBegin(const Plan &plan, uint32_t source_index)
{
    return static_cast<uint32_t>(plan.sources[source_index].dp) * plan.dp_width;
}

// Parsing is intentionally forward-compatible for the 22-value interface, but
// the current device kernel only understands the legacy dynamic plan.  Both
// the binding and host tiling must reject explicit plans before any launch.
inline Error CheckExecution(const Plan &plan)
{
    return plan.explicit_plan ? Error::ExplicitPlanUnsupported : Error::None;
}

inline uint32_t MemberCount(const Plan &plan)
{
    return plan.dp_width;
}

}  // namespace MegaPairPlan
