#pragma once

#include <cstdint>

#ifndef AFD_NATIVE_STAGE4_FN
#define AFD_NATIVE_STAGE4_FN inline
#endif

namespace AfdNativeStage4 {

// Native rank/expert prefixes are signed int32, including the padded end.
constexpr uint64_t kMaxNativeRows = INT32_MAX;

enum class Status : uint8_t {
    Ok,
    Limit,
    CannotFitRecord,
    InvalidInput,
    InvalidRecord,
    Overflow,
};

struct Budget {
    uint32_t valid;
    uint32_t physical;
};

struct Plan {
    Status status = Status::Ok;
    uint32_t records = 0;
    uint64_t valid = 0;
    uint64_t physical = 0;
};

template <uint32_t Experts>
struct Histogram {
    uint32_t counts[Experts]{};
};

template <uint32_t Experts, uint32_t TopK, uint32_t Align>
struct OrderedPrefix {
    static_assert(Experts != 0 && TopK != 0 && Align != 0);
    static_assert((Align & (Align - 1)) == 0);

    static AFD_NATIVE_STAGE4_FN constexpr uint64_t aligned(uint64_t count) {
        return (count + Align - 1) & ~(uint64_t{Align} - 1);
    }

    static AFD_NATIVE_STAGE4_FN Status extend_block(Plan &plan, Histogram<Experts> &selected,
                               uint32_t records, const Histogram<Experts> &block,
                               Budget budget) {
        uint64_t added_rows = 0;
        uint64_t physical = plan.physical;
        for (uint32_t expert = 0; expert < Experts; ++expert) {
            const uint64_t before = selected.counts[expert];
            const uint64_t after = before + block.counts[expert];
            if (after > kMaxNativeRows) {
                return Status::Overflow;
            }
            added_rows += block.counts[expert];
            physical += aligned(after) - aligned(before);
        }
        if (added_rows < records || added_rows > uint64_t{records} * TopK) {
            return Status::InvalidRecord;
        }
        const uint64_t valid = plan.valid + added_rows;
        if (valid > kMaxNativeRows || physical > kMaxNativeRows ||
            uint64_t{plan.records} + records > kMaxNativeRows) {
            return Status::Overflow;
        }
        if (valid > budget.valid || physical > budget.physical) {
            return Status::Limit;
        }
        for (uint32_t expert = 0; expert < Experts; ++expert) {
            selected.counts[expert] += block.counts[expert];
        }
        plan.records += records;
        plan.valid = valid;
        plan.physical = physical;
        return Status::Ok;
    }

    // The read adapter maps original k slots into local expert IDs. An invalid
    // k or a nonlocal route maps to -1. Repeated expert IDs retain multiplicity.
    template <class ReadRecord>
    static AFD_NATIVE_STAGE4_FN Status extend_record(Plan &plan, Histogram<Experts> &selected,
                                uint32_t record, Budget budget, ReadRecord &read_record) {
        int32_t routes[TopK]{};
        if (!read_record(record, routes)) {
            return Status::InvalidRecord;
        }
        uint32_t experts[TopK]{};
        uint32_t increments[TopK]{};
        uint32_t groups = 0;
        uint32_t routes_valid = 0;
        for (int32_t route : routes) {
            if (route == -1) {
                continue;
            }
            if (route < 0 || static_cast<uint32_t>(route) >= Experts) {
                return Status::InvalidRecord;
            }
            const uint32_t expert = static_cast<uint32_t>(route);
            uint32_t i = 0;
            while (i < groups && experts[i] != expert) {
                ++i;
            }
            if (i == groups) {
                experts[groups++] = expert;
            }
            ++increments[i];
            ++routes_valid;
        }
        if (routes_valid == 0) {
            return Status::InvalidRecord;
        }
        const uint64_t valid = plan.valid + routes_valid;
        uint64_t physical = plan.physical;
        for (uint32_t i = 0; i < groups; ++i) {
            const uint64_t before = selected.counts[experts[i]];
            const uint64_t after = before + increments[i];
            if (after > kMaxNativeRows) {
                return Status::Overflow;
            }
            physical += aligned(after) - aligned(before);
        }
        if (valid > kMaxNativeRows || physical > kMaxNativeRows || plan.records == kMaxNativeRows) {
            return Status::Overflow;
        }
        if (valid > budget.valid || physical > budget.physical) {
            return Status::Limit;
        }
        for (uint32_t i = 0; i < groups; ++i) {
            selected.counts[experts[i]] += increments[i];
        }
        ++plan.records;
        plan.valid = valid;
        plan.physical = physical;
        return Status::Ok;
    }

    // whole may reference an exact, authenticated native receive histogram.
    // read_block may supply exact read-only tiles or decline a tile, letting
    // the selector scan its individual packed records without another pass.
    template <class ReadBlock, class ReadRecord>
    static AFD_NATIVE_STAGE4_FN Plan select(uint32_t first, uint32_t end, uint32_t tile_records, Budget budget,
                       const Histogram<Experts> *whole, Histogram<Experts> &selected,
                       ReadBlock read_block, ReadRecord read_record) {
        Histogram<Experts> counts{};
        Plan plan{};
        if (first > end || end > kMaxNativeRows || tile_records == 0 ||
            budget.valid > kMaxNativeRows || budget.physical > kMaxNativeRows || whole == &selected) {
            return Plan{Status::InvalidInput};
        }
        if (whole != nullptr) {
            plan.status = extend_block(plan, counts, end - first, *whole, budget);
            if (plan.status == Status::Ok) {
                selected = counts;
                return plan;
            }
            if (plan.status != Status::Limit) {
                return Plan{plan.status};
            }
            plan.status = Status::Ok;
        }
        for (uint32_t cursor = first; cursor < end;) {
            const uint32_t remaining = end - cursor;
            const uint32_t to_tile_boundary = tile_records - cursor % tile_records;
            const uint32_t len = remaining < to_tile_boundary ? remaining : to_tile_boundary;
            Histogram<Experts> block{};
            if (read_block(cursor, len, block)) {
                const Status status = extend_block(plan, counts, len, block, budget);
                if (status == Status::Ok) {
                    cursor += len;
                    continue;
                }
                if (status != Status::Limit) {
                    return Plan{status};
                }
            }
            const uint32_t block_end = cursor + len;
            for (; cursor < block_end; ++cursor) {
                const Status status = extend_record(plan, counts, cursor, budget, read_record);
                if (status == Status::Limit) {
                    if (plan.records == 0) {
                        return Plan{Status::CannotFitRecord};
                    }
                    selected = counts;
                    return plan;
                }
                if (status != Status::Ok) {
                    return Plan{status};
                }
            }
        }
        selected = counts;
        return plan;
    }
};

}  // namespace AfdNativeStage4
