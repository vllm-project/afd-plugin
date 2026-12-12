// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#pragma once

#include "afd_native_dispatch_protocol.hpp"
#include "afd_native_ffn_active.hpp"
#include "afd_native_pa_device_round.hpp"
#include "cam_v2_pa_source_rounds.h"
#include "kernel_operator.h"

namespace deep_ep::afd {

enum class PaSourcePick { Waiting, Invalid, Selected };

__aicore__ inline __gm__ PaIndependentRounds* pa_independent_rounds(GM_ADDR workspace)
{
    return reinterpret_cast<__gm__ PaIndependentRounds*>(workspace + kPaIndependentRoundsOffset);
}

__aicore__ inline PaSourceRound read_pa_source_round(__gm__ PaSourceRound* state)
{
    return {
        AscendC::ReadGmByPassDCache(&state->generation), AscendC::ReadGmByPassDCache(&state->base),
        AscendC::ReadGmByPassDCache(&state->round), AscendC::ReadGmByPassDCache(&state->tokens),
        AscendC::ReadGmByPassDCache(&state->quantum), AscendC::ReadGmByPassDCache(&state->layer),
    };
}

__aicore__ inline PaSourcePick PickIndependentPaSource(__gm__ AfdDispatchControl* control,
    __gm__ uint64_t* observation, __gm__ AfdPaDeviceRoundLedger* ledger,
    __gm__ PaIndependentRounds* history, uint32_t sources, uint32_t members, uint32_t layers,
    uint64_t& generation, uint64_t& mask, uint64_t& model_layer)
{
    uint32_t start = 0;
    for (uint32_t rank = 0; rank < sources; ++rank) {
        if (mask == (1u << rank)) {
            start = (rank + 1) % sources;
            break;
        }
    }

    bool invalid = false;
    for (uint32_t offset = 0; offset < sources; ++offset) {
        const auto rank = (start + offset) % sources;
        if ((members & (1u << rank)) == 0) {
            continue;
        }
        auto* saved = &history->last_pick[rank];
        const auto observed = AscendC::ReadGmByPassDCache(observation + rank);
        if (observed <= AscendC::ReadGmByPassDCache(&saved->generation)) {
            continue;
        }
        auto& source = control->source[rank];
        if (observed != AscendC::ReadGmByPassDCache(&source.ready.generation)) {
            continue;
        }
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        const PaSourceRound candidate{
            observed, AscendC::ReadGmByPassDCache(&source.ready.pa_base_generation),
            AscendC::ReadGmByPassDCache(&source.ready.pa_round_index),
            AscendC::ReadGmByPassDCache(&source.ready.pa_microbatch_tokens),
            AscendC::ReadGmByPassDCache(&source.ready.pa_round_tokens),
            AscendC::ReadGmByPassDCache(&source.ready.model_layer),
        };
        if (!CanAdmitPaSourceRound(read_pa_source_round(saved), candidate,
                AscendC::ReadGmByPassDCache(&source.token_count.value), layers)) {
            invalid = true;
            continue;
        }

        // The caller publishes Active::phase last. It cannot select again
        // until CS retires that lease, including its last compute piece.
        AscendC::WriteGmByPassDCache(&saved->generation, candidate.generation);
        AscendC::WriteGmByPassDCache(&saved->base, candidate.base);
        AscendC::WriteGmByPassDCache(&saved->round, candidate.round);
        AscendC::WriteGmByPassDCache(&saved->tokens, candidate.tokens);
        AscendC::WriteGmByPassDCache(&saved->quantum, candidate.quantum);
        AscendC::WriteGmByPassDCache(&saved->layer, candidate.layer);
        AscendC::WriteGmByPassDCache(&ledger->f_microbatch, candidate.base);
        AscendC::WriteGmByPassDCache(&ledger->f_round_tokens, candidate.quantum);
        AscendC::WriteGmByPassDCache(&ledger->f_total_tokens[rank], candidate.tokens);
        generation = candidate.generation;
        mask = 1u << rank;
        model_layer = candidate.layer;
        return PaSourcePick::Selected;
    }
    return invalid ? PaSourcePick::Invalid : PaSourcePick::Waiting;
}

} // namespace deep_ep::afd
