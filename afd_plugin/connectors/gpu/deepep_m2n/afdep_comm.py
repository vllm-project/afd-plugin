# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""afdEP-comm transport of the DeepEP M2N connector.

Dispatch and combine run on afdEP-comm (https://github.com/afdEP/afdEP-comm),
through its role API: one ``afdep.Buffer`` per lane, built together as
``afdep.Lanes``. Attention ranks only send in dispatch and only receive in
combine, FFN ranks the reverse. Compared with FastAFD's DeepEP M2N (DeepEP V2
over one symmetric group with dummy expert slots on Attention ranks), it
drops the entry barriers, the all-rank count exchange and exits, and sizes
buffers and kernels by role.

afdEP-comm adds DeepEP's empty Attention expert blocks itself, so it takes
the real expert count. It supports both placements ``plan_transport_layout``
produces: FFN prefix (``ffn_ranks_per_domain=0``) and per-domain mode.
``afdep.Lanes`` and ``afdep.Buffer`` already provide the ``M2NLanes`` and
``M2NLane`` API.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, Literal, TypeAlias

from afdep import Config, Lanes

from afd_plugin.connectors.gpu.deepep_m2n.transport import (
    AFDEP_TRANSPORT_TRAITS,
    LaneBuildContext,
    M2NLanes,
    M2NTransport,
)

if TYPE_CHECKING:
    from afdep import DispatchHandle

# afdEP-comm's names for the two payloads (``afdep.Config.payload``).
AfdepPayload: TypeAlias = Literal["bf16", "fp8"]
AFDEP_BF16_PAYLOAD: Final[AfdepPayload] = "bf16"
AFDEP_FP8_PAYLOAD: Final[AfdepPayload] = "fp8"


class AfdepCommTransport(M2NTransport):
    """One afdEP-comm ``Buffer`` per lane on the transport group."""

    traits = AFDEP_TRANSPORT_TRAITS

    def build_lanes(self, context: LaneBuildContext) -> M2NLanes[DispatchHandle]:
        config = Config(
            capacity_tokens_per_rank=context.capacity_tokens_per_rank,
            hidden_size=context.hidden_size,
            # Real experts; afdEP-comm adds DeepEP's empty Attention blocks.
            num_experts=context.num_experts,
            top_k=context.top_k,
            # FFN ranks are transport ranks [0, F) (FFN prefix), or the first
            # ``ffn_ranks_per_domain`` of every NVLink domain (per-domain mode).
            ffn_ranks=context.ffn_ranks,
            attention_ranks=context.attention_ranks,
            ffn_ranks_per_domain=context.transport_layout.ffn_ranks_per_domain,
            expert_alignment=context.expert_alignment,
            # DeepEP's dispatch argument: False receives token-major rows
            # (afdEP-comm 1.3.0); their replies stay BF16.
            do_expand=not context.token_major,
            payload=(
                AFDEP_FP8_PAYLOAD if context.use_fp8_payload else AFDEP_BF16_PAYLOAD
            ),
            allow_hybrid_mode=context.network_plan.hybrid,
            num_sms=context.num_sms,
            num_qps=context.num_qps,
            rdma_traffic_class=context.network_plan.rdma_traffic_class,
            cpu_timeout_s=context.cpu_timeout_s,
            gpu_timeout_s=context.gpu_timeout_s,
        )
        # Checks ``Lanes``/``Buffer`` against the protocols wherever the type
        # checker sees afdEP-comm; with ``DispatchHandle`` as the receipt type.
        lanes: M2NLanes[DispatchHandle] = Lanes(
            group=context.group, config=config, lanes=context.num_lanes
        )
        return lanes
