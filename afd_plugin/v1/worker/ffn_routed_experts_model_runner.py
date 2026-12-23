# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""FFN-side model runner for connectors that deliver routed expert rows."""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Protocol, runtime_checkable

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.forward_context import DPMetadata, set_forward_context

from afd_plugin.connectors import (
    AFDConnectorBase,
    AFDDPMetadata,
    AFDRoutedExpertsConnector,
    AFDTransferContext,
)
from afd_plugin.model_executor.ffn.experts_shell import RoutedExpertsModel
from afd_plugin.model_executor.ffn.gpu.routed_experts import (
    FFNRoutedExperts,
    decomposed_routed_experts,
)
from afd_plugin.v1.worker.cuda_graph import AFDCUDAGraphPolicy
from afd_plugin.v1.worker.ffn_model_runner import GPUFFNModelRunner


@runtime_checkable
class CombineSMHandoffConnector(Protocol):
    """A routed-experts connector that can gate each captured expert pass on
    the other lane's combine starting (DeepEP M2N ``combine_sm_handoff``)."""

    @property
    def combine_sm_handoff(self) -> bool: ...


def _hands_off_combine_sms(connector: AFDRoutedExpertsConnector) -> bool:
    """Whether this step is captured with the combine SM handoff on."""
    return (
        isinstance(connector, CombineSMHandoffConnector)
        and connector.combine_sm_handoff
        and torch.cuda.is_current_stream_capturing()
    )


def _require_routed(connector: AFDConnectorBase) -> AFDRoutedExpertsConnector:
    if not isinstance(connector, AFDRoutedExpertsConnector):
        raise TypeError(
            f"{type(connector).__name__} is not an AFDRoutedExpertsConnector; "
            "use GPUFFNModelRunner",
        )
    return connector


class GPUFFNRoutedExpertsModelRunner(GPUFFNModelRunner):
    """FFN runner for connectors that deliver routed (token, expert) rows.

    Routing (gate and top-k) runs on Attention. For each MoE layer and stage,
    in the same order as Attention, the FFN receives the rows routed to its
    local experts, runs them on vLLM's experts kernel (``FFNRoutedExperts``)
    and sends the weighted rows back just before that stage's next receive.
    vLLM builds the model and loads the expert weights; its MoE layer forward
    (router, all-to-all) never runs, so the P2P path's DP metadata setup is
    skipped; an empty forward context is set for kernels that read it.

    The worker selects this runner for an ``AFDRoutedExpertsConnector``
    (DeepEP M2N).
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        *,
        afd_cudagraph_policy: AFDCUDAGraphPolicy,
    ) -> None:
        super().__init__(vllm_config, device, afd_cudagraph_policy=afd_cudagraph_policy)
        _require_routed(self.connector)
        self.moe_layer_indices: tuple[int, ...] = ()
        self.experts: FFNRoutedExperts | None = None
        # The connector's receive bound, once known; a reload reserves again.
        self._experts_rows: tuple[int, int] | None = None
        self._receiver_exited = False

    @property
    def routed_connector(self) -> AFDRoutedExpertsConnector:
        """The connector, typed as the routed-experts contract it must meet."""
        return _require_routed(self.connector)

    @property
    def receiver_exited(self) -> bool:
        """Whether ``mark_receiver_exited`` proved the receive loop finished."""
        return self._receiver_exited

    def load_model(
        self,
        load_dummy_weights: bool = False,
        *args,
        model: nn.Module | None = None,
        weights_allocation_context: AbstractContextManager | None = None,
        runtime_allocation_context: AbstractContextManager | None = None,
        **kwargs,
    ) -> None:
        """Construct modular MoE kernels under the worker's allocation scopes."""
        with decomposed_routed_experts():
            super().load_model(
                load_dummy_weights,
                *args,
                model=model,
                weights_allocation_context=weights_allocation_context,
                runtime_allocation_context=runtime_allocation_context,
                **kwargs,
            )

    def on_target_weights_replaced(self) -> None:
        """Refresh the kernel bindings and scratch buffers after each load."""
        super().on_target_weights_replaced()
        self._bind_experts(self.get_model())

    def _bind_experts(self, model: RoutedExpertsModel) -> None:
        """Bind the model's MoE layers to vLLM's experts kernels."""
        self.experts = FFNRoutedExperts(model)
        self.moe_layer_indices = self.experts.moe_layer_indices
        if self._experts_rows is not None:
            self.experts.reserve(*self._experts_rows)

    def _require_experts(self) -> FFNRoutedExperts:
        if self.experts is None:
            raise RuntimeError("load the model before running the FFN experts")
        return self.experts

    def mark_receiver_exited(self) -> None:
        """Record that the receive loop ended cleanly and its device work is done.

        Called on the receiver thread after its last step. Each step already
        ends with a synchronize; the extra fence here also covers a step that
        returned early because a stop cancelled its receive. The standalone FFN
        backend releases weights, CUDA graphs and DeepEP buffers only after
        this proof.
        """
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self._receiver_exited = True

    def initialize_afd_connector(self) -> None:
        """Check the experts across ranks, then size their workspaces."""
        experts = self._require_experts()
        connector = self.routed_connector
        connector.init_afd_connector(
            moe_layer_indices=self.moe_layer_indices,
            experts_spec=experts.spec,
        )
        self._experts_rows = connector.max_received_rows
        experts.reserve(*self._experts_rows)

    def shutdown(self) -> None:
        """Release kernel views of the weights once the graphs are retired."""
        try:
            super().shutdown()
        finally:
            self.experts = None

    def _ffn_forward(
        self,
        *,
        dp_metadata_list: dict[int, DPMetadata | AFDDPMetadata],
        is_graph_capturing: bool = False,
        is_warmup: bool = False,
        is_graph_replaying: bool = False,
        update_connector_state: bool = True,
    ) -> torch.Tensor | None:
        if update_connector_state:
            self._update_connector_state(
                dp_metadata_list,
                is_graph_capturing=is_graph_capturing,
                is_warmup=is_warmup,
                is_graph_replaying=is_graph_replaying,
            )
        connector = self.routed_connector
        experts = self._require_experts()
        stage_ids = sorted(int(stage_idx) for stage_idx in dp_metadata_list) or [0]
        # vLLM's Humming kernels read the forward context in apply() and
        # assert without one; routing already ran on Attention, so it is empty.
        with set_forward_context(attn_metadata=None, vllm_config=self.vllm_config):
            if _hands_off_combine_sms(connector):
                ffn_output = self._run_layers_with_combine_handoff(
                    connector, experts, stage_ids
                )
            else:
                ffn_output = self._run_layers_in_dbo_order(
                    connector, experts, stage_ids
                )
        # Lane streams forked by dispatch/combine must rejoin the caller's
        # stream before a CUDA-graph capture ends.
        connector.synchronize_lanes()
        return ffn_output

    def _run_layers_with_combine_handoff(
        self,
        connector: AFDRoutedExpertsConnector,
        experts: FFNRoutedExperts,
        stage_ids: list[int],
    ) -> torch.Tensor | None:
        """Captured with the combine SM handoff: each stage's combine right
        after its own experts, D0 E0 C0 D1 E1 C1 per layer, so the other
        stage's next expert pass can wait on the GPU for that combine to
        start (the connector adds the edge). Each lane keeps its D, C, D
        order; a replay issues nothing from the host, so the host-blocking
        concern of the DBO order applies only to eager steps."""
        ffn_output = None
        for layer_idx in self.moe_layer_indices:
            layer_experts = experts.layer(layer_idx)
            for stage_idx in stage_ids:
                payload = connector.recv_attn_output(ubatch_idx=stage_idx)
                ffn_output = connector.run_experts(payload, layer_experts)
                connector.send_ffn_output(ffn_output, payload.context)
        return ffn_output

    def _run_layers_in_dbo_order(
        self,
        connector: AFDRoutedExpertsConnector,
        experts: FFNRoutedExperts,
        stage_ids: list[int],
    ) -> torch.Tensor | None:
        """Each stage's combine waits until just before that stage's next
        dispatch, matching Attention's DBO micro-batch order
        D0(0) D1(0) C0(0) D0(1) C1(0) D1(1) ... C0(n) C1(n). Dispatch and
        combine can block the host, so a combine issued earlier would wait
        on an Attention combine that only follows the next stage's dispatch.
        On the first layer no stage has a result to send back yet."""
        ffn_output = None
        pending_outputs: dict[int, tuple[torch.Tensor, AFDTransferContext]] = {}
        for layer_idx in self.moe_layer_indices:
            layer_experts = experts.layer(layer_idx)
            for stage_idx in stage_ids:
                if stage_idx in pending_outputs:
                    connector.send_ffn_output(*pending_outputs.pop(stage_idx))
                payload = connector.recv_attn_output(ubatch_idx=stage_idx)
                ffn_output = connector.run_experts(payload, layer_experts)
                pending_outputs[stage_idx] = (ffn_output, payload.context)
        for stage_idx in stage_ids:
            if stage_idx in pending_outputs:
                connector.send_ffn_output(*pending_outputs.pop(stage_idx))
        return ffn_output


__all__ = [
    "GPUFFNRoutedExpertsModelRunner",
]
