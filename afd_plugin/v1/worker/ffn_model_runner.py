# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""FFN-side model runner for AFD GPU execution."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import TYPE_CHECKING, Any, cast

import torch
from torch import nn
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.config import update_config as update_vllm_config
from vllm.distributed.parallel_state import get_world_group, graph_capture
from vllm.forward_context import DPMetadata, get_forward_context, set_forward_context
from vllm.model_executor.layers.rotary_embedding import _ROPE_DICT
from vllm.model_executor.model_loader import get_model_loader
from vllm.model_executor.model_loader.reload.inplace import reload_weights
from vllm.utils.mem_utils import DeviceMemoryProfiler
from vllm.v1.worker.gpu.kv_connector import NO_OP_KV_CONNECTOR
from vllm.v1.worker.workspace import reset_workspace_manager

from afd_plugin.compat.profiler import (
    create_afd_gpu_profiler,
    step_afd_gpu_profiler,
    stop_afd_gpu_profiler,
)
from afd_plugin.config import AFDConfig, parse_afd_config
from afd_plugin.connectors import (
    AFDConnectorFactory,
    AFDControlPayload,
    AFDControlPlane,
    AFDDPMetadata,
)
from afd_plugin.connectors.base import AFDControlPlaneClosedError
from afd_plugin.v1.worker.cuda_graph import (
    AFDCUDAGraphPolicy,
    AFDGraphRunMode,
    graph_run_mode,
    make_ffn_graph_key,
)
from afd_plugin.v1.worker.ffn_metadata import (
    _set_moe_layer_index,
    aggregate_ffn_token_counts,
    project_ffn_token_counts_to_dp,
)

if TYPE_CHECKING:
    from vllm.sequence import IntermediateTensors
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheLayerConfig

logger = logging.getLogger(__name__)


class GPUFFNModelRunner:
    """FFN model runner for AFD GPU execution.

    FFN steps are driven by the connector control plane rather than the vLLM
    scheduler. Worker admits deployment and supplies the resolved graph policy.
    GPU only supports control-plane-driven connectors, so the runner
    asserts ``connector.control_plane is not None`` at construction; connectors
    without a control plane (``control_plane is None``) are not supported.
    """

    afd_expected_role = "ffn"

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        *,
        afd_cudagraph_policy: AFDCUDAGraphPolicy,
    ) -> None:
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.load_config = vllm_config.load_config
        self.device = device
        self.dtype = self.model_config.dtype
        self.afd_config = self.parse_config(vllm_config)
        self.afd_cudagraph_policy = afd_cudagraph_policy
        rank, local_rank = _resolve_world_ranks()
        self.connector = AFDConnectorFactory.create_connector(
            rank,
            local_rank,
            vllm_config,
            self.afd_config,
        )
        # TODO: Async GPU connector will be supported in the future
        assert self.connector.control_plane is not None, (
            "GPU model runner only supports control-plane-driven connectors"
        )

        # Native workers poll KV transfers even between unrelated RPCs and
        # construct PP transport after loading. AFD FFN owns neither service.
        self.kv_connector = NO_OP_KV_CONNECTOR
        self.intermediate_tensors = None
        self.pp_handler = None
        self.model: Any | None = None
        self.model_memory_usage = 0
        self.num_layers = int(self.model_config.hf_text_config.num_hidden_layers)
        self.use_cuda_graph = bool(
            self.afd_cudagraph_policy.enable_ffn_graph_cache,
        )
        self._cuda_graphs: dict[tuple, dict[str, Any]] = {}
        self._graph_memory_pool: Any | None = None
        self.prof = create_afd_gpu_profiler("ffn")

    @staticmethod
    def parse_config(vllm_config: VllmConfig) -> AFDConfig:
        return parse_afd_config(vllm_config, expected_role="ffn")

    def get_model(self) -> Any:
        return self.model

    def initialize_afd_connector(self) -> None:
        self.connector.init_afd_connector()

    # Worker.load_model supplies two independent allocation pools. Keep the
    # loader under weight accounting and bind FFN runtime views afterwards.
    # Signature: GPUModelRunner.load_model, vllm/v1/worker/gpu/model_runner.py
    # at fc6955592016cc3ab267446c9613936ef35e7823.
    def load_model(
        self,
        load_dummy_weights: bool = False,
        *args,
        model: nn.Module | None = None,
        weights_allocation_context: AbstractContextManager | None = None,
        runtime_allocation_context: AbstractContextManager | None = None,
        **kwargs,
    ) -> None:
        # ### PATCH START: load only FFN weights, then bind runtime views.
        # Imported on the GPU worker only. Ascend's pinned vLLM has no preload.
        from vllm.preload.model_share import wait_for_async_model_load

        if model is None and load_dummy_weights:
            self.load_config.load_format = "dummy"
        weights_ctx = weights_allocation_context or nullcontext()
        with weights_ctx, DeviceMemoryProfiler() as profiler:
            if model is None:
                model = get_model_loader(self.load_config).load_model(
                    vllm_config=self.vllm_config,
                    model_config=self.model_config,
                )
            self.model = model
        self.model_memory_usage = profiler.consumed_memory
        # FFN bypasses native compile_or_warm_up_model, which normally
        # joins peer weight copies before the first serving step.
        wait_for_async_model_load(self.model)
        with runtime_allocation_context or nullcontext():
            self.on_target_weights_replaced()
        # ### PATCH END: load only FFN weights, then bind runtime views.

    @torch.inference_mode()
    def profile_run(self, randomize_inputs: bool = False) -> None:
        """Only Attention initiates profiling steps on the connector."""

    # Patch reason: Worker.determine_available_memory can query graph memory
    # independently of the compile mode. The FFN runner has no native manager.
    # Patch functionality: report zero estimated CUDA graph memory so the
    # engine's memory planning is unchanged. The FFN runner captures its graphs
    # lazily from the connector loop after memory profiling, into its own
    # graph pool, so no graph memory belongs in the profiling estimate.
    # Signature: matches vLLM fc69555920 GPUModelRunner.profile_cudagraph_memory
    # exactly: (self) -> int.
    # Upstream: vLLM fc69555920, vllm/v1/worker/gpu/model_runner.py,
    # GPUModelRunner.profile_cudagraph_memory; commit
    # fc6955592016cc3ab267446c9613936ef35e7823.
    @torch.inference_mode()
    def profile_cudagraph_memory(self) -> int:
        return 0

    def reset_mm_cache(self) -> None:
        """Accept the worker startup multimodal-cache reset.

        AFD FFN runners do not allocate vLLM's multimodal budget or late
        interaction state, so there is no cache to release.
        """
        return None

    def get_kv_cache_layer_configs(self) -> dict[str, KVCacheLayerConfig]:
        """All KV cache layers belong to Attention."""
        return {}

    def initialize_kv_cache(
        self,
        kv_cache_config: KVCacheConfig,
        is_profiling: bool = False,
        kv_cache_allocation_context: AbstractContextManager | None = None,
        extensible: bool = False,
    ) -> None:
        return None

    def execute_connector_driven_step(
        self, *, cancel_requested: Callable[[], bool]
    ) -> bool:
        """Receive one control payload and run the FFN step it describes.

        Blocks in the control plane until Attention rank 0 sends the next
        payload. Warmup and capture payloads go to ``capture_model`` when FFN
        CUDA graphs are enabled; every other payload (eager, replay, or an
        eager fallback for a replay without a captured key) goes to
        ``execute_model``. Non-replay steps (warmup, capture, eager) end with a
        device synchronize so host buffers and capture state are settled;
        steady-state graph replays return immediately to the control receive so
        the next step's replay can enqueue back-to-back on the CUDA stream
        without a host round-trip bubble.

        ``cancel_requested`` tells a cancelled receive apart from a broken
        control plane: when the control plane was closed on purpose (the
        caller set its stop flag before closing it) the method returns
        ``False``; any other closed or failed receive raises unchanged, so a
        peer or transport failure is never reported as a clean stop.

        Shared by ``AFDFFNWorker._run_ffn_server_loop`` and the standalone
        FFN service backend, so both drive identical capture, replay and
        synchronization order.
        """
        control_plane = self.connector.control_plane
        if control_plane is None:
            raise NotImplementedError(
                "GPU FFN only supports control-plane-driven connectors; "
                "connectors without a control plane (control_plane is None) "
                "are not supported.",
            )

        try:
            payload = control_plane.recv_dp_metadata_list()
        except AFDControlPlaneClosedError:
            if not cancel_requested():
                raise
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            return False
        dp_metadata_list = payload.dp_metadata_list
        is_attn_graph_capturing = payload.is_graph_capturing
        is_warmup = payload.is_warmup
        is_graph_replaying = payload.is_graph_replaying

        if self.use_cuda_graph and (is_warmup or is_attn_graph_capturing):
            self.capture_model(
                dp_metadata_list=dp_metadata_list,
                is_warmup=is_warmup,
                is_attn_graph_capturing=is_attn_graph_capturing,
            )
            sync_after_step = True
        else:
            run_mode = graph_run_mode(
                is_warmup=is_warmup,
                is_graph_capturing=is_attn_graph_capturing,
                is_graph_replaying=is_graph_replaying,
                graph_enabled=bool(self.use_cuda_graph),
                graph_exists=make_ffn_graph_key(dp_metadata_list) in self._cuda_graphs,
            )
            self.execute_model(
                dp_metadata_list=dp_metadata_list,
                is_graph_capturing=is_attn_graph_capturing,
                is_warmup=is_warmup,
                is_graph_replaying=is_graph_replaying,
            )
            sync_after_step = run_mode is not AFDGraphRunMode.REPLAY

        if sync_after_step and self.device.type == "cuda":
            torch.cuda.synchronize()
        return True

    def execute_model(
        self,
        scheduler_output: SchedulerOutput | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
        *,
        dp_metadata_list: dict[int, DPMetadata | AFDDPMetadata] | None = None,
        is_graph_capturing: bool = False,
        is_warmup: bool = False,
        is_graph_replaying: bool = False,
    ) -> None:
        step_afd_gpu_profiler(self.prof)
        if dp_metadata_list is None:
            raise RuntimeError("GPUFFNModelRunner requires dp_metadata_list")
        graph_key = make_ffn_graph_key(dp_metadata_list)
        cuda_graph_info = self._cuda_graphs.get(graph_key)
        run_mode = graph_run_mode(
            is_warmup=is_warmup,
            is_graph_capturing=is_graph_capturing,
            is_graph_replaying=is_graph_replaying,
            graph_enabled=bool(self.use_cuda_graph),
            graph_exists=cuda_graph_info is not None,
        )
        if run_mode is AFDGraphRunMode.REPLAY:
            self._cuda_graphs[graph_key]["graph"].replay()
            return None

        # An eager fallback for a step Attention replays keeps the replay flag,
        # so the connector plans the step the way Attention does (graph mode,
        # no host sync).
        self._ffn_forward(
            dp_metadata_list=dp_metadata_list,
            is_graph_capturing=is_graph_capturing,
            is_warmup=is_warmup,
            is_graph_replaying=is_graph_replaying,
        )
        return None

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

        model = self.get_model()
        rank_ffn_output = None
        num_layers = max(int(self.num_layers or 0), 1)
        experts_layer_indices = frozenset(
            model.get_experts_layer_indices(),
        )
        layer_indices = (
            tuple(sorted(experts_layer_indices))
            if self.afd_config.compute_gate_on_attention
            else tuple(range(num_layers))
        )
        stage_ids = sorted(int(stage_idx) for stage_idx in dp_metadata_list) or [0]
        ffn_dp_metadata_list = {
            stage_idx: self._make_ffn_dp_metadata(dp_metadata_list[stage_idx])
            for stage_idx in stage_ids
        }
        # The wire slot carries one payload: either token ids or Attention-side
        # routing. Routing wins when the model declares it, because a sync
        # gate-on-Attention model does not need ids on the FFN side at all.
        recv_routing = model.afd_requires_attention_routing
        recv_input_ids = False if recv_routing else model.afd_requires_input_ids
        with _ffn_forward_context(self.vllm_config) as forward_context:
            for layer_idx in layer_indices:
                uses_remote_experts = layer_idx in experts_layer_indices
                routing_spec = (
                    model.get_experts_routing_spec(layer_idx)
                    if uses_remote_experts and self.afd_config.compute_gate_on_attention
                    else None
                )
                for stage_idx in stage_ids:
                    recv_kwargs: dict[str, Any] = {}
                    if routing_spec is not None:
                        recv_kwargs["routing_spec"] = routing_spec
                    if recv_routing:
                        recv_kwargs["recv_routing"] = True
                    elif recv_input_ids:
                        recv_kwargs["recv_input_ids"] = True
                    payload = self.connector.recv_attn_output(
                        ubatch_idx=stage_idx,
                        **recv_kwargs,
                    )
                    hidden_states = payload.hidden_states
                    context = payload.context
                    metadata = context.metadata
                    metadata.layer_idx = layer_idx
                    metadata.stage_idx = stage_idx
                    if forward_context is not None:
                        forward_context.dp_metadata = ffn_dp_metadata_list[
                            metadata.stage_idx
                        ]
                        forward_context.additional_kwargs["afd_metadata"] = metadata
                        _set_moe_layer_index(forward_context, layer_idx)
                    if (
                        uses_remote_experts
                        and self.afd_config.compute_gate_on_attention
                    ):
                        router_logits = payload.router_logits
                        assert router_logits is not None
                        rank_ffn_output = model.compute_experts_output(
                            hidden_states,
                            layer_idx,
                            router_logits,
                        )
                    else:
                        rank_ffn_output = self._execute_eager_mode(
                            hidden_states,
                            layer_idx,
                            input_ids=payload.input_ids,
                        )
                    self.connector.send_ffn_output(rank_ffn_output, context)
        return rank_ffn_output

    def _update_connector_state(
        self,
        dp_metadata_list: dict[int, DPMetadata | AFDDPMetadata],
        *,
        is_graph_capturing: bool,
        is_warmup: bool,
        is_graph_replaying: bool,
    ) -> None:
        cast(
            AFDControlPlane, self.connector.control_plane
        ).update_state_from_dp_metadata(
            _make_dp_metadata_payload(
                dp_metadata_list,
                is_graph_capturing=is_graph_capturing,
                is_warmup=is_warmup,
                is_graph_replaying=is_graph_replaying,
            ),
        )

    def _execute_eager_mode(
        self,
        hidden_states: torch.Tensor,
        layer_idx: int,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        model = self.get_model()
        if input_ids is None:
            return model.compute_ffn_output(hidden_states, layer_idx)
        return model.compute_ffn_output(
            hidden_states,
            layer_idx,
            input_ids=input_ids,
        )

    def _make_ffn_dp_metadata(
        self,
        dp_metadata: DPMetadata | AFDDPMetadata,
    ) -> AFDDPMetadata:
        attention_counts = tuple(
            int(count) for count in dp_metadata.num_tokens_across_dp_cpu
        )
        ffn_counts = aggregate_ffn_token_counts(
            attention_counts,
            attention_size=int(self.connector.attn_size),
            ffn_size=int(self.connector.ffn_size),
        )
        dp_counts = project_ffn_token_counts_to_dp(
            ffn_counts,
            dp_size=int(self.vllm_config.parallel_config.data_parallel_size),
        )
        return AFDDPMetadata(num_tokens_across_dp_cpu=dp_counts)

    def update_config(self, overrides: dict[str, Any]) -> None:
        for config_name, config_overrides in overrides.items():
            config = getattr(self, config_name)
            updated_config = update_vllm_config(config, config_overrides)
            setattr(self, config_name, updated_config)

    def reload_weights(
        self,
        weights_iterator: Iterable[tuple[str, torch.Tensor]] | None = None,
        weights_path: str | None = None,
        is_checkpoint_format: bool = True,
    ) -> None:
        """Reload the FFN model in place with the native worker's inputs."""
        if self.model is None:
            raise RuntimeError("Cannot reload weights before model is loaded")
        reload_weights(
            self.vllm_config,
            self.model,
            weights_iterator,
            weights_path,
            is_checkpoint_format,
        )
        self.on_target_weights_replaced()

    def on_target_weights_replaced(self) -> None:
        """Both reloads and native weight transfers can invalidate graph addresses."""
        self._reset_cuda_graphs()

    def _reset_cuda_graphs(self) -> None:
        if self._cuda_graphs:
            if torch.cuda.is_initialized():
                torch.cuda.synchronize()
            logger.warning(
                "Reloading weights drops %d captured FFN CUDA graphs; the "
                "affected steps run eagerly",
                len(self._cuda_graphs),
            )
        for graph_info in self._cuda_graphs.values():
            graph_info["graph"].reset()
        self._cuda_graphs.clear()

    def _dummy_run(
        self,
        cudagraph_runtime_mode: CUDAGraphMode,
        dp_metadata_list: dict[int, DPMetadata | AFDDPMetadata],
        is_attn_graph_capturing: bool,
    ) -> None:
        mode_name = getattr(cudagraph_runtime_mode, "name", str(cudagraph_runtime_mode))
        if mode_name.endswith(".FULL"):
            mode_name = "FULL"

        if mode_name == "FULL":
            if self._graph_memory_pool is None:
                self._graph_memory_pool = torch.cuda.graph_pool_handle()
            graph_key = make_ffn_graph_key(dp_metadata_list)
            cudagraph = torch.cuda.CUDAGraph()
            # DP metadata receive/update is a control-plane side effect and must
            # complete before CUDA graph capture starts.
            cast(
                AFDControlPlane, self.connector.control_plane
            ).update_state_from_dp_metadata(
                _make_dp_metadata_payload(
                    dp_metadata_list,
                    is_graph_capturing=is_attn_graph_capturing,
                ),
            )
            with torch.cuda.graph(cudagraph, pool=self._graph_memory_pool):
                output = self._ffn_forward(
                    dp_metadata_list=dp_metadata_list,
                    is_graph_capturing=is_attn_graph_capturing,
                    update_connector_state=False,
                )
            self._cuda_graphs[graph_key] = {
                "graph": cudagraph,
                "input_hidden_states": output,
                "output": output,
            }
        else:
            self._ffn_forward(
                dp_metadata_list=dp_metadata_list,
                is_graph_capturing=is_attn_graph_capturing,
            )

    def capture_model(
        self,
        dp_metadata_list: dict[int, DPMetadata | AFDDPMetadata] | None = None,
        is_warmup: bool = False,
        is_attn_graph_capturing: bool = True,
    ) -> int:
        if not self.use_cuda_graph:
            return 0
        if dp_metadata_list is None:
            raise RuntimeError("GPUFFNModelRunner.capture_model requires metadata")

        start_free_gpu_memory = torch.cuda.mem_get_info()[0]
        if self._graph_memory_pool is None:
            self._graph_memory_pool = torch.cuda.graph_pool_handle()

        with graph_capture(device=self.device):
            if is_warmup:
                cast(
                    AFDControlPlane, self.connector.control_plane
                ).update_state_from_dp_metadata(
                    _make_dp_metadata_payload(
                        dp_metadata_list,
                        is_graph_capturing=False,
                        is_warmup=True,
                    ),
                )
                self._ffn_forward(
                    dp_metadata_list=dp_metadata_list,
                    is_graph_capturing=False,
                    is_warmup=True,
                    update_connector_state=False,
                )
            else:
                self._dummy_run(
                    cudagraph_runtime_mode=CUDAGraphMode.FULL,
                    dp_metadata_list=dp_metadata_list,
                    is_attn_graph_capturing=is_attn_graph_capturing,
                )

        end_free_gpu_memory = torch.cuda.mem_get_info()[0]
        cuda_graph_size = start_free_gpu_memory - end_free_gpu_memory
        return int(cuda_graph_size)

    def sample_tokens(self, grammar_output: Any = None) -> Any:
        raise RuntimeError("FFN runners do not sample tokens")

    def add_lora(self, lora_request: Any) -> bool:
        return False

    def remove_lora(self, lora_id: int) -> bool:
        return False

    def pin_lora(self, lora_id: int) -> bool:
        return False

    def list_loras(self) -> set[int]:
        return set()

    @property
    def lora_config(self) -> None:
        return None

    @property
    def is_pooling_model(self) -> bool:
        return False

    def get_supported_tasks(self) -> tuple[Any, ...]:
        return ()

    # Patch reason: the FFN runner owns GPUModelRunner-equivalent CUDA state
    # without inheriting GPUModelRunner's shutdown implementation.
    # Patch functionality: mirror the pinned native GPU resource cleanup (the
    # portable subset; the FFN runner owns no KV caches or attention groups)
    # and then close AFD-owned profiler and connector resources.
    # Signature: matches GPUModelRunner.shutdown; no added parameters.
    # Upstream: vLLM fc69555920, vllm/v1/worker/gpu/model_runner.py
    # Commit: fc6955592016cc3ab267446c9613936ef35e7823
    def shutdown(self) -> None:
        # ### PATCH START: release native-equivalent and AFD-owned GPU state.
        try:
            stop_afd_gpu_profiler(self.prof)
        finally:
            try:
                self._reset_cuda_graphs()
                self._graph_memory_pool = None
                self.vllm_config.compilation_config.static_forward_context.clear()
                self.model = None
                _ROPE_DICT.clear()
                reset_workspace_manager()
            finally:
                self.connector.close()
        # ### PATCH END: release native-equivalent and AFD-owned GPU state.


def _resolve_world_ranks() -> tuple[int, int]:
    group = get_world_group()
    return int(group.rank), int(group.local_rank)


@contextmanager
def _ffn_forward_context(vllm_config: VllmConfig):
    with set_forward_context(attn_metadata=None, vllm_config=vllm_config):
        yield get_forward_context()


def _make_dp_metadata_payload(
    dp_metadata_list: dict[int, DPMetadata | AFDDPMetadata],
    *,
    is_graph_capturing: bool = False,
    is_warmup: bool = False,
    is_graph_replaying: bool = False,
) -> AFDControlPayload:
    return AFDControlPayload(
        dp_metadata_list=dp_metadata_list,
        is_graph_capturing=is_graph_capturing,
        is_warmup=is_warmup,
        is_graph_replaying=is_graph_replaying,
    )


__all__ = ["GPUFFNModelRunner"]
