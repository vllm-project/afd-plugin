# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""MRV2 Async CAM FFN runtime, composed from the model loader and connector."""

from __future__ import annotations

import time
from dataclasses import replace
from typing import TYPE_CHECKING, Literal, Protocol, cast

import torch
from vllm.logger import init_logger
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

from afd_plugin.compat.npu.profiler import (
    create_afd_npu_profiler,
    step_afd_npu_profiler,
    stop_afd_npu_profiler,
)
from afd_plugin.config import parse_afd_config
from afd_plugin.connectors.metadata import AFDA2FTransferPayload
from afd_plugin.connectors.npu.async_cam import (
    AFDAsyncTransferState,
    CAMAsyncAFDConnector,
)
from afd_plugin.connectors.npu.async_cam_runtime.async_cam_layered import (
    AsyncCAMLayeredExecutor,
)
from afd_plugin.connectors.npu.async_cam_runtime.async_cam_mega import (
    AsyncCAMMegaExecutor,
)
from afd_plugin.connectors.npu.async_cam_runtime.async_cam_startup import (
    GRAPH_STARTUP_TIMEOUT_SECONDS,
    POLL_SECONDS,
    FFNGraphPlan,
)
from afd_plugin.model_executor.ffn.npu.expert_weights import (
    QuantizedExpertWeights,
    expert_weight_signature,
)
from afd_plugin.validation import cam_receive_capacity

if TYPE_CHECKING:
    from blockrt.models.mega_ffn.cam_service import CamServiceConfig
    from blockrt.models.mega_ffn.ffn_runtime import MegaFfnRunner
    from vllm.config import VllmConfig
    from vllm.tasks import SupportedTask
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec


logger = init_logger(__name__)


class FFNModel(Protocol):
    def get_experts_layer_indices(self) -> tuple[int, ...]: ...
    def get_mxfp_expert_layers(self) -> dict[int, torch.nn.Module]: ...
    def get_quantized_expert_weights(
        self,
    ) -> tuple[list[QuantizedExpertWeights], str]: ...


class AsyncNPUFFNModelRunner:
    """Run Async FFN after Worker or standalone harness deployment admission."""

    afd_expected_role = "ffn"
    _service_runner: MegaFfnRunner | None = None

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        connector: CAMAsyncAFDConnector,
    ) -> None:
        self.vllm_config, self.device, self.connector = vllm_config, device, connector
        self.model_config = vllm_config.model_config
        self.afd_config = parse_afd_config(vllm_config, expected_role="ffn")
        self.model: FFNModel | None = None
        self.draft_model: FFNModel | None = None
        self.model_memory_usage = 0
        self.layer_ids: tuple[int, ...] = ()
        self._layered_executor: AsyncCAMLayeredExecutor | None = None
        self._mega_executor: AsyncCAMMegaExecutor | None = None
        self.session = self.connector.ffn_session()
        self._first_step = True
        self.requested_mode: Literal["eager", "full"] = (
            "eager" if self.model_config.enforce_eager else "full"
        )
        self.effective_mode = "eager"
        self._graph: torch.npu.NPUGraph | None = None
        self._graph_capture_count = self._graph_replay_count = 0
        self._graph_pending = self._graph_closed = False
        self._graph_receiver_exited = False
        self._graph_failure: Exception | None = None
        self._service_announced = self._is_shutdown = False
        self._failure: Exception | None = None
        self.prof = create_afd_npu_profiler("ffn")

    def attach_model(self, model: FFNModel, *, parameter_bytes: int) -> None:
        """Borrow an independently loaded model without constructing a Worker."""
        if self.model is not None or self.connector.is_initialized:
            raise RuntimeError("Async FFN model must be attached before CAM startup")
        if parameter_bytes < 0:
            raise ValueError("model parameter size must be nonnegative")
        self.model = model
        self.model_memory_usage = parameter_bytes

    def build_megaffn_service(
        self,
        owner,
        config: CamServiceConfig,
        group_name: str,
        *,
        operator_library=None,
    ) -> None:
        """Bind loaded experts and a communication-team-owned service graph.

        A test harness may provide local communication windows. This method
        neither creates nor interprets communication Context/Active contents.
        """
        if self.afd_config.ffn_compute_backend != "mega_ffn":
            raise ValueError("Select ffn_compute_backend=mega_ffn before building a service")
        from blockrt.models.mega_ffn.ffn_args import MegaFfnArgs
        from blockrt.models.mega_ffn.ffn_runtime import MegaFfnRunner
        from blockrt.models.mega_ffn.weight_loader import build_service_weights

        if (
            self.model is None
            or self.connector.is_initialized
            or self._service_runner is not None
        ):
            raise RuntimeError(
                "Build one MegaFFN service after model load and before CAM startup"
            )
        if self.requested_mode != "eager":
            raise ValueError("MegaFFN service requires eager AFD")
        if self.session.requires_drain:
            raise ValueError(
                "MegaFFN service needs a CAM Pull retirement binding before use"
            )
        layers = self._get_mxfp_expert_layers()
        if tuple(sorted(layers)) != config.layer_ids:
            raise ValueError("MegaFFN layer directory differs from loaded model layers")
        matrices = {}
        scales = {}
        limits = set()
        for layer in config.layer_ids:
            experts = layers[layer].experts
            routed, moe = experts.routed_experts, experts.moe_config
            if (
                routed.dynamic_eplb
                or experts._shared_experts is not None
                or routed.activation.value != "silu"
                or moe.swiglu_alpha not in (None, 1)
                or moe.swiglu_beta not in (None, 0)
                or moe.activation_situ_beta is not None
                or moe.activation_situ_linear_beta is not None
            ):
                raise ValueError(
                    "MegaFFN service requires static routed-only SwiGLU experts"
                )
            if routed.w13_weight.device != self.device:
                raise ValueError(
                    "Loaded experts and MegaFFN worker must share one device"
                )
            limits.add(0.0 if moe.swiglu_limit is None else moe.swiglu_limit)
            matrices[layer] = (routed.w13_weight, routed.w2_weight)
            if getattr(routed.w13_weight, "dtype", None) in (torch.int8, torch.uint8):
                scales[layer] = (routed.w13_weight_scale, routed.w2_weight_scale)
        if len(limits) != 1:
            raise ValueError("MegaFFN Target/Draft layers require one shared swiglu_limit")
        config = replace(config, swiglu_limit=limits.pop())
        w13, w2 = next(iter(matrices.values()))
        args = MegaFfnArgs(
            hidden_size=(routed.hidden_size if scales else w13.shape[1]),
            moe_intermediate_size=(routed.intermediate_size_per_partition if scales else w2.shape[1]),
            n_routed_experts=config.local_experts,
            num_experts_per_tok=owner.cfg["num_topk"],
            routed_scaling_factor=1.0,
        )
        weights = build_service_weights(
            args, matrices, rank_idx=owner.cfg["recv_rank"],
            **({"scales": scales} if scales else {}),
        )
        args.n_routed_experts = config.groups
        service = MegaFfnRunner(args, device_id=self.device.index)
        self._service_runner = service
        try:
            service.build_graph(
                mode="service",
                persistent=True,
                owner=owner,
                weights=weights,
                config=config,
                group_name=group_name,
                operator_library=operator_library,
            )
        except Exception as exc:
            self._failure = exc
            raise

    def mark_receiver_exited(self) -> None:
        """Allow release only after the owner joined a successful receive loop."""
        self._check_graph_live()
        if self._graph_pending:
            raise RuntimeError(
                "Async FFN has pending work; retain resources until device completion"
            )
        self._graph_receiver_exited = True

    def load_model(self) -> None:
        # Import the loader only in the isolated, initialized NPU worker.
        from vllm.model_executor.model_loader import get_model_loader
        from vllm.utils.mem_utils import DeviceMemoryProfiler
        from vllm_ascend.ascend_forward_context import (
            set_mc2_mask,
            set_mc2_tokens_capacity,
        )

        if self.model is not None:
            raise RuntimeError("Async FFN weights are already loaded")
        # Native MoE constructs its dispatchers even when CAM supplies routed
        # inputs. MRV2 initializes these shared helpers before model creation;
        # preserve that constructor contract without an Attention runner.
        speculative_config = self.vllm_config.speculative_config
        decode_query_len = 1 + (
            speculative_config.num_speculative_tokens
            if speculative_config is not None
            else 0
        )
        set_mc2_tokens_capacity(
            self.vllm_config,
            self.vllm_config.scheduler_config.max_num_seqs,
            decode_query_len,
        )
        set_mc2_mask(self.vllm_config, self.device)
        loader = get_model_loader(self.vllm_config.load_config)
        with DeviceMemoryProfiler() as profiler:
            self.model = cast(
                FFNModel,
                loader.load_model(
                    vllm_config=self.vllm_config, model_config=self.model_config
                ),
            )
            if speculative_config is not None and speculative_config.method == "dspark":
                from vllm.model_executor.models.utils import get_draft_quant_config

                # F has no draft attention or embedding/head to share. Use the
                # native quantization/weight loader with its role-local model.
                draft_config = replace(self.vllm_config)
                draft_config.quant_config = get_draft_quant_config(self.vllm_config)
                self.draft_model = cast(
                    FFNModel,
                    loader.load_model(
                        vllm_config=draft_config,
                        model_config=speculative_config.draft_model_config,
                    ),
                )
        self.model_memory_usage = profiler.consumed_memory
        self._initialize_compute_backend()

    def _initialize_compute_backend(self) -> None:
        if self.afd_config.ffn_compute_backend == "native":
            return
        layers = self._get_mxfp_expert_layers()
        counts = {layer.experts.routed_experts.w13_weight.shape[0]
                  for layer in layers.values()}
        if len(counts) != 1:
            raise ValueError("MegaFFN requires equal local expert counts across layers")
        owner, config, group_name = self.connector.prepare_megaffn_service(
            layer_ids=tuple(sorted(layers)), local_experts=counts.pop(), device=self.device
        )
        self.build_megaffn_service(owner, config, group_name)

    def get_model(self) -> torch.nn.Module:
        if self.model is None:
            raise RuntimeError("Async FFN model has not been loaded")
        return cast(torch.nn.Module, self.model)

    def initialize_afd_connector(self) -> None:
        if self._failure is not None:
            raise RuntimeError(
                "Async graph startup failed; retain resources"
            ) from self._failure
        if self.connector.is_initialized:
            return
        assert self.model is not None
        executor_error = signature = ""
        try:
            models = (self.model,) + (
                (self.draft_model,) if self.draft_model is not None else ()
            )
            layer_ids = [
                index for model in models for index in model.get_experts_layer_indices()
            ]
            if len(layer_ids) != len(set(layer_ids)):
                raise ValueError("Target and draft remote MoE layer IDs overlap")
            self.layer_ids = tuple(sorted(layer_ids))
            signature = self._initialize_ffn_executor()
        except Exception as exc:
            executor_error = str(exc) or type(exc).__name__
        self.connector.graph_startup.plan = FFNGraphPlan(
            requested=self.requested_mode,
            executor_error=executor_error,
            signature=signature,
            layer_ids=self.layer_ids,
        )
        try:
            self.connector.init_afd_connector()
            if self._mega_executor is not None:
                assert self.connector.comm_args is not None
                self._mega_executor.bind_communication(
                    self.connector.comm_args, self.connector.group_name
                )
            self.effective_mode = self.connector.graph_startup.mode
            if self._service_runner is not None:
                self._service_runner.start_persistent()
            if self.effective_mode == "full":
                chunks = self.connector.graph_startup_chunks() * (
                    self.connector.attn_size // self.connector.tp_size
                )
                for _ in range(chunks):
                    self._ffn_forward_connector_driven(single=True)
                done = torch.npu.Event()
                done.record()
                self._wait_graph_device(done)
                self.connector.graph_startup.phase("warmup")
                stream = torch.npu.Stream(device=self.device)
                stream.wait_stream(torch.npu.current_stream(self.device))
                self._initialize_graph(stream)
                self._capture_graph()
                self.connector.graph_startup.phase("captured")
        except Exception as exc:
            self._failure = exc
            self.connector.graph_startup.fail(exc)
            raise
        logger.info(
            "Async FFN requested=%s mode=%s",
            self.requested_mode,
            self.effective_mode,
        )

    def _wait_graph_device(self, event: torch.npu.Event) -> None:
        deadline = time.monotonic() + GRAPH_STARTUP_TIMEOUT_SECONDS
        while not event.query():
            self.connector.graph_startup.check_failure()
            if time.monotonic() >= deadline:
                raise TimeoutError("Async graph warmup timed out; retain resources")
            time.sleep(POLL_SECONDS)

    def _initialize_graph(self, stream: torch.npu.Stream) -> None:
        self._graph_stream = stream
        self._graph_pool = torch.npu.graph_pool_handle()
        self._graph_tensors: list[torch.Tensor] = []
        self._graph_payload: AFDA2FTransferPayload | None = None

    def _check_graph_live(self) -> None:
        if self._graph_failure is not None:
            raise RuntimeError(
                "Async FFN graph failed; retain resources"
            ) from self._graph_failure
        if self._graph_closed:
            raise RuntimeError("Async FFN graph is closed")

    @torch.inference_mode()
    def _capture_graph(self) -> None:
        self._check_graph_live()
        if self._graph is not None:
            raise RuntimeError("Async FFN may only capture once")
        assert self._layered_executor is not None or self._mega_executor is not None
        self._graph = torch.npu.NPUGraph()
        try:
            with torch.npu.graph(
                self._graph, pool=self._graph_pool, stream=self._graph_stream
            ):
                self._graph_output = self._run_ffn_transaction(
                    retained_tensors=self._graph_tensors
                )
            self._graph_capture_count = 1
        except Exception as exc:
            self._graph_failure = exc
            raise

    @torch.inference_mode()
    def _submit_graph(self, count: int = 1) -> None:
        self._check_graph_live()
        if (
            self._graph is None
            or self._graph_capture_count != 1
            or self._graph_pending
            or self._graph_receiver_exited
            or count < 1
        ):
            raise RuntimeError("Async FFN graph is not ready for replay")
        self._graph_pending = True  # A failed launch may already have queued work.
        try:
            with torch.npu.stream(self._graph_stream):
                for _ in range(count):
                    self._graph.replay()
                    self._graph_replay_count += 1
        except Exception as exc:
            self._graph_failure = exc
            raise

    def _complete_graph(self) -> bool:
        self._check_graph_live()
        if not self._graph_pending:
            raise RuntimeError("Async FFN has no pending replay")
        try:
            # One fence per bounded batch. The original DR cannot be cancelled;
            # a blocked batch retains its graph, model and communication buffers.
            torch.npu.synchronize()
            self.session.after_step()
        except Exception as exc:
            self._graph_failure = exc
            raise
        self._graph_pending = False
        return True

    def _close_graph(self) -> None:
        if self._graph_closed:
            return
        self._check_graph_live()
        if not self._graph_receiver_exited:
            raise RuntimeError(
                "Async graph resources require receiver exit and device completion"
            )
        assert self._graph is not None
        self._graph.reset()
        self._graph = None
        self._graph_tensors.clear()
        del self._graph_payload, self._graph_output
        del self._graph_pool, self._graph_stream
        self._graph_closed = True

    def _get_mxfp_expert_layers(self) -> dict[int, torch.nn.Module]:
        assert self.model is not None
        models = (self.model,) + (
            (self.draft_model,) if self.draft_model is not None else ()
        )
        layers = {}
        for model in models:
            exported = model.get_mxfp_expert_layers()
            if tuple(sorted(exported)) != tuple(
                sorted(model.get_experts_layer_indices())
            ):
                raise ValueError("MXFP weights do not cover the model MoE layer IDs")
            if layers.keys() & exported.keys():
                raise ValueError("MXFP target and draft have duplicate MoE layer IDs")
            layers.update(exported)
        return layers

    def _initialize_ffn_executor(self) -> str:
        assert self.model is not None
        if self._service_runner is not None:
            service = self._service_runner
            if service.model.config.layer_ids != self.layer_ids:
                raise ValueError(
                    "MegaFFN layer directory differs from loaded model layers"
                )
            weights = service.model.weights
            return (
                f"megaffn_service:{self.layer_ids}:{weights.hidden}:"
                f"{weights.intermediate}:{service.args.n_routed_experts}"
            )
        if self.afd_config.ffn_compute_backend == "mega_ffn":
            raise RuntimeError("MegaFFN service must be built before connector startup")
        if get_ascend_device_type() != AscendDeviceType.A3:
            raise ValueError("layered GMM requires Ascend 910C/A3")
        layers, reason = self.model.get_quantized_expert_weights()
        if not layers:
            raise ValueError(f"layered GMM target weights are unsupported: {reason}")
        if self.draft_model is not None:
            draft_layers, reason = self.draft_model.get_quantized_expert_weights()
            if not draft_layers:
                raise ValueError(f"layered GMM draft weights are unsupported: {reason}")
            layers = [*layers, *draft_layers]
        if tuple(sorted(layer.layer_idx for layer in layers)) != self.layer_ids:
            raise ValueError(
                "layered GMM weights do not cover the remote MoE layer IDs"
            )
        capacity = cam_receive_capacity()
        if self.connector.extra_info.ffn_mega_moe:
            self._mega_executor = AsyncCAMMegaExecutor(
                layers,
                topology=self.connector.topology,
                max_num_batched_tokens=self.connector.max_num_batched_tokens,
                topk=self.connector.topk,
                tp_size=self.connector.tp_size,
                capacity=capacity,
            )
            return "native_mc2:" + expert_weight_signature(layers, capacity)
        self._layered_executor = AsyncCAMLayeredExecutor(layers)
        logger.info(
            "Async CAM layered GMM quant=%s layers=%d mode=%s layer_mapping=%s "
            "swiglu_limit=%s ignored=%s",
            layers[0].quantization,
            len(layers),
            "per-channel" if layers[0].per_channel else "per-group",
            self._layered_executor.layer_id_to_slot is not None,
            layers[0].swiglu_limit,
            layers[0].quantization == "W8A8" and bool(layers[0].swiglu_limit),
        )
        return expert_weight_signature(layers, capacity)

    @torch.inference_mode()
    def execute_connector_driven_step(self, shutdown_requested: bool = False) -> bool:
        step_afd_npu_profiler(self.prof)
        if not self.session.keep_serving(shutdown_requested):
            return False
        if self._first_step:
            self.session.before_first_step()
            if self._graph is not None:
                self._graph_stream.wait_stream(torch.npu.current_stream(self.device))
            self._first_step = False
        if self._graph is None:
            # Eager and graph modes use the same selected compute implementation.
            self._ffn_forward_connector_driven()
            self.session.after_step()
            return True
        if not self._service_announced:
            self.connector.graph_startup.service_ready()
            self._service_announced = True
        # Match the reference's bounded submission count. Each DR still selects
        # ready work; this batch is not a request or model-forward boundary.
        self._submit_graph(len(self.layer_ids))
        return self._complete_graph()

    def drain(self) -> None:
        self.session.drain(self._run_one_transaction)

    def _run_one_transaction(self) -> None:
        if self._graph is not None:
            self._submit_graph(1)
            self._complete_graph()
        else:
            self._ffn_forward_connector_driven(single=True)
            if not self.uses_megaffn_service:
                torch.npu.synchronize()
            self.session.after_step()

    def _ffn_forward_connector_driven(
        self,
        *,
        single: bool = False,
    ) -> torch.Tensor | None:
        assert self.model is not None
        if self._service_runner is not None:
            return self._run_ffn_transaction()
        rank_ffn_output = None
        for _ in self.layer_ids[:1] if single else self.layer_ids:
            rank_ffn_output = self._run_ffn_transaction()
        return rank_ffn_output

    def _run_ffn_transaction(
        self, *, retained_tensors: list[torch.Tensor] | None = None
    ) -> torch.Tensor:
        if self._service_runner is not None:
            try:
                return self._service_runner.submit_service()
            except Exception as exc:
                self._failure = exc
                raise
        if self._mega_executor is not None:
            return self._mega_executor()
        assert self._layered_executor is not None
        payload = self.connector.recv_attn_output()
        if retained_tensors is not None:
            # A partial capture may already reference the received device buffers.
            self._graph_payload = payload
        states = cast(AFDAsyncTransferState, payload.context.states)
        assert states.token_nums_rankid_layeridx is not None
        assert states.group_list is not None
        assert states.dynamic_scales is not None
        output = self._layered_executor(
            payload.hidden_states,
            states.dynamic_scales,
            states.group_list,
            states.token_nums_rankid_layeridx,
            retained_tensors=retained_tensors,
        )
        if retained_tensors is not None:
            self._graph_output = output
        self.connector.send_ffn_output(output, payload.context)
        return output

    @property
    def uses_megaffn_service(self) -> bool:
        return self._service_runner is not None

    @property
    def receiver_exited(self) -> bool:
        return self._graph_receiver_exited

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        return {}

    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig) -> None:
        pass

    def profile_run(self) -> None:
        pass

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        return ()

    def update_max_model_len(self, max_model_len: int) -> None:
        self.model_config.max_model_len = max_model_len

    def shutdown(self) -> None:
        if self._is_shutdown:
            return
        if self._failure is not None:
            raise RuntimeError(
                "Failed graph startup retains resources"
            ) from self._failure
        if (
            self.session.requires_drain or self.uses_megaffn_service
        ) and not self._graph_receiver_exited:
            raise RuntimeError("Receiver has not exited; retain resources")
        from vllm.v1.worker.gpu.shutdown import free_before_shutdown

        if self._graph is not None:
            self.session.validate_shutdown()
            self._close_graph()
        if self._service_runner is not None:
            self._service_runner.stop_persistent()
        stop_afd_npu_profiler(self.prof)
        self.connector.close()
        self._service_runner = None
        self._mega_executor = None
        self._layered_executor = None
        free_before_shutdown(self.vllm_config)
        self.model = None
        self.draft_model = None
        self._is_shutdown = True
