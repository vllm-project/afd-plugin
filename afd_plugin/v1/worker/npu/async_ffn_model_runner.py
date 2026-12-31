# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""MRV2 Async CAM FFN runtime, composed from the model loader and connector."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Literal, cast

import torch
from vllm.logger import init_logger

from afd_plugin.compat.npu.profiler import (
    create_afd_npu_profiler,
    step_afd_npu_profiler,
    stop_afd_npu_profiler,
)
from afd_plugin.config import parse_afd_config
from afd_plugin.connectors.metadata import AFDA2FTransferPayload
from afd_plugin.connectors.npu.async_cam import CAMAsyncAFDConnector
from afd_plugin.connectors.npu.async_cam_runtime.async_cam_startup import (
    FFNGraphPlan,
)
from afd_plugin.v1.worker.npu.ffn_compute_backend import (
    FFNComputeBackend,
    FFNModel,
    create_ffn_compute_backend,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.tasks import SupportedTask
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec

    from afd_plugin.connectors.npu.async_cam_runtime.cam_v2_a5_pd_session import (
        CamV2A5PDSession,
    )
    from afd_plugin.v1.worker.npu.recovery import AFDRecoveryState


logger = init_logger(__name__)


def _loader_tensor_to_cpu(tensor: torch.Tensor) -> torch.Tensor:
    # Post-load MXFP4 transposes axes 1/2 on both NZ weights and E8M0
    # scales. Copy the contiguous layout, then restore logical axes on CPU.
    if tensor.ndim in (3, 4) and not tensor.is_contiguous():
        packed = tensor.transpose(1, 2)
        if packed.is_contiguous():
            return packed.cpu().transpose(1, 2)
    return tensor.cpu()


class AsyncNPUFFNModelRunner:
    """Run Async FFN after Worker or standalone harness deployment admission."""

    afd_expected_role = "ffn"
    # Class-level defaults keep object.__new__ harnesses (and any path that
    # skips __init__) safe to inspect before a backend exists.
    _compute_backend: FFNComputeBackend | None = None
    _startup_error: Exception | None = None
    effective_mode: Literal["eager", "full"] = "eager"
    afd_recovery: AFDRecoveryState | None = None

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
        self._compute_backend: FFNComputeBackend | None = None
        self._startup_error: Exception | None = None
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

    def rebind_afd_session(self) -> None:
        """Re-arm only after retirement; never mask a failed launch."""
        if self._is_shutdown or self._failure is not None:
            raise RuntimeError("AFD recovery requires a live runner")
        if self.effective_mode == "full":
            if (
                not self._graph_closed
                or self._graph_failure is not None
                or self._graph_pending
            ):
                raise RuntimeError("Previous FFN graph was not retired")
            self._graph_closed = self._service_announced = False
            self._graph_capture_count = self._graph_replay_count = 0
        self.session = self.connector.ffn_session()
        # Same slot: retain the model and executor. The native Pull backend
        # binds the replacement window and group; Push uses the live session.
        self._require_built_backend().start(self.connector)
        self._first_step = True
        self._graph_receiver_exited = False
        if self.effective_mode == "full":
            self._start_graph()

    def release_afd_graph(self) -> None:
        if self._graph_pending or self._graph_closed or self._graph is None:
            raise RuntimeError("No drained FFN graph to retire")
        self._close_graph()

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
        load_config = self.vllm_config.load_config
        loader = get_model_loader(load_config)
        if self.afd_config.ep_rank_offset is not None:
            from vllm.model_executor.model_loader import DefaultModelLoader

            from afd_plugin.model_executor.models.npu.deepseek_v4_cam_shard import (
                CAMShardModelLoader,
            )

            if type(loader) is not DefaultModelLoader:
                raise ValueError("FFN ep_rank_offset requires the default model loader")
            topology = self.connector.topology
            loader = CAMShardModelLoader(
                load_config, topology.role_rank, topology.expert_per_rank
            )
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
        # The FFN compute backend is NOT built here: a MegaFFN build failure
        # must reach Attention through the FFNGraphPlan negotiation instead of
        # aborting this worker before the plan exists (which would leave the
        # A side waiting until rendezvous timeout). The build runs inside the
        # startup-negotiation try of initialize_afd_connector(), still before
        # the formal connector initialization.

    def _initialize_compute_backend(self) -> None:
        """Build the selected backend outside the vLLM serve startup flow.

        vLLM serve never calls this: its build runs inside the startup-
        negotiation try of initialize_afd_connector(), so a MegaFFN failure
        reaches Attention as the negotiated FFNGraphPlan executor error
        instead of dying here before the plan exists. Harnesses and the FaaS
        attach path call this explicitly, before any CAM startup, and keep
        the built service for diagnostics when it fails.
        """
        if self.afd_config.ffn_compute_backend == "native":
            return
        assert self.model is not None
        self.layer_ids = self._merged_layer_ids()
        self._compute_backend = create_ffn_compute_backend(
            self.afd_config, self.device, self.requested_mode
        )
        self._compute_backend.build(
            self.model, self.draft_model, self.connector, self.layer_ids
        )

    def _merged_layer_ids(self) -> tuple[int, ...]:
        """Merge Target and Draft remote MoE layer IDs, rejecting overlap."""
        assert self.model is not None
        models = (self.model,) + (
            (self.draft_model,) if self.draft_model is not None else ()
        )
        layer_ids = [
            index for model in models for index in model.get_experts_layer_indices()
        ]
        if len(layer_ids) != len(set(layer_ids)):
            raise ValueError("Target and draft remote MoE layer IDs overlap")
        return tuple(sorted(layer_ids))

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
        quantization = None
        try:
            self.layer_ids = self._merged_layer_ids()
            if self._compute_backend is None:
                # Both backends are built inside this try: a failure becomes
                # the negotiated executor error that every rank, including
                # Attention, fails fast on instead of hanging in rendezvous.
                self._compute_backend = create_ffn_compute_backend(
                    self.afd_config, self.device, self.requested_mode
                )
            signature = self._compute_backend.build(
                self.model, self.draft_model, self.connector, self.layer_ids
            )
            if self.afd_recovery is not None:
                quantization = self._compute_backend.bind_recovery(
                    self.afd_recovery.check_running
                )
            if (
                self._compute_backend.requires_service_start
                and self.device.type == "npu"
            ):
                # The PD service owns a packed copy of every routed weight.
                # Keep the loader model accessible without holding a second
                # model on the NPU during dual-window capture.
                before = torch.npu.memory_allocated(self.device)
                model = self.get_model()
                offload = getattr(model, "offload_loader_to_cpu", None)
                if offload is not None:
                    # CAM-routed models own their parameters inside the
                    # native owner; torch recursion cannot see them.
                    offload(_loader_tensor_to_cpu)
                elif hasattr(model, "_apply"):
                    model._apply(_loader_tensor_to_cpu)
                else:
                    raise TypeError(
                        "MegaFFN PD loader model supports neither "
                        "offload_loader_to_cpu nor nn.Module._apply"
                    )
                torch.npu.empty_cache()
                logger.info(
                    "MegaFFN PD loader model moved to CPU, freed %d NPU bytes",
                    before - torch.npu.memory_allocated(self.device),
                )
        except Exception as exc:
            executor_error = str(exc) or type(exc).__name__
            self._startup_error = exc
        self.connector.graph_startup.plan = FFNGraphPlan(
            requested=self.requested_mode,
            executor_error=executor_error,
            signature=signature,
            layer_ids=self.layer_ids,
            quantization=quantization,
            requires_service_start=(
                self._compute_backend is not None
                and self._compute_backend.requires_service_start
            ),
        )
        try:
            self.connector.init_afd_connector()
            # signature is set only by a completed build; a failed backend is
            # retained for diagnostics but never started or executed.
            if (
                self._compute_backend is not None
                and self._compute_backend.signature is not None
            ):
                self._compute_backend.start(self.connector)
            # resolve_ffn_mode() already rejected anything outside the literal.
            self.effective_mode = cast(
                Literal["eager", "full"], self.connector.graph_startup.mode
            )
            if self.effective_mode == "full":
                self._start_graph()
        except Exception as exc:
            self._failure = exc
            try:
                self.connector.graph_startup.fail(exc)
            except Exception as publication_error:
                exc.add_note(
                    "AFD startup failure publication also failed: "
                    f"{publication_error!r}"
                )
            raise
        logger.info(
            "Async FFN requested=%s mode=%s",
            self.requested_mode,
            self.effective_mode,
        )

    def _start_graph(self) -> None:
        chunks = self.connector.graph_startup_chunks() * (
            self.connector.attn_size // self.connector.tp_size
        )
        for _ in range(chunks):
            self._ffn_forward_connector_driven(single=True)
        done = torch.npu.Event()
        done.record()
        self.connector.wait_graph_device(done, self.connector.graph_startup.deadline)
        self.connector.graph_startup.phase("warmup")
        stream = torch.npu.Stream(device=self.device)
        stream.wait_stream(torch.npu.current_stream(self.device))
        self._initialize_graph(stream)
        self._capture_graph()
        self.connector.graph_startup.phase("captured")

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
        self._require_built_backend()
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
                    if self.afd_recovery is not None:
                        # Linearize each admission with stop_submitting; do not
                        # hold the session lock during replay or device waits.
                        with self.afd_recovery.session.submission() as admitted:
                            if not admitted:
                                break
                            self._graph.replay()
                    else:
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
            # Drain the admitted prefix even when cancellation shortened it.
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

    def _require_built_backend(self) -> FFNComputeBackend:
        """Return the built backend or explain why none was built."""
        if self._compute_backend is not None and self._compute_backend.signature:
            return self._compute_backend
        if self._startup_error is not None:
            raise RuntimeError(
                f"FFN compute backend was not built: {self._startup_error}"
            ) from self._startup_error
        raise RuntimeError("FFN compute backend was not built")

    @torch.inference_mode()
    def execute_connector_driven_step(self, shutdown_requested: bool = False) -> bool:
        step_afd_npu_profiler(self.prof)
        if self._compute_backend is not None and self._compute_backend.service_stopped:
            return False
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
            if self._require_built_backend().service_stopped:
                return False
            self.session.after_step()
            return True
        # Publish only after successful enqueue, never wait for the first
        # completion: DR may depend on an A still waiting for service.
        self._submit_graph(len(self.layer_ids))
        if not self._service_announced:
            if self.afd_recovery is not None:
                if self.afd_recovery.stopped:
                    return self._complete_graph()
                if not self._graph_replay_count:
                    raise RuntimeError("FFN graph did not enqueue a receiver")
            self.connector.graph_startup.service_ready()
            self._service_announced = True
        return self._complete_graph()

    def drain(self) -> None:
        self.session.drain(self._run_one_transaction)
        # PD keeps submitting finite epochs until every source has completed
        # CombineRecv and published quiet. No submit is in flight at this point.
        if (
            self._compute_backend is not None
            and self._compute_backend.requires_service_start
        ):
            self._compute_backend.stop()

    def _run_one_transaction(self) -> None:
        if self._graph is not None:
            self._submit_graph(1)
            self._complete_graph()
        else:
            self._ffn_forward_connector_driven(single=True)
            if self.needs_eager_fence:
                torch.npu.synchronize()
            self.session.after_step()

    def _ffn_forward_connector_driven(
        self,
        *,
        single: bool = False,
    ) -> torch.Tensor | None:
        return self._require_built_backend().execute_step(single=single)

    def _run_ffn_transaction(
        self, *, retained_tensors: list[torch.Tensor] | None = None
    ) -> torch.Tensor | None:
        transaction = self._require_built_backend().execute_transaction(
            retained_tensors=retained_tensors,
            on_payload=(
                None if retained_tensors is None else self._retain_capture_payload
            ),
            on_output=(
                None if retained_tensors is None else self._retain_capture_output
            ),
        )
        if retained_tensors is not None:
            # A partial capture may already reference the received device buffers.
            self._graph_payload = transaction.payload
            self._graph_output = transaction.output
        return transaction.output

    def _retain_capture_payload(self, payload: AFDA2FTransferPayload) -> None:
        """Own the received payload before compute during a partial capture."""
        self._graph_payload = payload

    def _retain_capture_output(self, output: torch.Tensor) -> None:
        """Own the compute result before Combine-Send during a partial capture."""
        self._graph_output = output

    @property
    def needs_eager_fence(self) -> bool:
        """Whether the eager loop must fence the device after each step.

        Defaults to fencing when no backend is built yet: the fence is the
        safe completion contract, and only a built backend that synchronizes
        its own steps (MegaFFN persistent service) waives it.
        """
        return self.effective_mode == "eager" and (
            self._compute_backend is None
            or not self._compute_backend.signature
            or self._compute_backend.needs_eager_fence
        )

    @property
    def requires_ordered_shutdown(self) -> bool:
        """Whether shutdown must stop the backend before closing the connector."""
        return (
            self.effective_mode == "full"
            or self.session.requires_drain
            or (
                self._compute_backend is not None
                and self._compute_backend.requires_ordered_shutdown
            )
        )

    @property
    def compute_backend(self) -> FFNComputeBackend | None:
        """Read-only diagnostic seam into the selected FFN compute backend."""
        return self._compute_backend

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

    def request_shutdown(self) -> None:
        backend = self._compute_backend
        if backend is None:
            return
        if backend.requires_service_start and getattr(
            self.session, "persistent_pd", False
        ):
            # The persistent PD receiver blocks inside the documented
            # one-epoch Submit until traffic or Stop arrives; it cannot
            # recheck quiet between transactions. Publish the wakeup from
            # this thread once sources can no longer admit new work — an
            # early Stop would reject tail traffic A still dispatches. A
            # peer failure also ends admissions (attention fails fast on
            # the shared startup error), while a timeout means this rank
            # cannot prove the quiet: leave Stop unpublished and let the
            # verified-stop path below retain the resources instead of
            # fabricating a drained exit. The probe belongs to the CAM V2 PD
            # session, the only one that negotiates persistent_pd.
            pd_session = cast("CamV2A5PDSession", self.session)
            quiet = pd_session.wait_for_source_quiet()
            if quiet != "timeout":
                backend.request_service_stop()
            return
        backend.request_service_stop()

    def shutdown(self) -> None:
        if self._is_shutdown:
            return
        backend_failure = (
            self._compute_backend.failure if self._compute_backend is not None else None
        )
        failure = self._failure if self._failure is not None else backend_failure
        failed_service_start = (
            self._compute_backend is not None
            and self._compute_backend.startup_failed
            and failure is self._compute_backend.failure
        )
        if failure is not None and not failed_service_start:
            raise RuntimeError("Failed graph startup retains resources") from failure
        # A failed backend start never reaches receiver-thread startup. It still
        # requires verified final Stop before releasing its communication lease.
        if (
            self.requires_ordered_shutdown
            and not self._graph_receiver_exited
            and not failed_service_start
        ):
            raise RuntimeError("Receiver has not exited; retain resources")
        from vllm.v1.worker.gpu.shutdown import free_before_shutdown

        if self._graph is not None:
            self.session.validate_shutdown()
            self._close_graph()
        if self._compute_backend is not None:
            self._compute_backend.stop()
        stop_afd_npu_profiler(self.prof)
        self.connector.close()
        self._compute_backend = None
        free_before_shutdown(self.vllm_config)
        self.model = None
        self.draft_model = None
        self._is_shutdown = True
