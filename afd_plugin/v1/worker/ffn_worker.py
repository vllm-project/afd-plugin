# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""FFN-side worker for AFD GPU execution."""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING

import torch
from vllm.config import VllmConfig
from vllm.v1.worker.gpu_worker import Worker
from vllm.v1.worker.worker_base import CompilationTimes

from afd_plugin.config import AFDConfig, parse_afd_config
from afd_plugin.connectors import AFDConnectorFactory, AFDRoutedExpertsConnector
from afd_plugin.model_executor.models.model_utils import get_afd_model_config
from afd_plugin.v1.worker.ffn_model_runner import GPUFFNModelRunner
from afd_plugin.validation import (
    assert_compatible_afd_stack,
    validate_gpu_model_runner_v2_config,
)

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

logger = logging.getLogger(__name__)
FFN_LOOP_JOIN_TIMEOUT_S = 5


def _uses_routed_experts_connector(afd_config: AFDConfig) -> bool:
    connector_cls = AFDConnectorFactory.get_connector_class(afd_config.connector)
    return issubclass(connector_cls, AFDRoutedExpertsConnector)


class AFDFFNWorker(Worker):
    """FFN worker that owns the AFD daemon loop.

    The FFN side enters through native ``vllm serve`` after AFD configuration
    selects this worker. The native scheduler may still be present, but FFN
    work is driven by connector metadata.
    """

    afd_expected_role = "ffn"

    def __init__(
        self,
        vllm_config: VllmConfig,
        local_rank: int,
        rank: int,
        distributed_init_method: str,
        is_driver_worker: bool = False,
    ):
        super().__init__(
            vllm_config,
            local_rank,
            rank,
            distributed_init_method,
            is_driver_worker,
        )
        self._ffn_thread: threading.Thread | None = None
        self._ffn_shutdown_event: threading.Event | None = None
        self._ffn_loop_error: BaseException | None = None

    # Patch reason: native device initialization does not validate the AFD role
    # or select its model architecture before allocating GPU resources.
    # Patch functionality: validate and select the AFD model before delegating
    # native device, distributed, workspace and runner initialization.
    # Signature: matches vLLM fc69555920 Worker.init_device exactly: (self).
    # Upstream source: vllm/v1/worker/gpu_worker.py, Worker.init_device;
    # fc6955592016cc3ab267446c9613936ef35e7823.
    # Delegation exception: the large native device/distributed setup remains
    # in super().init_device(); this override contains only AFD preflight.
    # Removal plan: remove when native worker startup supports AFD preflight.
    def init_device(self):
        """Initialize the native GPU worker with the connector-driven runner."""

        # ### PATCH START: validate and select the AFD model.
        afd_config = assert_compatible_afd_stack(
            self.vllm_config,
            caller="AFDFFNWorker.init_device",
            expected_role="ffn",
        )
        self.afd_cudagraph_policy = validate_gpu_model_runner_v2_config(
            self.vllm_config,
            expected_role="ffn",
            device_type=self.device_config.device_type,
        )
        afd_model_config = get_afd_model_config(
            self.vllm_config.model_config,
            device_type="cuda",
            routed_experts_connector=_uses_routed_experts_connector(afd_config),
        )
        self.vllm_config.model_config = afd_model_config
        self.model_config = afd_model_config
        # ### PATCH END: validate and select the AFD model.

        super().init_device()
        torch.accelerator.empty_cache()

    # Upstream source: vllm/v1/worker/gpu_worker.py, Worker._make_model_runner;
    # fc6955592016cc3ab267446c9613936ef35e7823.
    # Select the connector-driven runner before native model loading. The
    # native factory returns the native V2 runner, while AFD returns a
    # connector-driven runner.
    def _make_model_runner(self) -> GPUModelRunner:
        """Construct the connector-driven runner via the native factory hook."""
        afd_config = parse_afd_config(self.vllm_config, expected_role="ffn")
        if _uses_routed_experts_connector(afd_config):
            from afd_plugin.v1.worker.ffn_routed_experts_model_runner import (
                GPUFFNRoutedExpertsModelRunner,
            )

            return GPUFFNRoutedExpertsModelRunner(
                self.vllm_config,
                self.device,
                afd_cudagraph_policy=self.afd_cudagraph_policy,
            )  # type: ignore[return-value]
        return GPUFFNModelRunner(
            self.vllm_config,
            self.device,
            afd_cudagraph_policy=self.afd_cudagraph_policy,
        )  # type: ignore[return-value]

    # Upstream: vllm/v1/worker/gpu_worker.py, Worker.initialize_from_config
    # at fc6955592016cc3ab267446c9613936ef35e7823. The FFN has no KV cache.
    # Use the same guarded connector handshake as the daemon startup RPC.
    def initialize_from_config(self, kv_cache_config: KVCacheConfig) -> None:
        """Skip KV cache allocation and start the FFN connector loop."""

        self.cache_config.num_gpu_blocks = kv_cache_config.num_blocks
        # ### PATCH START: initialize only the connector-driven FFN loop.
        self.model_runner.initialize_kv_cache(kv_cache_config)
        self.start_ffn_server_loop()
        # ### PATCH END: initialize only the connector-driven FFN loop.

    def compile_or_warm_up_model(self) -> CompilationTimes:
        """FFN workers perform no warmup/capture; model execution is driven
        entirely by connector metadata.
        """

        return CompilationTimes(language_model=0.0, encoder=0.0)

    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | None:
        """Fail fast if the default scheduler tries to execute FFN work."""

        raise RuntimeError(
            "AFD FFN workers are connector-driven; scheduler-driven "
            "execute_model() is not supported.",
        )

    # Upstream: vllm/v1/worker/gpu_worker.py, Worker.probe_forward;
    # fc6955592016cc3ab267446c9613936ef35e7823.
    # Patch reason: an independent dummy forward would consume the next
    # Attention payload out of order. FFN owns no native KV transfer.
    # Patch functionality: report receiver liveness and its original failure
    # through the native health probe's error-string contract.
    # Signature: matches Worker.probe_forward exactly.
    # Removal plan: retire when native probes can coordinate both AFD roles.
    def probe_forward(self) -> str | None:
        # ### PATCH START: probe the FFN receiver without injecting work.
        if self._ffn_loop_error is not None:
            return repr(self._ffn_loop_error)
        thread = self._ffn_thread
        stop = self._ffn_shutdown_event
        if thread is None or not thread.is_alive() or stop is None or stop.is_set():
            return "AFD FFN worker loop is not running"
        return None
        # ### PATCH END: probe the FFN receiver without injecting work.

    def start_ffn_server_loop(self) -> None:
        if self._ffn_thread is not None and self._ffn_thread.is_alive():
            self.raise_ffn_loop_error_if_any()
            return

        self.raise_ffn_loop_error_if_any()
        connector = self.model_runner.connector
        if not connector.is_initialized:
            self.model_runner.initialize_afd_connector()

        self._ffn_shutdown_event = threading.Event()
        self._ffn_loop_error = None

        def ffn_worker_loop() -> None:
            try:
                self._run_ffn_server_loop()
            except Exception as exc:
                self._ffn_loop_error = exc
                logger.exception("AFD FFN worker loop failed")

        self._ffn_thread = threading.Thread(
            target=ffn_worker_loop,
            name="afd-ffn-worker-loop",
            daemon=True,
        )
        self._ffn_thread.start()

    def _run_ffn_server_loop(self) -> None:
        """Drive connector steps until the shutdown event stops the loop.

        Each iteration delegates one receive-and-execute step to the runner's
        ``execute_connector_driven_step``. The loop ends when the event is set
        between steps, or when ``stop_ffn_server_loop`` set the event and then
        closed the control plane, which ends a receive blocked while idle.
        """
        event = self._ffn_shutdown_event
        if event is None:
            return

        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)

        while not event.is_set():
            if not self.model_runner.execute_connector_driven_step(
                cancel_requested=event.is_set
            ):
                break

    def raise_ffn_loop_error_if_any(self) -> None:
        error = self._ffn_loop_error
        if error is not None:
            # EngineCore and Worker can both stop the loop; retain its failure.
            raise RuntimeError("AFD FFN worker loop failed") from error

    def stop_ffn_server_loop(self) -> None:
        event = self._ffn_shutdown_event
        if event is not None:
            event.set()
            # EngineCore can stop the receiver before Worker.shutdown.
            control_plane = self.model_runner.connector.control_plane
            if control_plane is not None:
                control_plane.close()
        thread = self._ffn_thread
        if thread is not None:
            thread.join(timeout=FFN_LOOP_JOIN_TIMEOUT_S)
            if thread.is_alive():
                raise RuntimeError("AFD FFN worker loop did not stop before shutdown")
        self._ffn_thread = None
        self._ffn_shutdown_event = None
        self.raise_ffn_loop_error_if_any()

    # Upstream source: vLLM fc69555920, vllm/v1/worker/gpu_worker.py,
    # Worker.shutdown; fc6955592016cc3ab267446c9613936ef35e7823.
    # Patch reason: the native worker does not own AFD's metadata receiver.
    # Patch functionality: stop that receiver before releasing native resources,
    # including when the joined loop reports an earlier failure.
    # Signature: matches Worker.shutdown exactly: (self) -> None.
    # Delegation exception: native cleanup stays in super().shutdown().
    # Removal plan: remove when the native worker owns the AFD receiver lifecycle.
    def shutdown(self) -> None:
        # ### PATCH START: release native state only after the receiver exits.
        try:
            self.stop_ffn_server_loop()
        finally:
            if self._ffn_thread is None:
                super().shutdown()
        # ### PATCH END: release native state only after the receiver exits.


__all__ = ["AFDFFNWorker"]
