# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Description: NPU FFN-side worker for AFD execution.
# Create: 2026-05-16
# Note: The selected connector determines which FFN model runner to construct.
# History: 2026-05-16 create
"""NPU FFN-side worker for AFD execution."""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.config import VllmConfig
from vllm.distributed.parallel_state import get_world_group
from vllm.platforms import current_platform
from vllm.v1.worker.worker_base import CompilationTimes
from vllm.v1.worker.workspace import init_workspace_manager
from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.cpu_binding import bind_cpus
from vllm_ascend.utils import (
    AscendDeviceType,
    get_ascend_device_type,
)
from vllm_ascend.worker.worker import NPUWorker

from afd_plugin.compat.npu import (
    apply_afd_ascend_patches_if_needed,
    fail_if_unsupported_npu_afd_features,
    fix_all2all_backend_for_afd,
    npu_afd_num_ubatches,
)
from afd_plugin.compat.npu.feature_validation import require_bf16_push_device
from afd_plugin.compat.npu.ops import ensure_afd_async_ops_available
from afd_plugin.config import AFD_ASYNC_CONNECTOR, MEGA_CONNECTOR, parse_afd_config
from afd_plugin.connectors import AFDConnectorFactory
from afd_plugin.connectors.npu.async_cam import CAMAsyncAFDConnector
from afd_plugin.model_executor.models.model_utils import (
    configure_afd_dspark,
    get_afd_model_config,
)
from afd_plugin.v1.worker.npu.async_ffn_model_runner import AsyncNPUFFNModelRunner
from afd_plugin.v1.worker.npu.async_mega_ffn_model_runner import MegaNPUFFNModelRunner
from afd_plugin.v1.worker.npu.ffn_model_runner import AFDNPUFFNModelRunner
from afd_plugin.validation import (
    NPU_FFN_WORKER_FQCN,
    assert_compatible_afd_stack,
    is_v2_lite_bf16,
    validate_npu_model_runner_v2_config,
)

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheLayerConfig
    from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput

    from afd_plugin.connectors.npu.camp2p import CAMP2pAFDConnector

logger = logging.getLogger(__name__)

FFN_SHUTDOWN_TIMEOUT_SECONDS = 5
# Pull receivers must wait for all Attention ranks to stop publishing.
ASYNC_FFN_DRAIN_TIMEOUT_SECONDS = 60


def create_npu_ffn_model_runner(
    vllm_config: VllmConfig, device: torch.device
) -> AFDNPUFFNModelRunner | AsyncNPUFFNModelRunner | MegaNPUFFNModelRunner:
    """Select the FFN owner after Worker deployment admission."""
    afd_config = parse_afd_config(vllm_config, expected_role="ffn")
    if afd_config.connector == AFD_ASYNC_CONNECTOR:
        connector = AFDConnectorFactory.create_connector(
            int(get_world_group().rank), int(device.index), vllm_config, afd_config
        )
        return AsyncNPUFFNModelRunner(
            vllm_config, device, cast(CAMAsyncAFDConnector, connector)
        )
    if afd_config.connector == MEGA_CONNECTOR:
        return MegaNPUFFNModelRunner(vllm_config, device)
    return AFDNPUFFNModelRunner(vllm_config, device)


class AFDNPUFFNWorker(NPUWorker):
    """FFN worker that owns a connector-driven NPU daemon loop."""

    afd_expected_role = "ffn"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        apply_afd_ascend_patches_if_needed()
        super().__init__(*args, **kwargs)
        self._ffn_thread: threading.Thread | None = None
        self._ffn_shutdown_event: threading.Event | None = None
        self._ffn_loop_error: BaseException | None = None
        self._cpu_binding_attempted = False

    def init_device(self) -> None:
        afd_config = assert_compatible_afd_stack(
            self.vllm_config,
            caller="AFDNPUFFNWorker.init_device",
            expected_role="ffn",
            expected_worker_qualname_override=NPU_FFN_WORKER_FQCN,
        )
        fix_all2all_backend_for_afd(self.vllm_config)
        validate_npu_model_runner_v2_config(
            self.vllm_config,
            expected_role="ffn",
            device_type="npu",
        )

        fail_if_unsupported_npu_afd_features(self.vllm_config, afd_config=afd_config)
        self.model_config = self.vllm_config.model_config = get_afd_model_config(
            self.vllm_config.model_config,
            device_type="npu",
        )
        configure_afd_dspark(self.vllm_config)

        if afd_config.connector == AFD_ASYNC_CONNECTOR:
            if is_v2_lite_bf16(self.vllm_config):
                require_bf16_push_device(self.local_rank)
            elif get_ascend_device_type() != AscendDeviceType.A3:
                raise ValueError("layered GMM requires Ascend 910C/A3")
            ensure_afd_async_ops_available()
        super().init_device()

    # vLLM 770a0d5e Worker._init_workspace_and_model_runner only counts DBO.
    # Keep one FFN lane per AFD stage. Draft and target experts share the
    # connector-driven executor. Only Attention owns static graph kernels.
    def _init_workspace_and_model_runner(self) -> None:
        # ### PATCH START: connector-driven FFN workspaces and runner
        init_workspace_manager(
            self.device,
            npu_afd_num_ubatches(self.vllm_config),
            alloc_context=lambda: self._maybe_get_memory_pool_context("workspace"),
        )
        with self._maybe_get_memory_pool_context(tag="runtime"):
            self.model_runner = create_npu_ffn_model_runner(
                self.vllm_config, self.device
            )
        # ### PATCH END: connector-driven FFN workspaces and runner

    def get_kv_cache_layer_configs(self) -> dict[str, KVCacheLayerConfig]:
        return {}

    def initialize_from_config(self, kv_cache_config: KVCacheConfig) -> None:
        self.cache_config.num_gpu_blocks = kv_cache_config.num_blocks
        self.model_runner.initialize_kv_cache(kv_cache_config)
        self.model_runner.initialize_afd_connector()
        self.start_ffn_server_loop()

    def compile_or_warm_up_model(self) -> CompilationTimes:
        return CompilationTimes(language_model=0.0, encoder=0.0)

    def reset_mm_cache(self) -> None:
        """Acknowledge the startup cache reset for the activation-only worker."""
        return None

    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | None:
        raise RuntimeError(
            "AFD NPU FFN workers are connector-driven; scheduler-driven "
            "execute_model() is not supported.",
        )

    def start_ffn_server_loop(self) -> None:
        if self._ffn_thread is not None and self._ffn_thread.is_alive():
            self.raise_ffn_loop_error_if_any()
            return

        self.raise_ffn_loop_error_if_any()
        connector = self.model_runner.connector
        if not connector.is_initialized:
            self.model_runner.initialize_afd_connector()

        self._bind_cpus_once()
        self._ffn_shutdown_event = threading.Event()
        self._ffn_loop_error = None

        def ffn_worker_loop() -> None:
            try:
                self._run_ffn_server_loop()
                if self._requires_async_drain():
                    assert isinstance(self.model_runner, AsyncNPUFFNModelRunner)
                    self.model_runner.mark_receiver_exited()
            except Exception as exc:
                shutdown_event = self._ffn_shutdown_event
                if (
                    not self._requires_async_drain()
                    and shutdown_event is not None
                    and shutdown_event.is_set()
                ):
                    logger.debug(
                        "AFD NPU FFN receive loop stopped during shutdown",
                        exc_info=True,
                    )
                    return
                self._ffn_loop_error = exc
                logger.exception("AFD NPU FFN worker loop failed")

        self._ffn_thread = threading.Thread(
            target=ffn_worker_loop,
            name="afd-npu-ffn-worker-loop",
            daemon=True,
        )
        self._ffn_thread.start()

    def _bind_cpus_once(self) -> None:
        if self._cpu_binding_attempted:
            return
        self._cpu_binding_attempted = True

        if not get_ascend_config().enable_cpu_binding:
            return

        try:
            physical_npu_id = current_platform.device_id_to_physical_device_id(
                self.local_rank
            )
            bind_cpus(self.local_rank, npu_id=physical_npu_id)
        except Exception as exc:
            logger.warning(
                "Bind cpus failed in rank%s: %s Skip binding cpu.",
                self.local_rank,
                exc,
            )

    def _run_ffn_server_loop(self) -> None:
        event = self._ffn_shutdown_event
        if event is None:
            return

        torch.npu.set_device(self.device)
        if isinstance(self.model_runner, AsyncNPUFFNModelRunner):
            # The runner consults the session once per step; a second
            # predicate here would add Store round trips to the Pull hot path.
            while self.model_runner.execute_connector_driven_step(event.is_set()):
                if self.model_runner.effective_mode == "eager":
                    torch.npu.synchronize()
            self.model_runner.drain()
            self.model_runner.session.finish_receiver()
            return

        if isinstance(self.model_runner, MegaNPUFFNModelRunner):
            # The connector bounds submissions on its shared FFN stream.
            while not event.is_set():
                self.model_runner.execute_connector_driven_step()
            return

        while not event.is_set():
            control_plane = self.model_runner.connector.control_plane
            assert control_plane is not None
            payload = control_plane.recv_dp_metadata_list()
            dp_metadata_list = payload.dp_metadata_list
            is_attn_graph_capturing = payload.is_graph_capturing
            is_warmup = payload.is_warmup
            is_profile = payload.is_profile
            is_graph_replaying = payload.is_graph_replaying

            self.model_runner.execute_ffn_step(
                dp_metadata_list=dp_metadata_list,
                is_graph_capturing=is_attn_graph_capturing,
                is_warmup=is_warmup,
                is_profile=is_profile,
                is_graph_replaying=is_graph_replaying,
            )
            torch.npu.synchronize()

    def _requires_async_drain(self) -> bool:
        return isinstance(self.model_runner, AsyncNPUFFNModelRunner) and (
            self.model_runner.effective_mode == "full"
            or self.model_runner.session.requires_drain
        )

    def wait_for_ffn_loop_error(self, interval_s: float) -> None:
        """Release the GIL while the connector thread runs between health checks."""
        thread = self._ffn_thread
        if thread is not None and self._ffn_loop_error is None:
            thread.join(timeout=interval_s)
        self.raise_ffn_loop_error_if_any()

    def raise_ffn_loop_error_if_any(self) -> None:
        error = self._ffn_loop_error
        if error is not None:
            if not self._requires_async_drain():
                self._ffn_loop_error = None
            raise RuntimeError("AFD NPU FFN worker loop failed") from error

    def stop_ffn_server_loop(self) -> None:
        event = self._ffn_shutdown_event
        if self._requires_async_drain():
            if event is not None:
                event.set()
            thread = self._ffn_thread
            if thread is not None:
                timeout = (
                    ASYNC_FFN_DRAIN_TIMEOUT_SECONDS
                    if isinstance(self.model_runner, AsyncNPUFFNModelRunner)
                    and self.model_runner.session.requires_drain
                    else FFN_SHUTDOWN_TIMEOUT_SECONDS
                )
                thread.join(timeout=timeout)
                if thread.is_alive():
                    raise RuntimeError(
                        "Async graph receive is pending; retain resources"
                    )
            self.raise_ffn_loop_error_if_any()
            self.model_runner.shutdown()
            self._ffn_thread = None
            self._ffn_shutdown_event = None
            return
        if isinstance(self.model_runner, MegaNPUFFNModelRunner):
            # SIGTERM reaches both roles together. Keep the daemon serving
            # the last decode before waking idle device polls and joining it.
            if event is not None and not event.is_set():
                self.model_runner.mega_connector.stop_after_attention()
                event.set()
            thread = self._ffn_thread
            if thread is not None:
                thread.join(timeout=FFN_SHUTDOWN_TIMEOUT_SECONDS)
                if thread.is_alive():
                    raise RuntimeError("Mega FFN step is pending; retain resources")
            self.raise_ffn_loop_error_if_any()
            self.model_runner.shutdown()
            self._ffn_thread = None
            self._ffn_shutdown_event = None
            return
        connector = self.model_runner.connector
        a2 = (
            cast("CAMP2pAFDConnector", connector)
            if getattr(connector, "a2_windows", False)
            else None
        )
        if event is not None and not event.is_set():
            if a2 is not None:
                a2.drain_control_receiver()
            event.set()
        if a2 is not None:
            a2.wake_control_receiver()
        else:
            connector.close()
        thread = self._ffn_thread
        if thread is not None:
            thread.join(timeout=FFN_SHUTDOWN_TIMEOUT_SECONDS)
            if thread.is_alive():
                raise RuntimeError(
                    "AFD NPU FFN worker loop did not stop; retain resources",
                )
        if a2 is not None:
            a2.close()
        self._ffn_thread = None
        self._ffn_shutdown_event = None
        self.raise_ffn_loop_error_if_any()

    def shutdown(self) -> None:
        # Stop the connector-driven daemon before NPUWorker releases the model
        # runner and its tensors.
        self.stop_ffn_server_loop()
        super().shutdown()


__all__ = ["AFDNPUFFNWorker"]
