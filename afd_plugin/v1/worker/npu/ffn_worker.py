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
import time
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
    register_ascend_fla_customop,
)
from vllm_ascend.worker.worker import NPUWorker

from afd_plugin.compat.npu import (
    apply_afd_ascend_patches_if_needed,
    fail_if_unsupported_npu_afd_features,
    fix_all2all_backend_for_afd,
    npu_afd_num_ubatches,
)
from afd_plugin.compat.npu.ops import ensure_afd_async_ops_available
from afd_plugin.config import AFD_ASYNC_CONNECTOR, MEGA_CONNECTOR, parse_afd_config
from afd_plugin.connectors import AFDConnectorFactory
from afd_plugin.connectors.npu.async_cam import CAMAsyncAFDConnector
from afd_plugin.distributed.cam_v2_pd import CAM_V2_PD_ROLE_KEY
from afd_plugin.model_executor.models.model_utils import (
    configure_afd_dspark,
    get_afd_model_config,
)
from afd_plugin.v1.fault_tolerance.worker_control_channel import RecoverCommand
from afd_plugin.v1.worker.npu import recovery
from afd_plugin.v1.worker.npu.async_ffn_model_runner import AsyncNPUFFNModelRunner
from afd_plugin.v1.worker.npu.async_mega_ffn_model_runner import MegaNPUFFNModelRunner
from afd_plugin.v1.worker.npu.ffn_model_runner import AFDNPUFFNModelRunner
from afd_plugin.validation import (
    NPU_FFN_WORKER_FQCN,
    assert_compatible_afd_stack,
    validate_npu_model_runner_v2_config,
)

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec
    from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput

    from afd_plugin.connectors.npu.async_cam_runtime.async_cam_session import (
        PushCAMSession,
    )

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
        self._receiver_failed_during_startup = False
        self._cpu_binding_attempted = False

    afd_recovery: recovery.AFDRecoveryState | None = None

    def bind_afd_recovery(self, rank: int) -> None:
        if self._ffn_thread is not None or not isinstance(
            self.model_runner, AsyncNPUFFNModelRunner
        ):
            raise RuntimeError("bind AFD recovery before starting the CAM loop")
        state = recovery.bind_afd_recovery(self, rank)
        self.model_runner.afd_recovery = self.afd_recovery = state

    @property
    def afd_generation(self) -> int:
        return recovery.state_for(self).generation

    prepare_afd_recovery = recovery.prepare_afd_recovery
    supports_afd_candidate = recovery.supports_afd_candidate
    prepare_afd_candidate = recovery.prepare_afd_candidate
    expire_afd_candidate = recovery.expire_afd_candidate
    rebuild_afd_group = recovery.rebuild_afd_group
    verify_afd_replacement = recovery.verify_afd_replacement

    def get_afd_recovery_streams(self) -> tuple[torch.npu.Stream, ...]:
        return recovery.state_for(self).streams

    def wait_afd_execution_exit(self, command: RecoverCommand) -> None:
        thread = self._ffn_thread
        if thread is not None:
            thread.join(timeout=command.remaining())
            if thread.is_alive():
                raise TimeoutError("old AFD receive thread still running")
        self._raise_receiver_error()

    def resume_afd_execution(self, command: RecoverCommand) -> None:
        assert isinstance(self.model_runner, AsyncNPUFFNModelRunner)
        self.model_runner.rebind_afd_session()
        command.remaining()
        self.start_ffn_server_loop()

    def check_afd_execution(self) -> None:
        self._raise_receiver_error()
        if self._ffn_thread is None or not self._ffn_thread.is_alive():
            raise RuntimeError("new AFD receive thread not running")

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
            if get_ascend_device_type() not in (
                AscendDeviceType.A3,
                AscendDeviceType.A5,
            ):
                raise ValueError("Async CAM requires Ascend 910C/A3 or 950/A5")
            ensure_afd_async_ops_available(
                cam_v2=afd_config.connector_extra_config.get(CAM_V2_PD_ROLE_KEY)
                is not None
            )
        self.device = self._init_device()
        # FLA registration needs the selected device, before Runner construction.
        register_ascend_fla_customop()
        init_workspace_manager(
            self.device,
            npu_afd_num_ubatches(self.vllm_config),
        )
        self.model_runner = create_npu_ffn_model_runner(self.vllm_config, self.device)

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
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
            self._raise_receiver_error()
            return

        self._raise_receiver_error()
        connector = self.model_runner.connector
        if not connector.is_initialized:
            self.model_runner.initialize_afd_connector()

        self._bind_cpus_once()
        self._ffn_shutdown_event = threading.Event()
        self._ffn_loop_error = None
        self._receiver_failed_during_startup = False
        state = self.afd_recovery
        session = state.session if state is not None else None
        startup_command = state.command if state is not None else None
        startup = (
            cast(CAMAsyncAFDConnector, connector).graph_startup
            if state is not None
            and (state.command is not None or state.replacement is not None)
            else None
        )

        def ffn_worker_loop() -> None:
            try:
                self._run_ffn_server_loop()
                if self._requires_async_drain():
                    assert isinstance(self.model_runner, AsyncNPUFFNModelRunner)
                    self.model_runner.mark_receiver_exited()
                if (
                    startup is not None
                    and state is not None
                    and not state.stopped
                    and self._ffn_shutdown_event is not None
                    and not self._ffn_shutdown_event.is_set()
                ):
                    raise RuntimeError("CAM receiver exited unexpectedly")
            except Exception as exc:
                shutdown_event = self._ffn_shutdown_event
                if (
                    state is None
                    and not self._requires_async_drain()
                    and shutdown_event is not None
                    and shutdown_event.is_set()
                ):
                    logger.debug(
                        "AFD NPU FFN receive loop stopped during shutdown",
                        exc_info=True,
                    )
                    return
                if state is not None and startup is not None:
                    with state.condition:
                        if state.session is not session:
                            logger.exception("Retired CAM receiver failed")
                            return
                        self._ffn_loop_error = exc
                        # A new receiver can outlive its verification RPC. Do
                        # not contact its old Store on a later Prepare.
                        self._receiver_failed_during_startup = (
                            state.command is not None
                            and state.command == startup_command
                        ) or state.replacement is not None
                        if self._receiver_failed_during_startup:
                            state.failed(exc)
                    if self._receiver_failed_during_startup:
                        startup.fail(exc)
                else:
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
            state = self.afd_recovery
            if state is not None:
                # Capture on the receiver thread, not the control thread.
                stream = torch.npu.current_stream(self.device)
                try:
                    while True:
                        with state.operation(stream):
                            if not self.model_runner.execute_connector_driven_step(
                                event.is_set()
                            ):
                                break
                            state.check_running()
                            if self.model_runner.needs_eager_fence:
                                torch.npu.synchronize()
                except recovery.StepCancelledError:
                    # Recovery keeps the old group alive. Shutdown owns close.
                    return
            else:
                while self.model_runner.execute_connector_driven_step(event.is_set()):
                    if self.model_runner.needs_eager_fence:
                        torch.npu.synchronize()
            self.model_runner.drain()
            self.model_runner.session.finish_receiver()
            return

        if isinstance(self.model_runner, MegaNPUFFNModelRunner):
            # The fused operator waits for the next ready ubatch and keeps one
            # shared stream and one completion event, so the driver must
            # not add a per-step device fence.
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
            self.model_runner.requires_ordered_shutdown
        )

    def raise_ffn_loop_error_if_any(self) -> None:
        # EngineCore polling must not kill an already isolated engine. The
        # recovery RPC, restart and shutdown still see the sticky failure.
        state = self.afd_recovery
        if state is not None and self._receiver_failed_during_startup:
            with state.condition:
                if state.stopped:
                    return
        self._raise_receiver_error()

    def _raise_receiver_error(self) -> None:
        error = self._ffn_loop_error
        if error is not None:
            if self.afd_recovery is None and not self._requires_async_drain():
                self._ffn_loop_error = None
            raise RuntimeError("AFD NPU FFN worker loop failed") from error

    def _stop_eager_push(self, state: recovery.AFDRecoveryState) -> None:
        """Wake an idle DR without closing its live window or aborting streams."""
        self._raise_receiver_error()
        with state.condition:
            if (
                state.stopped
                or state.command is not None
                or state.replacement is not None
            ):
                raise RuntimeError("Retain Push session during recovery")
            state.stopped = True
        assert self._ffn_thread is not None
        session = cast("PushCAMSession", state.session)
        if session is not self.model_runner.connector.ffn_session():
            raise RuntimeError("Push session changed before shutdown")
        deadline = time.monotonic() + FFN_SHUTDOWN_TIMEOUT_SECONDS
        torch.npu.set_device(self.device)
        session.stop_submitting()
        session.issue_cancel_copy()
        if not session.wait_submissions_stopped(deadline):
            raise TimeoutError("Push submissions still active; retain resources")
        self._ffn_thread.join(timeout=max(0, deadline - time.monotonic()))
        if self._ffn_thread.is_alive():
            raise TimeoutError("Push receiver still running; retain resources")
        self._raise_receiver_error()
        self.synchronize_device()
        if time.monotonic() >= deadline:
            raise TimeoutError("Push shutdown expired; retain resources")
        session.confirm_shutdown()

    def stop_ffn_server_loop(self) -> None:
        event = self._ffn_shutdown_event
        if self._requires_async_drain():
            if event is not None:
                event.set()
            if isinstance(self.model_runner, AsyncNPUFFNModelRunner):
                self.model_runner.request_shutdown()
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
            self._raise_receiver_error()
            self.model_runner.shutdown()
            self._ffn_thread = None
            self._ffn_shutdown_event = None
            return
        if isinstance(self.model_runner, MegaNPUFFNModelRunner):
            # The fused operator may still be running on device. Let the loop
            # leave the step first; closing a window under an in-flight step is
            # what the connector's bounded close has to reject.
            if event is not None:
                event.set()
            thread = self._ffn_thread
            if thread is not None:
                thread.join(timeout=FFN_SHUTDOWN_TIMEOUT_SECONDS)
                if thread.is_alive():
                    raise RuntimeError("Mega FFN step is pending; retain resources")
            self._raise_receiver_error()
            self.model_runner.shutdown()
            self._ffn_thread = None
            self._ffn_shutdown_event = None
            return
        if self.afd_recovery is not None and self._ffn_thread is not None:
            # Pull and FULL took the drain path above. The cancellation fence
            # stops the Eager Push loop even between two submissions.
            self._stop_eager_push(self.afd_recovery)
            self._ffn_thread = None
        if event is not None:
            event.set()

        # Non-recovery receivers still need close to unblock their operator.
        self.model_runner.connector.close()
        thread = self._ffn_thread
        if thread is not None:
            thread.join(timeout=FFN_SHUTDOWN_TIMEOUT_SECONDS)
            if thread.is_alive():
                raise RuntimeError(
                    "AFD NPU FFN worker loop did not stop after connector close",
                )
        self._ffn_thread = None
        self._ffn_shutdown_event = None
        self._raise_receiver_error()

    def shutdown(self) -> None:
        # Stop the connector-driven daemon before NPUWorker releases the model
        # runner and its tensors.
        self.stop_ffn_server_loop()
        super().shutdown()


__all__ = ["AFDNPUFFNWorker"]
