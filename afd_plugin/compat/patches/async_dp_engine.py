# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Ascend patches for AFD async-DP engine scheduling.

This module patches:
1. ``vllm.v1.engine.core.EngineCoreProc.run_engine_core``
2. ``vllm.v1.engine.utils.launch_core_engines``

Why:
    vLLM 0.34.0's native MoE DP path uses ``DPEngineCoreProc`` and DP wave
    notifications. AFD async-DP Attention ranks are connector-driven and must
    step independently while keeping the original DP/EP topology for expert
    placement and weight loading.

How:
    For Async CAM Attention, AFD selects async-DP through
    ``additional_config["afd"]["async_dp"]``. Its MoE DP engine processes
    instantiate ``EngineCoreProc`` instead of ``DPEngineCoreProc``. The DP
    coordinator keeps publishing request counts for load balancing with wave
    coordination disabled for these ranks.
    vLLM 0.34 starts waves in ``DPEngineCoreProc.add_request``. The request
    client uses the native implementation.

Future plan:
    Remove the remaining patches when vLLM exposes an external async-DP
    scheduling hook selectable by plugin config. The copied DP-coordinator
    patches that existed for vLLM 0.26.0 were removed because vLLM absorbed
    the non-lockstep stats handling upstream (#49204, present since 0.28.0):
    the coordinator now gates lockstep timeouts and step/wave ordering on
    ``enable_wave_coordination`` itself.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

import vllm.v1.engine.core as engine_core_module
import vllm.v1.engine.core_client as core_client_module
import vllm.v1.engine.utils as engine_utils_module
from vllm.v1.engine import EngineCoreRequestType
from vllm.v1.engine.core import EngineCoreProc

from afd_plugin.compat.patches import load_recovery_plugins_in_child
from afd_plugin.compat.vllm import (
    is_target_vllm_compatible as _is_target_vllm_compatible,
)
from afd_plugin.config import is_afd_async_dp, parse_optional_afd_config

if TYPE_CHECKING:
    from multiprocessing.queues import Queue

    from vllm.config import VllmConfig
    from vllm.v1.engine.utils import CoreEngineLaunch, EngineZmqAddresses
    from vllm.v1.executor import Executor


# Upstream source: vLLM v0.34.0 (62d4bc3c7e33b1b6c906e233e6af2d3506c482ca),
# vllm/v1/engine/core.py::EngineCoreProc.run_engine_core.
# Patch reason: vLLM's MoE DP engine process uses DPEngineCoreProc, but AFD
# async Attention ranks are connector-driven and must not run DP wave logic.
# Patch functionality: keep upstream startup flow while selecting EngineCoreProc
# for AFD async Attention configs. Load recovery before the constructor in
# spawned children, including single-rank services.
# Signature: matches upstream; no added parameters.
def run_engine_core(*args, dp_rank: int = 0, local_dp_rank: int = 0, **kwargs):
    """Launch EngineCore busy loop in background process."""
    vllm_config: VllmConfig = kwargs["vllm_config"]
    if logging_config := getattr(vllm_config, "logging_config", None):
        engine_core_module.configure_logging(logging_config)

    # Ensure we can serialize transformer config after spawning
    engine_core_module.maybe_register_config_serialize_by_value()

    engine_core: EngineCoreProc | None = None
    signal_callback: engine_core_module.SignalCallback | None = None
    clean_shutdown = False
    try:
        parallel_config: engine_core_module.ParallelConfig = vllm_config.parallel_config
        data_parallel = parallel_config.data_parallel_size > 1 or dp_rank > 0
        if data_parallel:
            parallel_config.data_parallel_rank_local = local_dp_rank
            process_title = f"EngineCore_DP{dp_rank}"
        else:
            process_title = "EngineCore"
        engine_core_module.set_process_title(process_title)
        engine_core_module.maybe_init_worker_tracer(
            "vllm.engine_core", "engine_core", process_title
        )
        engine_core_module.decorate_logs()
        if parallel_config.numa_bind:
            engine_core_module.numa_utils.log_current_affinity_state(process_title)

        if data_parallel and vllm_config.kv_transfer_config is not None:
            # modify the engine_id and append the dp_rank to it to ensure
            # that the kv_transfer_config is unique for each DP rank.
            vllm_config.kv_transfer_config.engine_id = (
                f"{vllm_config.kv_transfer_config.engine_id}_dp{dp_rank}"
            )
            engine_core_module.logger.debug(
                "Setting kv_transfer_config.engine_id to %s",
                vllm_config.kv_transfer_config.engine_id,
            )

        # declare engine core as None and register signal handler before
        # engine_core initialization in case engine core process is terminated
        # in the middle of initialization. For example, frontend process exits
        # unexpectedly, if signal handler is not registered, engine core process
        # will use default signal handler which will terminate the process
        # silently. If engine core model executor has been initialized, it will
        # not be terminated asap. Register signal handler early and only log a
        # message will make engine core process alive. engine core process and
        # its subprocesses(model executor processes) will be force killed in
        # CoreEngineProcManager.shutdown.
        engine_core = None
        # A termination signal can arrive while engine_core is still being
        # constructed. At that point the request cannot be recorded on
        # engine_core, so keep it in its own flag and apply it later.
        shutdown_requested = False

        def wakeup_engine():
            # Wakes up idle engine via input_queue when shutdown is requested
            # Not safe in a signal handler - we may interrupt the main thread
            # while it is holding the non-reentrant input_queue.mutex
            assert engine_core is not None
            engine_core.input_queue.put_nowait((EngineCoreRequestType.WAKEUP, None))

        def signal_handler(signum, frame):
            nonlocal shutdown_requested
            signal_name = engine_core_module.signal.Signals(signum).name
            engine_core_module.logger.info(
                "[shutdown] EngineCore: trigger received signal=%s",
                signal_name,
            )
            if signum == engine_core_module.signal.SIGTERM:
                engine_core_module.get_watch_dog().handle_failure(signal_name)
            # Record the request first so it survives the construction window.
            shutdown_requested = True
            if engine_core is not None:
                engine_core.shutdown_state = (
                    engine_core_module.EngineShutdownState.REQUESTED
                )
            # signal_callback is armed only after engine_core exists. Don't
            # trigger it earlier: it is one-shot, and a wakeup cannot be
            # delivered while there is no input_queue to wake.
            # For more info: https://github.com/vllm-project/vllm/pull/52299#pullrequestreview-5370255271
            if signal_callback is not None:
                signal_callback.trigger()

        engine_core_module.signal.signal(
            engine_core_module.signal.SIGTERM, signal_handler
        )
        engine_core_module.signal.signal(
            engine_core_module.signal.SIGINT, signal_handler
        )

        # ### PATCH START: install recovery before EngineCore construction
        load_recovery_plugins_in_child()
        # ### PATCH END: install recovery before EngineCore construction
        parallel_config.data_parallel_index = dp_rank
        if data_parallel and vllm_config.model_config.is_moe:
            # Set data parallel rank for this engine process.
            parallel_config.data_parallel_rank = dp_rank
            # ### PATCH START: AFD async-DP Attention engine selection
            if _is_afd_async_attention_config(vllm_config):
                # DP workers build the draft in separate processes. The engine
                # must also keep all MTP SWA layers when grouping cache specs.
                spec = getattr(vllm_config, "speculative_config", None)
                if (
                    spec is not None
                    and spec.method == "dspark"
                    and vllm_config.device_config.device_type == "npu"
                    and vllm_config.model_config.hf_text_config.model_type
                    in ("deepseek_v41", "deepseek_v41_text")
                ):
                    from afd_plugin.model_executor.models.npu.deepseek_v41_dspark import (
                        install_draft_cache_grouping,
                    )

                    install_draft_cache_grouping()
                engine_core = EngineCoreProc(*args, engine_index=dp_rank, **kwargs)
            else:
                engine_core = engine_core_module.DPEngineCoreProc(*args, **kwargs)
            # ### PATCH END: AFD async-DP Attention engine selection
        else:
            # Non-MoE DP ranks are completely independent, so treat like DP=1.
            # Note that parallel_config.data_parallel_index will still reflect
            # the original DP rank.
            parallel_config.reconfigure_for_independent_dp_rank()
            engine_core = EngineCoreProc(*args, engine_index=dp_rank, **kwargs)

        assert engine_core is not None

        # Apply a signal received during construction before entering the
        # loop. run_busy_loop calls _handle_shutdown first, so the loop exits
        # right away instead of blocking on an idle input_queue.
        if shutdown_requested:
            engine_core.shutdown_state = (
                engine_core_module.EngineShutdownState.REQUESTED
            )

        # Arm the wakeup callback only now that input_queue exists, so a
        # later signal can still wake an idle busy loop.
        signal_callback = engine_core_module.SignalCallback(wakeup_engine)
        if (
            _is_afd_async_attention_config(vllm_config)
            and vllm_config.device_config.device_type == "npu"
        ):
            # torch_npu can lazily import npugraph_ex in the first real
            # model step, even in eager mode. Its process-wide handlers
            # don't wake EngineCore's input queue. Reclaim our handlers
            # before returning to the idle loop, without importing or
            # changing graph compilation or its atexit cleanup.
            signals = engine_core_module.signal

            def restore_shutdown_handlers():
                for signum in (signals.SIGTERM, signals.SIGINT):
                    if signals.getsignal(signum) is not signal_handler:
                        signals.signal(signum, signal_handler)

            restore_shutdown_handlers()
            process_engine_step = engine_core._process_engine_step

            def process_step():
                try:
                    return process_engine_step()
                finally:
                    restore_shutdown_handlers()

            engine_core._process_engine_step = process_step

        engine_core_module.start_watch_dog(
            f"engine_{dp_rank}", vllm_config.watchdog_config, engine_core_module.logger
        )
        engine_core.run_busy_loop()

    except SystemExit as e:
        engine_core_module.logger.info_once("[shutdown] EngineCore: exiting busy loop")
        clean_shutdown = (
            e.code in (None, 0)
            and engine_core is not None
            and engine_core.shutdown_state
            == engine_core_module.EngineShutdownState.SHUTTING_DOWN
            and not engine_core.has_work()
            and engine_core.vllm_config.shutdown_timeout == 0
        )
        raise
    except Exception as e:
        if engine_core is None:
            engine_core_module.logger.exception("EngineCore failed to start.")
        else:
            engine_core_module.logger.exception("EngineCore encountered a fatal error.")
            engine_core._send_engine_dead()
        raise e
    finally:
        engine_core_module.signal.signal(
            engine_core_module.signal.SIGTERM, engine_core_module.signal.SIG_DFL
        )
        engine_core_module.signal.signal(
            engine_core_module.signal.SIGINT, engine_core_module.signal.SIG_DFL
        )
        if signal_callback is not None:
            signal_callback.stop()
        if engine_core is not None:
            engine_core.shutdown()
        if clean_shutdown:
            from vllm.platforms import current_platform

            if current_platform.is_rocm():
                # Cleanup above already unfreezes and collects the heap.
                # Freeze the surviving graph to skip another slow cyclic-GC
                # scan during finalization; process exit reclaims it.
                engine_core_module.gc.freeze()


# Upstream source: vLLM v0.34.0 (62d4bc3c7e33b1b6c906e233e6af2d3506c482ca),
# vllm/v1/engine/utils.py::launch_core_engines.
# Patch reason: vLLM enables MoE DP wave coordination when launching DP cores,
# while AFD async-DP only needs coordinator stats.
# Patch functionality: preserve upstream engine launch behavior but disable wave
# coordination for AFD async-DP Attention configs.
# Signature: matches upstream; no added parameters.
@contextmanager
def launch_core_engines(
    vllm_config: VllmConfig,
    executor_class: type[Executor],
    log_stats: bool,
    addresses: EngineZmqAddresses,
) -> Iterator[CoreEngineLaunch]:
    """Launch engine and DP coordinator processes as needed."""
    parallel_config = vllm_config.parallel_config
    dp_size = parallel_config.data_parallel_size
    local_engine_count = parallel_config.data_parallel_size_local
    local_start_index = parallel_config.data_parallel_rank_local
    dp_rank = parallel_config.data_parallel_rank
    host = parallel_config.data_parallel_master_ip
    local_engines_only = parallel_config.local_engines_only

    offline_mode = local_start_index is not None

    # Create a single tensor IPC queue for sharing multimodal tensors between
    # API servers and engine core. Returns a single queue since we only support
    # DP=1 for this data flow.
    tensor_queue: Queue | None = None
    multimodal_config = vllm_config.model_config.multimodal_config
    if multimodal_config is not None and multimodal_config.mm_tensor_ipc == "torch_shm":
        tensor_queue = engine_utils_module.get_mp_context().Queue()

    # Run the DP Coordinator process with rank 0 when in online DP mode.
    # The coordinator is needed for:
    # 1. Internal/hybrid LB: collecting and publishing queue stats for load balancing
    # 2. MoE models: wave coordination in addition to stats
    run_coordinator = (
        vllm_config.needs_dp_coordinator and not offline_mode and dp_rank == 0
    )

    coord_store = None

    create_coord_store = (
        parallel_config.enable_elastic_ep
        and parallel_config.data_parallel_backend != "ray"
        and dp_rank == 0
        and not parallel_config._coord_store_port
    )

    if create_coord_store:
        from vllm.distributed.utils import create_tcp_store

        coord_store = create_tcp_store(
            host,
            0,
            is_master=True,
            world_size=-1,
            wait_for_workers=False,
        )
        parallel_config._coord_store_port = coord_store.port
        engine_utils_module.logger.info(
            "Created Elastic EP coordination TCPStore on %s:%d",
            host,
            coord_store.port,
        )

    if run_coordinator:
        coordinator = engine_utils_module.DPCoordinator(
            parallel_config,
            # ### PATCH START: AFD async-DP coordinator wave mode
            enable_wave_coordination=(
                vllm_config.model_config.is_moe
                and not _is_afd_async_attention_config(vllm_config)
            ),
            # ### PATCH END: AFD async-DP coordinator wave mode
            logging_config=vllm_config.logging_config,
        )

        addresses.coordinator_input, addresses.coordinator_output = (
            coordinator.get_engine_socket_addresses()
        )
        addresses.frontend_stats_publish_address = (
            coordinator.get_stats_publish_address()
        )

        engine_utils_module.logger.info(
            "Started DP Coordinator process (PID: %d)", coordinator.proc.pid
        )
        if coord_store is not None:
            coordinator._coord_store = coord_store
    else:
        coordinator = None

    # Hold a coordination TCPStore (alive for this frame) so engines pick DP
    # master ports at bind time; pre-allocated ports can be taken before use.
    if (
        dp_size > 1
        and not offline_mode
        and dp_rank == 0
        and local_engine_count > 0
        and not parallel_config.enable_elastic_ep
    ):
        from vllm.distributed.utils import create_tcp_store

        coord_store = create_tcp_store(
            host, 0, is_master=True, world_size=-1, wait_for_workers=False
        )
        parallel_config._coord_store_port = coord_store.port

    if parallel_config.data_parallel_backend == "ray":
        engine_utils_module.logger.info("Starting ray-based data parallel backend")

        engine_actor_manager = engine_utils_module.CoreEngineActorManager(
            vllm_config=vllm_config,
            addresses=addresses,
            executor_class=executor_class,
            log_stats=log_stats,
        )

        yield engine_utils_module.CoreEngineLaunch(
            engine_actor_manager, coordinator, addresses, tensor_queue
        )
        return

    if offline_mode:
        assert local_engine_count == 1
        engines_to_handshake = [
            engine_utils_module.CoreEngine(index=dp_rank, local=True)
        ]
    elif dp_rank == 0:
        # Rank 0 holds Coordinator, so it handshakes with all Cores
        # in both external dplb and internal dplb mode.
        # Note this also covers the case where we have zero local engines
        # and rank 0 is headless.
        engines_to_handshake = [
            engine_utils_module.CoreEngine(index=i, local=(i < local_engine_count))
            for i in range(dp_size)
        ]
    else:
        # Rank > 0 handshakes with just the local cores it is managing.
        assert local_engines_only, (
            "Attempting to launch core_engines from dp_rank > 0, but "
            "found internal DPLB, which is incompatible."
        )
        engines_to_handshake = [
            engine_utils_module.CoreEngine(index=i, local=True)
            for i in range(dp_rank, dp_rank + local_engine_count)
        ]

    # Whether the started engines will handshake only with co-located
    # front-end processes. In external_dp_lb mode, ranks > 0 handshake with
    # their co-located frontend and also the rank 0 front-end, and hence this
    # will be False.
    handshake_local_only = offline_mode or local_engine_count == dp_size

    # NOTE(yongji): handling scaling from intra-node to inter-node
    if parallel_config.enable_elastic_ep:
        handshake_local_only = False

    handshake_address = engine_utils_module.get_engine_client_zmq_addr(
        handshake_local_only,
        host,
        parallel_config.data_parallel_rpc_port,
    )

    if local_engines_only and dp_rank > 0:
        assert not handshake_local_only
        local_handshake_address = engine_utils_module.get_open_zmq_ipc_path()
        client_handshake_address = local_handshake_address
    else:
        local_handshake_address = handshake_address
        client_handshake_address = None

    with engine_utils_module.zmq_socket_ctx(
        local_handshake_address, engine_utils_module.zmq.ROUTER, bind=True
    ) as handshake_socket:
        # Start local engines.
        if local_engine_count:
            local_engine_manager = engine_utils_module.CoreEngineProcManager(
                vllm_config=vllm_config,
                executor_class=executor_class,
                log_stats=log_stats,
                handshake_address=handshake_address,
                client_handshake_address=client_handshake_address,
                local_client=True,
                local_engine_count=local_engine_count,
                start_index=dp_rank,
                local_start_index=local_start_index or 0,
                tensor_queue=tensor_queue,
            )
        else:
            local_engine_manager = None

        if (
            coord_store is not None
            and coordinator is None
            and (local_engine_manager is not None)
        ):
            local_engine_manager._coord_store = coord_store

        launch = engine_utils_module.CoreEngineLaunch(
            local_engine_manager, coordinator, addresses, tensor_queue
        )
        yield launch
        engine_utils_module.wait_for_engine_startup(
            handshake_socket,
            engines_to_handshake,
            parallel_config,
            dp_size > 1 and vllm_config.model_config.is_moe,
            vllm_config.cache_config,
            launch,
        )


def _is_afd_async_attention_config(vllm_config: VllmConfig) -> bool:
    afd_config = parse_optional_afd_config(vllm_config, validate=False)
    return (
        afd_config is not None
        and is_afd_async_dp(vllm_config)
        and afd_config.role == "attention"
    )


def apply_async_dp_engine_patch() -> bool:
    """Install the async-DP patches against the current vLLM bindings.

    vLLM-Ascend installs platform patches after general plugins and also wraps
    ``EngineCoreProc.run_engine_core``. Re-applying this installer after the
    final AFD Attention config is built ensures the process target captured by
    vLLM uses AFD's async-DP entry point. The caller scopes that late install to
    AFD async Attention, so non-AFD and FFN Ascend scheduling remain untouched.
    """

    if not _is_target_vllm_compatible(allow_missing=False):
        return False

    EngineCoreProc.run_engine_core = staticmethod(run_engine_core)
    engine_utils_module.launch_core_engines = launch_core_engines
    core_client_module.launch_core_engines = launch_core_engines
    # The CLI can bind the launch function before general plugins are loaded.
    if (serve_module := sys.modules.get("vllm.entrypoints.cli.serve")) is not None:
        serve_module.launch_core_engines = launch_core_engines
    engine_core_module.logger.debug("AFD async-DP engine patch applied")
    return True


apply_async_dp_engine_patch()


__all__ = ["apply_async_dp_engine_patch"]
