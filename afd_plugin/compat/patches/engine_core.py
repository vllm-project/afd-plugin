# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""EngineCore compatibility patches for AFD runtime modes.

The AFD FFN side runs as a connector daemon, not as a normal request-scheduling
EngineCore. After constructing the model executor, FFN EngineCore
initialization returns before KV cache and scheduler setup. This keeps FFN
startup out of HybridKVCacheCoordinator.

AFD async-DP Attention uses the regular ``EngineCoreProc`` to avoid vLLM's
synchronous DP-wave loop; see the async-DP engine patch for the constructor
selection. vLLM 0.30.0 publishes DP load-balancer request counts from the base
busy loop itself, so no AFD async-Attention publication loop is layered on top.
"""

from __future__ import annotations

import gc
import queue
import sys
import time
from collections import deque
from collections.abc import Callable
from contextlib import suppress
from typing import TYPE_CHECKING, Any

import vllm.v1.engine.core as core_module
from vllm.v1.engine.core import _R

from afd_plugin.compat.npu.profiler_control import create_ffn_profiler_control
from afd_plugin.compat.vllm import (
    TARGET_VLLM_VERSION,
)
from afd_plugin.compat.vllm import (
    is_target_vllm_compatible as _is_target_vllm_compatible,
)
from afd_plugin.config import (
    HCCL_P2P_CONNECTOR,
    WINDOW_CONNECTOR,
    AFDConfig,
    parse_optional_afd_config,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.executor import Executor
    from vllm.v1.kv_cache_interface import KVCacheConfig


# Patch reason: AFD FFN ranks run as connector daemons instead of normal
# request-scheduling EngineCore instances.
# Patch functionality: returns after model executor construction for AFD FFN
# configs while preserving the target upstream tag's normal EngineCore startup
# logic for non-AFD configs.
# Signature: matches upstream; no added parameters.
def __init__(
    self,
    vllm_config: VllmConfig,
    executor_class: type[Executor],
    log_stats: bool,
    executor_fail_callback: Callable | None = None,
    include_finished_set: bool = False,
):
    # ### PATCH START: AFD FFN EngineCore daemon initialization
    # FFN ranks are connector daemons, so stop EngineCore initialization after
    # executor construction instead of setting up KV cache and scheduler state.
    if _is_afd_ffn_config(vllm_config):
        _initialize_ffn_engine_core(
            self,
            core_module,
            vllm_config,
            executor_class,
            log_stats,
            executor_fail_callback,
        )
        return
    # ### PATCH END: AFD FFN EngineCore daemon initialization

    # plugins need to be loaded at the engine/scheduler level too
    from vllm.plugins import load_general_plugins

    load_general_plugins()

    self.vllm_config = vllm_config
    if not vllm_config.parallel_config.data_parallel_rank_local:
        core_module.logger.info(
            "Initializing a V1 LLM engine (v%s) with config: %s",
            core_module.VLLM_VERSION,
            vllm_config,
        )

    self.log_stats = log_stats
    # Opaque weight version supplied by the caller.
    self._weight_version = "default"

    # Setup Model.
    self.model_executor = executor_class(vllm_config)
    self._pooler_config_logged = False
    if executor_fail_callback is not None:
        self.model_executor.register_failure_callback(executor_fail_callback)

    self.available_gpu_memory_for_kv_cache = -1

    if core_module.envs.VLLM_ELASTIC_EP_SCALE_UP_LAUNCH:
        self._eep_scale_up_before_kv_init()

    # Setup KV Caches and update CacheConfig after profiling.
    kv_cache_config = self._initialize_kv_caches(vllm_config)
    self.structured_output_manager = core_module.StructuredOutputManager(vllm_config)

    # Setup scheduler.
    Scheduler = vllm_config.scheduler_config.get_scheduler_cls()

    if len(kv_cache_config.kv_cache_groups) == 0:  # noqa: SIM102
        # Encoder models without KV cache don't support
        # chunked prefill. But do SSM models?
        if vllm_config.scheduler_config.enable_chunked_prefill:
            core_module.logger.warning(
                "Disabling chunked prefill for model without KVCache"
            )
            vllm_config.scheduler_config.enable_chunked_prefill = False

    scheduler_block_size, hash_block_size = core_module.resolve_kv_cache_block_sizes(
        kv_cache_config,
        vllm_config,
    )

    self.scheduler = Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=self.structured_output_manager,
        include_finished_set=include_finished_set,
        log_stats=self.log_stats,
        block_size=scheduler_block_size,
        hash_block_size=hash_block_size,
    )
    self.use_spec_decode = vllm_config.speculative_config is not None
    self.check_for_draft_tokens = (
        self.use_spec_decode or vllm_config.model_config.is_diffusion
    )
    if self.scheduler.connector is not None:  # type: ignore
        self.model_executor.init_kv_output_aggregator(self.scheduler.connector)  # type: ignore
    if self.scheduler.ec_connector is not None:  # type: ignore
        self.model_executor.init_ec_output_aggregator()

    mm_registry = core_module.MULTIMODAL_REGISTRY
    self.mm_receiver_cache = mm_registry.engine_receiver_cache_from_config(vllm_config)

    # If a KV connector is initialized for scheduler, we want to collect
    # handshake metadata from all workers so the connector in the scheduler
    # will have the full context
    kv_connector = self.scheduler.get_kv_connector()
    if kv_connector is not None:
        # Collect and store KV connector xfer metadata from workers
        # (after KV cache registration)
        xfer_handshake_metadata = (
            self.model_executor.get_kv_connector_handshake_metadata()
        )

        if xfer_handshake_metadata:
            # xfer_handshake_metadata is list of dicts from workers
            # Each dict already has structure {(pp_rank, tp_rank): metadata}
            # Merge all worker dicts into a single dict
            content: dict[tuple[int, int], Any] = {}
            for worker_dict in xfer_handshake_metadata:
                if worker_dict is not None:
                    content.update(worker_dict)
            kv_connector.set_xfer_handshake_metadata_pp_aware(content)

    # Setup batch queue for pipeline parallelism.
    # Batch queue for scheduled batches. This enables us to asynchronously
    # schedule and execute batches, and is required by pipeline parallelism
    # to eliminate pipeline bubbles.
    self.batch_queue_size = vllm_config.max_concurrent_batches
    self.batch_queue = None
    if self.batch_queue_size > 1:
        core_module.logger.debug(
            "Batch queue is enabled with size %d",
            self.batch_queue_size,
        )
        self.batch_queue = deque(maxlen=self.batch_queue_size)

    self.is_ec_consumer = (
        vllm_config.ec_transfer_config is None
        or vllm_config.ec_transfer_config.is_ec_consumer
    )
    self.is_pooling_model = vllm_config.model_config.runner_type == "pooling"

    self.request_block_hasher = None
    if vllm_config.cache_config.enable_prefix_caching or kv_connector is not None:
        caching_hash_fn = core_module.get_hash_fn_by_name(
            vllm_config.cache_config.prefix_caching_hash_algo
        )
        core_module.init_none_hash(caching_hash_fn)

        self.request_block_hasher = core_module.get_request_block_hasher(
            hash_block_size,
            caching_hash_fn,
        )

    self.step_fn = self.step if self.batch_queue is None else self.step_with_batch_queue
    self.async_scheduling = vllm_config.scheduler_config.async_scheduling

    self.aborts_queue = queue.Queue()

    self._idle_state_callbacks: list[Callable] = []

    # Mark the startup heap as static so that it's ignored by GC.
    # Reduces pause times of oldest generation collections.
    core_module.freeze_gc_heap()
    # If enable, attach GC debugger after static variable freeze.
    core_module.maybe_attach_gc_debug_callback()
    # Enable environment variable cache (e.g. assume no more
    # environment variable overrides after this point)
    core_module.enable_envs_cache()


# Upstream source: vllm/v1/engine/core.py @ ced6857afa0ea7b2e3f0846a62e1394e90f15607.
# Patch reason: Multiproc worker replies have no RPC ID. A timed-out or partial
# profiler collective can leave replies that a later RPC would read.
# Patch functionality: retire the Multiproc channel on NPU HCCL or Window FFN
# profile/status failures, including interrupts, and notify the native fatal
# callback. FFN cleanup skips STOP on the failed channel.
# Cost: no new normal-path RPC, synchronization or allocation; failure handling
# changes existing executor state and submits its existing fatal notification.
# Remove when upstream correlates/drains failed replies or terminalizes this
# executor before any subsequent collective or model execution can reuse it.
# Signature: matches upstream, including its original _R; no added parameters.
def collective_rpc(
    self,
    method: str | Callable[..., _R],
    timeout: float | None = None,
    args: tuple = (),
    kwargs: dict[str, Any] | None = None,
) -> list[_R]:
    # ### PATCH START: profiler RPC failure ownership
    try:
        # ### PATCH END: profiler RPC failure ownership
        return self.model_executor.collective_rpc(method, timeout, args, kwargs)
    # ### PATCH START: profiler RPC failure ownership
    except BaseException:
        if (
            method in ("profile", "afd_profiler_status")
            and self.vllm_config.device_config.device_type == "npu"
        ):
            afd_config = _get_afd_config(self.vllm_config)
            if afd_config is not None and (
                afd_config.connector == HCCL_P2P_CONNECTOR
                or (afd_config.connector == WINDOW_CONNECTOR and afd_config.role == "ffn")
            ):
                # Lazy worker-backend loading preserves UniProc/Ray isolation;
                # only this failed NPU management path needs the MP class.
                from vllm.v1.executor.multiproc_executor import MultiprocExecutor

                executor = self.model_executor
                if isinstance(executor, MultiprocExecutor):
                    executor.is_failed = True
                    if afd_config.role == "ffn":
                        self._afd_ffn_rpc_failed = True
                    failure_callback = executor.failure_callback
                    executor.failure_callback = None
                    if failure_callback is not None:
                        try:
                            failure_callback()
                        except BaseException:
                            # Preserve the original RPC error even if either
                            # notification or best-effort logging also fails.
                            with suppress(BaseException):
                                core_module.logger.exception(
                                    "AFD profiler fatal notification failed; "
                                    "preserving the original RPC failure"
                                )
        raise
    # ### PATCH END: profiler RPC failure ownership


# Patch reason: AFD FFN daemon engines skip scheduler/KV setup, so upstream
# shutdown can touch attributes that were intentionally not initialized.
# Patch functionality: stops the connector worker loop and shuts down the model
# executor for AFD FFN engines while preserving upstream shutdown for non-AFD
# engines.
# HCCL cleanup failures preserve an active ordinary engine failure. Failed
# executor shutdown skips subsequent global group destruction until process exit.
# HCCL completion logs distinguish acknowledged peer STOP and successful native
# resource teardown; errors and interrupts do not advertise a clean exit. Remove
# these diagnostics when native headless lifecycle exposes equivalent results.
# Signature: matches upstream; no added parameters.
def shutdown(self):
    # ### PATCH START: AFD FFN EngineCore shutdown
    # Stop the connector-driven worker loop before shutting down the executor;
    # scheduler/KV state may not exist for FFN daemon engines.
    if _is_afd_ffn_engine(self):
        active_error = sys.exc_info()[1]
        afd_config = _get_afd_config(self.vllm_config)
        try:
            # A timed-out/partial management collective leaves untagged replies.
            # Native executor shutdown closes death pipes and owns process
            # termination; sending a further STOP RPC could consume stale data.
            if not self._afd_ffn_rpc_failed:
                _stop_ffn_worker_loop(self)
            model_executor = getattr(self, "model_executor", None)
            if model_executor is not None:
                model_executor.shutdown()
            with suppress(Exception):
                gc.unfreeze()
            core_module.cleanup_dist_env_and_memory()
            if (
                not self._afd_ffn_rpc_failed
                and self._afd_hccl_peer_stop_complete
                and (
                    active_error is None
                    or isinstance(active_error, SystemExit)
                    and active_error.code in (None, 0)
                )
            ):
                core_module.logger.info("AFD HCCL FFN engine cleanup complete.")
        except Exception:
            if (
                afd_config is None
                or afd_config.connector != HCCL_P2P_CONNECTOR
                or not isinstance(active_error, Exception)
            ):
                raise
            # Native run_engine_core calls shutdown from finally. Preserve its
            # active terminal failure; a failed worker shutdown must not lead
            # to destroying groups that its receive thread may still use.
            core_module.logger.exception(
                "HCCL FFN cleanup failed; preserving the active engine failure"
            )
        return
    # ### PATCH END: AFD FFN EngineCore shutdown

    core_module.logger.debug_once("[shutdown] EngineCore: tearing down local resources")
    self.structured_output_manager.clear_backend()
    if self.model_executor:
        self.model_executor.shutdown()
    if self.scheduler:
        self.scheduler.shutdown()

    # Undo the gc.freeze() from __init__ so that the objects allocated
    # during engine startup (model weights, KV caches, etc.) become
    # visible to the garbage collector again. Without this, deleting
    # the engine in-process (e.g. unit tests) leaks GPU memory.
    gc.unfreeze()
    # Tear down distributed state initialized in this EngineCore process
    # before it exits and release cached memory.
    core_module.cleanup_dist_env_and_memory()
    core_module.logger.debug_once(
        "[shutdown] EngineCore: local resource teardown complete"
    )


# Patch reason: late-loaded AFD FFN EngineCore paths may ask for KV cache setup
# even though FFN daemons do not own request KV blocks.
# Patch functionality: returns a minimal KV-cache-shaped result for AFD FFN
# configs while preserving upstream KV cache initialization for non-AFD configs.
# DSpark PD also retains the per-layer worker schema for scheduler tickets.
# Signature: matches upstream; no added parameters.
@core_module.instrument(span_name="Prepare model")
def _initialize_kv_caches(self, vllm_config: VllmConfig) -> KVCacheConfig:
    # ### PATCH START: AFD FFN late-loaded KV cache bypass
    # FFN daemon engines do not schedule requests or own KV cache blocks, but
    # late-loaded paths still need a minimal KV cache config-shaped result.
    if _is_afd_ffn_config(vllm_config):
        _prepare_late_loaded_ffn_engine_core(self, vllm_config)
        return _AFDFFNKVCacheConfig()
    # ### PATCH END: AFD FFN late-loaded KV cache bypass

    # ### PATCH START: NPU KV cache utils patch hook
    if vllm_config.device_config.device_type == "npu":
        import vllm_ascend.patch.platform.patch_kv_cache_utils  # noqa: F401
    # ### PATCH END: NPU KV cache utils patch hook

    start = time.time()

    # register all kvcache specs in enginecore process.
    core_module.register_all_kvcache_specs(vllm_config)

    # Get all kv cache needed by the model
    kv_cache_specs = self.model_executor.get_kv_cache_specs()

    # Some layers (e.g. Prefix LM attention) run non-causally and tag their
    # KV cache spec with ``non_causal=True``. The specs are collected here in
    # the engine-core process (the same process that builds the scheduler),
    # so this is the multiproc-safe place to translate that layer-level
    # signal into a scheduling policy: chunked prefill and prefix caching
    # both assume causal attention and would corrupt non-causal prefill.
    if any(
        getattr(spec, "non_causal", False)
        for worker_specs in kv_cache_specs
        for spec in worker_specs.values()
    ):
        if vllm_config.scheduler_config.enable_chunked_prefill:
            core_module.logger.info(
                "Disabling chunked prefill: model has non-causal attention layers."
            )
            vllm_config.scheduler_config.enable_chunked_prefill = False
        if vllm_config.cache_config.enable_prefix_caching:
            core_module.logger.info(
                "Disabling prefix caching: model has non-causal attention layers."
            )
            vllm_config.cache_config.enable_prefix_caching = False

    # Resolve the KV cache layout before memory profiling: workers that
    # capture full cudagraphs initialize a minimal KV cache during it.
    # Attention-free models resolve the default so layout reads never precede
    # resolution.
    layout = core_module.resolve_kv_cache_layout(
        vllm_config,
        self.model_executor.get_supported_kv_cache_layouts(),
        [s for specs in kv_cache_specs for s in specs.values()],
    )
    self.model_executor.set_kv_cache_layout(layout.name)

    has_kv_cache = any(kv_cache_spec for kv_cache_spec in kv_cache_specs)
    if has_kv_cache:
        if core_module.envs.VLLM_ELASTIC_EP_SCALE_UP_LAUNCH:
            # NOTE(yongji): should already be set
            # during _eep_scale_up_before_kv_init
            assert self.available_gpu_memory_for_kv_cache > 0
            available_gpu_memory = [self.available_gpu_memory_for_kv_cache] * len(
                kv_cache_specs
            )
        else:
            # Profiles the peak memory usage of the model to determine how
            # much memory can be allocated for kv cache.
            available_gpu_memory = self.model_executor.determine_available_memory()
            self.available_gpu_memory_for_kv_cache = available_gpu_memory[0]
    else:
        # Attention free models don't need memory for kv cache
        available_gpu_memory = [0] * len(kv_cache_specs)

    assert len(kv_cache_specs) == len(available_gpu_memory)

    # Track max_model_len before KV cache config to detect auto-fit changes
    max_model_len_before = vllm_config.model_config.max_model_len

    kv_cache_configs = core_module.get_kv_cache_configs(
        vllm_config, kv_cache_specs, available_gpu_memory
    )
    for kv_cache_config in kv_cache_configs:
        kv_cache_config.kv_cache_layout = vllm_config.cache_config.kv_cache_layout

    # If auto-fit reduced max_model_len, sync the new value to workers.
    # This is needed because workers were spawned before memory profiling
    # and have the original (larger) max_model_len cached.
    max_model_len_after = vllm_config.model_config.max_model_len
    if max_model_len_after != max_model_len_before:
        self.collective_rpc("update_max_model_len", args=(max_model_len_after,))

    scheduler_kv_cache_config = core_module.generate_scheduler_kv_cache_config(
        kv_cache_configs
    )
    # ### PATCH START: keep the DSpark PD worker schema at the scheduler seam
    if (
        vllm_config.device_config.device_type == "npu"
        and vllm_config.kv_transfer_config is not None
    ):
        from afd_plugin.compat.npu.runtime_config import uses_deepseek_v41_dspark_pd

        if uses_deepseek_v41_dspark_pd(vllm_config):
            from afd_plugin.compat.npu.dspark_pd import draft_schema_digest

            # The scheduler's representative spec loses per-layer details.
            # Bind the ticket to the same full schema the workers register.
            schemas = {draft_schema_digest(vllm_config, cfg) for cfg in kv_cache_configs}
            if len(schemas) != 1:
                raise ValueError("DSpark PD requires one worker KV schema per engine")
            scheduler_kv_cache_config.afd_dspark_schema_digest = schemas.pop()
    # ### PATCH END: keep the DSpark PD worker schema at the scheduler seam
    vllm_config.cache_config.num_gpu_blocks = scheduler_kv_cache_config.num_blocks
    kv_cache_groups = scheduler_kv_cache_config.kv_cache_groups
    if kv_cache_groups:
        # Exclude groups that opt out of prefix caching (e.g. GLM-5.3-Flash
        # kpool tail, a 1-block/req scratch buffer with block_size=kpool):
        # their small block_size would otherwise drag the global block_size
        # below the real allocator block size and desync it from mamba.
        participating = [
            g.kv_cache_spec.block_size
            for g in kv_cache_groups
            if g.kv_cache_spec.prefix_cacheable
        ]
        vllm_config.cache_config.block_size = min(
            participating
            if participating
            else [g.kv_cache_spec.block_size for g in kv_cache_groups]
        )
        core_module.update_kv_cache_capacity(vllm_config, scheduler_kv_cache_config)

    vllm_config.validate_block_size()

    self.model_executor.initialize_from_config(kv_cache_configs)
    if not core_module.envs.VLLM_ELASTIC_EP_SCALE_UP_LAUNCH:
        self.model_executor.compile_or_warm_up_model()

    elapsed = time.time() - start
    compile_time = vllm_config.compilation_config.compilation_time
    encoder_compile_time = vllm_config.compilation_config.encoder_compilation_time
    if encoder_compile_time > 0:
        core_module.logger.info_once(
            "init engine (profile, create kv cache, warmup model) took "
            "%.2f s (compilation: %.2f s — language_model: %.2f s, "
            "encoder: %.2f s)",
            elapsed,
            compile_time + encoder_compile_time,
            compile_time,
            encoder_compile_time,
        )
    elif compile_time > 0:
        core_module.logger.info_once(
            "init engine (profile, create kv cache, warmup model) took "
            "%.2f s (compilation: %.2f s)",
            elapsed,
            compile_time,
        )
    else:
        core_module.logger.info_once(
            "init engine (profile, create kv cache, warmup model) took %.2f s",
            elapsed,
        )
    return scheduler_kv_cache_config


# Patch reason: AFD FFN ranks run a connector daemon, so the native busy loops
# must not drive request scheduling on FFN engines.
# Patch functionality: diverts AFD FFN engines to the connector loop while
# preserving the target upstream tag's normal busy loops for all other engines.
# vLLM 0.30.0 publishes DP load-balancer request counts from the base busy
# loop itself, so no AFD async-Attention loop is layered on top anymore.
# Signature: matches upstream; no added parameters.
@core_module.fault_tolerant_wrapper
def run_busy_loop(self):
    # ### PATCH START: AFD FFN connector busy loop
    # FFN ranks run the connector server loop and poll worker-side failures
    # instead of executing vLLM's normal request scheduling loop.
    if _is_afd_ffn_engine(self):
        result = _run_ffn_busy_loop(self, core_module)
        return result
    # ### PATCH END: AFD FFN connector busy loop

    if isinstance(self, core_module.DPEngineCoreProc):
        """Core busy loop of the EngineCore for data parallel case."""

        # Loop until process is sent a SIGINT or SIGTERM
        while self._handle_shutdown():
            # 1) Poll the input queue until there is work to do.
            was_running = self.engines_running
            self._process_input_queue()
            # Publish request counts before and after GPU step to ensure freshness.
            self._maybe_publish_request_counts()

            if self.eep_scaling_state is not None:
                state = self.eep_scaling_state
                if state.commit_requested or not state.is_ready_for_switch():
                    state.progress()
                if state.is_complete():
                    if state.worker_type == "removing":
                        raise SystemExit
                    self.process_input_queue_block = True
                    self.eep_scaling_state = None
                elif not state.commit_requested and state.is_ready_for_switch():
                    self.process_input_queue_block = True

            executed = self._process_engine_step()
            self._maybe_publish_request_counts()

            local_unfinished_reqs = self.scheduler.has_unfinished_requests()
            if not executed:
                if not local_unfinished_reqs and not self.engines_running:
                    # All engines are idle.
                    continue

                # Execute a dummy pass when no ready requests ran, unless the
                # engine is sleeping.
                elif not self.model_executor.is_sleeping:
                    with self.capture_iteration_details(None) as iteration_details:
                        self.execute_dummy_batch()
                    if iteration_details is not None and not self.has_coordinator:
                        stats = self._make_iteration_details_stats(iteration_details)
                        self.output_queue.put_nowait(
                            (
                                0,
                                core_module.EngineCoreOutputs(
                                    scheduler_stats=stats,
                                ),
                            )
                        )

            # 3) All-reduce operation to determine global unfinished reqs.
            self.engines_running = self._has_global_unfinished_reqs(
                local_unfinished_reqs
            )

            if not self.engines_running:
                if self.dp_rank == 0 or not self.has_coordinator:
                    # Notify client that we are pausing the loop.
                    core_module.logger.debug(
                        "Wave %d finished, pausing engine loop.", self.current_wave
                    )
                    # In the coordinator case, dp rank 0 sends updates to the
                    # coordinator. Otherwise (offline spmd case), each rank
                    # sends the update to its colocated front-end process.
                    client_index = -1 if self.has_coordinator else 0
                    self.output_queue.put_nowait(
                        (
                            client_index,
                            core_module.EngineCoreOutputs(
                                wave_complete=self.current_wave
                            ),
                        )
                    )
                # Increment wave count and reset step counter.
                self.current_wave += 1
                self.step_counter = 0
            elif (
                not was_running
                and self.has_coordinator
                and self.dp_rank == 0
                and not self.pending_pause
            ):
                # Mirror of the wave_complete notification above: the
                # coordinator must observe this edge too rather than assume
                # that a START_DP_WAVE it sent was acted upon, since a paused
                # engine discards it.
                self.output_queue.put_nowait(
                    (-1, core_module.EngineCoreOutputs(start_wave=self.current_wave))
                )

        raise SystemExit

    """Core busy loop of the EngineCore."""
    while self._handle_shutdown():
        # 1) Poll the input queue until there is work to do.
        self._process_input_queue()
        # Publish request counts before and after GPU step to ensure freshness.
        self._maybe_publish_request_counts()
        # 2) Step the engine core and return the outputs.
        self._process_engine_step()
        self._maybe_publish_request_counts()

    raise SystemExit


class _AFDFFNKVCacheConfig:
    kv_cache_groups: list[Any] = []


class _AFDFFNNoopScheduler:
    # A cold FFN engine loads the patches mid-native-init and then runs on
    # with this noop, so it must mirror every scheduler member upstream
    # touches after KV-cache setup.
    connector = None
    ec_connector = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def get_kv_connector(self) -> None:
        return None

    def get_kv_event_publisher_config(self) -> None:
        return None

    def get_ec_connector(self) -> None:
        return None

    def shutdown(self) -> None:
        return None

    def has_requests(self) -> bool:
        return False

    def has_unfinished_requests(self) -> bool:
        return False

    def get_num_unfinished_requests(self) -> int:
        return 0

    def finish_requests(self, *args: Any, **kwargs: Any) -> list[Any]:
        return []


def _initialize_ffn_engine_core(
    self,
    core_module: Any,
    vllm_config: VllmConfig,
    executor_class: type[Executor],
    log_stats: bool,
    executor_fail_callback: Callable | None,
) -> None:
    try:
        from vllm.plugins import load_general_plugins

        load_general_plugins()
    except Exception:
        core_module.logger.debug(
            "AFD FFN EngineCore could not reload vLLM plugins",
            exc_info=True,
        )

    afd_config = _get_afd_config(vllm_config)
    self.vllm_config = vllm_config
    self.afd_config = afd_config
    self.log_stats = log_stats
    self._afd_hccl_peer_stop_complete = False
    self._afd_ffn_rpc_failed = False

    with suppress(Exception):
        vllm_config.afd_config = afd_config

    parallel_config = getattr(vllm_config, "parallel_config", None)
    local_dp_rank = getattr(parallel_config, "data_parallel_rank_local", 0)
    if not local_dp_rank:
        version = getattr(core_module, "VLLM_VERSION", "unknown")
        core_module.logger.info(
            "Initializing an AFD FFN V1 engine (v%s) with config: %s",
            version,
            vllm_config,
        )

    self.model_executor = executor_class(vllm_config)
    self._pooler_config_logged = False
    if executor_fail_callback is not None:
        self.model_executor.register_failure_callback(executor_fail_callback)

    cache_config = getattr(vllm_config, "cache_config", None)
    if cache_config is not None:
        cache_config.num_gpu_blocks = 0
        cache_config.num_cpu_blocks = 0

    # These attributes let common shutdown/debug utility paths tolerate the
    # intentionally skipped KV/scheduler initialization. The noop scheduler
    # (not None) is required: the native ready handshake calls
    # scheduler.get_kv_event_publisher_config() unconditionally.
    self.available_gpu_memory_for_kv_cache = -1
    self.structured_output_manager = None
    self.scheduler = _AFDFFNNoopScheduler()
    self.mm_receiver_cache = None
    self.batch_queue_size = 0
    self.batch_queue = None
    self.request_block_hasher = None
    self.aborts_queue = queue.Queue()
    self._idle_state_callbacks = []
    self.use_spec_decode = False
    self.is_pooling_model = False
    self.is_ec_consumer = True


def _prepare_late_loaded_ffn_engine_core(
    self,
    vllm_config: VllmConfig,
) -> None:
    afd_config = _get_afd_config(vllm_config)
    self.afd_config = afd_config
    self._afd_hccl_peer_stop_complete = False
    self._afd_ffn_rpc_failed = False
    with suppress(Exception):
        vllm_config.afd_config = afd_config

    cache_config = getattr(vllm_config, "cache_config", None)
    if cache_config is not None:
        cache_config.num_gpu_blocks = 0
        cache_config.num_cpu_blocks = 0
        with suppress(Exception):
            cache_config.enable_prefix_caching = False

    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    if scheduler_config is not None:
        with suppress(Exception):
            scheduler_config.enable_chunked_prefill = False
        with suppress(Exception):
            scheduler_config.get_scheduler_cls = lambda: _AFDFFNNoopScheduler


def _process_npu_ffn_control_requests(engine: core_module.EngineCoreProc) -> None:
    """Drain native management requests without entering the FFN scheduler."""
    types = core_module.EngineCoreRequestType
    while True:
        try:
            request_type, request = engine.input_queue.get_nowait()
        except queue.Empty:
            return
        if request_type in (types.UTILITY, types.WAKEUP, types.EXECUTOR_FAILED):
            engine._handle_client_request(request_type, request)
        else:
            core_module.logger.warning(
                "Ignoring unsupported NPU FFN request %s", request_type
            )


# Plugin-owned daemon loop reached by the patched native run_busy_loop. The
# existing executor and management thread also own the explicitly configured
# local profiler endpoint; default execution creates no listener. Remove that
# adapter when native headless EngineCore offers an external fixed profiler API.
def _run_ffn_busy_loop(self, core_module: Any) -> None:
    afd_config = _get_afd_config(self.vllm_config)
    uses_hccl = afd_config is not None and afd_config.connector == HCCL_P2P_CONNECTOR
    started = False
    peer_stopped = False
    profiler_control = None
    if uses_hccl:
        self.process_input_queue_block = False
    try:
        # ### PATCH START: explicitly owned headless F profiler management
        # This plugin helper owns the existing F executor and management thread.
        # Bind before worker startup so an invalid explicit socket cannot leave
        # a running worker behind. Disabled mode performs no socket operations.
        profiler_control = create_ffn_profiler_control(
            self.vllm_config, self.model_executor
        )
        # ### PATCH END: explicitly owned headless F profiler management
        try:
            self.model_executor.collective_rpc("start_ffn_server_loop")
        except BaseException:
            if uses_hccl:
                self._afd_ffn_rpc_failed = True
            raise
        started = True
        # Emit readiness only after the collective start RPC succeeded; the
        # worker connector loop may not be ready to receive before this point.
        core_module.logger.info(
            "AFD FFN EngineCore started; workers run connector loop."
        )
        while True:
            if uses_hccl:
                if not self._handle_shutdown():
                    break
                # Keep native management RPCs and executor failure messages
                # live while the worker thread owns connector computation.
                self._process_input_queue()
                # ### PATCH START: fixed profiler requests to this F executor
                if profiler_control is not None:
                    profiler_control.poll()
                # ### PATCH END: fixed profiler requests to this F executor
                # HCCL STOP ends the service thread without raising an error.
                # Each DP core polls only its own executor's workers. All of
                # them must report STOP before this core can exit cleanly.
                executor_world_size = self.vllm_config.parallel_config.world_size
                try:
                    statuses = self.model_executor.collective_rpc(
                        "poll_hccl_ffn_service"
                    )
                except BaseException:
                    self._afd_ffn_rpc_failed = True
                    raise
                if len(statuses) != executor_world_size or any(
                    type(status) is not bool for status in statuses
                ):
                    raise RuntimeError(
                        "HCCL FFN status RPC must return one boolean per executor "
                        f"worker (expected {executor_world_size})"
                    )
                if not any(statuses):
                    self.shutdown_state = core_module.EngineShutdownState.SHUTTING_DOWN
                    peer_stopped = True
                    break
            else:
                if not _is_running(self, core_module):
                    break
                if self.vllm_config.device_config.device_type == "npu":
                    _process_npu_ffn_control_requests(self)
                self.model_executor.collective_rpc("raise_ffn_loop_error_if_any")
            time.sleep(0.5)
    except KeyboardInterrupt:
        if self._afd_ffn_rpc_failed or (
            profiler_control is not None and profiler_control.rpc_failed
        ):
            raise
        core_module.logger.info(
            "AFD FFN EngineCore shutting down after KeyboardInterrupt"
        )
    except Exception:
        if profiler_control is not None and profiler_control.rpc_failed:
            self._afd_ffn_rpc_failed = True
        core_module.logger.exception("AFD FFN EngineCore encountered a fatal error")
        raise
    finally:
        # ### PATCH START: failed ordered management RPC channel
        # Profiler/start/poll/STOP failures can leave late untagged replies.
        # One host flag prevents more collectives; native executor shutdown
        # owns process termination. No device work or synchronization is added.
        if profiler_control is not None and profiler_control.rpc_failed:
            self._afd_ffn_rpc_failed = True
        # ### PATCH END: failed ordered management RPC channel
        # ### PATCH START: release only the owned local management endpoint
        if profiler_control is not None:
            try:
                profiler_control.close()
            except OSError:
                core_module.logger.debug(
                    "AFD FFN profiler control cleanup failed", exc_info=True
                )
        # ### PATCH END: release only the owned local management endpoint
        if started and not self._afd_ffn_rpc_failed:
            _stop_ffn_worker_loop(self, raise_errors=uses_hccl and peer_stopped)
            # ### PATCH START: acknowledged HCCL shutdown diagnostics
            if uses_hccl and peer_stopped:
                self._afd_hccl_peer_stop_complete = True
                core_module.logger.info("AFD HCCL FFN peer STOP complete.")
            # ### PATCH END: acknowledged HCCL shutdown diagnostics

    raise SystemExit


def _stop_ffn_worker_loop(self, *, raise_errors: bool = False) -> None:
    model_executor = getattr(self, "model_executor", None)
    if model_executor is None:
        return
    if self._afd_ffn_rpc_failed:
        return
    try:
        model_executor.collective_rpc("stop_ffn_server_loop")
    except BaseException as error:
        afd_config = _get_afd_config(self.vllm_config)
        if afd_config is not None and afd_config.connector == HCCL_P2P_CONNECTOR:
            self._afd_ffn_rpc_failed = True
        if raise_errors or not isinstance(error, Exception):
            raise
        core_module.logger.debug(
            "AFD FFN worker loop stop failed or was already stopped",
            exc_info=True,
        )


def _is_running(self, core_module: Any) -> bool:
    shutdown_state = getattr(self, "shutdown_state", None)
    engine_shutdown_state = getattr(core_module, "EngineShutdownState", None)
    running_state = getattr(engine_shutdown_state, "RUNNING", None)
    if shutdown_state is None or running_state is None:
        return True
    return shutdown_state == running_state


def _is_afd_ffn_engine(self) -> bool:
    return _is_afd_ffn_config(getattr(self, "vllm_config", None))


def _is_afd_ffn_config(vllm_config: VllmConfig | None) -> bool:
    config = _get_afd_config(vllm_config)
    return config is not None and config.role == "ffn"


def _get_afd_config(vllm_config: VllmConfig | None) -> AFDConfig | None:
    existing = getattr(vllm_config, "afd_config", None)
    if isinstance(existing, AFDConfig):
        return existing
    try:
        return parse_optional_afd_config(vllm_config, validate=False)
    except Exception:
        core_module.logger.debug(
            "Unable to parse AFD config from vLLM config",
            exc_info=True,
        )
        return None


if _is_target_vllm_compatible():
    core_module.EngineCore.__init__ = __init__
    core_module.EngineCore._initialize_kv_caches = _initialize_kv_caches
    core_module.EngineCore.collective_rpc = collective_rpc
    core_module.EngineCore.shutdown = shutdown
    core_module.EngineCoreProc.run_busy_loop = run_busy_loop
    core_module.DPEngineCoreProc.run_busy_loop = run_busy_loop
    core_module.logger.debug("AFD EngineCore patch applied")
else:
    core_module.logger.warning(
        "Skipping AFD EngineCore patch: vLLM %s does not match target %s",
        getattr(core_module, "VLLM_VERSION", "unknown"),
        TARGET_VLLM_VERSION,
    )


__all__: list[str] = []
