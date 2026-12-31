# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Description: NPU Attention-side worker for AFD execution.
# Create: 2026-05-25
# Note: Async transport operators are checked before device and distributed
#       initialization.
# History: 2026-05-25 create
"""NPU Attention-side worker for AFD execution."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import copy
from functools import partial
from typing import TYPE_CHECKING, Any, cast

from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
from vllm.v1.worker.workspace import init_workspace_manager
from vllm_ascend.utils import register_ascend_fla_customop
from vllm_ascend.worker.worker import NPUWorker

from afd_plugin.compat.npu import (
    apply_afd_ascend_patches_if_needed,
    fail_if_unsupported_npu_afd_features,
    fix_all2all_backend_for_afd,
    npu_afd_num_ubatches,
)
from afd_plugin.compat.npu.ops import ensure_afd_async_ops_available
from afd_plugin.compat.npu.runtime_config import configure_async_cam_dbo
from afd_plugin.config import (
    AFD_ASYNC_CONNECTOR,
    is_afd_async_dp,
    is_v41_attention,
    uses_private_engram,
)
from afd_plugin.distributed.cam_v2_pd import CAM_V2_PD_ROLE_KEY
from afd_plugin.model_executor.models.model_utils import (
    configure_afd_dspark,
    get_afd_model_config,
)
from afd_plugin.v1.fault_tolerance.worker_control_channel import RecoverCommand
from afd_plugin.v1.worker.npu import recovery
from afd_plugin.v1.worker.npu.attention_model_runner_v2 import (
    AFDNPUAttentionModelRunnerV2,
)
from afd_plugin.validation import (
    NPU_ATTENTION_WORKER_FQCN,
    assert_compatible_afd_stack,
    validate_npu_model_runner_v2_config,
)

if TYPE_CHECKING:
    import torch
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import GrammarOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.outputs import DraftTokenIds, KVConnectorOutput
    from vllm.v1.worker.worker_base import CompilationTimes

    from afd_plugin.connectors.npu.async_cam import CAMAsyncAFDConnector


def _cancelled_output(
    state: recovery.AFDRecoveryState,
    session: recovery.RecoverySession,
    req_ids: list[str],
    output: AsyncModelRunnerOutput | ModelRunnerOutput | None,
) -> ModelRunnerOutput:
    """Keep scheduler IDs and KV completions without reading sampled tokens."""
    if isinstance(output, AsyncModelRunnerOutput):
        # The D2H copy may still reference tensors owned by the native output.
        # Keep them alive until the cancellation stream and device have synced.
        with state.condition:
            if state.session is session and state.discarded_outputs is not None:
                state.discarded_outputs.append(output)
        kv = output.get_kv_connector_output()
    else:
        kv = output.kv_connector_output if output is not None else None
    return ModelRunnerOutput(req_ids=req_ids, kv_connector_output=kv)


class _RecoveryOutput(AsyncModelRunnerOutput):
    """Resolve the native future on vLLM's chosen output thread, or discard it."""

    def __init__(
        self,
        output: AsyncModelRunnerOutput,
        state: recovery.AFDRecoveryState,
        stream: torch.npu.Stream,
        req_ids: list[str],
    ) -> None:
        self.output = output
        self.state = state
        self.session = state.session
        self.stream = stream
        self.req_ids = req_ids

    def get_kv_connector_output(self) -> KVConnectorOutput | None:
        return self.output.get_kv_connector_output()

    def get_output(self) -> ModelRunnerOutput:
        try:
            with self.state.operation(self.stream, output_session=self.session):
                return self.output.get_output()
        except recovery.StepCancelledError:
            return _cancelled_output(
                self.state, self.session, self.req_ids, self.output
            )


class AFDNPUAttentionWorker(NPUWorker):
    """Attention worker that creates an AFD-aware vLLM-Ascend runner."""

    vllm_config: VllmConfig
    afd_expected_role = "attention"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        apply_afd_ascend_patches_if_needed()
        super().__init__(*args, **kwargs)

    afd_recovery: recovery.AFDRecoveryState | None = None

    @contextmanager
    def _replacement_startup(self) -> Iterator[None]:
        # CAM joins at load_model. Native initialization precedes Sentinel
        # binding, so the replacement verification RPC cannot catch these.
        runner = self.model_runner
        if self.afd_recovery is not None or runner.afd_config.change_id is None:
            yield
            return
        startup = cast("CAMAsyncAFDConnector", runner.connector).graph_startup
        if not startup.recovery:
            yield
            return
        try:
            startup.raise_if_failed()
            startup.check_deadline()
            yield
            startup.raise_if_failed()
            startup.check_deadline()
        except Exception as exc:
            startup.fail(exc)
            raise

    # Ascend 7dcdb690 NPUWorker, unchanged signature. Keep native profiling
    # and propagate replacement failures until upstream owns CAM startup.
    def determine_available_memory(self) -> int:
        # ### PATCH START: guard replacement profiling.
        with self._replacement_startup():
            return super().determine_available_memory()
        # ### PATCH END: guard replacement profiling.

    # Ascend 7dcdb690 NPUWorker, unchanged signature. Delegate KV allocation
    # under the same CAM budget until upstream exposes a startup failure hook.
    def initialize_from_config(self, kv_cache_config: KVCacheConfig) -> None:
        # ### PATCH START: guard replacement KV initialization.
        with self._replacement_startup():
            super().initialize_from_config(kv_cache_config)
        # ### PATCH END: guard replacement KV initialization.

    # Ascend 7dcdb690 NPUWorker, unchanged signature. Delegate native warmup
    # and capture until upstream can notify CAM peers of compilation failures.
    def compile_or_warm_up_model(self) -> CompilationTimes:
        # ### PATCH START: guard replacement warmup.
        with self._replacement_startup():
            return super().compile_or_warm_up_model()
        # ### PATCH END: guard replacement warmup.

    def bind_afd_recovery(self, rank: int) -> None:
        self.afd_recovery = recovery.bind_afd_recovery(self, rank)
        self._afd_req_ids: list[str] = []

    @property
    def afd_generation(self) -> int:
        return recovery.state_for(self).generation

    prepare_afd_recovery = recovery.prepare_afd_recovery
    supports_afd_candidate = recovery.supports_afd_candidate
    prepare_afd_candidate = recovery.prepare_afd_candidate
    expire_afd_candidate = recovery.expire_afd_candidate
    rebuild_afd_group = recovery.rebuild_afd_group
    verify_afd_replacement = recovery.verify_afd_replacement

    def finish_afd_execution(
        self, change_id: str, generation: int, deadline: float
    ) -> int:
        command = RecoverCommand(
            change_id, generation, self.parallel_config.data_parallel_rank, deadline
        )
        return recovery.finish_afd_execution(self, command)

    def get_afd_recovery_streams(self) -> tuple[torch.npu.Stream, ...]:
        return recovery.state_for(self).streams

    def wait_afd_execution_exit(self, command: RecoverCommand) -> None:
        recovery.state_for(self).wait_idle(command, outputs=True)

    def resume_afd_execution(self, command: RecoverCommand) -> None:
        # A cancellation between execute_model and sample_tokens leaves the
        # previous step's model state and possibly unrecorded copy events.
        command.remaining()
        runner = self.model_runner
        runner.execute_model_state = None
        # A fenced execute_model can consume the scheduler's cleanup-only
        # batch without reaching MRV2. All resident requests belong to the
        # retired generation. Return their slots before admitting new work.
        cleanup = SchedulerOutput.make_empty()
        cleanup.finished_req_ids.update(runner.req_states.req_id_to_index)
        runner.finish_requests(cleanup)
        self._afd_req_ids = []
        if runner.speculator is not None or runner.sync_spec_pp_cpu_counts:
            import torch

            runner.num_computed_tokens_event = torch.npu.Event()
        if runner.speculator is not None:
            from vllm.v1.worker.gpu.spec_decode.utils import DraftTokensHandler

            runner.speculator.input_batch = None
            runner.draft_tokens_handler = DraftTokensHandler(self.device)

    def check_afd_execution(self) -> None:
        recovery.state_for(self).check_running()

    def _run_afd_step(
        self,
        state: recovery.AFDRecoveryState,
        run: Callable[[], ModelRunnerOutput | AsyncModelRunnerOutput | None],
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | None:
        runner = self.model_runner
        streams: tuple[torch.npu.Stream, ...] = (runner.output_copy_stream,)
        if runner.speculator is not None or runner.sync_spec_pp_cpu_counts:
            streams += (runner.num_computed_tokens_stream,)
        if runner.speculator is not None:
            streams += (runner.draft_tokens_handler.copy_stream,)
        output = None
        session = state.session
        try:
            with state.operation(runner.main_stream, dependencies=streams):
                output = run()
                # Preserve None: EngineCore uses it to broadcast sample_tokens.
                # Drop non-empty old results only after native TP work ran.
                if (
                    state.ordered_finish
                    and state.command is not None
                    and output is not None
                ):
                    return _cancelled_output(state, session, self._afd_req_ids, output)
                if isinstance(output, AsyncModelRunnerOutput):
                    return _RecoveryOutput(
                        output, state, runner.output_copy_stream, self._afd_req_ids
                    )
                return output
        except recovery.StepCancelledError:
            return _cancelled_output(state, session, self._afd_req_ids, output)

    # Ascend 7dcdb690 NPUWorker, unchanged signature. Delegate native forward
    # under the CAM fence until the executor can retire a session's outputs.
    def execute_model(
        self, scheduler_output: SchedulerOutput
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | None:
        # ### PATCH START: preserve request identity across the execution fence.
        state = self.afd_recovery
        if state is None:
            return super().execute_model(scheduler_output)
        # Async scheduling may issue the paired sample RPC even if this
        # execution was already fenced. Both need this exact set of IDs.
        self._afd_req_ids = list(scheduler_output.num_scheduled_tokens)
        return self._run_afd_step(
            state, partial(super().execute_model, scheduler_output)
        )
        # ### PATCH END: preserve request identity across the execution fence.

    # Ascend 7dcdb690 NPUWorker, unchanged signature. Keep native sampling
    # paired with forward until the executor fences both as a single step.
    def sample_tokens(
        self, grammar_output: GrammarOutput
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput:
        # ### PATCH START: fence the paired sample and its output copy.
        state = self.afd_recovery
        if state is None:
            return super().sample_tokens(grammar_output)
        output = self._run_afd_step(
            state, partial(super().sample_tokens, grammar_output)
        )
        # vLLM also uses None to relay an earlier failed execute_model RPC.
        return output
        # ### PATCH END: fence the paired sample and its output copy.

    # vLLM 62d4bc3c GPUWorker (inherited), unchanged signature. Delegate the
    # draft copy until native output fencing also covers deferred token reads.
    def take_draft_token_ids(self) -> DraftTokenIds | None:
        # ### PATCH START: reject reads from the retired draft stream.
        state = self.afd_recovery
        if state is None:
            return super().take_draft_token_ids()
        try:
            with state.operation(
                self.model_runner.draft_tokens_handler.copy_stream,
                output_session=state.session,
            ):
                tokens = super().take_draft_token_ids()
                # Ordered cancellation can begin while D2H is completing.
                # Do not pass that generation's drafts back to the scheduler.
                with state.condition:
                    return tokens if state.command is None else None
        except recovery.StepCancelledError:
            return None
        # ### PATCH END: reject reads from the retired draft stream.

    def _init_worker_distributed_environment(self) -> None:
        config = self.vllm_config
        engram = config.engram_config
        dspark = getattr(config.speculative_config, "method", None) == "dspark"
        if not (
            engram is not None
            and config.parallel_config.data_parallel_size > 1
            and config.parallel_config.tensor_parallel_size == 1
            and is_v41_attention(config)
            and is_afd_async_dp(config)
            and ((dspark and not engram.cpu_offload) or uses_private_engram(config))
            and not engram.dp_shared_memory
            and not engram.embedding_across_dp
        ):
            return super()._init_worker_distributed_environment()

        # Async A ranks can be idle independently. A sharded Engram table would
        # require every rank to enter the same hash gather on each forward.
        # Suppress only Engram group creation, then load a full table per A.
        group_config = copy(config)
        group_config.engram_config = None
        self.vllm_config = group_config
        try:
            super()._init_worker_distributed_environment()
        finally:
            self.vllm_config = config

    def init_device(self) -> None:
        afd_config = assert_compatible_afd_stack(
            self.vllm_config,
            caller="AFDNPUAttentionWorker.init_device",
            expected_role="attention",
            expected_worker_qualname_override=NPU_ATTENTION_WORKER_FQCN,
        )
        configure_async_cam_dbo(self.vllm_config)
        fix_all2all_backend_for_afd(self.vllm_config)
        validate_npu_model_runner_v2_config(
            self.vllm_config,
            expected_role="attention",
            device_type="npu",
        )

        fail_if_unsupported_npu_afd_features(self.vllm_config, afd_config=afd_config)
        self.model_config = self.vllm_config.model_config = get_afd_model_config(
            self.vllm_config.model_config,
            device_type="npu",
        )
        configure_afd_dspark(self.vllm_config)

        if afd_config.connector == AFD_ASYNC_CONNECTOR:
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
        self.model_runner = AFDNPUAttentionModelRunnerV2(
            self.vllm_config,
            self.device,
        )


__all__ = ["AFDNPUAttentionWorker"]
