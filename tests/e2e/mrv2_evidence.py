# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Test-only counters for completed GPU/NPU graph and two-stage DBO execution.

Native RPC resets each named window; a marker arms FFN for that same window.
Attention reports after evaluation; FFN reports through its existing health
RPC. Its daemon does not service HTTP RPC. The standalone FFN service has no
Worker or health RPC: ``tests.e2e.ffn_service_evidence`` installs the same
probe there and polls ``flush_ffn_service_evidence``.
Shared vLLM target: 770a0d5eab903ce8c34f7fd24334cb190dabae94 (0.36.0).
Ascend target: 86f638ed289d480cac305f2a94b1fdbfbe74f3b5.
Remove these wrappers when upstream exposes equivalent live Attention/FFN
replay and microbatch counters.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

from vllm.distributed import get_tensor_model_parallel_rank
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from afd_plugin.v1.worker.cuda_graph import AFDGraphRunMode, make_ffn_graph_key

if current_platform.device_type == "npu":
    from afd_plugin.v1.worker.npu import ffn_model_runner, ffn_worker

    FFN_RUNNER = ffn_model_runner.AFDNPUFFNModelRunner
    FFN_WORKER = ffn_worker.AFDNPUFFNWorker
else:
    from afd_plugin.v1.worker import ffn_model_runner, ffn_worker

    FFN_RUNNER = ffn_model_runner.GPUFFNModelRunner
    FFN_WORKER = ffn_worker.AFDFFNWorker

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch
    from vllm.config import VllmConfig
    from vllm.forward_context import DPMetadata
    from vllm.sequence import IntermediateTensors
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from afd_plugin.connectors import AFDDPMetadata

__all__ = ["Worker", "flush_ffn_service_evidence"]

DBO_NUM_STAGES = 2
MRV2_EVIDENCE_START_ENV = "AFD_E2E_MRV2_EVIDENCE_START"
ExecutionLayout = tuple[tuple[int, tuple[int, ...]], ...]


@dataclass
class _ExecutionCounts:
    graph_replays: int = 0
    two_stage_steps: int = 0
    two_stage_graph_replays: int = 0
    two_stage_layouts: set[ExecutionLayout] = field(default_factory=set)
    consecutive_graph_layouts: set[ExecutionLayout] = field(default_factory=set)
    previous_replay_layout: ExecutionLayout | None = None

    def record(self, replayed: bool, layout: ExecutionLayout | None) -> None:
        self.graph_replays += int(replayed)
        if layout is not None:
            self.two_stage_steps += 1
            self.two_stage_layouts.add(layout)
            self.two_stage_graph_replays += int(replayed)
            if replayed and layout == self.previous_replay_layout:
                self.consecutive_graph_layouts.add(layout)
        self.previous_replay_layout = layout if replayed else None


def _install_probes() -> tuple[type, Callable[[], None]]:
    counts = _ExecutionCounts()
    counts_lock = Lock()
    armed = False
    ffn_in_flight = False
    window = ""
    start_marker = Path(os.environ[MRV2_EVIDENCE_START_ENV])
    complete_marker = start_marker.with_name("evaluation-complete")
    attention_replayed = False
    ffn_mode: AFDGraphRunMode | None = None
    ffn_vllm_config: VllmConfig | None = None
    native_execute = GPUModelRunner.execute_model
    native_replay = ModelCudaGraphManager.run_fullgraph
    ffn_execute = FFN_RUNNER.execute_model
    ffn_check = FFN_WORKER.raise_ffn_loop_error_if_any
    select_mode = ffn_model_runner.graph_run_mode

    def log_execution_evidence(
        vllm_config: VllmConfig, *, only_if_armed: bool = False
    ) -> None:
        nonlocal armed, counts
        with counts_lock:
            # A returned native call may still be waiting to submit its
            # counters. Retry on the next existing health RPC; never wait for
            # execution while holding this lock.
            if ffn_in_flight or (only_if_armed and not armed):
                return
            armed = False
            # All writers use this lock. Detach the completed window so its
            # counters/sets stay immutable while encoding and writing stdout.
            snapshot = counts
            counts = _ExecutionCounts()
        layouts = json.dumps(
            {
                "two_stage": sorted(snapshot.two_stage_layouts),
                "consecutive_graph": sorted(snapshot.consecutive_graph_layouts),
            },
            separators=(",", ":"),
        )
        # Native worker log decoration splits print's body/newline writes.
        # Keep the frame together; stdout also bypasses logging-level filters.
        sys.stdout.write(
            "AFD E2E execution: "
            f"window={window} "
            f"dp_rank={vllm_config.parallel_config.data_parallel_rank} "
            f"tp_rank={get_tensor_model_parallel_rank()} "
            f"graph_replays={snapshot.graph_replays} "
            f"two_stage_steps={snapshot.two_stage_steps} "
            f"two_stage_graph_replays={snapshot.two_stage_graph_replays} "
            f"layouts={layouts}\n",
        )
        sys.stdout.flush()

    class Worker:
        """Native worker extension; counters are private to this worker process."""

        vllm_config: VllmConfig

        def afd_reset_execution_evidence(
            self, evaluation_window: str = "evaluation"
        ) -> None:
            nonlocal counts, armed, window
            with counts_lock:
                counts = _ExecutionCounts()
                window = evaluation_window
                armed = True

        def afd_log_execution_evidence(self) -> None:
            log_execution_evidence(self.vllm_config)

    @wraps(native_replay)
    # Patch reason: configured graph mode does not prove replay occurred.
    # Patch functionality: observe completed native FULL replay unchanged.
    # Signature/source: ModelCudaGraphManager.run_fullgraph at vLLM 770a0d5e,
    # vllm/v1/worker/gpu/cudagraph_utils.py. Delegation is observation-only.
    def replay(
        self, desc: BatchExecutionDescriptor
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]] | IntermediateTensors:
        result = native_replay(self, desc)
        # ### PATCH START: observe completed native replay.
        nonlocal attention_replayed
        attention_replayed = True
        # ### PATCH END: observe completed native replay.
        return result

    @wraps(native_execute)
    # Patch reason: graph/DBO configuration alone can pass accuracy via eager.
    # Patch functionality: count completed live replay and nonempty microbatches.
    # Signature/source: GPUModelRunner.execute_model at vLLM 770a0d5e,
    # vllm/v1/worker/gpu/model_runner.py. Delegation is observation-only.
    def execute(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        is_profile: bool = False,
        context_len: int = 0,
        valid_dummy_state_slots: bool = False,
        randomize_inputs: bool = False,
    ) -> ModelRunnerOutput | IntermediateTensors | None:
        # ### PATCH START: reset replay observation for this step.
        nonlocal attention_replayed
        attention_replayed = False
        # ### PATCH END: reset replay observation for this step.
        result = native_execute(
            self,
            scheduler_output,
            intermediate_tensors,
            dummy_run,
            skip_attn_for_dummy_run,
            is_profile,
            context_len,
            valid_dummy_state_slots,
            randomize_inputs=randomize_inputs,
        )
        # ### PATCH START: count only completed evaluation work.
        with counts_lock:
            metadata = self._afd_pending_metadata
            if armed and not (dummy_run or is_profile) and metadata is not None:
                real_tokens = metadata.tokens_unpadded_lens
                if any(count > 0 for count in real_tokens):
                    layout: ExecutionLayout | None = None
                    if metadata.num_stages == DBO_NUM_STAGES and all(
                        count > 0 for count in real_tokens
                    ):
                        dp_size = (
                            1
                            if self.afd_config.async_dp
                            else self.vllm_config.parallel_config.data_parallel_size
                        )
                        layout = tuple(
                            (stage, (tokens,) * dp_size)
                            for stage, tokens in enumerate(metadata.tokens_lens)
                        )
                    counts.record(attention_replayed, layout)
                else:
                    counts.previous_replay_layout = None
            else:
                counts.previous_replay_layout = None
        # ### PATCH END: count only completed evaluation work.
        return result

    @wraps(select_mode)
    # Patch reason: FFN replay is selected in the connector-driven runtime.
    # Patch functionality: observe the actual selection without recomputing it.
    # Signature/source: afd_plugin.v1.worker.cuda_graph.graph_run_mode.
    # Delegation is observation-only; remove with the FFN execution probe.
    def mode(
        *,
        is_warmup: bool,
        is_graph_capturing: bool,
        is_graph_replaying: bool,
        graph_enabled: bool,
        graph_exists: bool,
    ) -> AFDGraphRunMode:
        # ### PATCH START: observe native FFN mode selection.
        nonlocal ffn_mode
        ffn_mode = select_mode(
            is_warmup=is_warmup,
            is_graph_capturing=is_graph_capturing,
            is_graph_replaying=is_graph_replaying,
            graph_enabled=graph_enabled,
            graph_exists=graph_exists,
        )
        return ffn_mode
        # ### PATCH END: observe native FFN mode selection.

    def arm_ffn() -> None:
        # ### PATCH START: arm once for each explicitly named evaluation window.
        nonlocal counts, armed, window
        next_window = start_marker.read_text() if start_marker.exists() else ""
        if next_window and next_window != window:
            with counts_lock:
                counts = _ExecutionCounts()
                window = next_window
                armed = True
        # ### PATCH END: arm once for each explicitly named evaluation window.

    def record_ffn(dp_metadata_list, is_warmup, is_graph_capturing) -> None:
        # ### PATCH START: count completed live FFN work.
        live = not (is_warmup or is_graph_capturing)
        replayed = ffn_mode is AFDGraphRunMode.REPLAY
        with counts_lock:
            if armed and live:
                assert dp_metadata_list is not None and ffn_mode is not None
                layout = (
                    make_ffn_graph_key(dp_metadata_list)
                    if len(dp_metadata_list) == DBO_NUM_STAGES
                    else None
                )
                counts.record(replayed, layout)
            else:
                counts.previous_replay_layout = None
        # ### PATCH END: count completed live FFN work.

    @wraps(ffn_execute)
    # Patch reason: Attention replay does not prove matching FFN replay ran.
    # Patch functionality: count FFN work only after the real call returns.
    # Signature/source: afd_plugin.v1.worker.ffn_model_runner.execute_model.
    # Delegation is observation-only; remove when FFN exposes equivalent counts.
    def execute_ffn(
        self,
        scheduler_output: SchedulerOutput | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
        *,
        dp_metadata_list: dict[int, DPMetadata | AFDDPMetadata] | None = None,
        is_graph_capturing: bool = False,
        is_warmup: bool = False,
        is_graph_replaying: bool = False,
    ) -> None:
        nonlocal ffn_in_flight, armed, ffn_vllm_config
        # The standalone FFN service reports with its runner's config.
        ffn_vllm_config = self.vllm_config
        arm_ffn()
        with counts_lock:
            ffn_in_flight = True
        try:
            ffn_execute(
                self,
                scheduler_output,
                intermediate_tensors,
                dp_metadata_list=dp_metadata_list,
                is_graph_capturing=is_graph_capturing,
                is_warmup=is_warmup,
                is_graph_replaying=is_graph_replaying,
            )
            record_ffn(dp_metadata_list, is_warmup, is_graph_capturing)
        except BaseException:
            with counts_lock:
                armed = False
            raise
        finally:
            with counts_lock:
                ffn_in_flight = False

    @wraps(ffn_execute)
    # Patch reason: sync NPU FFN has a profile argument in its concrete API.
    # Patch functionality: count completed connector-driven work in the same
    # evaluation window as Attention. Signature matches AFDNPUFFNModelRunner
    # execute_model. Observation only; remove with the test-only GPU probe.
    def execute_npu_ffn(
        self,
        scheduler_output: SchedulerOutput | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
        *,
        dp_metadata_list: dict[int, DPMetadata | AFDDPMetadata] | None = None,
        is_graph_capturing: bool = False,
        is_warmup: bool = False,
        is_profile: bool = False,
        is_graph_replaying: bool = False,
    ) -> None:
        # ### PATCH START: observe NPU completion without adding device fences.
        nonlocal ffn_in_flight, armed
        arm_ffn()
        with counts_lock:
            ffn_in_flight = True
        try:
            ffn_execute(
                self,
                scheduler_output,
                intermediate_tensors,
                dp_metadata_list=dp_metadata_list,
                is_graph_capturing=is_graph_capturing,
                is_warmup=is_warmup,
                is_profile=is_profile,
                is_graph_replaying=is_graph_replaying,
            )
            record_ffn(dp_metadata_list, is_warmup or is_profile, is_graph_capturing)
        except BaseException:
            with counts_lock:
                armed = False
            raise
        finally:
            with counts_lock:
                ffn_in_flight = False
        # ### PATCH END: observe NPU completion without adding device fences.

    @wraps(ffn_check)
    # Patch reason: the FFN daemon does not service HTTP collective RPC.
    # Patch functionality: report completed work through its existing health RPC.
    # Signature/source: AFDFFNWorker.raise_ffn_loop_error_if_any, afd_plugin/v1/
    # worker/ffn_worker.py. Delegation is observation-only, before GPU teardown.
    # Remove with the FFN probe when equivalent native counters are available.
    def check_ffn(self) -> None:
        nonlocal armed
        try:
            ffn_check(self)
        except BaseException:
            # ### PATCH START: preserve failure without later success evidence.
            with counts_lock:
                armed = False
            # ### PATCH END: preserve failure without later success evidence.
            raise
        # ### PATCH START: freeze once after the completed evaluation window.
        flush_completed_window(self.vllm_config)
        # ### PATCH END: freeze once after the completed evaluation window.

    def flush_completed_window(vllm_config: VllmConfig) -> None:
        if armed and complete_marker.exists() and complete_marker.read_text() == window:
            log_execution_evidence(vllm_config, only_if_armed=True)

    def flush_ffn_service_evidence() -> None:
        """The standalone FFN service's stand-in for the Worker health RPC.

        Its receiver blocks in the control receive once Attention is idle, so
        a host thread calls this; nothing is logged before the first FFN step.
        """
        if ffn_vllm_config is not None:
            flush_completed_window(ffn_vllm_config)

    GPUModelRunner.execute_model = execute
    ModelCudaGraphManager.run_fullgraph = replay
    ffn_model_runner.graph_run_mode = mode
    FFN_RUNNER.execute_model = (
        execute_npu_ffn if current_platform.device_type == "npu" else execute_ffn
    )
    FFN_WORKER.raise_ffn_loop_error_if_any = check_ffn
    return Worker, flush_ffn_service_evidence


Worker, flush_ffn_service_evidence = _install_probes()
