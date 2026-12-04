# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""DSpark PD prefix ownership shared by native and AFD V2 runners."""

from __future__ import annotations

from contextlib import contextmanager, suppress
from typing import TYPE_CHECKING

import torch
from vllm.distributed import get_tp_group
from vllm.distributed.kv_transfer import get_kv_transfer_group

from afd_plugin.compat.npu.dspark_pd import (
    DsparkPdPrefixConsumer,
    DsparkPdSourceRequest,
    DsparkPdWriteReport,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.model_runner import ExecuteModelState
    from vllm_ascend.worker.v2.spec_decode.dspark.speculator import (
        AscendDSparkSpeculator,
    )

    from afd_plugin.compat.npu.kv_layout_connector import MooncakeHybridConnector


class DsparkPdRunnerMixin:
    vllm_config: VllmConfig
    model: torch.nn.Module
    device: torch.device
    speculator: AscendDSparkSpeculator | None
    execute_model_state: ExecuteModelState | None
    dspark_pd_consumer: DsparkPdPrefixConsumer | None = None
    _dspark_pd_pending_scheduler: SchedulerOutput | None = None
    _dspark_pd_load_started = False

    def _agree_dspark_pd_batch(
        self, report: DsparkPdWriteReport
    ) -> tuple[DsparkPdWriteReport, ...]:
        group = get_tp_group()
        if group.world_size == 1:
            return (report,)
        reports = [report for _ in range(group.world_size)]
        torch.distributed.all_gather_object(reports, report, group=group.cpu_group)
        return tuple(reports)

    def _get_dspark_pd_connector(self) -> MooncakeHybridConnector:
        # Deferred so ordinary AFD workers do not import optional Mooncake.
        from afd_plugin.compat.npu.kv_layout_connector import MooncakeHybridConnector

        connector = get_kv_transfer_group()
        if type(connector) is not MooncakeHybridConnector:
            raise RuntimeError("DSpark prefix ownership requires its exact PD connector")
        return connector

    def _bind_dspark_pd_model(self) -> None:
        group = get_tp_group()
        speculator = self.speculator
        transfer = self.vllm_config.kv_transfer_config
        assert speculator is not None and transfer is not None
        self.dspark_pd_consumer = DsparkPdPrefixConsumer(
            self.vllm_config,
            speculator,
            target_model=self.model,
            device=self.device,
            source_engine_id=str(transfer.engine_id),
            tp_rank=group.rank_in_group,
            tp_size=group.world_size,
            agree_batch=self._agree_dspark_pd_batch,
        )

    def _bind_dspark_pd_cache(self, kv_cache_config: KVCacheConfig) -> None:
        consumer = self.dspark_pd_consumer
        if consumer is None:
            return
        connector = self._get_dspark_pd_connector()
        worker = connector.connector_worker
        if worker is None or worker.kv_cache_config is not kv_cache_config:
            raise RuntimeError("DSpark PD must bind the native KV config owner")
        connector.bind_dspark_model(consumer)
        # Native Ascend reads this before planning layerwise scratch buffers.
        kv_cache_config.dspark_draft_layer_names = frozenset(
            consumer.binding.draft_layer_names
        )

    @contextmanager
    def _dspark_pd_execution(
        self, scheduler_output: SchedulerOutput, *, dummy_run: bool, is_profile: bool
    ) -> Iterator[None]:
        consumer = self.dspark_pd_consumer
        if consumer is None:
            yield
            return
        self._check_dspark_pd_quiescent()
        consumer.reap_finished(scheduler_output.finished_req_ids)
        transfer = self.vllm_config.kv_transfer_config
        assert transfer is not None
        publish_step = (
            not dummy_run
            and not is_profile
            and bool(scheduler_output.total_num_scheduled_tokens)
            and transfer.kv_role == "kv_producer"
        )
        try:
            yield
            if publish_step:
                self._dspark_pd_pending_scheduler = scheduler_output
        except BaseException:
            # Native RPC supervision owns failures before the write-report round.
            consumer.fail()
            raise

    @contextmanager
    def _dspark_pd_sampling(self) -> Iterator[None]:
        consumer = self.dspark_pd_consumer
        if consumer is None:
            yield
            return
        scheduler_output = self._dspark_pd_pending_scheduler
        state = self.execute_model_state
        if consumer.terminal and (state is not None or scheduler_output is not None):
            raise RuntimeError("DSpark prefix consumer is terminal")
        report_started = False
        try:
            yield
            if scheduler_output is not None:
                connector = None
                sources: tuple[DsparkPdSourceRequest, ...] = ()
                source_error: Exception | None = None
                try:
                    connector = self._get_dspark_pd_connector()
                    sources = connector.get_dspark_prefill_sources(
                        scheduler_output.kv_connector_metadata
                    )
                except Exception as exc:
                    source_error = exc
                # Native sampling has advanced state and finished its proposal.
                # Project from the original parent, including its auxiliary rows.
                report_started = True
                ready = consumer.consume_prefill(
                    scheduler_output, state, sources, source_error=source_error
                )
                assert connector is not None
                connector.publish_dspark_ready(ready)
                self._dspark_pd_pending_scheduler = None
        except BaseException as exc:
            if (
                isinstance(exc, Exception)
                and scheduler_output is not None
                and not report_started
            ):
                # Peers that finished native sampling enter this final report.
                with suppress(BaseException):
                    consumer.consume_prefill(
                        scheduler_output, None, (), source_error=exc
                    )
            consumer.fail()
            raise

    def _check_dspark_pd_quiescent(self) -> None:
        consumer = self.dspark_pd_consumer
        if consumer is not None:
            if consumer.terminal:
                raise RuntimeError("DSpark prefix consumer is terminal")
            if self._dspark_pd_pending_scheduler is not None:
                consumer.fail()
                raise RuntimeError("DSpark prefix publication is pending native sampling")
