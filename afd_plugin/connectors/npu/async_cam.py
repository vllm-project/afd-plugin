# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Ascend CAM connector for Attention/FFN disaggregation.

The connector validates payloads and manages the Attention-first HCCL world
``[A0, A1, ..., F0, F1, ...]``. Push/Pull sessions own transfer state and
protocol rules; the FFN ModelRunner owns eager/FULL execution. Attention
microbatching uses native DBO. Native operators carry routing/count metadata
without a separate Gloo control plane.

See ``docs/npu/CAM_ASYNC_CONNECTOR_USER_GUIDE.md`` for configuration, rank
derivation and supported paths.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from datetime import timedelta
from functools import partial
from threading import Event, Lock, Thread
from typing import TYPE_CHECKING, Any, Final, cast
from uuid import UUID

import torch
from torch import Tensor

from afd_plugin.compat.npu.ops import ensure_push_graph_recovery_available
from afd_plugin.config import (
    AFDConfig,
    validate_recovery_config,
)
from afd_plugin.config_utils import (
    cam_dynamic_quant,
    cam_version,
    coerce_extra_bool,
    coerce_extra_positive_int,
    coerce_optional_extra_positive_int,
)
from afd_plugin.connectors.base import (
    AFDConnectorBase,
    ConnectorExtraInfo,
)
from afd_plugin.connectors.metadata import (
    AFDA2FTransferPayload,
    AFDTransferContext,
    AFDTransferMetadata,
)
from afd_plugin.connectors.npu.async_cam_runtime.async_cam_session import (
    CAM_COMM_ID,
    CAMReceiverStoppedError,
    CompactCAMSession,
    PullCAMSession,
    PushCAMSession,
)
from afd_plugin.connectors.npu.async_cam_runtime.async_cam_startup import (
    GRAPH_STARTUP_TIMEOUT_SECONDS,
    POLL_SECONDS,
    AsyncCAMGraphStartup,
    CandidatePlanRejectedError,
    remaining_seconds,
)
from afd_plugin.connectors.npu.async_cam_runtime.async_cam_window import (
    ensure_independent_windows,
    query_hccl_window,
)
from afd_plugin.connectors.npu.async_cam_runtime.backend import (
    CAMBackend,
    DispatchLimits,
    select_cam_backend,
)
from afd_plugin.connectors.npu.async_cam_runtime.compact_payload import (
    AFDAsyncTransferState,
    _validate_topk_payload,
)
from afd_plugin.connectors.npu.async_cam_runtime.io_log import cam_logger
from afd_plugin.connectors.npu.async_cam_runtime.megaffn_cores import MegaFFNCoreConfig
from afd_plugin.connectors.npu.async_cam_runtime.registered_buffer_session import (
    RegisteredBufferSession,
)
from afd_plugin.distributed import (
    create_hccl_process_group_options,
    init_afd_process_group,
)
from afd_plugin.distributed.cam_v2_pd import (
    CAM_V2_PD_ROLE_KEY,
    DA_MAX_WINDOWS,
    DA_WINDOW_TOKENS,
    PA_ROUND_LIMIT,
    CamV2PDRole,
    cam_v2_role_source_masks,
    parse_cam_v2_pd_role,
)
from afd_plugin.execution_plan import resolve_execution_plan
from afd_plugin.v1.fault_tolerance.replacement import ReplacementBudget
from afd_plugin.validation import (
    CAM_MAX_SOURCE_ROWS,
    cam_receive_capacity,
    recovery_attention_features,
    supports_online_executor,
    validate_recovery_runtime,
)

if TYPE_CHECKING:
    from torch.distributed import Store
    from torch.distributed.distributed_c10d import ProcessGroup
    from vllm.config import VllmConfig
    from vllm.model_executor.layers.fused_moe import FusedMoERouter

    from afd_plugin.connectors.npu.async_cam_runtime.async_cam_layout import (
        CAMDispatchLayout,
    )


@dataclass(frozen=True)
class MegaFFNServiceBinding:
    """Fixed registered resources borrowed by a MegaFFN service graph.

    The owner retains the AFDBuffer and every Tensor used by the service.
    Connector close is prohibited until the backend verifies Persistent stop
    and releases this lease; no raw address outlives its registration.
    """

    owner: Any
    group_name: str
    num_topk: int
    recv_rank: int
    device: torch.device
    aic_num: int | None = None


AFD_ASYNC_CAM_GROUP_NAME = "afd_async_cam"
HCCL_DEFAULT_BUFFER_MIB = 408
HCCL_MAX_BUFFER_MIB = 32768
MIB = 1024 * 1024
DEFAULT_REGISTRATION_TIMEOUT_S = 1800
ATTN_RANKS_PER_DP_CONFIG_KEY = "attn_ranks_per_dp"

_CAM_V2_OPTIONS: Final = (
    "dispatch_dtype",
    "pa_comm_round_tokens",
    "window_count",
    "attention_topology",
    "num_pa_dps",
)
_AFD_ASYNC_EXTRA_CONFIG_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "cam_version",
        "dynamicQuant",
        "megaffn_core_config",
        "ffn_mega_moe",
        ATTN_RANKS_PER_DP_CONFIG_KEY,
        "hccl_buffer_size",
        "registration_timeout_s",
        CAM_V2_PD_ROLE_KEY,
        *_CAM_V2_OPTIONS,
    },
)


def select_cam_experts(
    *,
    hidden_states: Tensor,
    router_logits: Tensor,
    top_k: int,
    use_grouped_topk: bool,
    renormalize: bool,
    scoring_func: str,
    num_expert_group: int,
    topk_group: int,
    routed_scaling_factor: float,
    e_score_correction_bias: Tensor | None,
    mix_placement: bool,
    num_logical_experts: int,
    num_shared_experts: int,
    num_experts: int,
    router: FusedMoERouter | None = None,
) -> tuple[Tensor, Tensor]:
    """Select routed-only CAM experts using Ascend's native router policy."""
    if mix_placement:
        raise RuntimeError(
            "Async CAM uses routed-only expert IDs and does not support mix_placement"
        )
    # No EPLB state or fused shared experts: CAM dispatch consumes logical
    # routed IDs. Ascend owns fused/fallback selection and weight scaling.
    if router is None:
        from vllm_ascend.ops.fused_moe.router.router_factory import (
            create_ascend_fused_moe_router,
        )

        router = create_ascend_fused_moe_router(
            top_k=top_k,
            global_num_experts=router_logits.shape[-1],
            num_expert_group=num_expert_group,
            topk_group=topk_group,
            use_grouped_topk=use_grouped_topk,
            renormalize=renormalize,
            scoring_func=scoring_func,
            routed_scaling_factor=routed_scaling_factor,
            e_score_correction_bias=e_score_correction_bias,
        )
    topk_weights, topk_ids = router.select_experts(
        hidden_states,
        router_logits,
        topk_indices_dtype=torch.int32,
    )
    return topk_weights, topk_ids


@dataclass(frozen=True)
class AFDAsyncExtraInfo(ConnectorExtraInfo):
    """Typed async CAM connector configuration.

    Attributes:
        dynamic_quant: Dynamic quantization mode accepted by CAM operators.
        attn_ranks_per_dp: Number of Attention ranks in each data-parallel group.
        hccl_buffer_size: Optional buffer size in MB for the CAM HCCL domain.
        ffn_mega_moe: Enable Mega FFN and its pull protocol on every A/F rank.
    """

    ffn_mega_moe: bool = False
    dynamic_quant: int = 0
    attn_ranks_per_dp: int = 1
    hccl_buffer_size: int | None = None
    cam_version: str | None = None
    cam_v2_pd_role: CamV2PDRole | None = None
    dispatch_dtype: str = "mxfp8"
    pa_comm_round_tokens: int = PA_ROUND_LIMIT
    window_count: int | None = None
    attention_topology: str = "mixed"
    num_pa_dps: int | None = None
    registration_timeout_s: int = DEFAULT_REGISTRATION_TIMEOUT_S
    megaffn_core_config: MegaFFNCoreConfig | None = None

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> AFDAsyncExtraInfo:
        if raw is None:
            raw = {}
        if not isinstance(raw, Mapping):
            raise TypeError(
                f"{cls.__name__} connector_extra_config must be a mapping, "
                f"got {type(raw).__name__}",
            )
        unknown = sorted(
            str(key) for key in raw if key not in _AFD_ASYNC_EXTRA_CONFIG_FIELDS
        )
        if unknown:
            raise ValueError(
                "unknown AFD async connector_extra_config field(s): "
                + ", ".join(unknown),
            )

        version = cam_version(raw)
        result = cls(
            cam_version=version if "cam_version" in raw else None,
            ffn_mega_moe=coerce_extra_bool(
                raw.get("ffn_mega_moe", False), field_name="ffn_mega_moe"
            ),
            dynamic_quant=cam_dynamic_quant(raw),
            megaffn_core_config=(
                MegaFFNCoreConfig.from_mapping(raw["megaffn_core_config"])
                if "megaffn_core_config" in raw
                else None
            ),
            attn_ranks_per_dp=coerce_extra_positive_int(
                raw.get(ATTN_RANKS_PER_DP_CONFIG_KEY, 1),
                field_name=ATTN_RANKS_PER_DP_CONFIG_KEY,
            ),
            registration_timeout_s=coerce_extra_positive_int(
                raw.get("registration_timeout_s", DEFAULT_REGISTRATION_TIMEOUT_S),
                field_name="registration_timeout_s",
            ),
            cam_v2_pd_role=parse_cam_v2_pd_role(raw.get(CAM_V2_PD_ROLE_KEY)),
            dispatch_dtype=raw.get("dispatch_dtype", "mxfp8"),
            window_count=coerce_optional_extra_positive_int(
                raw.get("window_count"), field_name="window_count"
            ),
            pa_comm_round_tokens=coerce_extra_positive_int(
                raw.get("pa_comm_round_tokens", PA_ROUND_LIMIT),
                field_name="pa_comm_round_tokens",
            ),
            attention_topology=raw.get("attention_topology", "mixed"),
            num_pa_dps=coerce_optional_extra_positive_int(
                raw.get("num_pa_dps"), field_name="num_pa_dps"
            ),
            hccl_buffer_size=coerce_optional_extra_positive_int(
                raw.get("hccl_buffer_size"),
                field_name="hccl_buffer_size",
            ),
        )

        if result.cam_v2_pd_role is None:
            if any(key in raw for key in _CAM_V2_OPTIONS):
                raise ValueError("CAM V2 settings require cam_v2_pd_role")
        else:
            if result.window_count is not None:
                if result.cam_v2_pd_role == "shared_ffn":
                    raise ValueError("window_count is a source-side setting")
                limit = DA_MAX_WINDOWS if result.cam_v2_pd_role == "da" else 1
                if result.window_count > limit:
                    raise ValueError(f"CAM V2 source supports 1..{limit} windows")
            if result.dynamic_quant != 0:
                raise ValueError("CAM V2 requires dynamicQuant=0")
            if result.dispatch_dtype not in ("mxfp8", "bf16"):
                raise ValueError("dispatch_dtype must be mxfp8 or bf16")
            if result.attention_topology not in ("mixed", "pa", "da"):
                raise ValueError("attention_topology must be mixed, pa or da")
            if result.num_pa_dps is not None and result.attention_topology != "mixed":
                raise ValueError("num_pa_dps requires mixed attention_topology")
            if result.pa_comm_round_tokens > PA_ROUND_LIMIT:
                raise ValueError(f"pa_comm_round_tokens must be <= {PA_ROUND_LIMIT}")
        if result.ffn_mega_moe and result.dynamic_quant != 1:
            raise ValueError("ffn_mega_moe requires dynamicQuant=1")
        return result

    def to_mapping(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "dynamicQuant": self.dynamic_quant,
            ATTN_RANKS_PER_DP_CONFIG_KEY: self.attn_ranks_per_dp,
        }
        if self.cam_version is not None:
            result["cam_version"] = self.cam_version
        if self.megaffn_core_config is not None:
            result["megaffn_core_config"] = self.megaffn_core_config.to_mapping()
        if self.ffn_mega_moe:
            result["ffn_mega_moe"] = True
        if self.registration_timeout_s != DEFAULT_REGISTRATION_TIMEOUT_S:
            result["registration_timeout_s"] = self.registration_timeout_s
        if self.cam_v2_pd_role is not None:
            result[CAM_V2_PD_ROLE_KEY] = self.cam_v2_pd_role
            result["dispatch_dtype"] = self.dispatch_dtype
            result["pa_comm_round_tokens"] = self.pa_comm_round_tokens
            if self.window_count is not None:
                result["window_count"] = self.window_count
            result["attention_topology"] = self.attention_topology
            if self.num_pa_dps is not None:
                result["num_pa_dps"] = self.num_pa_dps
        if self.hccl_buffer_size is not None:
            result["hccl_buffer_size"] = self.hccl_buffer_size
        return result


@dataclass(frozen=True, slots=True)
class AFDAsyncTopology:
    """Role-local and HCCL-world rank information for one CAM participant."""

    role: str
    role_rank: int
    world_rank: int
    attn_size: int
    ffn_size: int
    expert_per_rank: int

    @property
    def world_size(self) -> int:
        """Return the total number of Attention and FFN ranks."""
        return self.attn_size + self.ffn_size


@dataclass
class _CAMRecovery:
    """Retain both domains across partial failures. Only serving groups may close."""

    change_id: str | None
    graph: bool = False
    watch_stop: Event = field(default_factory=Event)
    watcher: Thread | None = None
    stage: str = "starting"
    candidate_pg: ProcessGroup | None = None
    candidate_session: PushCAMSession | PullCAMSession | None = None
    prepared: tuple[AsyncCAMGraphStartup, str] | None = None
    lock: Lock = field(default_factory=Lock)


def _cam_recovery(config: AFDConfig, vllm_config: VllmConfig) -> _CAMRecovery | None:
    if config.role_rank_offset is None:
        return None
    from vllm import envs

    if "afd_recovery" not in (envs.VLLM_PLUGINS or ()):
        return None
    validate_recovery_config(config)
    validate_recovery_runtime(vllm_config, config)
    graph = not vllm_config.model_config.enforce_eager
    if graph:
        ensure_push_graph_recovery_available()
    return _CAMRecovery(config.change_id, graph)


class CAMAsyncAFDConnector(AFDConnectorBase):
    """CAM-backed asynchronous connector for Ascend NPU AFD.

    Attention ranks occupy the first part of the HCCL world and FFN ranks the
    second. CAM dispatch/combine operators own both the collective data motion
    and its routing metadata, so this connector has no DP metadata control
    plane (``control_plane`` stays ``None``) and FFN work is triggered directly
    by the connector receive loop. Worker or standalone harness admission
    precedes construction and loads transport operators before initialization.
    """

    control_plane = None
    extra_info: AFDAsyncExtraInfo
    _recovery: _CAMRecovery | None = None

    @classmethod
    def parse_extra_config(
        cls,
        raw: Mapping[str, Any] | None,
    ) -> AFDAsyncExtraInfo:
        return AFDAsyncExtraInfo.from_mapping(raw)

    def __init__(
        self,
        rank: int,
        local_rank: int,
        vllm_config: VllmConfig,
        afd_config: AFDConfig,
        role_rank: int,
    ) -> None:
        """Derive CAM topology, tensor dimensions, and connector state.

        Communication resources are created collectively by
        ``init_afd_connector``. ``role_rank`` is resolved before connector
        construction. A CAM V2 DP includes all PCP and TP ranks, but only
        TP partitions an already PCP-local tensor at the dispatch boundary.
        """
        super().__init__(rank, local_rank, vllm_config, afd_config, role_rank)
        self._initialized = False
        hf_config = vllm_config.model_config.hf_config
        self.hidden_size = hf_config.hidden_size
        self.activation_dtype = vllm_config.model_config.dtype
        self.topk = hf_config.num_experts_per_tok
        self.num_routed_experts = hf_config.n_routed_experts
        extra_info = cast(AFDAsyncExtraInfo, self.extra_info)
        self.dynamic_quant = extra_info.dynamic_quant
        self.hccl_buffer_size_mb = extra_info.hccl_buffer_size
        self.group_name = ""
        self.max_num_batched_tokens = (
            vllm_config.scheduler_config.max_num_batched_tokens
        )
        self.tp_size = (
            vllm_config.parallel_config.tensor_parallel_size
            if extra_info.cam_v2_pd_role == "pa"
            else extra_info.attn_ranks_per_dp
        )
        self.cam_pg: ProcessGroup | None = None
        self.topology = build_async_topology(
            afd_config,
            role_rank,
            num_routed_experts=self.num_routed_experts,
        )
        self.world_rank = self.topology.world_rank
        self.attn_size = self.topology.attn_size
        self.ffn_size = self.topology.ffn_size
        self.expert_per_rank = self.topology.expert_per_rank
        backend = select_cam_backend(pull=extra_info.ffn_mega_moe)
        if (
            afd_config.role_rank_offset is not None
            and backend is CAMBackend.REGISTERED_BUFFER
        ):
            raise ValueError("AFD rank offsets require compact native Async CAM")
        self._recovery = _cam_recovery(afd_config, vllm_config)
        self.graph_startup = AsyncCAMGraphStartup(
            self.world_rank,
            self.attn_size,
            self.topology.world_size,
            recovery=self._recovery is not None,
            graph_recovery=bool(self._recovery and self._recovery.graph),
        )
        self._session = self._create_session(backend, extra_info)
        pd = extra_info.cam_v2_pd_role
        cam_logger.info(
            "CAM version=%s role=%s rank=%s backend=%s mode=%s "
            "dispatch=%s transport=%s",
            "v2" if pd else "v1",
            pd or afd_config.role,
            self.world_rank,
            afd_config.ffn_compute_backend,
            afd_config.mega_ffn_execution_mode
            if afd_config.ffn_compute_backend == "mega_ffn"
            else "native",
            extra_info.dispatch_dtype if pd else f"dynamicQuant={self.dynamic_quant}",
            backend.name,
        )

    def linear_draft_layout(self) -> tuple[int, int, int] | None:
        """First draft layer, local expert count and logical K for linear EP."""
        if self.ffn_size == 1:
            return None
        spec = self.vllm_config.speculative_config
        if spec is None or spec.method != "dspark":
            return None
        target = self.vllm_config.model_config.hf_text_config
        if target.model_type not in ("deepseek_v41", "deepseek_v41_text"):
            return None
        draft = spec.draft_model_config.hf_text_config
        count, remainder = divmod(draft.n_routed_experts, self.ffn_size)
        if remainder or not 0 < count <= self.expert_per_rank:
            raise ValueError("Draft experts must fit equal CAM rank partitions")
        return target.num_hidden_layers, count, draft.num_experts_per_tok

    def _create_session(
        self, backend: CAMBackend, extra_info: AFDAsyncExtraInfo
    ) -> PushCAMSession | PullCAMSession | RegisteredBufferSession:
        if extra_info.megaffn_core_config is not None and (
            self.afd_config.ffn_compute_backend != "mega_ffn"
            or backend is not CAMBackend.REGISTERED_BUFFER
            or extra_info.cam_v2_pd_role is not None
        ):
            raise ValueError(
                "megaffn_core_config requires registered Async CAM MegaFFN"
            )
        if extra_info.cam_v2_pd_role is not None:
            if self.num_routed_experts % self.ffn_size:
                raise ValueError("CAM V2 requires equal expert counts across FFN ranks")
            if (
                backend is not CAMBackend.REGISTERED_BUFFER
                or self.activation_dtype != torch.bfloat16
            ):
                raise ValueError(
                    "CAM V2 PA/DA requires the A5 registered BF16 connector"
                )
            from .async_cam_runtime.cam_v2_a5_pd_session import CamV2A5PDSession

            return CamV2A5PDSession(
                self.graph_startup,
                self.topology,
                self.hidden_size,
                self.topk,
                self.max_num_batched_tokens // self.tp_size,
                self.tp_size,
                dp_width=extra_info.attn_ranks_per_dp,
                pd_role=extra_info.cam_v2_pd_role,
                persistent=self.afd_config.ffn_compute_backend == "mega_ffn",
                dispatch_dtype=extra_info.dispatch_dtype,
                pa_comm_round_tokens=extra_info.pa_comm_round_tokens,
                attention_topology=extra_info.attention_topology,
                num_pa_dps=extra_info.num_pa_dps,
            )
        if backend is CAMBackend.REGISTERED_BUFFER:
            if extra_info.ffn_mega_moe or self.activation_dtype != torch.bfloat16:
                raise ValueError("Ascend 950 AFD_ASYNC requires BF16 Push transport")
            return RegisteredBufferSession(
                self.graph_startup,
                self.topology,
                self.hidden_size,
                self.topk,
                self.max_num_batched_tokens // self.tp_size,
                self.tp_size,
                cam_receive_capacity(),
                megaffn=self.afd_config.ffn_compute_backend == "mega_ffn",
                draft_layout=self.linear_draft_layout(),
                core_config=extra_info.megaffn_core_config,
            )
        return self._new_compact_session(self.graph_startup)

    def _new_compact_session(
        self, startup: AsyncCAMGraphStartup
    ) -> PushCAMSession | PullCAMSession:
        if self.extra_info.ffn_mega_moe:
            return PullCAMSession(
                startup,
                self.topology,
                hidden_size=self.hidden_size,
                topk=self.topk,
                max_num_batched_tokens=self.max_num_batched_tokens,
                tp_size=self.tp_size,
                receive_capacity=cam_receive_capacity(),
            )
        return PushCAMSession(self.activation_dtype, recovery=startup.recovery)

    @property
    def comm_args(self) -> Tensor | None:
        """Expose the selected protocol's live window to Mega compute."""
        return self._session.comm_args

    @property
    def comm_id(self) -> int:
        return self._session.comm_id

    @property
    def has_pending_attention(self) -> bool:
        return self._session.has_pending_attention

    @property
    def dispatch_limits(self) -> DispatchLimits | None:
        return self._session.dispatch_limits

    @property
    def allows_overlapping_attention_windows(self) -> bool:
        limits = self.dispatch_limits
        return limits is not None and limits.supports_concurrent_dispatch

    @property
    def is_initialized(self) -> bool:
        """Return whether the CAM HCCL group and operator buffers are ready."""
        return self._initialized

    def prepare_megaffn_service(
        self,
        *,
        layer_ids: tuple[int, ...],
        local_experts: int,
        device: torch.device,
    ) -> MegaFFNServiceBinding:
        """Borrow the initialized FFN allocation until Persistent has stopped."""
        if not self._initialized:
            raise RuntimeError(
                "Initialize CAM registered buffers before binding MegaFFN"
            )
        if not isinstance(self._session, RegisteredBufferSession):
            raise NotImplementedError(
                "CAM MegaFFN service communication binding is not available"
            )
        return self._session.prepare_megaffn_service(layer_ids, local_experts, device)

    def release_megaffn_service(self) -> None:
        assert isinstance(self._session, RegisteredBufferSession)
        self._session.release_megaffn_service()

    def init_afd_connector(self) -> None:
        """Collectively initialize the CAM HCCL world and operator buffers.

        All Attention and FFN ranks must call this method with identical
        rendezvous and topology settings. Missing/duplicate ranks or mismatched
        world sizes fail or time out. Replacements use the control timeout.
        """
        if self._initialized:
            return

        recovery = self._recovery
        change_id = recovery.change_id if recovery else None
        if recovery is not None:
            with recovery.lock:
                if recovery.stage != "starting":
                    raise RuntimeError("CAM initialization already attempted")
                recovery.stage = "joining"
        budget = None
        try:
            if change_id is not None:
                # Publish before entering rendezvous. The existing plan exchange
                # guarantees all local records are complete before we read them.
                deadline = time.monotonic() + self.afd_config.control_timeout_s
                self.graph_startup.deadline = deadline
                budget = ReplacementBudget(
                    self.afd_config, self.vllm_config.parallel_config.data_parallel_size
                )
                budget.publish(self.role_rank, deadline)
            self.cam_pg = self._create_group(
                self.graph_startup,
                self.afd_config.host,
                self.afd_config.port,
                change_id,
                budget,
            )
            self.graph_startup.check_deadline()
            self.group_name = self._comm_name(self.cam_pg)
            self.graph_startup.check_deadline()
            self._session.initialize(f"npu:{self.local_rank}", self.group_name)
            self._session.await_registration(self.extra_info.registration_timeout_s)
            if self.world_rank < self.attn_size:
                if self.extra_info.cam_v2_pd_role is not None:
                    if self.graph_startup.requires_service_start:
                        self.graph_startup.wait_service_ready(
                            timeout_seconds=self.extra_info.registration_timeout_s,
                        )
                elif self.afd_config.ffn_compute_backend == "mega_ffn":
                    self.graph_startup.phase("megaffn-ready", timeout_seconds=900)
            if change_id is not None:
                # Probe only after the worker has bound all new receivers.
                assert recovery is not None and self.graph_startup.deadline is not None
                self.graph_startup.check_deadline()
                query_hccl_window(self.group_name, self.world_rank)
                self._confirm_candidate(self.graph_startup)
                if self.graph_startup.pause is not None:
                    self.graph_startup.confirm_retirement(
                        None, self.graph_startup.deadline
                    )
                recovery.stage = "awaiting probe"
            self._initialized = True
            if change_id is not None:
                self._start_recovered_session()
        except Exception as exc:
            self.graph_startup.fail(exc)
            if budget is not None:
                budget.discard()
            raise
        if (
            change_id is None
            and self.world_rank < self.attn_size
            and (
                self.graph_startup.mode == "full"
                or self.afd_config.dp_rank_offset is not None
            )
        ):
            self._run_attention_startup()
        if recovery and change_id is None:
            recovery.stage = "serving"

    def _create_group(
        self,
        startup: AsyncCAMGraphStartup,
        host: str,
        port: int,
        change_id: str | None,
        budget: ReplacementBudget | None = None,
    ) -> ProcessGroup:
        name = AFD_ASYNC_CAM_GROUP_NAME
        timeout = timedelta(minutes=30)
        if change_id is not None:
            name = f"{name}_{change_id}"
            assert startup.deadline is not None
            timeout = timedelta(seconds=remaining_seconds(startup.deadline))
        return init_afd_process_group(
            backend="hccl",
            init_method=f"tcp://{host}:{port}",
            world_size=self.topology.world_size,
            rank=self.world_rank,
            group_name=name,
            timeout=timeout,
            deadline=startup.deadline,
            pg_options=create_hccl_process_group_options(self.hccl_buffer_size_mb),
            store_callback=partial(
                self._initialize_graph_startup, startup=startup, budget=budget
            ),
        )

    def _comm_name(self, group: ProcessGroup) -> str:
        backend = group._get_backend(torch.device("npu"))
        return str(backend.get_hccl_comm_name(self.world_rank))

    def _supports_online(self) -> bool:
        if (
            self.dynamic_quant != 1
            or self.vllm_config.lora_config is not None
            or not supports_online_executor(self.vllm_config, self.afd_config)
        ):
            return False
        # The transport uses the Attention TP width on both roles.
        graph = self.graph_startup.graph_recovery
        if isinstance(self._session, PullCAMSession):
            features = recovery_attention_features(self.vllm_config)
            # Mirror GetMaxWindowSize and the domain override. Only TP1 has
            # a legacy immediate path when the inboxes do not fit.
            limit = min(
                int(os.environ.get("HCCL_BUFFSIZE", HCCL_DEFAULT_BUFFER_MIB)),
                self.hccl_buffer_size_mb or HCCL_MAX_BUFFER_MIB,
                HCCL_MAX_BUFFER_MIB,
            )
            return (
                self.tp_size in (1, 2)
                and self.attn_size * self._session.inbox_stride <= limit * MIB
                and not graph
                and (not features or (self.tp_size == 1 and features == ("draft",)))
            )
        if self.afd_config.is_attention_server:
            features = recovery_attention_features(self.vllm_config)
            if features not in (
                (),
                ("dbo",),
                ("sp",),
                ("async",),
                ("dbo", "async"),
                ("draft",),
                ("draft_graph",),
            ):
                return False
            if graph and (
                self.vllm_config.compilation_config.cudagraph_mode.name
                != "FULL_DECODE_ONLY"
            ):
                return False
        return isinstance(self._session, PushCAMSession) and self.tp_size in (1, 2, 4)

    def _initialize_graph_startup(
        self,
        store: Store,
        *,
        startup: AsyncCAMGraphStartup | None = None,
        budget: ReplacementBudget | None = None,
    ) -> float | None:
        if startup is None:
            startup = self.graph_startup
        if budget is not None:
            # A partial replacement can block before negotiation or HTTP startup.
            # This records local Store access, not group or candidate readiness.
            cam_logger.info(
                "AFD replacement change=%s rank=%d stage=store_connected deadline=%.6f",
                self.afd_config.change_id,
                self.world_rank,
                startup.deadline,
            )
        geometry: tuple[int | str, ...] = (
            self.attn_size,
            self.ffn_size,
            self.hidden_size,
            self.topk,
            self.num_routed_experts,
            str(self.activation_dtype),
            self.dynamic_quant,
            self.extra_info.attn_ranks_per_dp,
        )
        if self._session.shares_scheduler_batch_limit:
            geometry += (self.max_num_batched_tokens,)
        hccl_mib = self.hccl_buffer_size_mb or os.environ.get("HCCL_BUFFSIZE", "")
        geometry += self._session.allocation_signature(str(hccl_mib))
        signature = self._session.signature_prefix + repr(geometry)
        if startup.recovery:
            startup.online_capable = self._supports_online()
            if not self.extra_info.ffn_mega_moe:
                signature += ":push_roles_v2"
            startup.attention_tp = self.tp_size
            if self.afd_config.is_attention_server:
                startup.attention_features = recovery_attention_features(
                    self.vllm_config
                )
            spec = self.vllm_config.speculative_config
            if spec is not None:
                # Both roles must load the same remote draft layer range.
                from vllm_ascend.models.deepseek_v4.dspark import (
                    _get_dspark_num_mtp_layers,
                )

                draft = spec.draft_model_config.hf_text_config
                start = draft.num_hidden_layers
                target_depth = (
                    self.vllm_config.model_config.hf_text_config.num_hidden_layers
                )
                startup.draft_layers = tuple(
                    range(
                        target_depth, target_depth + _get_dspark_num_mtp_layers(draft)
                    )
                )
                signature += (
                    f":dspark={spec.num_speculative_tokens}:{start}:"
                    f"{draft.dspark_block_size}:{startup.draft_layers}:"
                    f"{tuple(draft.dspark_target_layer_ids)}"
                )
        if startup.deadline is not None:
            # A peer without the candidate barrier could retire its old group
            # while another rank is still validating its window.
            signature += ":candidate_v2"
        if self.extra_info.cam_v2_pd_role is not None:
            _, da_sources = cam_v2_role_source_masks(
                self.attn_size,
                self.extra_info.attention_topology,
                self.extra_info.attn_ranks_per_dp,
                self.extra_info.num_pa_dps,
            )
            if da_sources:
                parallel = self.vllm_config.parallel_config
                count = 0
                if self.extra_info.cam_v2_pd_role == "da":
                    stages = int(parallel.num_ubatches) if parallel.use_ubatching else 1
                    if self.extra_info.window_count is not None:
                        count = self.extra_info.window_count
                    else:
                        plan = resolve_execution_plan(self.vllm_config)
                        count = 1 if plan.uses_serial_microbatch else stages
                startup.initialize(
                    store, signature + ":da-mb", da_offer=(da_sources, count)
                )
            else:
                startup.initialize(store, signature)
        else:
            startup.initialize(store, signature)
        if self.extra_info.cam_v2_pd_role is not None:
            # The profile run dispatches the full admitted budget as one
            # unsplit DA window, and the A5 transport rejects a window over
            # DA_WINDOW_TOKENS source rows. Fail here, before peers enter
            # HCCL construction, instead of crashing inside the profile run.
            # A non-divisible budget rounds one rank's share up (1025 over
            # 2 places 513 rows), so the boundary is judged on
            # budget / attn_ranks_per_dp rounded up, not floor division.
            try:
                # Publish local failures after the store nonce is bound. Otherwise
                # peers wait for a missing offer until the handshake times out.
                if self.extra_info.cam_v2_pd_role == "da":
                    windows = startup.da_window_count
                    if windows is not None and 1 < windows < stages:
                        raise ValueError(
                            "CAM V2 needs one shared window or one per stage"
                        )
                per_rank_rows = -(-self.max_num_batched_tokens // self.tp_size)
                if self.extra_info.cam_v2_pd_role == "da" and (
                    per_rank_rows > DA_WINDOW_TOKENS
                ):
                    raise ValueError(
                        f"CAM V2 DA budget "
                        f"{self.max_num_batched_tokens} over "
                        f"attn_ranks_per_dp={self.tp_size} can place "
                        f"{per_rank_rows} source rows on one rank but one "
                        f"DA window carries at most "
                        f"{DA_WINDOW_TOKENS}; lower max_num_batched_tokens to "
                        f"{DA_WINDOW_TOKENS * self.tp_size} or raise attn_ranks_per_dp"
                    )
            except Exception as exc:
                startup.fail(exc)
                raise
            startup.phase("da-window")
        # This store callback runs before ProcessGroupHCCL construction.
        # Do not let the peer enter HCCL if local resource admission fails.
        if (
            isinstance(self._session, RegisteredBufferSession)
            and self._session.core_config
        ):
            try:
                self._session.resolve_cores(self.local_rank)
                startup.phase("megaffn-cores")
            except Exception as exc:
                startup.fail(exc)
                raise
        if budget is not None:
            assert startup.deadline is not None
            startup.deadline = min(startup.deadline, budget.earliest())
            startup.check_deadline()
            cam_logger.info(
                "AFD replacement change=%s rank=%d stage=negotiated deadline=%.6f",
                self.afd_config.change_id,
                self.world_rank,
                startup.deadline,
            )
        if startup.pause is None and startup.deadline is not None:
            # Survivors reach rebuild only after all local workers synchronized.
            # A new process has no old window; its predecessor has exited.
            previous = (
                None
                if startup is self.graph_startup
                else self.graph_startup.session_epoch
            )
            if previous is not None and isinstance(self._session, PullCAMSession):
                # Immediate rebuild votes here, before the new group exists.
                self._session.validate_retirement()
            startup.confirm_retirement(previous, startup.deadline)
        if startup.uses_graph and not startup.graph_recovery:
            # The eager peer still emits or receives cancellable Push traffic.
            ensure_push_graph_recovery_available()
            validate_recovery_runtime(
                self.vllm_config, self.afd_config, graph_peer=True
            )
        if startup.mode == "full":
            if startup.recovery:
                # Stripe the same warmup routes on every TP rank. One chunk
                # per domain must hold the busiest destination's entire share.
                routes = ((self.ffn_size + self.topk - 1) // self.topk) * self.topk
                if (
                    (routes + self.ffn_size - 1) // self.ffn_size
                ) * self.tp_size > cam_receive_capacity():
                    raise ValueError(
                        "AsyncPush recovery warmup exceeds one receive chunk"
                    )
            if self.max_num_batched_tokens // self.tp_size > CAM_MAX_SOURCE_ROWS:
                raise ValueError(
                    "Async CAM graph source rows exceed the uint16 protocol bound"
                )
            startup.phase("validated")
        return startup.deadline

    def _confirm_candidate(self, startup: AsyncCAMGraphStartup) -> None:
        """Confirm every candidate, including replacements, before CAM retirement."""
        assert startup.deadline is not None
        remaining_seconds(startup.deadline)
        startup.phase("candidate", startup.deadline)

    def wait_graph_device(
        self, event: torch.npu.Event, deadline: float | None = None
    ) -> None:
        if deadline is None:
            deadline = time.monotonic() + GRAPH_STARTUP_TIMEOUT_SECONDS
        while not event.query():
            self.graph_startup.check_failure()
            if time.monotonic() >= deadline:
                raise TimeoutError("Async graph warmup timed out; retain resources")
            time.sleep(min(POLL_SECONDS, remaining_seconds(deadline)))

    def graph_startup_chunks(self) -> int:
        """One striped recovery chunk or the normal [0, topk) warmup."""
        if self.graph_startup.recovery and self.graph_startup.mode == "full":
            return 1
        if isinstance(self._session, PullCAMSession):
            # A fused launch drains every receive round of the selected source.
            return 1
        local_experts = max(
            0,
            min(
                self.expert_per_rank,
                self.topk - (self.world_rank - self.attn_size) * self.expert_per_rank,
            ),
        )
        experts_per_chunk = cam_receive_capacity() // self.tp_size
        return max(1, (local_experts + experts_per_chunk - 1) // experts_per_chunk)

    def _run_attention_startup(
        self, deadline: float | None = None, *, probe: bool = False
    ) -> None:
        if deadline is not None:
            remaining_seconds(deadline)
        layer = self.graph_startup.warmup_layer_id
        assert layer is not None
        device = torch.device(f"npu:{self.local_rank}")
        try:
            rows = 1
            if self._recovery is not None:
                # Stripe top-k routes across all FFN ranks, even when there
                # are more ranks than experts selected by a single token.
                rows = (self.ffn_size + self.topk - 1) // self.topk
                routes = [
                    (i % self.ffn_size) * self.expert_per_rank
                    + (i // self.ffn_size) % self.expert_per_rank
                    for i in range(rows * self.topk)
                ]
                ids = torch.tensor(routes, dtype=torch.int32, device=device).view(
                    rows, self.topk
                )
            else:
                ids = torch.arange(self.topk, dtype=torch.int32, device=device).view(
                    1, -1
                )
            hidden = torch.ones(
                (rows, self.hidden_size), dtype=self.activation_dtype, device=device
            )
            weights = torch.full((rows, self.topk), 1 / self.topk, device=device)
            context = AFDTransferContext(AFDTransferMetadata(layer, 0, [rows]))
            self.send_attn_output(hidden, context, topk_ids=ids, topk_weights=weights)
            output = self.recv_ffn_output(hidden, context=context)
            done = torch.npu.Event()
            done.record()
            self.wait_graph_device(done, deadline)
            if self._recovery is not None and not torch.isfinite(output).all().item():
                raise RuntimeError("CAM probe returned non-finite values")
            del output
            if not probe and self.graph_startup.mode == "full":
                self.graph_startup.phase("warmup")
                self.graph_startup.phase("captured")
                self.graph_startup.wait_service_ready()
        except Exception as exc:
            self.graph_startup.fail(exc)
            raise

    def ffn_session(self) -> PushCAMSession | PullCAMSession | RegisteredBufferSession:
        return self._session

    def attention_step(self) -> AbstractContextManager[None]:
        return self._session.attention_step()

    def close(self) -> None:
        """Destroy the HCCL process group and clear pending transfer states."""
        recovery = self._recovery
        if recovery is None:
            self._session.prepare_close(self._initialized)
        else:
            with recovery.lock:
                if recovery.stage == "closed":
                    return
                if recovery.stage not in {"serving", "starting"}:
                    raise RuntimeError(f"Retain CAM resources during {recovery.stage}")
                self._session.prepare_close(self._initialized)
                recovery.stage = "closing"
        if self.cam_pg is not None:
            torch.distributed.destroy_process_group(self.cam_pg)
        self.cam_pg = None
        self._session.release()
        self._initialized = False
        if recovery:
            recovery.stage = "closed"

    def rebuild_session(
        self,
        change_id: str,
        host: str,
        port: int,
        deadline: float,
        *,
        release_graph: Callable[[], None] | None = None,
    ) -> bool:
        """Swap a quiescent CAM session after proving local window isolation."""
        self._require_initialized()
        old_session = self._session
        recovery = self._recovery
        if (
            recovery is None
            or self.cam_pg is None
            or not isinstance(old_session, CompactCAMSession)
        ):
            raise RuntimeError("CAM recovery is disabled")
        change_id = str(UUID(change_id))
        remaining_seconds(deadline)
        if not old_session.wait_submissions_stopped(deadline):
            raise RuntimeError("CAM session has not drained")
        self._prepare_session(
            recovery,
            change_id,
            host,
            port,
            deadline,
            online=False,
            release_graph=release_graph,
        )
        return self._install_session(recovery, change_id, online=False)

    def prepare_online_session(
        self,
        change_id: str,
        host: str,
        port: int,
        deadline: float,
        *,
        pause: bool = False,
    ) -> int:
        """Prepare a survivor's candidate on its background stream.

        The returned epoch is not authorization to use or retire either group.
        """
        change_id = str(UUID(change_id))
        recovery = self._recovery
        if (
            recovery is None
            or not self.graph_startup.online_capable
            or not self._supports_online()
        ):
            raise ValueError("Online preparation requires eligible CAM recovery")
        remaining_seconds(deadline)
        with torch.npu.stream(torch.npu.Stream(device=f"npu:{self.local_rank}")):
            return self._prepare_session(
                recovery, change_id, host, port, deadline, online=True, pause=pause
            )

    def _prepare_session(
        self,
        recovery: _CAMRecovery,
        change_id: str,
        host: str,
        port: int,
        deadline: float,
        *,
        online: bool,
        pause: bool = True,
        release_graph: Callable[[], None] | None = None,
    ) -> int:
        with recovery.lock:
            if (
                recovery.stage != "serving"
                or recovery.change_id == change_id
                or self.cam_pg is None
            ):
                raise RuntimeError("stale or overlapping CAM rebuild")
            recovery.change_id = change_id
            recovery.stage = "joining"
        startup = AsyncCAMGraphStartup(
            self.world_rank,
            self.attn_size,
            self.topology.world_size,
            recovery=True,
            graph_recovery=recovery.graph,
            deadline=deadline,
        )
        startup.plan = self.graph_startup.plan
        startup.previous_epoch = self.graph_startup.session_epoch
        if online:
            startup.pause = pause
        session = self._new_compact_session(startup)
        recovery.candidate_session = session
        try:
            old_window = query_hccl_window(self.group_name, self.world_rank)
            if not online:
                cam_logger.info(
                    "AFD retirement change=%s rank=%d epoch=%d stage=prepared",
                    change_id,
                    self.world_rank,
                    self.graph_startup.session_epoch,
                )
            group = self._create_group(startup, host, port, change_id)
            recovery.candidate_pg = group
            remaining_seconds(deadline)
            name = self._comm_name(group)
            remaining_seconds(deadline)
            window = query_hccl_window(name, self.world_rank)
            ensure_independent_windows(old_window, window)
            remaining_seconds(deadline)
            if online and isinstance(session, PushCAMSession):
                session.initialize(f"npu:{self.local_rank}", name, online=True)
            else:
                session.initialize(f"npu:{self.local_rank}", name)
            # Immediate-only profiles already published quiescence before
            # joining the group. Their last release fence remains candidate.
            if recovery.graph and not online:
                self._retire_graph(release_graph, deadline)
            self._confirm_candidate(startup)
            with recovery.lock:
                recovery.prepared = (startup, name)
                recovery.stage = "online candidate" if online else "candidate"
            return startup.session_epoch
        except CandidatePlanRejectedError:
            # The Store callback rejected before PG creation. No device work
            # was submitted on this candidate; leave the old fence untouched.
            with recovery.lock:
                recovery.candidate_session = None
                recovery.stage = "serving"
            raise
        except Exception as exc:
            if self.cam_pg is not None:
                cam_logger.warning(
                    "AFD retirement change=%s rank=%d epoch=%d stage=retained",
                    change_id,
                    self.world_rank,
                    self.graph_startup.session_epoch,
                )
            startup.fail(exc)
            raise

    def fail_candidate(self, change_id: str, error: Exception) -> None:
        """Report a failed local fence on the new Store, never the old one."""
        recovery = self._recovery
        if (
            recovery is not None
            and recovery.change_id == change_id
            and recovery.prepared
        ):
            recovery.prepared[0].fail(error)

    @staticmethod
    def _retire_graph(
        release_graph: Callable[[], None] | None, deadline: float
    ) -> None:
        if release_graph is None:
            raise RuntimeError("Graph retirement required before CAM retirement")
        remaining_seconds(deadline)
        release_graph()

    def activate_online_session(
        self, change_id: str, *, release_graph: Callable[[], None] | None = None
    ) -> bool:
        """Commit only after the worker joined old execution and fenced the device."""
        recovery = self._recovery
        if recovery is None:
            raise RuntimeError("CAM recovery is disabled")
        return self._install_session(
            recovery, str(UUID(change_id)), online=True, release_graph=release_graph
        )

    def _install_session(
        self,
        recovery: _CAMRecovery,
        change_id: str,
        *,
        online: bool,
        release_graph: Callable[[], None] | None = None,
    ) -> bool:
        with recovery.lock:
            expected = "online candidate" if online else "candidate"
            if (
                recovery.change_id != change_id
                or recovery.stage != expected
                or self.cam_pg is None
                or recovery.prepared is None
            ):
                raise RuntimeError("No matching CAM candidate")
            startup, name = recovery.prepared
            group, session = recovery.candidate_pg, recovery.candidate_session
            assert group is not None and session is not None
            deadline = startup.deadline
            assert deadline is not None
            recovery.stage = "committing"
        old_session = self._session
        assert isinstance(old_session, CompactCAMSession)
        try:
            if online:
                if (
                    not old_session.wait_submissions_stopped(deadline)
                    or self.has_pending_attention
                ):
                    raise RuntimeError("Online CAM session has not drained")
                if isinstance(old_session, PullCAMSession):
                    old_session.validate_retirement()
                if recovery.graph:
                    # Only the executor may reset a drained graph. Keep its
                    # old window live until every peer confirms this fence.
                    startup.check_failure()
                    self._retire_graph(release_graph, deadline)
                previous = self.graph_startup.session_epoch
                cam_logger.info(
                    "AFD retirement change=%s rank=%d epoch=%d stage=prepared",
                    change_id,
                    self.world_rank,
                    previous,
                )
                startup.confirm_retirement(previous, deadline)
            # No further queries or submissions to the old communicator.
            # Never retry an ambiguous HCCL shutdown, including from close().
            recovery.stage = "retiring old group"
            cam_logger.info(
                "AFD retirement change=%s rank=%d epoch=%d stage=destroying",
                change_id,
                self.world_rank,
                self.graph_startup.session_epoch,
            )
            remaining_seconds(deadline)
            torch.distributed.destroy_process_group(self.cam_pg)
            self.cam_pg = None
            self._initialized = False
            recovery.stage = "old group retired"
            remaining_seconds(deadline)
            recovery.stage = "releasing old session"
            old_session.release()
            cam_logger.info(
                "AFD retirement change=%s rank=%d epoch=%d stage=released",
                change_id,
                self.world_rank,
                self.graph_startup.session_epoch,
            )
            self.cam_pg, self.group_name = group, name
            self.graph_startup, self._session = startup, session
            recovery.candidate_pg = recovery.candidate_session = None
            recovery.prepared = None
            recovery.stage = "old session released"
            remaining_seconds(deadline)
            self._initialized = True
            recovery.stage = "awaiting probe"
            self._start_recovered_session()
            return True
        except Exception as exc:
            startup.fail(exc)
            raise

    def _start_recovered_session(self) -> None:
        startup = self.graph_startup
        if startup.uses_graph:
            self._watch_graph_startup()
            if self.world_rank < self.attn_size:
                # FULL F consumes exactly one striped warmup per TP domain
                # before capture. Eager F serves it on its ordinary receiver.
                self._run_attention_startup(startup.deadline)

    def _watch_graph_startup(self) -> None:
        """Interrupt blocked new-session CAM waits, including replacement startup.

        Never abort a native stream or release resources from this thread.
        The watcher is joined before admission and never follows a session swap.
        """
        recovery = self._recovery
        startup, session = self.graph_startup, self._session
        assert isinstance(session, PushCAMSession)
        assert recovery is not None and startup.deadline is not None
        deadline = startup.deadline
        recovery.watch_stop.clear()

        def watch() -> None:
            try:
                while not recovery.watch_stop.wait(
                    min(POLL_SECONDS, remaining_seconds(deadline))
                ):
                    startup.check_failure()
            except Exception as exc:
                startup.fail(exc)
                try:
                    torch.npu.set_device(self.local_rank)
                    session.stop_submitting()
                    session.issue_cancel_copy()
                except Exception:
                    cam_logger.exception(
                        "CAM startup cancellation failed on rank %d", self.world_rank
                    )

        recovery.watcher = Thread(target=watch, name="AFDGraphStartup", daemon=True)
        recovery.watcher.start()

    def verify_session(self, change_id: str, deadline: float) -> bool:
        """Wait for every Attention rank to complete a CAM round trip."""
        recovery = self._recovery
        if recovery is None:
            raise RuntimeError("CAM recovery is disabled")
        with recovery.lock:
            if recovery.stage != "awaiting probe" or recovery.change_id != change_id:
                raise RuntimeError("unexpected CAM verification")
            recovery.stage = "verifying"
        try:
            if self.graph_startup.deadline is not None:
                deadline = min(deadline, self.graph_startup.deadline)
            remaining_seconds(deadline)
            if self.world_rank < self.attn_size:
                self.graph_startup.wait_service_ready(deadline)
                remaining_seconds(deadline)
                self._run_attention_startup(deadline, probe=True)
            elif recovery.graph:
                # Only the live receiver may publish service, after enqueue.
                self.graph_startup.wait_service_ready(deadline)
            else:
                self.graph_startup.service_ready()
            self.graph_startup.phase("probe", deadline)
            if self.graph_startup.uses_graph:
                recovery.watch_stop.set()
                assert recovery.watcher is not None
                recovery.watcher.join(timeout=remaining_seconds(deadline))
                self.graph_startup.raise_if_failed()
                if recovery.watcher.is_alive():
                    raise TimeoutError("Graph startup watcher did not exit")
                remaining_seconds(deadline)
                # Worker health and session identity are checked before close
                # or a subsequent rebuild can be admitted.
            else:
                if isinstance(self._session, PullCAMSession):
                    # pull_quiet/pull_stopped belong to a later normal shutdown,
                    # not to the recovery transaction that just completed.
                    remaining_seconds(deadline)
                    self.graph_startup.deadline = None
                recovery.stage = "serving"
            cam_logger.info(
                "AFD probe change=%s rank=%d execution=%s deadline=%.6f",
                change_id,
                self.world_rank,
                "graph" if recovery.graph else "eager",
                deadline,
            )
            return True
        except Exception as exc:
            self.graph_startup.fail(exc)
            raise

    def commit_graph_startup(self) -> None:
        """Local only. The Worker holds its admission lock; watcher is joined."""
        recovery = self._recovery
        if (
            recovery is None
            or not self.graph_startup.uses_graph
            or recovery.stage != "verifying"
        ):
            raise RuntimeError("unexpected CAM graph admission")
        self.graph_startup.raise_if_failed()
        recovery.stage = "serving"

    def select_experts(self, **kwargs: Any) -> tuple[Tensor, Tensor]:
        """Run the target vLLM-Ascend router on Attention."""
        return select_cam_experts(**kwargs)

    def _routing_topk(self, layer_idx: int) -> int:
        """Check logical K before RegisteredBufferSession pads to wire K."""
        if isinstance(self._session, RegisteredBufferSession):
            spec = self.vllm_config.speculative_config
            if spec is not None and spec.method == "dspark":
                target = self.vllm_config.model_config.hf_text_config
                if (
                    target.model_type in ("deepseek_v41", "deepseek_v41_text")
                    and layer_idx >= target.num_hidden_layers
                ):
                    return spec.draft_model_config.hf_text_config.num_experts_per_tok
        return self.topk

    def send_attn_output(
        self,
        hidden_states: Tensor,
        context: AFDTransferContext,
        *,
        topk_ids: Tensor | None = None,
        topk_weights: Tensor | None = None,
        dispatch_layout: CAMDispatchLayout | None = None,
        **kwargs: Any,
    ) -> None:
        """Validate routed activations, then submit through the selected protocol."""
        self._require_initialized()
        metadata = context.metadata
        if not metadata.validate_tensor_shape(tuple(hidden_states.shape)):
            raise ValueError(
                f"hidden_states shape {hidden_states.shape!r} does not match "
                f"AFD async metadata token count {metadata.total_tokens}",
            )
        states = AFDAsyncTransferState(
            batch_size=metadata.total_tokens,
            hidden_size=self.hidden_size,
            topk=self.topk,
            layer_idx=metadata.layer_idx,
        )
        context.states = states
        if topk_ids is None or topk_weights is None:
            raise RuntimeError(
                "CAMAsyncAFDConnector send_attn_output requires topk_ids/topk_weights",
            )
        topk_ids = topk_ids.to(dtype=self._session.topk_dtype).contiguous()
        topk_weights = topk_weights.to(dtype=torch.float32).contiguous()
        _validate_topk_payload(
            topk_ids,
            topk_weights,
            batch_size=states.batch_size,
            topk=self._routing_topk(metadata.layer_idx),
        )
        if states.batch_size > self.max_num_batched_tokens // self.tp_size:
            raise ValueError(
                "Async CAM batch exceeds max_num_batched_tokens / TP capacity"
            )
        hidden_states = hidden_states.contiguous()
        self._session.send_attention(
            self, context, hidden_states, topk_ids, topk_weights, dispatch_layout
        )

    def recv_ffn_output(
        self,
        ref_tensor: Tensor,
        ubatch_idx: int = 0,
        **kwargs: Any,
    ) -> Tensor:
        """Combine the oldest matching Push dispatch or the exclusive Pull window."""
        self._require_initialized()
        context = kwargs.get("context")
        return self._session.combine_attention(self, ref_tensor, ubatch_idx, context)

    def recv_attn_output(
        self,
        ubatch_idx: int = 0,
        **kwargs: Any,
    ) -> AFDA2FTransferPayload:
        """Receive a Push work item and preserve its compact return metadata."""
        self._require_initialized()
        return self._session.receive_ffn(self, ubatch_idx, **kwargs)

    def send_ffn_output(
        self,
        ffn_output: Tensor,
        context: AFDTransferContext,
        **kwargs: Any,
    ) -> None:
        """Return a Push work item with its original dispatch metadata."""
        self._require_initialized()
        self._session.return_ffn(self, ffn_output, context, **kwargs)

    def _require_initialized(self) -> None:
        if not self._initialized:
            raise RuntimeError("CAMAsyncAFDConnector is not initialized")


def build_async_topology(
    afd_config: AFDConfig,
    role_rank: int,
    *,
    num_routed_experts: int | None = None,
) -> AFDAsyncTopology:
    """Map the actual role-local rank after config and deployment admission.

    The world is Attention-first: Attention role rank ``i`` maps to world rank
    ``i`` and FFN role rank ``j`` maps to
    ``num_attention_ranks + j``. Routed experts are evenly distributed across FFN
    ranks, so the routed-expert count must divide by the FFN rank count.
    """
    attn_size = afd_config.num_attention_ranks
    ffn_size = afd_config.num_ffn_ranks
    if role_rank < 0:
        raise ValueError(f"AFD async role rank must be non-negative, got {role_rank}")

    if afd_config.role == "attention":
        if role_rank >= attn_size:
            raise ValueError(
                "Attention role rank must be within attention size "
                f"(rank={role_rank}, size={attn_size})",
            )
        world_rank = role_rank
    else:
        if role_rank >= ffn_size:
            raise ValueError(
                "FFN role rank must be within FFN size "
                f"(rank={role_rank}, size={ffn_size})",
            )
        world_rank = attn_size + role_rank

    expert_count = num_routed_experts if num_routed_experts is not None else ffn_size
    # Divisibility is enforced at worker admission by
    # fail_if_unsupported_npu_afd_features on both roles.
    expert_per_rank = expert_count // ffn_size
    return AFDAsyncTopology(
        role=afd_config.role,
        role_rank=role_rank,
        world_rank=world_rank,
        attn_size=attn_size,
        ffn_size=ffn_size,
        expert_per_rank=expert_per_rank,
    )


__all__ = [
    "AFD_ASYNC_CAM_GROUP_NAME",
    "CAMAsyncAFDConnector",
    "CAMReceiverStoppedError",
    "AFDAsyncTransferState",
    "AFDAsyncTopology",
    "ATTN_RANKS_PER_DP_CONFIG_KEY",
    "CAM_COMM_ID",
    "build_async_topology",
    "select_cam_experts",
]
