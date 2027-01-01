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
from collections.abc import Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING, Any, Final, cast

import torch
from torch import Tensor

from afd_plugin.config import AFDConfig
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
    PullCAMSession,
    PushCAMSession,
)
from afd_plugin.connectors.npu.async_cam_runtime.async_cam_startup import (
    GRAPH_STARTUP_TIMEOUT_SECONDS,
    POLL_SECONDS,
    AsyncCAMGraphStartup,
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
from afd_plugin.validation import CAM_MAX_SOURCE_ROWS, cam_receive_capacity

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
                limit = DA_MAX_WINDOWS if result.cam_v2_pd_role == "da" else 2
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
        self.graph_startup = AsyncCAMGraphStartup(
            self.world_rank, self.attn_size, self.topology.world_size
        )
        backend = select_cam_backend(pull=extra_info.ffn_mega_moe)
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

            cudagraph_mode = getattr(
                getattr(self.vllm_config, "compilation_config", None),
                "cudagraph_mode",
                None,
            )
            cudagraph_mode_name = str(
                getattr(cudagraph_mode, "name", cudagraph_mode) or "NONE"
            ).upper()
            use_graph_cam_ops = (
                extra_info.cam_v2_pd_role in ("pa", "da")
                and not self.vllm_config.model_config.enforce_eager
                and cudagraph_mode_name in ("FULL", "FULL_DECODE_ONLY")
            )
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
                use_graph_cam_ops=use_graph_cam_ops,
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
        if backend is CAMBackend.PULL:
            return PullCAMSession(
                self.graph_startup,
                self.topology,
                hidden_size=self.hidden_size,
                topk=self.topk,
                max_num_batched_tokens=self.max_num_batched_tokens,
                tp_size=self.tp_size,
                receive_capacity=cam_receive_capacity(),
            )
        return PushCAMSession(self.activation_dtype)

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
        world sizes fail or time out during the 30-minute rendezvous.
        """
        if self._initialized:
            return

        self.cam_pg = init_afd_process_group(
            backend="hccl",
            init_method=f"tcp://{self.afd_config.host}:{self.afd_config.port}",
            world_size=self.topology.world_size,
            rank=self.world_rank,
            group_name=AFD_ASYNC_CAM_GROUP_NAME,
            timeout=timedelta(minutes=30),
            pg_options=create_hccl_process_group_options(
                self.hccl_buffer_size_mb,
            ),
            store_callback=self._initialize_graph_startup,
        )
        backend = self.cam_pg._get_backend(torch.device("npu"))
        self.group_name = str(backend.get_hccl_comm_name(self.world_rank))
        try:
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
        except Exception as exc:
            self.graph_startup.fail(exc)
            raise
        self._initialized = True
        if self.graph_startup.mode == "full" and self.world_rank < self.attn_size:
            self._run_attention_graph_startup()

    def _initialize_graph_startup(self, store: Store) -> None:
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
        if self.extra_info.cam_v2_pd_role is not None:
            pa_sources, da_sources = cam_v2_role_source_masks(
                self.attn_size,
                self.extra_info.attention_topology,
                self.extra_info.attn_ranks_per_dp,
                self.extra_info.num_pa_dps,
            )
            if da_sources:
                parallel = self.vllm_config.parallel_config
                pa_count = 0
                if self.extra_info.cam_v2_pd_role == "pa":
                    pa_count = self.extra_info.window_count or 1
                count = 0
                if self.extra_info.cam_v2_pd_role == "da":
                    stages = int(parallel.num_ubatches) if parallel.use_ubatching else 1
                    if self.extra_info.window_count is not None:
                        count = self.extra_info.window_count
                    else:
                        plan = resolve_execution_plan(self.vllm_config)
                        if plan.uses_serial_microbatch:
                            count = 1
                        else:
                            count = stages
                self.graph_startup.initialize(
                    store,
                    signature + ":da-mb",
                    da_offer=(da_sources, count),
                    pa_offer=(pa_sources, pa_count),
                )
            else:
                self.graph_startup.initialize(store, signature)
        else:
            self.graph_startup.initialize(store, signature)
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
                if (
                    self.extra_info.window_count == 2
                    and self.extra_info.cam_v2_pd_role == "pa"
                ):
                    parallel = self.vllm_config.parallel_config
                    mode = self.vllm_config.compilation_config.cudagraph_mode
                    if (
                        not da_sources
                        or not parallel.use_ubatching
                        or parallel.num_ubatches != 2
                        or not self._session._use_graph_cam_ops()
                        or str(getattr(mode, "name", mode)).upper() != "FULL"
                    ):
                        raise ValueError("Dual PA windows require mixed FULL Graph DBO2")
                if getattr(self.graph_startup, "pa_window_count", 1) == 2 and (
                    not self._session.persistent_pd or self._session.dp_width != 1
                ):
                    raise ValueError(
                        "Dual PA windows require Persistent per-rank sources"
                    )
                if self.extra_info.cam_v2_pd_role == "da":
                    windows = self.graph_startup.da_window_count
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
                self.graph_startup.fail(exc)
                raise
            self.graph_startup.phase("da-window")
        # This store callback runs before ProcessGroupHCCL construction.
        # Do not let the peer enter HCCL if local resource admission fails.
        if (
            isinstance(self._session, RegisteredBufferSession)
            and self._session.core_config
        ):
            try:
                self._session.resolve_cores(self.local_rank)
                self.graph_startup.phase("megaffn-cores")
            except Exception as exc:
                self.graph_startup.fail(exc)
                raise
        if self.graph_startup.mode == "full":
            try:
                if self.max_num_batched_tokens // self.tp_size > CAM_MAX_SOURCE_ROWS:
                    raise ValueError(
                        "Async CAM graph source rows exceed the uint16 protocol bound"
                    )
                self.graph_startup.phase("validated")
            except Exception as exc:
                self.graph_startup.fail(exc)
                raise

    def wait_graph_device(self, event: torch.npu.Event) -> None:
        deadline = time.monotonic() + GRAPH_STARTUP_TIMEOUT_SECONDS
        while not event.query():
            self.graph_startup.check_failure()
            if time.monotonic() >= deadline:
                raise TimeoutError("Async graph warmup timed out; retain resources")
            time.sleep(POLL_SECONDS)

    def graph_startup_chunks(self) -> int:
        """Every A TP rank sends one row to experts [0, topk)."""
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

    def _run_attention_graph_startup(self) -> None:
        assert self.graph_startup.warmup_layer_id is not None
        device = torch.device(f"npu:{self.local_rank}")
        hidden = torch.ones(
            (1, self.hidden_size), dtype=self.activation_dtype, device=device
        )
        ids = torch.arange(self.topk, dtype=torch.int32, device=device).view(1, -1)
        weights = torch.full((1, self.topk), 1 / self.topk, device=device)
        try:
            # Every A/F rank participates in cold MC2 warmup before capture.
            context = AFDTransferContext(
                AFDTransferMetadata(self.graph_startup.warmup_layer_id, 0, [1])
            )
            self.send_attn_output(hidden, context, topk_ids=ids, topk_weights=weights)
            output = self.recv_ffn_output(hidden, context=context)
            done = torch.npu.Event()
            done.record()
            self.wait_graph_device(done)
            del output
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
        self._session.prepare_close(self._initialized)
        if self.cam_pg is not None:
            import torch.distributed as dist

            dist.destroy_process_group(self.cam_pg)
        self.cam_pg = None
        self._session.release()
        self._initialized = False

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
    "AFDAsyncTransferState",
    "AFDAsyncTopology",
    "ATTN_RANKS_PER_DP_CONFIG_KEY",
    "CAM_COMM_ID",
    "build_async_topology",
    "select_cam_experts",
]
