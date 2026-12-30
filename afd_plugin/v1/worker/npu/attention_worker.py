# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Description: NPU Attention-side worker for AFD execution.
# Create: 2026-05-25
# Note: Async transport operators are checked before device and distributed
#       initialization.
# History: 2026-05-25 create
"""NPU Attention-side worker for AFD execution."""

from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING, Any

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
from afd_plugin.v1.worker.npu.attention_model_runner_v2 import (
    AFDNPUAttentionModelRunnerV2,
)
from afd_plugin.validation import (
    NPU_ATTENTION_WORKER_FQCN,
    assert_compatible_afd_stack,
    validate_npu_model_runner_v2_config,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class AFDNPUAttentionWorker(NPUWorker):
    """Attention worker that creates an AFD-aware vLLM-Ascend runner."""

    vllm_config: VllmConfig
    afd_expected_role = "attention"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        apply_afd_ascend_patches_if_needed()
        super().__init__(*args, **kwargs)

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
                cam_v2=afd_config.connector_extra_config.get(CAM_V2_PD_ROLE_KEY) is not None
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
