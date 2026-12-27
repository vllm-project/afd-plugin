# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Description: NPU Attention-side worker for AFD execution.
# Create: 2026-05-25
# Note: Async transport operators are checked before device and distributed
#       initialization.
# History: 2026-05-25 create
"""NPU Attention-side worker for AFD execution."""

from __future__ import annotations

from typing import Any

from vllm.v1.worker.gpu_worker import _num_workspace_lanes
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
from afd_plugin.config import AFD_ASYNC_CONNECTOR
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


class AFDNPUAttentionWorker(NPUWorker):
    """Attention worker that creates an AFD-aware vLLM-Ascend runner."""

    afd_expected_role = "attention"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        apply_afd_ascend_patches_if_needed()
        super().__init__(*args, **kwargs)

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
            ensure_afd_async_ops_available()
        self.device = self._init_device()
        # FLA registration needs the selected device, before Runner construction.
        register_ascend_fla_customop()
        # Match vLLM's target/draft workspace isolation while keeping one
        # workspace per AFD stage even for explicit ubatch_size.
        init_workspace_manager(
            self.device,
            npu_afd_num_ubatches(self.vllm_config),
            _num_workspace_lanes(self.vllm_config),
        )
        self.model_runner = AFDNPUAttentionModelRunnerV2(
            self.vllm_config,
            self.device,
        )


__all__ = ["AFDNPUAttentionWorker"]
