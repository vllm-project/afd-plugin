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
from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.compilation.static_kernel import initialize_static_kernel_runtime
from vllm_ascend.worker.worker import NPUWorker

from afd_plugin.compat.npu import (
    apply_afd_ascend_patches_if_needed,
    fail_if_unsupported_npu_afd_features,
    fix_all2all_backend_for_afd,
    npu_afd_num_ubatches,
)
from afd_plugin.compat.npu.feature_validation import require_bf16_push_device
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
    is_v2_lite_bf16,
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
            if is_v2_lite_bf16(self.vllm_config):
                require_bf16_push_device(self.local_rank)
            ensure_afd_async_ops_available()
        super().init_device()

    # vLLM 770a0d5e Worker._init_workspace_and_model_runner only counts DBO.
    # AFD also needs separate workspaces for explicit ubatch_size. Keep the
    # target/draft lanes and the native sleep-mode allocation boundaries.
    def _init_workspace_and_model_runner(self) -> None:
        # ### PATCH START: preserve AFD stage geometry
        init_workspace_manager(
            self.device,
            npu_afd_num_ubatches(self.vllm_config),
            _num_workspace_lanes(self.vllm_config),
            alloc_context=lambda: self._maybe_get_memory_pool_context("workspace"),
        )
        # ### PATCH END: preserve AFD stage geometry
        with self._maybe_get_memory_pool_context(tag="runtime"):
            self.model_runner = self._make_model_runner()

    # Ascend 86f638ed NPUWorker._make_model_runner hardcodes the native runner.
    # Bind AFD Attention while retaining capture setup and native shutdown.
    def _make_model_runner(self):
        # ### PATCH START: use the AFD Attention runner
        model_runner = AFDNPUAttentionModelRunnerV2(self.vllm_config, self.device)
        # ### PATCH END: use the AFD Attention runner
        compilation = get_ascend_config().ascend_compilation_config
        if compilation.enable_static_kernel and not compilation.enable_npugraph_ex:
            initialize_static_kernel_runtime(self.vllm_config, capture=True)
            self._static_kernel_runtime_initialized = True
        return model_runner


__all__ = ["AFDNPUAttentionWorker"]
