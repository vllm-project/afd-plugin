# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Own the F-local GPU, the F-only vLLM config and its compute groups.

The connector world (bootstrap, control/lanes or symmetric window) belongs to
the connector. The vLLM world, DP and EP groups created here span only the
``torchrun`` F ranks; they exist so vLLM can construct FusedMoE and place
experts, and carry no per-step traffic.
"""

from __future__ import annotations

import os
from abc import abstractmethod
from typing import TYPE_CHECKING, Protocol, TypeVar

from afd_plugin.ffn_faas.platforms.environment import (
    FFNEnvironmentBase,
    FFNEnvironmentSettings,
)
from afd_plugin.ffn_faas.platforms.gpu.settings import (
    GPUAsyncFFNConfig,
    GPUFFNConfig,
)
from afd_plugin.ffn_faas.platforms.launch import reassert_external_launcher

if TYPE_CHECKING:
    from argparse import Namespace

    import torch
    from vllm.config import VllmConfig

# The connector imports its transport's library and vLLM's bundled DeepGEMM
# lazily, so a missing package would otherwise fail only after 27 GiB of
# experts were read. The preflight checks both before loading weights.
FUSED_EXPERTS_BACKEND = "fused_experts"
# Set by torchrun: rendezvous in its workers join the agent's TCP store.
TORCHELASTIC_AGENT_STORE_ENV = "TORCHELASTIC_USE_AGENT_STORE"
# vLLM's GPU Worker gives DBO two workspace slots.
DBO_WORKSPACE_UBATCHES = 2


class GPUEnvironmentSettings(FFNEnvironmentSettings, Protocol):
    """Settings required by the shared GPU FFN environment lifecycle."""

    @property
    def local_rank(self) -> int: ...


GPUSettingsT = TypeVar("GPUSettingsT", bound=GPUEnvironmentSettings)


class GPUFFNEnvironmentBase(FFNEnvironmentBase[GPUSettingsT]):
    """Shared GPU device, F-only config and compute-group lifecycle."""

    def __init__(self, settings: GPUSettingsT) -> None:
        """Record the settings; nothing native happens until ``initialize_device``."""
        super().__init__(settings, platform_name="GPU")

    @abstractmethod
    def _preflight_runtime(self) -> None:
        """Fail fast before reading weights when runtime dependencies are missing."""

    @abstractmethod
    def _validate_device(self, device: torch.device) -> None:
        """Check GPU device capability constraints for the selected connector."""

    def initialize_device(self, config: VllmConfig) -> None:
        """Select this rank's GPU after checking the launcher and runtime stack."""
        self.require_uninitialized()
        self.require_launcher_environment()
        self.require_no_borrowed_native_groups()
        self._preflight_runtime()

        import torch
        from vllm.platforms import current_platform
        from vllm.platforms.interface import set_assigned_physical_gpu_ids

        # Same step as vLLM's GPU Worker.init_device: register --device-ids
        # before mapping the local rank to a device.
        assigned = config.parallel_config.assigned_physical_gpu_ids
        if assigned is not None:
            if self.settings.local_rank >= len(assigned):
                raise ValueError("LOCAL_RANK is outside the --device-ids list")
            set_assigned_physical_gpu_ids(assigned)
        visible_index = current_platform.logical_device_id_to_visible_device_id(
            self.settings.local_rank
        )
        device = torch.device("cuda", visible_index)
        self._validate_device(device)
        torch.accelerator.set_device_index(device)
        self._device = device

    def _build_base_config(
        self, args: Namespace, *, routed_experts_connector: bool
    ) -> VllmConfig:
        """Build the F-only ``VllmConfig`` and apply the AFD model selection."""
        from vllm.engine.arg_utils import EngineArgs

        from afd_plugin.model_executor.models.model_utils import get_afd_model_config

        config = EngineArgs.from_cli_args(args).create_engine_config()
        # The F world is the already launched torchrun world, whatever executor
        # platform defaults would pick for an ordinary engine.
        reassert_external_launcher(config)
        config.model_config = get_afd_model_config(
            config.model_config,
            device_type="cuda",
            routed_experts_connector=routed_experts_connector,
        )
        return config

    def initialize_compute(self, config: VllmConfig) -> None:
        """Create the F-only NCCL world, model-parallel groups and workspace.

        Uses ``init_worker_distributed_environment``, the same function vLLM's
        GPU Worker calls (batch invariance, custom all-reduce setting, world,
        TP/PP/DP/EP groups), with the ``env://`` rendezvous ``torchrun``
        provides. With ``external_launcher`` vLLM keeps the launcher's world
        size and rank, so EP spans exactly the F ranks; this is re-checked
        because the connector's handshake assumes contiguous expert ranges
        over that world. Ownership is recorded before the first collective so
        a partial initialization is still torn down by ``close``. Then stops
        later rendezvous from joining the torchrun agent's store, so the AFD
        world can host its own, and initializes vLLM's workspace manager with
        the Worker's micro-batch count (two under DBO).
        """
        self.require_compute_initializable()
        from vllm.config import set_current_vllm_config
        from vllm.distributed.parallel_state import get_ep_group
        from vllm.platforms import current_platform
        from vllm.v1.worker.gpu_worker import init_worker_distributed_environment
        from vllm.v1.worker.workspace import init_workspace_manager

        settings = self.settings
        with set_current_vllm_config(config):
            self.mark_groups_owned()
            init_worker_distributed_environment(
                config,
                settings.rank,
                "env://",
                settings.local_rank,
                current_platform.dist_backend,
            )
            self._ep_group = get_ep_group()
            self.validate_ep_group(
                error_message="vLLM expert group differs from the F-only world"
            )
        # torchrun asks every ``tcp://``/``env://`` rendezvous in its workers
        # to join the agent's store. That is right for the F-only world above,
        # but the connector's AFD rendezvous at ``--host:--port`` must be
        # hosted independently, as in a ``vllm serve`` FFN; with the flag set,
        # every rank would wait as a client and nobody would listen. vLLM's
        # groups are already created, so drop it.
        os.environ.pop(TORCHELASTIC_AGENT_STORE_ENV, None)
        # Same slot count as Worker._init_workspace_and_model_runner.
        init_workspace_manager(
            self._device,
            DBO_WORKSPACE_UBATCHES if config.parallel_config.enable_dbo else 1,
        )

    def activate_thread(self) -> None:
        """Select this rank's GPU on the calling (receiver) thread.

        CUDA's current device is per thread; graph capture and the connector's
        streams run on the receiver thread.
        """
        import torch

        torch.cuda.set_device(self.device)

    def _destroy_groups(self) -> None:
        """Destroy the vLLM model-parallel groups and the F-only world.

        Only after the runner released CUDA graphs and connector buffers; a
        failed native seam never reaches here, so groups stay owned until
        process isolation.
        """
        from vllm.distributed.parallel_state import (
            destroy_distributed_environment,
            destroy_model_parallel,
        )
        from vllm.v1.worker.workspace import reset_workspace_manager

        reset_workspace_manager()
        destroy_model_parallel()
        destroy_distributed_environment()


class GPUFFNEnvironment(GPUFFNEnvironmentBase[GPUFFNConfig]):
    """GPU environment for DeepEP M2N routed-experts FFN."""

    def _preflight_runtime(self) -> None:
        from afd_plugin.connectors.gpu.deepep_m2n.connector import DeepEPM2NConfig
        from afd_plugin.connectors.gpu.deepep_m2n.transport import load_transport

        config = DeepEPM2NConfig.from_mapping(self.settings.connector_extra_config)
        load_transport(config.transport)
        if config.expert_backend != FUSED_EXPERTS_BACKEND:
            from afd_plugin.connectors.gpu.deepep_m2n.deepgemm import load_deepgemm

            load_deepgemm()

    def _validate_device(self, device: torch.device) -> None:
        import torch

        from afd_plugin.connectors.gpu.deepep_m2n.connector import MIN_SM_MAJOR

        major, minor = torch.cuda.get_device_capability(device)
        if major < MIN_SM_MAJOR:
            raise RuntimeError(
                f"DeepEP M2N needs SM{MIN_SM_MAJOR}0 or newer, got SM{major}{minor}"
            )

    def build_config(self, args: Namespace) -> VllmConfig:
        """Build the F-only ``VllmConfig`` and pin vLLM's MoE backend to Triton.

        The pin must happen before any FusedMoE is constructed: FusedMoE picks
        its weight layout at construction, and a reordered layout would be read
        silently wrong.
        """
        from afd_plugin.v1.worker.ffn_routed_experts_model_runner import (
            select_routed_moe_backend,
        )

        config = self._build_base_config(args, routed_experts_connector=True)
        select_routed_moe_backend(config)
        return config


class GPUAsyncFFNEnvironment(GPUFFNEnvironmentBase[GPUAsyncFFNConfig]):
    """GPU environment for asynchronous NVSHMEM FFN."""

    def _preflight_runtime(self) -> None:
        from afd_plugin.connectors.gpu.async_nvshmem.library import find_host_library

        find_host_library()

    def _validate_device(self, device: torch.device) -> None:
        return None

    def build_config(self, args: Namespace) -> VllmConfig:
        """Build the F-only ``VllmConfig`` keeping modular MoE and AFD role model."""
        return self._build_base_config(args, routed_experts_connector=False)
