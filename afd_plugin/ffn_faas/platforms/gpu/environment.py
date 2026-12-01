# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Own the F-local GPU, the F-only vLLM config and its compute groups.

The M2N world (bootstrap, control and lane groups) belongs to the connector.
The vLLM world, DP and EP groups created here span only the ``torchrun`` F
ranks; they exist so vLLM can construct FusedMoE and place experts, and carry
no per-step traffic.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from afd_plugin.ffn_faas.platforms.environment import FFNEnvironmentBase
from afd_plugin.ffn_faas.platforms.gpu.settings import GPUFFNConfig
from afd_plugin.ffn_faas.platforms.launch import reassert_external_launcher

if TYPE_CHECKING:
    from argparse import Namespace

    from vllm.config import VllmConfig

# The connector imports its transport's library and vLLM's bundled DeepGEMM
# lazily, so a missing package would otherwise fail only after 27 GiB of
# experts were read. The preflight checks both before loading weights.
FUSED_EXPERTS_BACKEND = "fused_experts"
# Set by torchrun: rendezvous in its workers join the agent's TCP store.
TORCHELASTIC_AGENT_STORE_ENV = "TORCHELASTIC_USE_AGENT_STORE"
# vLLM's GPU Worker gives DBO two workspace slots.
DBO_WORKSPACE_UBATCHES = 2


class GPUFFNEnvironment(FFNEnvironmentBase[GPUFFNConfig]):
    """Never borrow unrelated groups or tear them down on a failed native seam.

    ``FFNEnvironmentBase`` owns the state, launcher checks, ownership flags,
    the EP-group check and close-state handling. This class adds the GPU
    device, the F-only ``VllmConfig`` (AFD routed-experts architecture and
    pinned MoE backend) and vLLM's GPU Worker distributed initializer.
    """

    def __init__(self, settings: GPUFFNConfig) -> None:
        """Record the settings; nothing native happens until ``initialize_device``."""
        super().__init__(settings, platform_name="GPU")

    def initialize_device(self, config: VllmConfig) -> None:
        """Select this rank's GPU after checking the launcher and native stack.

        Requires the ``torchrun`` environment to still match the settings and
        no pre-initialized ``torch.distributed`` or vLLM model-parallel state,
        so this process never adopts groups it does not own. Parses the
        connector options as the connector will and imports the selected
        transport (``transport``, afdEP-comm by default) and, for the
        DeepGEMM expert backend, the DeepGEMM bundled with vLLM, both through
        the connector's own loaders, so an invalid option or a missing
        package fails before any weight is read. Maps ``LOCAL_RANK``
        to the visible GPU the way vLLM's GPU Worker does: first registers the
        ``--device-ids`` assignment that ``config`` resolved, then maps through
        it (and ``CUDA_VISIBLE_DEVICES``). Requires SM90 or newer.
        """
        self.require_uninitialized()
        self.require_launcher_environment()
        self.require_no_borrowed_native_groups()
        settings = self.settings
        import torch
        from vllm.platforms import current_platform
        from vllm.platforms.interface import set_assigned_physical_gpu_ids

        from afd_plugin.connectors.gpu.deepep_m2n.connector import (
            MIN_SM_MAJOR,
            DeepEPM2NConfig,
        )
        from afd_plugin.connectors.gpu.deepep_m2n.transport import load_transport

        connector_config = DeepEPM2NConfig.from_mapping(settings.connector_extra_config)
        load_transport(connector_config.transport)
        if connector_config.expert_backend != FUSED_EXPERTS_BACKEND:
            from afd_plugin.connectors.gpu.deepep_m2n.deepgemm import load_deepgemm

            load_deepgemm()

        # Same step as vLLM's GPU Worker.init_device: register --device-ids
        # before mapping the local rank to a device.
        assigned = config.parallel_config.assigned_physical_gpu_ids
        if assigned is not None:
            if settings.local_rank >= len(assigned):
                raise ValueError("LOCAL_RANK is outside the --device-ids list")
            set_assigned_physical_gpu_ids(assigned)
        visible_index = current_platform.logical_device_id_to_visible_device_id(
            settings.local_rank
        )
        device = torch.device("cuda", visible_index)
        major, minor = torch.cuda.get_device_capability(device)
        if major < MIN_SM_MAJOR:
            raise RuntimeError(
                f"DeepEP M2N needs SM{MIN_SM_MAJOR}0 or newer, got SM{major}{minor}"
            )
        torch.accelerator.set_device_index(device)
        self._device = device

    def build_config(self, args: Namespace) -> VllmConfig:
        """Build the F-only ``VllmConfig`` exactly as the GPU FFN Worker sees it.

        Creates the config from the native engine CLI arguments through
        ``EngineArgs.from_cli_args`` and ``create_engine_config`` (with the
        AFD plugin's config patches, which accept DBO without a DeepEP
        all2all backend), then
        re-asserts the ``external_launcher`` executor, swaps in the
        FFN-only routed-experts architecture that ``AFDFFNWorker.init_device``
        selects for this connector, and selects vLLM's MoE backend as
        ``AFDFFNWorker._make_model_runner`` does: ``auto`` becomes Triton, and
        with the expert-major receive layout any other backend is rejected.
        Both must happen before any FusedMoE is constructed: FusedMoE picks its
        weight layout at construction, and the connector's executor would read
        a reordered layout silently wrong. With the token-major layout the FFN
        runs the selected backend's own kernel, so an explicit backend stays.
        """
        from vllm.engine.arg_utils import EngineArgs

        from afd_plugin.connectors.gpu.deepep_m2n.connector import (
            DeepEPM2NAFDConnector,
        )
        from afd_plugin.model_executor.models.model_utils import get_afd_model_config
        from afd_plugin.v1.worker.ffn_routed_experts_model_runner import (
            select_routed_moe_backend,
        )

        config = EngineArgs.from_cli_args(args).create_engine_config()
        # The F world is the already launched torchrun world, whatever executor
        # platform defaults would pick for an ordinary engine.
        reassert_external_launcher(config)
        config.model_config = get_afd_model_config(
            config.model_config,
            device_type="cuda",
            routed_experts_connector=True,
        )
        select_routed_moe_backend(
            config,
            token_rows=DeepEPM2NAFDConnector.delivers_token_rows(
                self.settings.connector_extra_config
            ),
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
        later rendezvous from joining the torchrun agent's store, so the M2N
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
        # but the connector's M2N rendezvous at ``--host:--port`` must be
        # hosted by M2N world rank 0 (F rank 0), as in a ``vllm serve`` FFN;
        # with the flag set, every rank would wait as a client and nobody
        # would listen. vLLM's groups are already created, so drop it.
        os.environ.pop(TORCHELASTIC_AGENT_STORE_ENV, None)
        # Same slot count as Worker._init_workspace_and_model_runner.
        init_workspace_manager(
            self._device,
            DBO_WORKSPACE_UBATCHES if config.parallel_config.enable_dbo else 1,
        )

    def activate_thread(self) -> None:
        """Select this rank's GPU on the calling (receiver) thread.

        CUDA's current device is per thread; graph capture and the connector's
        lane streams run on the receiver thread.
        """
        import torch

        torch.cuda.set_device(self.device)

    def _destroy_groups(self) -> None:
        """Destroy the vLLM model-parallel groups and the F-only world.

        Only after the runner released CUDA graphs and DeepEP buffers; a failed
        native seam never reaches here, so groups stay owned until process
        isolation.
        """
        from vllm.distributed.parallel_state import (
            destroy_distributed_environment,
            destroy_model_parallel,
        )
        from vllm.v1.worker.workspace import reset_workspace_manager

        reset_workspace_manager()
        destroy_model_parallel()
        destroy_distributed_environment()
