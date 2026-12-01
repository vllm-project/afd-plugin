# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""GPU standalone FFN backends for DeepEP M2N and async NVSHMEM.

The adapters and settings are CPU-only. The environments, FFN models and
backends load torch, vLLM and the selected transport after launch validation.
"""

GPU_ASYNC_BACKEND = "gpu-async"
GPU_DEEPEP_M2N_BACKEND = "gpu-deepep-m2n"
