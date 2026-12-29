# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Shared deterministic tensors and validation for the asynchronous benchmarks."""

import hashlib

import torch

TOPK = 6
HIDDEN, INTERMEDIATE, CAPACITY = 5120, 2304, 4096


def check(ok: bool, reason: str) -> None:
    if not ok:
        raise RuntimeError(reason)


def digest(tensors: tuple[torch.Tensor, ...]) -> str:
    value = hashlib.sha256()
    for t in tensors:
        value.update(t.contiguous().view(torch.uint8).cpu().numpy())
    return value.hexdigest()


def make_pair(shape: tuple[int, ...], seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    # Same packed formats as DeepGEMM-Ascend tests/test_mega_moe.py.
    torch.npu.manual_seed(seed)
    if len(shape) == 3:
        data = torch.randint(
            -128, 128, (*shape[:-1], shape[-1] // 2), dtype=torch.int8, device="npu"
        )
    else:
        data = (torch.randn(shape, dtype=torch.bfloat16, device="npu") * 32).to(
            torch.float8_e4m3fn
        )
    scales = torch.randint(
        123, 131, (*shape[:-1], shape[-1] // 32), dtype=torch.uint8, device="npu"
    )
    return data, scales.view(torch.int16)
