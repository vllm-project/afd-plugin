# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Build BF16 group sizes without reading the CAM layer ID on the host."""

import torch


def dense_groups(
    counts: torch.Tensor, layer: torch.Tensor, groups: int
) -> torch.Tensor:
    experts = counts.numel()
    if not experts or groups != 26 * experts or groups > 1024 or layer.numel() != 1:
        raise ValueError("Expected 26 layers and at most 1024 BF16 groups")
    indices = torch.arange(1, 27, device=counts.device).view(-1, 1)
    return torch.where(indices == layer, counts.reshape(1, experts).long(), 0).flatten()
