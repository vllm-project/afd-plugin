# SPDX-License-Identifier: MIT
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# Description: Export the packed weight conversion used by AsyncMega.
# Create: 2026-12-22
# Note: MIT covers this AsyncMega code. See the repository LICENSE.
# History: 2026-12-30 document AsyncMega source attribution.

from .weights import transform_weights_for_mega_moe

__all__ = ["transform_weights_for_mega_moe"]
