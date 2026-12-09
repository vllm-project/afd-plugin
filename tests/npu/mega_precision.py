# SPDX-License-Identifier: MIT
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Description: Qualify the three bundled Mega operators against a CPU reference.
# Create: 2026-12-01
# Note: Launch with torchrun -m tests.npu.mega_precision on A5.
# History: 2026-12-01 create
from tests.npu.mega_common import run

if __name__ == "__main__":
    raise SystemExit(run(performance=False))
