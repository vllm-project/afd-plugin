# SPDX-License-Identifier: MIT
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Description: Measure per-operator and complete-chain Mega latency on A5.
# Create: 2026-12-01
# Note: Precision preflight must pass before warmup and timed samples.
# History: 2026-12-01 create
from tests.npu.mega_common import run

if __name__ == "__main__":
    raise SystemExit(run(performance=True))
