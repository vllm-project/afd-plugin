# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Admission for single-domain CAMP2P windows."""

import os
from threading import Lock

# Graphs and the native tiling cache retain communicator addresses until exit.
_session = Lock()


def reserve_windows(
    attn: int,
    ffn: int,
    rows: int,
    hidden: int,
    topk: int,
    element_bytes: int,
    buffer_mb: int | None,
) -> None:
    if ffn <= 0 or attn <= 0 or attn + ffn > 8 or attn % ffn:
        raise ValueError("910B requires integral A/F fan-in and at most 8 ranks")
    # Per Attention peer, including HCCL reservation, mailbox and route fields.
    capacity = buffer_mb or int(os.getenv("HCCL_BUFFSIZE", "200"))
    required = (6 << 20) + 8 * 512 + 32 + rows * (hidden * element_bytes + 8 * topk)
    if required > capacity << 20:
        raise ValueError(f"910B needs {required} bytes per HCCL window")
    if not _session.acquire(blocking=False):
        raise RuntimeError("Restart the process before recreating 910B CAMP2P")
