# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Public import for the DeepEP reference harness to register the 950 operators."""

from afd_plugin.compat.npu.ops import (
    ensure_afd_ascend_ops_loaded,
    uses_afd_async_registered_buffers,
)

ensure_afd_ascend_ops_loaded()
if not uses_afd_async_registered_buffers():
    raise ImportError(
        "The registered-buffer operators require an Ascend 950 plugin build"
    )

from torch import ops  # noqa: E402 -- loading the extension registers the schemas

afd_async_dispatch_send_arch35 = ops.afd_async_op_lib.afd_async_dispatch_send_arch35
afd_async_dispatch_recv_arch35 = ops.afd_async_op_lib.afd_async_dispatch_recv_arch35
afd_async_combine_send_arch35 = ops.afd_async_op_lib.afd_async_combine_send_arch35
afd_async_combine_recv_arch35 = ops.afd_async_op_lib.afd_async_combine_recv_arch35
