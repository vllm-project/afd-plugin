# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Apply to the pinned DeepEP reference harness before torchrun.
/^import .*# noqa: F401 - registers .* torch ops$/c\
import afd_async_op_lib  # noqa: F401 -- load the plugin registrations
/^CAM = torch\.ops\./c\
CAM = torch.ops.afd_async_op_lib
s/CAM\.cam_deepep_(dispatch|combine)_(send|recv)\(/CAM.afd_async_\1_\2_arch35(/g
