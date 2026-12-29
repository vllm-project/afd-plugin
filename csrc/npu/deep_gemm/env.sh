#!/bin/bash
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

# Source from Bash before invoking either the compiler or torchrun.
# shellcheck source=/dev/null
source /usr/local/Ascend/ascend-toolkit/set_env.sh || exit 1
# shellcheck source=/dev/null
source /usr/local/Ascend/cann/share/info/ascendnpu-ir/bin/set_env.sh || exit 1
# shellcheck source=/dev/null
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1 || exit 1
export PYTHONDONTWRITEBYTECODE=1
