// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#pragma once

#include <pybind11/pybind11.h>

namespace afd_plugin::native_afd {

void bind_native_afd_owner(pybind11::module_& module);
pybind11::dict resolve_v2_operator_providers();

}  // namespace afd_plugin::native_afd
