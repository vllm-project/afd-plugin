// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#pragma once

#include <pybind11/pybind11.h>
#include <ATen/core/Tensor.h>

namespace afd_plugin::cam_v2 {

at::Tensor inspect_queue_context(const at::Tensor& context);
void bind_cam_v2_owner(pybind11::module_& module);
void bind_cam_v2_module(pybind11::module_& module);
pybind11::dict resolve_v2_operator_providers();

}  // namespace afd_plugin::cam_v2
