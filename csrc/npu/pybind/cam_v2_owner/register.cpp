#include "cam_v2_owner.hpp"

void afd_plugin::cam_v2::bind_cam_v2_module(pybind11::module_& module) {
    afd_plugin::cam_v2::bind_cam_v2_owner(module);
    module.def("resolve_v2_operator_providers", &afd_plugin::cam_v2::resolve_v2_operator_providers);
}
