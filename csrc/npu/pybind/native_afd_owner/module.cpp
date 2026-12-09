#include "native_afd_owner.hpp"

PYBIND11_MODULE(_C_ascend_native_afd, module) {
    afd_plugin::native_afd::bind_native_afd_owner(module);
    module.def("resolve_v2_operator_providers", &afd_plugin::native_afd::resolve_v2_operator_providers);
}
