# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

# Keep upstream #include paths and DeepJIT's recursive source hashing intact.
# Only the device include tree is needed after the host extension is built.
set(MEGA_SRC "${AFD_NPU_CSRC_DIR}/ascend_kernels")
set(MEGA_STAGE "${CMAKE_CURRENT_BINARY_DIR}/async_mega")
set(MEGA_INCLUDE "${MEGA_STAGE}/include/deep_gemm")

file(GLOB_RECURSE MEGA_HEADERS CONFIGURE_DEPENDS
  RELATIVE "${MEGA_SRC}/mega_utils" "${MEGA_SRC}/mega_utils/*.hpp")
foreach(header IN LISTS MEGA_HEADERS)
  configure_file("${MEGA_SRC}/mega_utils/${header}" "${MEGA_STAGE}/${header}" COPYONLY)
endforeach()

function(stage_mega_op directory name)
  set(src "${MEGA_SRC}/afd_async_${directory}_arch35")
  configure_file("${src}/op_api/${name}.hpp" "${MEGA_STAGE}/csrc/apis/${name}.hpp" COPYONLY)
  configure_file("${src}/op_host/${name}.hpp" "${MEGA_STAGE}/csrc/jit_kernels/${name}.hpp" COPYONLY)
  configure_file("${src}/op_kernel/arch35/${name}.hpp" "${MEGA_INCLUDE}/${name}.hpp" COPYONLY)
  configure_file("${src}/op_kernel/arch35/comm/${name}.hpp" "${MEGA_INCLUDE}/comm/${name}.hpp" COPYONLY)
endfunction()
stage_mega_op(atten_send async_attn_send)
configure_file(
  "${MEGA_SRC}/afd_async_atten_send_arch35/op_kernel/arch35/comm/async_attn_send_bucket.hpp"
  "${MEGA_INCLUDE}/comm/async_attn_send_bucket.hpp" COPYONLY)
stage_mega_op(mega_ffn async_mega_ffn)
stage_mega_op(atten_recv async_attn_recv)

set(AFD_MAX_MBT "32768" CACHE STRING "Maximum total rows across two A5 DBO slots")
if(NOT AFD_MAX_MBT MATCHES "^[1-9][0-9]*$" OR AFD_MAX_MBT GREATER 131072)
  message(FATAL_ERROR "AFD_MAX_MBT must be an integer in 1..131072")
endif()
set(MEGA_SLOT_ROWS 4096)
while(TRUE)
  math(EXPR total_rows "2 * ${MEGA_SLOT_ROWS}")
  if(total_rows GREATER_EQUAL AFD_MAX_MBT)
    break()
  endif()
  set(MEGA_SLOT_ROWS "${total_rows}")
endwhile()
configure_file("${MEGA_SRC}/mega_utils/include/deep_gemm/layout/async_capacity.hpp.in"
  "${MEGA_INCLUDE}/layout/async_capacity.hpp" @ONLY)

pybind11_add_module(afd_plugin_mega_C NO_EXTRAS "${CMAKE_CURRENT_LIST_DIR}/module.cpp")
set_target_properties(afd_plugin_mega_C PROPERTIES
  OUTPUT_NAME "_C_afd_async_mega"
  CXX_STANDARD 20
  INSTALL_RPATH "$ORIGIN;$ORIGIN/../torch/lib;$ORIGIN/../torch_npu/lib;${ASCEND_HOME_PATH}/lib64")
target_compile_definitions(afd_plugin_mega_C PRIVATE
  TORCH_EXTENSION_NAME=_C_afd_async_mega FMT_HEADER_ONLY)
separate_arguments(MEGA_TORCH_FLAGS NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
target_compile_options(afd_plugin_mega_C PRIVATE ${MEGA_TORCH_FLAGS}
  -fno-gnu-unique -Wno-psabi -Wno-deprecated-declarations)
target_include_directories(afd_plugin_mega_C BEFORE PRIVATE
  "${MEGA_STAGE}/csrc"
  "${MEGA_STAGE}/include"
  "${MEGA_SRC}/third_party/deep_jit/include"
  "${ASCEND_HOME_PATH}/include"
  "${TORCH_NPU_PATH}/include"
  "${TORCH_NPU_PATH}/include/third_party/acl/inc"
  "${TORCH_NPU_PATH}/.."
  ${TORCH_INCLUDE_DIRS})
target_link_directories(afd_plugin_mega_C PRIVATE
  "${TORCH_INSTALL_PREFIX}/lib" "${TORCH_NPU_PATH}/lib" "${ASCEND_HOME_PATH}/lib64")
target_link_libraries(afd_plugin_mega_C PRIVATE
  ${TORCH_LIBRARIES} torch_python torch_npu ascendcl hccl_fwk hccl hcomm opapi dl)
target_link_options(afd_plugin_mega_C PRIVATE "-Wl,-Bsymbolic-functions")
install(TARGETS afd_plugin_mega_C LIBRARY DESTINATION afd_plugin)
install(DIRECTORY "${MEGA_STAGE}/include/" DESTINATION afd_plugin/_mega_jit/include)
