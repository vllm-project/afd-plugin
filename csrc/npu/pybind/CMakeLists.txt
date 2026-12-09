cmake_minimum_required(VERSION 3.16)
project(afd_plugin_ascend_ops LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(pybind11 REQUIRED)

execute_process(
  COMMAND "${PYTHON_EXECUTABLE}" "-c" "import torch; print(torch.utils.cmake_prefix_path)"
  OUTPUT_VARIABLE TORCH_CMAKE_PREFIX
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE TORCH_PREFIX_RESULT)
if(NOT TORCH_PREFIX_RESULT EQUAL 0)
  message(FATAL_ERROR "Failed to locate torch CMake prefix")
endif()
list(APPEND CMAKE_PREFIX_PATH "${TORCH_CMAKE_PREFIX}")

find_package(Torch REQUIRED)

if(NOT DEFINED TORCH_NPU_PATH OR TORCH_NPU_PATH STREQUAL "")
  execute_process(
    COMMAND "${PYTHON_EXECUTABLE}" "-c" "import pathlib, torch_npu; print(pathlib.Path(torch_npu.__file__).parent)"
    OUTPUT_VARIABLE TORCH_NPU_PATH
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE TORCH_NPU_RESULT)
  if(NOT TORCH_NPU_RESULT EQUAL 0)
    message(FATAL_ERROR "Failed to locate torch_npu")
  endif()
endif()

if(NOT DEFINED ASCEND_HOME_PATH OR ASCEND_HOME_PATH STREQUAL "")
  set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")
endif()
if(ASCEND_HOME_PATH STREQUAL "")
  set(ASCEND_HOME_PATH "$ENV{ASCEND_TOOLKIT_HOME}")
endif()
if(ASCEND_HOME_PATH STREQUAL "")
  set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

set(AFD_PLUGIN_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../..")
set(AFD_NPU_CSRC_DIR "${AFD_PLUGIN_ROOT}/csrc/npu")
set(AFD_CANN_OPS_DIR "${AFD_PLUGIN_ROOT}/afd_plugin/_cann_ops_custom/vendors/afd-plugin/op_api/lib")

pybind11_add_module(afd_plugin_ascend_C
  "${CMAKE_CURRENT_LIST_DIR}/torch_binding.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/torch_binding_meta.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/torch_binding_gmm_swiglu_quant.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/torch_binding_grouped_matmul.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/pytorch_extension/NPUBridge.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/pytorch_extension/NPUStorageImpl.cpp")

# Keep the extension and the run package on the same transport ABI.
if(NOT DEFINED AFD_SOC_VERSION OR AFD_SOC_VERSION STREQUAL "")
  set(AFD_SOC_VERSION "$ENV{SOC_VERSION}")
endif()
if(AFD_SOC_VERSION STREQUAL "")
  set(AFD_SOC_VERSION "910c")
endif()
if(AFD_SOC_VERSION STREQUAL "910c" OR AFD_SOC_VERSION MATCHES "^ascend910_93")
  target_sources(afd_plugin_ascend_C PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/afd_async_bindings.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/torch_binding_mega_moe_pull.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/torch_binding_mega_moe_comm.cpp")
elseif(AFD_SOC_VERSION STREQUAL "950" OR AFD_SOC_VERSION MATCHES "^[Aa]scend950")
  target_sources(afd_plugin_ascend_C PRIVATE
    afd_async/registrations.cpp
    afd_async/afd_async_dispatch_send_arch35.cpp
    afd_async/afd_async_dispatch_recv_arch35.cpp
    afd_async/afd_async_combine_send_arch35.cpp
    afd_async/afd_async_combine_recv_arch35.cpp)
  target_compile_definitions(afd_plugin_ascend_C PRIVATE AFD_ASYNC_REGISTERED_BUFFERS=1)
else()
  message(FATAL_ERROR "Unsupported AFD_SOC_VERSION: ${AFD_SOC_VERSION}")
endif()

set_target_properties(afd_plugin_ascend_C PROPERTIES OUTPUT_NAME "_C_ascend")
target_compile_definitions(afd_plugin_ascend_C PRIVATE TORCH_EXTENSION_NAME=_C_ascend)

target_include_directories(afd_plugin_ascend_C PRIVATE
  "${AFD_NPU_CSRC_DIR}"
  "${AFD_NPU_CSRC_DIR}/pybind/pytorch_extension"
  "${AFD_NPU_CSRC_DIR}/ascend_kernels"
  "${TORCH_INCLUDE_DIRS}"
  "${TORCH_NPU_PATH}/include"
  "${ASCEND_HOME_PATH}/include"
  "${ASCEND_HOME_PATH}/include/aclnn"
  "${ASCEND_HOME_PATH}/include/aclnn_kernels")

target_link_directories(afd_plugin_ascend_C PRIVATE
  "${TORCH_LIBRARY_DIRS}"
  "${TORCH_NPU_PATH}/lib"
  "${ASCEND_HOME_PATH}/lib64"
  "${AFD_CANN_OPS_DIR}")

target_link_libraries(afd_plugin_ascend_C PRIVATE
  "${TORCH_LIBRARIES}"
  torch_npu
  ascendcl
  dl
  opapi)

target_link_options(afd_plugin_ascend_C PRIVATE
  "-Wl,-rpath,$ORIGIN:$ORIGIN/_cann_ops_custom/vendors/afd-plugin/op_api/lib")

install(TARGETS afd_plugin_ascend_C LIBRARY DESTINATION afd_plugin)

# Mega conversion helpers contain non-inline definitions. Keep their single
# translation unit in a separate DSO instead of mixing it with _C_ascend.
if(AFD_SOC_VERSION STREQUAL "950" OR AFD_SOC_VERSION MATCHES "^[Aa]scend950")
  pybind11_add_module(afd_plugin_mega_C "${CMAKE_CURRENT_LIST_DIR}/afd_async_mega/module.cpp")
  set_target_properties(afd_plugin_mega_C PROPERTIES OUTPUT_NAME "_C_afd_async_mega")
  target_compile_definitions(afd_plugin_mega_C PRIVATE TORCH_EXTENSION_NAME=_C_afd_async_mega)
  separate_arguments(MEGA_TORCH_FLAGS NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
  target_compile_options(afd_plugin_mega_C PRIVATE ${MEGA_TORCH_FLAGS})

  # CANN must precede torch-npu's bundled ACL headers for FP8/FP4 enum values.
  target_include_directories(afd_plugin_mega_C BEFORE PRIVATE
    "${ASCEND_HOME_PATH}/include"
    "${ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/include"
    "${ASCEND_HOME_PATH}/include/aclnnop"
    "${TORCH_NPU_PATH}/include/third_party/hccl/inc"
    "${TORCH_NPU_PATH}/include/third_party/op-plugin"
    "${TORCH_NPU_PATH}/include"
    "${TORCH_NPU_PATH}/.."
    ${TORCH_INCLUDE_DIRS}
    "${AFD_NPU_CSRC_DIR}/ascend_kernels/mega_utils")
  target_link_directories(afd_plugin_mega_C PRIVATE
    "${TORCH_INSTALL_PREFIX}/lib"
    "${TORCH_NPU_PATH}/lib"
    "${ASCEND_HOME_PATH}/lib64")
  target_link_libraries(afd_plugin_mega_C PRIVATE
    ${TORCH_LIBRARIES} torch_python torch_npu ascendcl dl)
  set_target_properties(afd_plugin_mega_C PROPERTIES
    INSTALL_RPATH "$ORIGIN;$ORIGIN/../torch/lib;$ORIGIN/../torch_npu/lib;${ASCEND_HOME_PATH}/lib64")
  install(TARGETS afd_plugin_mega_C LIBRARY DESTINATION afd_plugin)
endif()

# Build separately from the existing A3 and registered CAM providers.
if((AFD_SOC_VERSION STREQUAL "950" OR AFD_SOC_VERSION MATCHES "^[Aa]scend950")
   AND "$ENV{AFD_ENABLE_NATIVE_AFD}" STREQUAL "1")
  set(NATIVE_AFD_OWNER_INCLUDE "${CMAKE_CURRENT_BINARY_DIR}/native_afd_owner")
  execute_process(
    COMMAND "${PYTHON_EXECUTABLE}" -B "${AFD_NPU_CSRC_DIR}/scripts/stage_native_ep_owner.py"
      --source "$ENV{AFD_NATIVE_EP_SOURCE}" --output "${NATIVE_AFD_OWNER_INCLUDE}"
    RESULT_VARIABLE NATIVE_AFD_STAGE_RESULT)
  if(NOT NATIVE_AFD_STAGE_RESULT EQUAL 0)
    message(FATAL_ERROR "Failed to stage pinned Native AFD owner headers")
  endif()
  pybind11_add_module(afd_plugin_native_afd_C
    native_afd_owner/module.cpp native_afd_owner/native_afd_owner.cpp
    torch_binding_native_afd.cpp pytorch_extension/NPUBridge.cpp pytorch_extension/NPUStorageImpl.cpp)
  set_target_properties(afd_plugin_native_afd_C PROPERTIES OUTPUT_NAME "_C_ascend_native_afd")
  target_compile_definitions(afd_plugin_native_afd_C PRIVATE AFD_NATIVE_AFD_PROVIDER=1)
  target_include_directories(afd_plugin_native_afd_C BEFORE PRIVATE
    "${ASCEND_HOME_PATH}/include" "${ASCEND_HOME_PATH}/aarch64-linux/include"
    "${ASCEND_HOME_PATH}/aarch64-linux/asc" "${ASCEND_HOME_PATH}/aarch64-linux/asc/include"
    "${ASCEND_HOME_PATH}/aarch64-linux/asc/include/adv_api" "${NATIVE_AFD_OWNER_INCLUDE}"
    "${AFD_NPU_CSRC_DIR}/ascend_kernels" "${AFD_NPU_CSRC_DIR}/ascend_kernels/utils/op_kernel"
    "${TORCH_NPU_PATH}/include" "${TORCH_NPU_PATH}/.." ${TORCH_INCLUDE_DIRS})
  target_link_directories(afd_plugin_native_afd_C PRIVATE
    "${TORCH_INSTALL_PREFIX}/lib"
    "${TORCH_LIBRARY_DIRS}"
    "${TORCH_NPU_PATH}/lib" "${ASCEND_HOME_PATH}/lib64" "${ASCEND_HOME_PATH}/aarch64-linux/lib64")
  target_link_libraries(afd_plugin_native_afd_C PRIVATE ${TORCH_LIBRARIES} torch_python
    torch_npu ascendcl dl opapi hcomm topoaddrinfo)
  set_target_properties(afd_plugin_native_afd_C PROPERTIES
    INSTALL_RPATH "$ORIGIN;$ORIGIN/../torch/lib;$ORIGIN/../torch_npu/lib;${ASCEND_HOME_PATH}/lib64")
  install(TARGETS afd_plugin_native_afd_C LIBRARY DESTINATION afd_plugin)
endif()
