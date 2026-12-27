# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# op_kernel build for the AFD Ascend custom-op run package (npu_op_* build
# system): collects kernel compile options, then builds the AscendC kernel
# library linked against the tiling library.

# Collect all kernel compile options into a single list to avoid overwriting
# custom_compile_options.ini. Options carried over from the legacy
# per-operator CMakeLists (a2e/e2a): --cce-auto-sync=off,
# -Wno-deprecated-declarations, -Werror.
set(KERNEL_COMPILE_OPTS)

# Common options: add current source dir as global header search path
# (resolves the shared utils/op_kernel headers copied next to the kernels).
list(APPEND KERNEL_COMPILE_OPTS -I${CMAKE_CURRENT_SOURCE_DIR} -DASCENDC_DUMP=0 --cce-auto-sync=off -Wno-deprecated-declarations -Werror)

# Ascend 950 MX uses the numerical kernels and dispatch templates from CANN.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/grouped_matmul_layered_mx.cpp")
    set(AFD_CANN_MX_SRC "$ENV{AFD_CANN_MX_SRC}")
    if(NOT EXISTS "${AFD_CANN_MX_SRC}/grouped_matmul/op_kernel/grouped_matmul_apt.cpp")
        message(FATAL_ERROR "AFD_CANN_MX_SRC must point to the CANN ops-transformer AscendC source root")
    endif()
    set(AFD_MX_ADAPTED "${CMAKE_CURRENT_BINARY_DIR}/afd_layered_mx")
    execute_process(
        COMMAND python3 "${CMAKE_CURRENT_SOURCE_DIR}/afd_adapt_cann_layered_mx.py"
            "${AFD_CANN_MX_SRC}" "${AFD_MX_ADAPTED}" "${CMAKE_CURRENT_SOURCE_DIR}"
        RESULT_VARIABLE AFD_MX_ADAPT_STATUS
        ERROR_VARIABLE AFD_MX_ADAPT_ERROR)
    if(NOT AFD_MX_ADAPT_STATUS EQUAL 0)
        message(FATAL_ERROR "Unable to adapt CANN MX kernels: ${AFD_MX_ADAPT_ERROR}")
    endif()
    list(APPEND KERNEL_COMPILE_OPTS
        "-I${CMAKE_CURRENT_BINARY_DIR}" "-I${AFD_MX_ADAPTED}/common"
        "-I${AFD_CANN_MX_SRC}/common" "-I${AFD_CANN_MX_SRC}/common/op_kernel"
        "-I${AFD_CANN_MX_SRC}/common/cgmct/kernel")
endif()

# Mega uses CANN's W4A8 BlockMmad directly; ordinary operator builds do not need it.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/afd_mega_moe_pull_native.cpp")
    set(AFD_TRANSFORMER_DIR "opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc")
    find_path(AFD_MC2_INCLUDE_DIR
        NAMES template_linear_algebra_v2/catlass.hpp
        HINTS "${ASCEND_CANN_PACKAGE_PATH}" "$ENV{ASCEND_HOME_PATH}"
        PATH_SUFFIXES ${AFD_TRANSFORMER_DIR}/mega_moe/arch22
        NO_DEFAULT_PATH)
    if(AFD_MC2_INCLUDE_DIR AND EXISTS "${AFD_MC2_INCLUDE_DIR}/utils/block_mmad_w4a4.hpp")
        list(APPEND KERNEL_COMPILE_OPTS -I${AFD_MC2_INCLUDE_DIR})
        set(AFD_MC2_ACTIVATION_DIR "${AFD_MC2_INCLUDE_DIR}")
    else()
        find_path(AFD_MC2_92_DIR NAMES utils/block_mmad_w4a4.hpp
            HINTS "${ASCEND_CANN_PACKAGE_PATH}" "$ENV{ASCEND_HOME_PATH}"
            PATH_SUFFIXES ${AFD_TRANSFORMER_DIR}/mega_moe/op_kernel/arch22 NO_DEFAULT_PATH)
        find_path(AFD_CATLASS_92_DIR NAMES catlass/catlass.hpp
            HINTS "${ASCEND_CANN_PACKAGE_PATH}" "$ENV{ASCEND_HOME_PATH}"
            PATH_SUFFIXES ${AFD_TRANSFORMER_DIR}/common/catlass/include NO_DEFAULT_PATH)
        if(NOT AFD_MC2_92_DIR OR NOT AFD_CATLASS_92_DIR)
            message(FATAL_ERROR "AfdMegaMoePullNative requires CANN MC2 W4A8 and Catlass headers")
        endif()
        list(APPEND KERNEL_COMPILE_OPTS -DAFD_CANN_CATLASS_92=1 -DCATLASS_ARCH=2201
            -Wno-ignored-attributes -I${AFD_MC2_92_DIR} -I${AFD_CATLASS_92_DIR})
        set(AFD_MC2_ACTIVATION_DIR "${AFD_MC2_92_DIR}")
    endif()
    # The generated activation header lives outside the SDK utils directory.
    # Resolve sibling includes such as swiglu_epilogue_common.hpp from CANN 9.3.
    list(APPEND KERNEL_COMPILE_OPTS -I${AFD_MC2_ACTIVATION_DIR}/utils)
    # Keep the SDK pipeline while matching Layered's activation rounding.
    execute_process(
        COMMAND python3 "${CMAKE_CURRENT_SOURCE_DIR}/afd_mega_moe_patch_activation.py"
            "${AFD_MC2_ACTIVATION_DIR}/utils/block_epilogue_w4a8post_pertoken_swiglu.hpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/afd_mega_moe_activation.h"
        RESULT_VARIABLE AFD_ACTIVATION_PATCH_RESULT
        ERROR_VARIABLE AFD_ACTIVATION_PATCH_ERROR)
    if(NOT AFD_ACTIVATION_PATCH_RESULT EQUAL 0)
        message(FATAL_ERROR "Unable to adapt CANN activation: ${AFD_ACTIVATION_PATCH_ERROR}")
    endif()
endif()

# ### PATCH START: shared Mega headers and installed CANN dependencies
set(MEGA_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../mega_utils")
if(EXISTS "${MEGA_ROOT}")
    list(APPEND KERNEL_COMPILE_OPTS -DBUILD_OPEN_PROJECT)
    foreach(inc "${MEGA_ROOT}" ${MEGA_KERNEL_SDK_INCLUDES})
        list(APPEND KERNEL_COMPILE_OPTS "-I${inc}")
    endforeach()
    # Some SDK simple-kernel targets omit custom_compile_options.ini. The build
    # driver forwards this exact list to those generated OPC commands as well.
    set(MEGA_OPC_OPTIONS ${KERNEL_COMPILE_OPTS})
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        list(APPEND MEGA_OPC_OPTIONS -g -O0)
    endif()
    file(WRITE "${CMAKE_BINARY_DIR}/mega_kernel_options.txt" "${MEGA_OPC_OPTIONS}")
endif()
# ### PATCH END: shared Mega headers and installed CANN dependencies

# set custom compile options (single call to avoid overwriting)
if ("${CMAKE_BUILD_TYPE}x" STREQUAL "Debugx")
    npu_op_kernel_options("" ALL OPTIONS -g -O0 ${KERNEL_COMPILE_OPTS})
else()
    npu_op_kernel_options("" ALL OPTIONS ${KERNEL_COMPILE_OPTS})
endif()

# Collect AscendC kernel source files
npu_op_kernel_sources(ascendc_kernels
    KERNEL_DIR ./
)

set(NATIVE_AFD_COMPILE_OPTS ${KERNEL_COMPILE_OPTS}
    -I${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/asc/include/adv_api
    -mllvm -enable-hiipu-vf-loop-unroll
    -mllvm -cce-aicore-dcpreload-args=false)
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/afd_ffn_piece_plan_v2.cpp")
    npu_op_kernel_options(ascendc_kernels AfdFfnPiecePlanV2 OPTIONS ${NATIVE_AFD_COMPILE_OPTS})
endif()
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cam_afd_ffn_poll_timestamp_v2.cpp")
    npu_op_kernel_options(ascendc_kernels CamAfdFfnPollTimestampV2 OPTIONS ${NATIVE_AFD_COMPILE_OPTS})
endif()
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cam_afd_ffn_reference_scheduler_v2.cpp")
    npu_op_kernel_options(ascendc_kernels CamAfdFfnReferenceSchedulerV2 OPTIONS ${NATIVE_AFD_COMPILE_OPTS})
endif()
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/afd_ffn_scheduler_v2.cpp")
    npu_op_kernel_options(ascendc_kernels AfdFfnSchedulerV2 OPTIONS ${NATIVE_AFD_COMPILE_OPTS})
endif()
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/afd_async_dispatch_recv_v2.cpp")
    npu_op_kernel_options(ascendc_kernels AfdAsyncDispatchRecvV2 OPTIONS ${NATIVE_AFD_COMPILE_OPTS})
endif()
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/afd_async_dispatch_send_v2.cpp")
    npu_op_kernel_options(ascendc_kernels AfdAsyncDispatchSendV2 OPTIONS ${NATIVE_AFD_COMPILE_OPTS}
        -I${CMAKE_CURRENT_SOURCE_DIR}/native_afd_send)
endif()
foreach (combine_dir IN ITEMS send recv)
    if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/afd_async_combine_${combine_dir}_v2.cpp")
        if (combine_dir STREQUAL "send")
            set(combine_type AfdAsyncCombineSendV2)
            # Keep the Native metadata loop and its unroll hint. Bisheng can
            # report a missed transform for the AOT specialization.
            set(combine_options -Wno-error=pass-failed)
        else()
            set(combine_type AfdAsyncCombineRecvV2)
            set(combine_options)
        endif()
        npu_op_kernel_options(ascendc_kernels ${combine_type} OPTIONS ${NATIVE_AFD_COMPILE_OPTS}
            -I${CMAKE_CURRENT_SOURCE_DIR}/native_afd_combine ${combine_options})
    endif()
endforeach()
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/afd_cam_v2_dispatch_send_graph.cpp")
    npu_op_kernel_options(ascendc_kernels AfdCamV2DispatchSendGraph OPTIONS ${NATIVE_AFD_COMPILE_OPTS}
        -I${CMAKE_CURRENT_SOURCE_DIR}/native_afd_send)
endif()
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/afd_cam_v2_combine_recv_graph.cpp")
    npu_op_kernel_options(ascendc_kernels AfdCamV2CombineRecvGraph OPTIONS ${NATIVE_AFD_COMPILE_OPTS}
        -I${CMAKE_CURRENT_SOURCE_DIR}/native_afd_combine)
endif()

# Compile AscendC kernels and link with tiling library
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}/
    TILING_LIBRARY cust_optiling
)

# Register kernel library into the package
npu_op_package_add(${package_name}
    LIBRARY ascendc_kernels
)
