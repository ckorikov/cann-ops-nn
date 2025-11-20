# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

file(GLOB CURRENT_DIRS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)
foreach(SUB_DIR ${CURRENT_DIRS})
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${SUB_DIR}/CMakeLists.txt")
        add_subdirectory(${SUB_DIR})
    endif()
endforeach()


if(BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG)
  npu_op_library(${ONNX_PLUGIN_NAME}_common_obj GRAPH)
else()
  add_library(${ONNX_PLUGIN_NAME}_common_obj OBJECT)
endif()

file(GLOB ONNX_PLUGIN_NAME_COMMON_CPP_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/src/framework/*.cpp")

target_sources(${ONNX_PLUGIN_NAME}_common_obj PRIVATE ${ONNX_PLUGIN_NAME_COMMON_CPP_SOURCES})

target_include_directories(${ONNX_PLUGIN_NAME}_common_obj
  PRIVATE
  ${ONNX_PLUGIN_COMMON_INCLUDE}
)

target_link_libraries(${ONNX_PLUGIN_NAME}_common_obj
  PRIVATE
  $<BUILD_INTERFACE:intf_pub_cxx17>
)
