# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Amlogic, Inc.

# Runtime graph engine of the ggml-adla backend.
#
# Shared plan/graph/artifact contracts live in ../include; all runtime code is
# here: executor, runtime nodes, plan runtime, nnsdk/DMA sessions, CPU kernels
# and mmproj tower adapters. No compiler SDK and no model compile/plan code is
# part of this target.
option(GGML_ADLA_LOG_STANDALONE "Log without ggml for the graph tests" OFF)

file(GLOB ADLA_GRAPH_RUNTIME_SRC CONFIGURE_DEPENDS
    "*.cpp" "*.c"
    "nodes/*.cpp" "nodes/*.c"
    "runtime/*.cpp" "runtime/*.c")
# These TUs are part of prebuilt/aarch64/libggml-adla-internal.a.
list(REMOVE_ITEM ADLA_GRAPH_RUNTIME_SRC
    ${CMAKE_CURRENT_SOURCE_DIR}/nodes/adla_node.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/nodes/encoder_node.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/nodes/fa_npu_node.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/nodes/gdn_node.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime/kernel_customop.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime/kernel_layernorm.c
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime/kernel_neon_attn.c
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime/kernel_neon_gather.c
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime/kernel_rope.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime/kernel_solvetri.c)

set(ADLA_GRAPH_SHARED_SRC
    ${CMAKE_CURRENT_SOURCE_DIR}/../graph.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../node.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../tensor.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../plan.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../artifact_name.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../convert.c)

add_library(ggml-adla-graph STATIC ${ADLA_GRAPH_RUNTIME_SRC} ${ADLA_GRAPH_SHARED_SRC})
add_library(ggml-adla::graph ALIAS ggml-adla-graph)
if(TARGET adla-schemas)
    add_dependencies(ggml-adla-graph adla-schemas)
endif()

target_include_directories(ggml-adla-graph PUBLIC
    ${ADLA_SCHEMA_GEN_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/nodes
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime
    ${CMAKE_CURRENT_SOURCE_DIR}/../..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../include
    ${GGML_ADLA_NNSDK_INCLUDE_DIR}
    ${Vulkan_INCLUDE_DIRS})

target_compile_definitions(ggml-adla-graph PRIVATE ${ADLA_DEFS})
target_link_libraries(ggml-adla-graph PRIVATE
    ggml-base
    ${CMAKE_DL_LIBS}
    Vulkan::Vulkan)
if (GGML_OPENMP_TARGET_C)
    target_link_libraries(ggml-adla-graph PRIVATE ${GGML_OPENMP_TARGET_C})
endif()
if (GGML_ADLA_LOG_STANDALONE)
    target_compile_definitions(ggml-adla-graph PUBLIC GGML_ADLA_LOG_STANDALONE=1)
endif()
set_target_properties(ggml-adla-graph PROPERTIES POSITION_INDEPENDENT_CODE ON)
