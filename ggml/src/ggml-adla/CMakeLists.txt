# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Amlogic, Inc.

# ADLA NPU Backend
#
# Public release build. Users provide the system NNSDK release (nnsdk2.h);
# libnnsdk.so is loaded with dlopen only on the target board.
#
# Code that depends on unstable NNSDK/custom-op APIs is shipped in a separate
# prebuilt release package (x86_64, aarch64 and android64). The package is not
# tracked in Git/LFS; extract it and point GGML_ADLA_PREBUILT_DIR at it (or
# extract it to ggml/src/ggml-adla/prebuilt). On the host the runtime symbols
# are exported by x86_64/libggml-adla-models.so, which also provides the
# offline compiler and plan builder.
#
# Layout: include/ (shared headers), schema/ (FlatBuffers), graph/ (runtime),
# prebuilt/ (external release package). The glue below owns only the ggml
# backend/device/buffer vtables, graph_compute() and CPU affinity.

set(GGML_ADLA_NNSDK_INCLUDE_DIR "" CACHE PATH "Directory containing the system NNSDK header nnsdk2.h")
if(NOT GGML_ADLA_NNSDK_INCLUDE_DIR)
    find_path(GGML_ADLA_NNSDK_INCLUDE_DIR NAMES nnsdk2.h
        HINTS
            "$ENV{ADLA_SDK_ROOT}/include"
            "${ADLA_SDK_ROOT}/include"
            "/usr/include"
            "/usr/local/include")
endif()
if(NOT GGML_ADLA_NNSDK_INCLUDE_DIR)
    message(FATAL_ERROR "ADLA: nnsdk2.h not found. Install the NNSDK release or set GGML_ADLA_NNSDK_INCLUDE_DIR.")
endif()

set(GGML_ADLA_PREBUILT_DIR "" CACHE PATH "Directory containing the extracted ADLA prebuilt package (x86_64, aarch64, android64)")
if(NOT GGML_ADLA_PREBUILT_DIR)
    if(DEFINED ENV{GGML_ADLA_PREBUILT_DIR} AND NOT "$ENV{GGML_ADLA_PREBUILT_DIR}" STREQUAL "")
        set(GGML_ADLA_PREBUILT_DIR "$ENV{GGML_ADLA_PREBUILT_DIR}" CACHE PATH "Directory containing the extracted ADLA prebuilt package (x86_64, aarch64, android64)" FORCE)
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/prebuilt")
        set(GGML_ADLA_PREBUILT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/prebuilt" CACHE PATH "Directory containing the extracted ADLA prebuilt package (x86_64, aarch64, android64)" FORCE)
    endif()
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Android")
    set(_adla_is_board ON)
    set(_adla_prebuilt_arch android64)
    set(GGML_ADLA_MODELS_PREBUILT "" CACHE FILEPATH "Host-only prebuilt libggml-adla-models.so (not used on Android)")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    set(_adla_is_board ON)
    set(_adla_prebuilt_arch aarch64)
    set(GGML_ADLA_MODELS_PREBUILT "" CACHE FILEPATH "Host-only prebuilt libggml-adla-models.so (not used on the board)")
else()
    set(_adla_is_board OFF)
    set(_adla_prebuilt_arch x86_64)
    if(GGML_ADLA_PREBUILT_DIR)
        set(_adla_default_models "${GGML_ADLA_PREBUILT_DIR}/x86_64/libggml-adla-models.so")
    else()
        set(_adla_default_models "")
    endif()
    set(GGML_ADLA_MODELS_PREBUILT "${_adla_default_models}" CACHE FILEPATH "Host-only prebuilt libggml-adla-models.so (or its directory)")
endif()
if(_adla_is_board AND GGML_ADLA_MODELS_PREBUILT)
    message(FATAL_ERROR "ADLA: the board/Android runtime must not link the compiler/models library")
endif()
set(GGML_ADLA_WITH_MODELS OFF)
if(GGML_ADLA_MODELS_PREBUILT)
    set(GGML_ADLA_WITH_MODELS ON)
endif()

if(_adla_is_board)
    if(GGML_ADLA_PREBUILT_DIR)
        set(_adla_default_archive "${GGML_ADLA_PREBUILT_DIR}/${_adla_prebuilt_arch}/libggml-adla-internal.a")
    else()
        set(_adla_default_archive "")
    endif()
    set(GGML_ADLA_INTERNAL_ARCHIVE
        "${_adla_default_archive}"
        CACHE FILEPATH "Prebuilt board archive with the NNSDK-dependent runtime code")
    if(NOT EXISTS "${GGML_ADLA_INTERNAL_ARCHIVE}")
        message(FATAL_ERROR "ADLA: prebuilt internal archive not found: ${GGML_ADLA_INTERNAL_ARCHIVE}. Download the ADLA prebuilt release package and set GGML_ADLA_PREBUILT_DIR (or extract it to ggml/src/ggml-adla/prebuilt).")
    endif()
else()
    set(GGML_ADLA_INTERNAL_ARCHIVE "" CACHE FILEPATH "Unused on host: runtime symbols come from libggml-adla-models.so")
    if(NOT GGML_ADLA_MODELS_PREBUILT)
        message(FATAL_ERROR "ADLA: host build needs the prebuilt libggml-adla-models.so. Download the ADLA prebuilt release package and set GGML_ADLA_PREBUILT_DIR (or extract it to ggml/src/ggml-adla/prebuilt), or set GGML_ADLA_MODELS_PREBUILT.")
    endif()
endif()

set(GGML_ADLA_NNSDK_LIB "" CACHE FILEPATH "Optional libnnsdk.so path baked into the runtime loader")
set(GGML_ADLA_COMPILER_LIB "" CACHE FILEPATH "Optional host libcompiler_adla.so for linking prebuilt libggml-adla-models.so")

# ---------------------------------------------------------------------------
# FlatBuffers schemas
#
# The checked-in headers under include/ are the fallback for builds without
# flatc (and for the standalone graph tests). When flatc is available the
# headers are generated into the build tree from schema/*.fbs, so a schema
# change is picked up by the normal build.
# ---------------------------------------------------------------------------
option(GGML_ADLA_SCHEMA_GEN "ggml-adla: regenerate FlatBuffers headers with flatc (dev only; checked-in headers under include/ are the default)" OFF)
find_program(ADLA_FLATC NAMES flatc HINTS "${ADLA_SDK_ROOT}/bin" "$ENV{ADLA_SDK_ROOT}/bin")
set(ADLA_SCHEMA_FBS
    graph_schema cpu_attn_core embed_node layout_node rope_node)
set(ADLA_SCHEMA_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated/include")
set(ADLA_SCHEMA_GEN_OUTPUTS "")
if(GGML_ADLA_SCHEMA_GEN AND ADLA_FLATC)
    foreach(_schema ${ADLA_SCHEMA_FBS})
        set(_fbs "${CMAKE_CURRENT_SOURCE_DIR}/schema/${_schema}.fbs")
        set(_out "${ADLA_SCHEMA_GEN_DIR}/${_schema}_generated.h")
        add_custom_command(
            OUTPUT "${_out}"
            COMMAND "${CMAKE_COMMAND}"
                    "-DFLATC=${ADLA_FLATC}"
                    "-DFBS=${_fbs}"
                    "-DOUT_DIR=${ADLA_SCHEMA_GEN_DIR}"
                    -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/GenerateFlatbuffers.cmake"
            DEPENDS "${_fbs}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/GenerateFlatbuffers.cmake"
            COMMENT "Generating FlatBuffers header ${_schema}_generated.h"
            VERBATIM)
        list(APPEND ADLA_SCHEMA_GEN_OUTPUTS "${_out}")
    endforeach()
    add_custom_target(adla-schemas DEPENDS ${ADLA_SCHEMA_GEN_OUTPUTS})
    message(STATUS "ADLA: FlatBuffers headers generated with ${ADLA_FLATC}")
else()
    message(STATUS "ADLA: flatc not used; using checked-in FlatBuffers headers in include/")
endif()

# ---------------------------------------------------------------------------
# Shared compile definitions
# ---------------------------------------------------------------------------
set(ADLA_DEFS "")
if(GGML_ADLA_WITH_MODELS)
    list(APPEND ADLA_DEFS GGML_ADLA_WITH_MODELS=1)
else()
    list(APPEND ADLA_DEFS GGML_ADLA_WITH_MODELS=0)
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    # Device build: runtime is available; enable the amlnn_* execution path.
    list(APPEND ADLA_DEFS GGML_ADLA_TARGET_ARM64=1)
    if(GGML_ADLA_NNSDK_LIB)
        list(APPEND ADLA_DEFS GGML_ADLA_NNSDK_LIB="${GGML_ADLA_NNSDK_LIB}")
    endif()
else()
    # Host build: compiler-only. Runtime path is compiled in but dlopen will
    # fail gracefully at runtime (host has no NPU).
    list(APPEND ADLA_DEFS GGML_ADLA_HOST_COMPILE=1)
endif()

# ---------------------------------------------------------------------------
# The glue library
# ---------------------------------------------------------------------------

# Explicit source list: a new file here is a deliberate change, not a glob.
ggml_add_backend_library(ggml-adla
    ggml-adla.cpp
    include/ggml-adla-log.h)

target_compile_definitions(ggml-adla PRIVATE ${ADLA_DEFS} GGML_ADLA_EMBED_VULKAN=1)

# The dynamic backend loader expects filenames matching libggml-{name}-*.so.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    set_target_properties(ggml-adla PROPERTIES OUTPUT_NAME "ggml-adla-aarch64")
else()
    set_target_properties(ggml-adla PROPERTIES OUTPUT_NAME "ggml-adla-x64")
endif()

# NNSDK runtime: header-only at build time; libnnsdk.so is dlopen'd at runtime.
target_include_directories(ggml-adla PRIVATE ${GGML_ADLA_NNSDK_INCLUDE_DIR})

# dlopen support for the runtime loader.
target_link_libraries(ggml-adla PRIVATE ${CMAKE_DL_LIBS})

# --- embedded Vulkan backend (attention-core sink) ---------------------
# ggml-vulkan is compiled directly into this library (instead of being shipped
# as a separate dlopened backend) so llama never sees a second GPU device: the
# ADLA backend remains the only offload target and drives the Vulkan sink
# internally through ggml_backend_vk_reg().

find_package(Vulkan COMPONENTS glslc REQUIRED)
find_package(SPIRV-Headers CONFIG REQUIRED)

target_include_directories(ggml-adla PRIVATE
    ${Vulkan_INCLUDE_DIRS}
    ${CMAKE_CURRENT_BINARY_DIR})

target_link_libraries(ggml-adla PRIVATE Vulkan::Vulkan)

# graph/: runtime only. Shared plan/graph/artifact contracts live in this
# directory; graph/ implements execution, nodes, sessions and tower adapters.
target_include_directories(ggml-adla PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/graph
    ${CMAKE_CURRENT_SOURCE_DIR}/graph/runtime)
if(TARGET adla-schemas)
    target_include_directories(ggml-adla PRIVATE ${ADLA_SCHEMA_GEN_DIR})
    add_dependencies(ggml-adla adla-schemas)
endif()
add_subdirectory(graph)
target_link_libraries(ggml-adla PRIVATE ggml-adla-graph)
if(GGML_ADLA_INTERNAL_ARCHIVE)
    target_link_libraries(ggml-adla PRIVATE "${GGML_ADLA_INTERNAL_ARCHIVE}" ggml-adla-graph)
endif()

# models/: prebuilt host-only compiler/plan library.
if(GGML_ADLA_MODELS_PREBUILT)
    set(_adla_models_lib "${GGML_ADLA_MODELS_PREBUILT}")
    if(IS_DIRECTORY "${_adla_models_lib}")
        find_library(_adla_models_lib_found NAMES ggml-adla-models
                     PATHS "${_adla_models_lib}" NO_DEFAULT_PATH)
        set(_adla_models_lib "${_adla_models_lib_found}")
    endif()
    if(NOT _adla_models_lib OR NOT EXISTS "${_adla_models_lib}")
        message(FATAL_ERROR "ADLA: prebuilt models library not found: ${GGML_ADLA_MODELS_PREBUILT}")
    endif()
    add_library(ggml-adla-models SHARED IMPORTED GLOBAL)
    set_target_properties(ggml-adla-models PROPERTIES
        IMPORTED_LOCATION "${_adla_models_lib}"
        INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_link_libraries(ggml-adla PRIVATE ggml-adla-models)
    if(GGML_ADLA_COMPILER_LIB)
        if(NOT EXISTS "${GGML_ADLA_COMPILER_LIB}")
            message(FATAL_ERROR "ADLA: libcompiler_adla.so not found: ${GGML_ADLA_COMPILER_LIB}")
        endif()
        target_link_libraries(ggml-adla PUBLIC "${GGML_ADLA_COMPILER_LIB}")
    else()
        set(_adla_compiler_hints "$ENV{ADLA_SDK_ROOT}/libs/x86_64-linux-gnu")
        if(GGML_ADLA_PREBUILT_DIR)
            list(APPEND _adla_compiler_hints "${GGML_ADLA_PREBUILT_DIR}/x86_64")
        endif()
        find_library(_adla_compiler_lib NAMES compiler_adla
            HINTS ${_adla_compiler_hints})
        if(_adla_compiler_lib)
            target_link_libraries(ggml-adla PUBLIC "${_adla_compiler_lib}")
        else()
            message(STATUS "ADLA: libcompiler_adla.so not found; host link needs it (set GGML_ADLA_COMPILER_LIB)")
        endif()
    endif()
endif()

if (CMAKE_CROSSCOMPILING)
    find_program(HOST_C_COMPILER NAMES gcc clang NO_CMAKE_FIND_ROOT_PATH)
    find_program(HOST_CXX_COMPILER NAMES g++ clang++ NO_CMAKE_FIND_ROOT_PATH)
    if (NOT HOST_C_COMPILER OR NOT HOST_CXX_COMPILER)
        message(FATAL_ERROR "Host compiler not found for vulkan shaders-gen")
    endif()
    configure_file(${CMAKE_CURRENT_SOURCE_DIR}/../ggml-vulkan/cmake/host-toolchain.cmake.in ${CMAKE_CURRENT_BINARY_DIR}/host-toolchain.cmake @ONLY)
endif()

set(HOST_CMAKE_TOOLCHAIN_FILE "")
if (CMAKE_CROSSCOMPILING)
    set(HOST_CMAKE_TOOLCHAIN_FILE ${CMAKE_CURRENT_BINARY_DIR}/host-toolchain.cmake)
endif()

include(ExternalProject)
ExternalProject_Add(vulkan-shaders-gen-adla
    SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../ggml-vulkan/vulkan-shaders
    CMAKE_ARGS -DCMAKE_INSTALL_PREFIX=${CMAKE_CURRENT_BINARY_DIR}/adla-vk-shaders
               -DCMAKE_INSTALL_BINDIR=.
               -DCMAKE_BUILD_TYPE=$<CONFIG>
               -DCMAKE_TOOLCHAIN_FILE=${HOST_CMAKE_TOOLCHAIN_FILE}
    BUILD_COMMAND ${CMAKE_COMMAND} --build . --config $<CONFIG>
    BUILD_ALWAYS  TRUE
    INSTALL_COMMAND ${CMAKE_COMMAND} -E env --unset=DESTDIR
                    ${CMAKE_COMMAND} --install . --config $<CONFIG>
)

set (_ggml_adla_genshaders_dir "${CMAKE_CURRENT_BINARY_DIR}/adla-vk-shaders")
set (_ggml_adla_genshaders_cmd "${_ggml_adla_genshaders_dir}/vulkan-shaders-gen")
set (_ggml_adla_header     "${CMAKE_CURRENT_BINARY_DIR}/ggml-vulkan-shaders.hpp")
set (_ggml_adla_input_dir  "${CMAKE_CURRENT_SOURCE_DIR}/../ggml-vulkan/vulkan-shaders")
set (_ggml_adla_output_dir "${CMAKE_CURRENT_BINARY_DIR}/vulkan-shaders.spv")

file(GLOB _ggml_adla_shader_files CONFIGURE_DEPENDS "${_ggml_adla_input_dir}/*.comp")
file(GLOB _ggml_adla_shaders_gen_sources CONFIGURE_DEPENDS
          "${_ggml_adla_input_dir}/*.cpp"
          "${_ggml_adla_input_dir}/*.h")

add_custom_command(
    OUTPUT ${_ggml_adla_header}
    COMMAND ${_ggml_adla_genshaders_cmd}
        --output-dir ${_ggml_adla_output_dir}
        --target-hpp ${_ggml_adla_header}
    DEPENDS ${_ggml_adla_shaders_gen_sources}
            vulkan-shaders-gen-adla
    COMMENT "Generate vulkan shaders header (adla)"
)
target_sources(ggml-adla PRIVATE ${_ggml_adla_header})

foreach (file_full ${_ggml_adla_shader_files})
    get_filename_component(file ${file_full} NAME)
    set (_ggml_adla_target_cpp "${CMAKE_CURRENT_BINARY_DIR}/${file}.cpp")
    add_custom_command(
        OUTPUT  ${_ggml_adla_target_cpp}
        DEPFILE ${_ggml_adla_target_cpp}.d
        COMMAND ${_ggml_adla_genshaders_cmd}
            --glslc      ${Vulkan_GLSLC_EXECUTABLE}
            --source     ${file_full}
            --output-dir ${_ggml_adla_output_dir}
            --target-hpp ${_ggml_adla_header}
            --target-cpp ${_ggml_adla_target_cpp}
        DEPENDS ${file_full}
                ${_ggml_adla_shaders_gen_sources}
                vulkan-shaders-gen-adla
        COMMENT "Generate vulkan shaders for ${file} (adla)"
    )
    target_sources(ggml-adla PRIVATE ${_ggml_adla_target_cpp})
endforeach()

# v0.7.0 split the backend into ggml-vulkan.cpp (core), -buffers.cpp (buffer
# and transfer helpers) and -debug.cpp (logging/check helpers); all three are
# compiled into this library. They share the headers next to them, so the
# source dir is on the include path.
target_include_directories(ggml-adla PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../ggml-vulkan)
target_sources(ggml-adla PRIVATE
    ../ggml-vulkan/ggml-vulkan.cpp
    ../ggml-vulkan/ggml-vulkan-buffers.cpp
    ../ggml-vulkan/ggml-vulkan-debug.cpp)

# The kernel parallelizes over systems with OpenMP. OpenMP::OpenMP_C carries
# -fopenmp only for C sources, so the C++ TUs of this target are unchanged.
# GGML_OPENMP_TARGET_C is set by ggml/src/CMakeLists.txt (GGML_OPENMP option).
if(GGML_OPENMP_TARGET_C)
    target_link_libraries(ggml-adla PRIVATE ${GGML_OPENMP_TARGET_C})
endif()
