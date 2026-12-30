# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Amlogic, Inc.

# Generate one FlatBuffers C++ header and adapt it to the SDK's flatbuffers
# the SDK flatbuffers ABI: drop the generated version guard and use Verifier instead of
# VerifierTemplate<B>. Invoked by add_custom_command from the ADLA CMakeLists.
#
# Inputs (-D): FLATC=flatc path, FBS=schema path, OUT_DIR=output directory.

if(NOT FLATC OR NOT FBS OR NOT OUT_DIR)
    message(FATAL_ERROR "GenerateFlatbuffers.cmake: FLATC, FBS and OUT_DIR are required")
endif()

get_filename_component(_name "${FBS}" NAME_WE)
set(_out "${OUT_DIR}/${_name}_generated.h")

file(MAKE_DIRECTORY "${OUT_DIR}")
execute_process(
    COMMAND "${FLATC}" --cpp -o "${OUT_DIR}" "${FBS}"
    RESULT_VARIABLE _rc
    OUTPUT_VARIABLE _stdout
    ERROR_VARIABLE _stderr)
if(NOT _rc EQUAL 0)
    message(FATAL_ERROR "flatc failed for ${FBS} (${_rc}):\n${_stdout}${_stderr}")
endif()

file(READ "${_out}" _text)
string(REGEX REPLACE
    "// Ensure the included flatbuffers\\.h is the same version[^\n]*\n// generated,[^\n]*\nstatic_assert\\([^\n]*\n[^\n]*\n[^\n]*\n[^\n]*\n"
    ""
    _text "${_text}")
string(REPLACE "::flatbuffers::VerifierTemplate<B>" "::flatbuffers::Verifier" _text "${_text}")
file(WRITE "${_out}" "${_text}")
