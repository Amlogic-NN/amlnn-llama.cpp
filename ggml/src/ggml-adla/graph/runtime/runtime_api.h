// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

// Graph runtime context for the ADLA backend.
//
// Owns the runtime-only state (CPU fallback, output directory, plan model
// identity). It has no compiler/model code: the board and host plan execution
// both go through this API.
#ifndef ADLA_GRAPH_RUNTIME_API_H
#define ADLA_GRAPH_RUNTIME_API_H

#include <stdint.h>
#include <string>

#include "ggml.h"
#include "ggml-adla-exec.h"

struct adla_graph_runtime;

adla_graph_runtime * adla_graph_runtime_open(const char * output_dir,
                                             const char * model_name,
                                             const char * arch);
void adla_graph_runtime_close(adla_graph_runtime * rt);
void adla_graph_runtime_set_name(adla_graph_runtime * rt, const char * model_name);
void adla_graph_runtime_set_arch(adla_graph_runtime * rt, const char * arch);

// Returns ADLA_EXEC_OK/ADLA_EXEC_FAILED/NOT_HANDLED. On OK, *handled_nodes is
// the leading cgraph prefix the plan produced; the runtime runs the rest on
// the CPU fallback.
adla_exec_result adla_graph_runtime_execute(adla_graph_runtime * rt, ggml_cgraph * g,
                                            int32_t * handled_nodes);
void adla_graph_runtime_cpu_slice(adla_graph_runtime * rt, ggml_cgraph * g,
                                  int i0, int i1);

const std::string & adla_graph_runtime_output_dir();
const std::string & adla_graph_runtime_model_name();
const std::string & adla_graph_runtime_arch();

#endif
