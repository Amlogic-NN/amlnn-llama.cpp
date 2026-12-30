// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

// Model-agnostic plan execution for ggml text graphs.
//
// The runtime loads a precompiled plan and the artifact files it names. It has
// no model builder, no manifest and no model switch: the plan's Graph.io entries
// are the ggml boundary and say which ggml tensors map to which plan inputs and
// outputs; the supported ubatches come from the nodes' QueryBatch.
#ifndef ADLA_GRAPH_PLAN_RUNTIME_H
#define ADLA_GRAPH_PLAN_RUNTIME_H

#include "ggml.h"
#include "ggml-adla-exec.h"

// Returns ADLA_EXEC_OK or ADLA_EXEC_FAILED. On OK, *handled_nodes (when not
// null) is the number of leading cgraph nodes the plan produced; the caller
// runs nodes [handled_nodes, n_nodes) as the ggml tail (pooling and similar).
adla_exec_result adla_graph_plan_execute(ggml_cgraph * g, int32_t * handled_nodes);

// Release the loaded plan and graph regions when the backend context closes.
void adla_graph_plan_shutdown();

#endif  // ADLA_GRAPH_PLAN_RUNTIME_H
