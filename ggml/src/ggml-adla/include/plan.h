// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

// Plan helpers shared by graph.cpp and plan.cpp.

#ifndef ADLA_GRAPH_PLAN_H
#define ADLA_GRAPH_PLAN_H

#include "graph.h"
#include "plan_conv.h"

namespace ggml_adla::graph {

// Read the graph IO boundary (inputs then outputs) from a plan file. Used before
// LoadPlan to find the ggml inputs; no node or artifact is opened here.
struct PlanIo {
    GraphIo io;
    bool    is_input = true;
};
bool ReadPlanIo(const std::string & path, std::vector<PlanIo> * out, std::string * err);

}  // namespace ggml_adla::graph

#endif
