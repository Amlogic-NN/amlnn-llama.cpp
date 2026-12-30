// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

// Built-in node factories. Registered once, independently of any model.
#ifndef ADLA_GRAPH_FACTORIES_H
#define ADLA_GRAPH_FACTORIES_H

namespace ggml_adla::graph {

// Idempotent. Called when a Graph is created so every plan executor tag has a
// factory even when no model code ran before the graph.
void RegisterBuiltinFactories();

}  // namespace ggml_adla::graph

#endif  // ADLA_GRAPH_FACTORIES_H
