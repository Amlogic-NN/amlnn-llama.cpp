// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

// Enum conversions between the graph types and the plan flatbuffer.

#ifndef ADLA_GRAPH_PLAN_CONV_H
#define ADLA_GRAPH_PLAN_CONV_H

#include "graph_schema_generated.h"
#include "tensor.h"
#include "node.h"

namespace ggml_adla::graph::planconv {

ggml_adla::plan::TensorKind to_fb_role(TensorRole v);
TensorRole                  from_fb_role(ggml_adla::plan::TensorKind v);

ggml_adla::plan::IoKind to_fb_io_kind(IoKind v);
IoKind                  from_fb_io_kind(ggml_adla::plan::IoKind v);

}  // namespace ggml_adla::graph::planconv

#endif
