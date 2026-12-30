// SPDX-License-Identifier: MIT
/*
 * Copyright (c) 2026 The ggml authors
 * Portions Copyright (c) 2026 Amlogic, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */


// Execution engine of the ggml-adla inference graph.
//
// The loop only: take the graph batch, switch the nodes with Graph::ChangeBatch,
// fill the inputs from the ggml side, walk the step program (or the node order
// for a simple graph), pass the step phase in RunExtents and call Run, publish
// the outputs. Data movement inside a node belongs to the node, including its
// staging and ownership, so nothing here can read a region early.
#ifndef ADLA_GRAPH_EXECUTOR_H
#define ADLA_GRAPH_EXECUTOR_H

#include <cstdint>
#include <string>
#include <vector>

#include "graph.h"
#include "node.h"
#include "tensor.h"

namespace ggml_adla::graph {

// Copy path between a graph tensor and the outside world. The ggml glue
// implements it later; these four calls keep this header free of ggml types.
class IGraphBridge {
public:
    virtual ~IGraphBridge() = default;
    virtual bool Read(const GraphIo & io, void * dst, size_t bytes) = 0;
    virtual bool Write(const GraphIo & io, const void * src, size_t bytes) = 0;
    virtual bool SyncIn(const GraphIo & io) = 0;
    virtual bool SyncOut(const GraphIo & io) = 0;
};

class Executor {
public:
    Executor();
    ~Executor();
    Executor(const Executor &) = delete;
    Executor & operator=(const Executor &) = delete;

    bool Attach(Graph * graph);
    void SetBridge(IGraphBridge * bridge);

    // One run at the given batch (0 = keep the current one). Walks the program
    // steps when the graph has any, otherwise the node order. Each step passes
    // its phase in RunExtents; BindPorts already received every phase binding.
    // end_step >= 0 runs only steps [0, end_step) and does not publish outputs:
    // a token tail uses this to run the layers but skip the final MLP/LMH block.
    // new_sequence marks the first token of a new sequence in RunExtents; nodes
    // with recurrent state reset it inside Run.
    // Returns false on the first node that fails; that node is left in Fault.
    // start_step > 0 runs only [start_step, end_step); publish=false leaves the
    // graph outputs unpublished, for callers that copy them row by row.
    bool Run(int32_t batch = 0, int32_t n_tokens = 0, int32_t end_step = -1,
             bool new_sequence = false, int32_t start_step = 0, bool publish = true);
private:
    bool fill_inputs();
    bool publish_outputs();
    bool run_node(IComputeNode * node, int32_t phase, const RunExtents & extents);

    Graph *        graph_ = nullptr;
    IGraphBridge * bridge_ = nullptr;
};

}  // namespace ggml_adla::graph

#endif
