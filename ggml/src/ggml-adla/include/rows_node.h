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

// Row index node of the ggml-adla inference graph.
//
// The KV cache wants, for every token of the batch, the cache row that token
// writes and that its attention window reaches. That mapping belongs to the
// graph, not to a single node: the cache owner feeds the data the mapping comes
// from (today the positions), and this node turns it into the I32 row tensor
// bound as AuxRows to the nodes that write the cache.
//
// Ports: pos (I32, input, [n] or [4n] for M-RoPE), rows (I32, output, [n]).
// With one sequence and a compact cache row = position, so rows[t] = pos[t]
// (the t section of an M-RoPE position tensor). A cache that compacts or reuses
// rows replaces this mapping without touching the writers.
#ifndef ADLA_GRAPH_ROWS_NODE_H
#define ADLA_GRAPH_ROWS_NODE_H

#include <cstdint>
#include <string>
#include <vector>

#include "node.h"
#include "tensor.h"

namespace ggml_adla::graph {

class RowsNode final : public IComputeNode {
public:
    explicit RowsNode(std::string name = std::string());
    ~RowsNode() override;

    const std::string & name() const override { return name_; }
    size_t port_count() const override { return ports_.size(); }
    const PortDesc & port(size_t index) const override { return ports_[index]; }

    bool Init(const NodeCfg & cfg) override;
    bool NegotiateIOTensor(const std::string & tensor_name, TensorNegotiateRequest & req) override;
    bool BindPorts(std::vector<TensorBinding> & bindings) override;
    void UnbindPorts() override;
    int  QueryBatch(std::vector<int32_t> & batches) const override;
    bool ChangeBatch(int32_t batch) override;
    bool Run(const RunExtents & extents) override;
    void ExportStateTensors(std::vector<ITensor *> & out) override;
    void Reset() override;

private:
    struct Bound {
        int32_t   phase = 0;
        int32_t   batch = 0;
        TensorRef tensor;
    };
    static const Bound * choose(const std::vector<Bound> & list, int32_t phase, int32_t batch);
    std::string              name_;
    std::vector<PortDesc>    ports_;
    std::vector<Bound>       pos_binds_;
    std::vector<Bound>       rows_binds_;
};

}  // namespace ggml_adla::graph

#endif  // ADLA_GRAPH_ROWS_NODE_H
