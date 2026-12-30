// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

// CPU row gather node of the ggml-adla inference graph.
//
// Copies F16 rows out of a token-major hidden tensor into the LM head input
// buffer, in the order of the out_ids tensor supplied by the caller. The hidden
// tensor is [D, M] (M rows of D f16 values) and the output is [D, N] (N rows of
// D f16 values), so the LM head input keeps the same M-major row layout.
//
// Ports: src (F16, input, [D, M]), ids (I32, input, [N]), dst (F16, output, [D, N]).
#ifndef ADLA_GRAPH_GATHER_NODE_H
#define ADLA_GRAPH_GATHER_NODE_H

#include <cstdint>
#include <string>
#include <vector>

#include "node.h"
#include "tensor.h"

namespace ggml_adla::graph {

class GatherNode final : public IComputeNode {
public:
    explicit GatherNode(std::string name = std::string());
    ~GatherNode() override;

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
    std::vector<Bound>       src_binds_;
    std::vector<Bound>       ids_binds_;
    std::vector<Bound>       dst_binds_;
};

}  // namespace ggml_adla::graph

#endif  // ADLA_GRAPH_GATHER_NODE_H
