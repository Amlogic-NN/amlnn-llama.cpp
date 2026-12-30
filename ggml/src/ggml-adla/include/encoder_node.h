// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

// Encoder layer-part node: chunked direct-bind AdlaNode for embeddinggemma2.
//
// The artifact is one plan-format encf layer part: F16 token-major ports
// {1,1,M',C}, with several subgraphs for different M' (64/128/256/512). The
// plan binds full token-major tensors whose token axis may be any M. Run picks
// a subgraph chunk size M' and tiles M: full chunks bind each port directly at
// the token-row byte offset; the last partial chunk stages zero-padded inputs
// and copies the real output rows back. QueryBatch reports dynamic (-1) and
// ChangeBatch accepts any positive M.
#ifndef ADLA_GRAPH_ENCODER_NODE_H
#define ADLA_GRAPH_ENCODER_NODE_H

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "adla_node.h"
#include "node.h"
#include "tensor.h"

namespace ggml_adla::graph {

class AdlaEncoderNode final : public AdlaNode {
public:
    explicit AdlaEncoderNode(std::string name = std::string());
    ~AdlaEncoderNode() override;

    size_t port_count() const override;
    const PortDesc & port(size_t index) const override;

    bool Init(const NodeCfg & cfg) override;
    bool NegotiateIOTensor(const std::string & tensor_name,
                           TensorNegotiateRequest & req) override;
    bool BindPorts(std::vector<TensorBinding> & bindings) override;
    void UnbindPorts() override;
    int  QueryBatch(std::vector<int32_t> & batches) const override;
    bool ChangeBatch(int32_t batch) override;
    bool Run(const RunExtents & extents) override;
    void Reset() override;

private:
    struct PortMeta;
    struct SubMeta;
    struct Bound;
    struct Stage;
    struct Impl;

    bool on_cfg(const NodeCfg & cfg) override;
    bool uses_direct_binding() const override { return true; }
    bool aux_bindings_are_ports() const override { return true; }
    bool derive_geometry();
    int32_t chunk_for(int32_t m) const;
    int32_t subgraph_for_chunk(int32_t chunk) const;
    const Bound * choose(int32_t port, int32_t phase, int32_t batch) const;
    bool alloc_stages();
    void release_stages();

    std::unique_ptr<Impl> impl_;

};

}  // namespace ggml_adla::graph

#endif  // ADLA_GRAPH_ENCODER_NODE_H
