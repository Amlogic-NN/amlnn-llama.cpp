// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

// GDN group node: S/cS state pairs are node-owned and swap input/output after every run.
//
// The artifact exposes S/cS state inputs and outputs as normal ports. The node
// hides them from the graph port table, allocates two dmabufs per state
// (TensorRole::State), binds input to one and output to the other, and swaps the
// two bindings after each Run. The next Run therefore reads the state the
// previous Run produced, across decode, prefill chunks and subgraph changes.
// RunExtents::new_sequence zeroes both buffers inside Run, so the graph never
// reaches into the node's state. Non-state ports (hidden, l_out, AP outputs)
// stay ordinary graph ports.
// Clean Qwen3.5 artifacts use the same port names in both subgraphs; older
// artifacts prefix the second subgraph with gg1_ and Run renames them.
#ifndef ADLA_GRAPH_GDN_NODE_H
#define ADLA_GRAPH_GDN_NODE_H

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "adla_node.h"
#include "node.h"
#include "tensor.h"

namespace ggml_adla::graph {

struct GDNStatePortMatch {
    std::string key;
    size_t      input = 0;
    size_t      output = 0;
};

class AdlaGDNNode final : public AdlaNode {
public:
    explicit AdlaGDNNode(std::string name = std::string());
    ~AdlaGDNNode() override;

    size_t port_count() const override;
    const PortDesc & port(size_t index) const override;

    bool Init(const NodeCfg & cfg) override;
    bool BindPorts(std::vector<TensorBinding> & bindings) override;
    bool ChangeBatch(int32_t batch) override;
    bool Run(const RunExtents & extents) override;
    void ExportStateTensors(std::vector<ITensor *> & out) override;
    void Reset() override;

    size_t state_pair_count() const;

    // Parse one artifact port name into a state key. S/cS keys are
    // "S:<layer>" and "cs:<layer>:<tap>"; non-state ports return false.
    static bool state_port_key(const std::string & name, std::string * key, bool * is_input);
    static bool match_state_ports(const std::vector<std::string> & inputs,
                                  const std::vector<std::string> & outputs,
                                  std::vector<GDNStatePortMatch> * matches);

private:
    struct StatePair;
    struct Impl;

    bool on_cfg(const NodeCfg & cfg) override;
    bool build_state_ports();
    bool is_state_port(const char * name) const;
    void zero_state();

    std::unique_ptr<Impl> impl_;

};

}  // namespace ggml_adla::graph

#endif  // ADLA_GRAPH_GDN_NODE_H
