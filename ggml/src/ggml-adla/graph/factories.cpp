// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

// Built-in node factories. The graph owns these node types; no model runtime
// registers anything.
#include "factories.h"

#include "graph.h"
#include "adla_node.h"
#include "attn_core_node.h"
#include "embed_node.h"
#include "embd_node.h"
#include "encoder_node.h"
#include "fa_npu_node.h"
#include "gather_node.h"
#include "gdn_node.h"
#include "layout_node.h"
#include "rope_node.h"
#include "rows_node.h"

namespace ggml_adla::graph {

void RegisterBuiltinFactories() {
    static bool done = false;
    if (done) {
        return;
    }
    done = true;
    Graph::RegisterFactory("adla", [](const std::string & n) {
        return std::make_unique<AdlaNode>(n);
    });
    Graph::RegisterFactory("rope", [](const std::string & n) {
        return std::make_unique<RopeNode>(n);
    });
    Graph::RegisterFactory("attn", [](const std::string & n) {
        return std::make_unique<AttnCoreNode>(n);
    });
    Graph::RegisterFactory("rows", [](const std::string & n) {
        return std::make_unique<RowsNode>(n);
    });
    Graph::RegisterFactory("fa_npu", [](const std::string & n) {
        return std::make_unique<FaNpuNode>(n);
    });
    Graph::RegisterFactory("embed", [](const std::string & n) {
        return std::make_unique<EmbedNode>(n);
    });
    Graph::RegisterFactory("embd", [](const std::string & n) {
        return std::make_unique<EmbdNode>(n);
    });
    Graph::RegisterFactory("layout", [](const std::string & n) {
        return std::make_unique<LayoutNode>(n);
    });
    Graph::RegisterFactory("gather", [](const std::string & n) {
        return std::make_unique<GatherNode>(n);
    });
    Graph::RegisterFactory("adla_gdn", [](const std::string & n) {
        return std::make_unique<AdlaGDNNode>(n);
    });
    Graph::RegisterFactory("adla_enc", [](const std::string & n) {
        return std::make_unique<AdlaEncoderNode>(n);
    });
}

}  // namespace ggml_adla::graph
