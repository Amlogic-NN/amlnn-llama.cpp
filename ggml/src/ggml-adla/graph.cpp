// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

// Inference graph: storage, binding and batch switching (see graph.h).

#include "ggml-adla-log.h"

#include "graph.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <set>

#include "factories.h"
#include "graph_schema_generated.h"
#include "plan_conv.h"
#include "plan_shape.h"

namespace fb = ggml_adla::plan;
using namespace ggml_adla::graph::planconv;

#include <fstream>
#include <sstream>

namespace ggml_adla::graph {

struct Graph::TensorSlot {
    std::string             name;
    std::unique_ptr<ITensor> tensor;
    bool                     attached = false;  // region came from outside
    bool                     supplied = false;  // AttachTensor() replaced the plan placeholder
    // Plan view metadata (SetTensorView / Tensor.parent).
    std::string             view_parent;
    int32_t                 view_row_offset = 0;
    uint64_t                view_offset = 0;
    // Plan shape kept on LoadPlan so the digest covers the plan, not the
    // runtime dtype/alloc chosen by negotiation and Aux allocation.
    std::vector<int32_t>    plan_shape;
};

struct Graph::NodeSlot {
    std::string             name;
    std::string             executor;     // plan tag, also the factory key
    std::unique_ptr<IComputeNode> node;
    std::vector<uint8_t>    cfg;          // owned copy of the node cfg bytes
    std::vector<int32_t>    batches;      // from QueryBatch
};

struct Graph::BindingSlot {
    size_t      node = 0;
    std::string port;
    std::string tensor;
    int32_t     batch = 0;
    int32_t     phase = 0;
    int32_t     buffer = 0;
};


namespace {

Graph * g_instance = nullptr;

bool name_ok(const std::string & name) {
    if (name.empty()) {
        ADLA_LOG_ERROR("ADLA-graph: empty name\n");
        return false;
    }
    if (name.size() > kMaxNameLength) {
        ADLA_LOG_ERROR("ADLA-graph: name too long (%zu > %zu): %s\n", name.size(),
                     kMaxNameLength, name.substr(0, 32).c_str());
        return false;
    }
    return true;
}

}  // namespace

namespace {
std::unordered_map<std::string, NodeFactory> & factory_map() {
    static std::unordered_map<std::string, NodeFactory> m;
    return m;
}
}  // namespace

Graph & Graph::Instance() {
    if (!g_instance) {
        g_instance = new Graph();
    }
    return *g_instance;
}

void Graph::Shutdown() {
    delete g_instance;
    g_instance = nullptr;
}

Graph::Graph() {
    RegisterBuiltinFactories();
}

Graph::~Graph() {
    // nodes hold references into the tensors: tear them down first, in the same order
    // Reset uses, so no tensor is destroyed under a live reference
    Reset();
}

void Graph::Reset() {
    // Release every node explicitly before dropping tensor regions: node
    // reset tears down artifact sessions, direct/offset pools and state IO,
    // while bounds still point at valid tensors. Then tensors free all DMABUF
    // and host allocations, and only after that the plan may be replaced.
    for (auto & slot : nodes_) {
        if (slot && slot->node) slot->node->Reset();
    }
    nodes_.clear();
    order_.clear();
    order_ptr_.clear();
    steps_.clear();
    tensors_.clear();
    bindings_.clear();
    extra_bindings_.clear();
    type_negotiations_.clear();
    access_negotiations_.clear();
    access_negotiated_ = false;
    inputs_.clear();
    outputs_.clear();
    tensor_index_.clear();
    node_index_.clear();
    node_ptr_index_.clear();
    batch_mask_.clear();
    node_batches_.clear();
    bound_ = false;
    finalized_ = false;
    prepared_ = false;
    faulted_ = false;
    batch_ = 0;
    recurrent_ = false;
    tail_start_ = 0;
}

ITensor * Graph::AddTensor(std::unique_ptr<ITensor> tensor) {
    if (!tensor) {
        return nullptr;
    }
    const std::string name = tensor->name();
    if (!name_ok(name)) {
        return nullptr;
    }
    if (tensor_index_.count(name)) {
        ADLA_LOG_ERROR("ADLA-graph: duplicate tensor '%s'\n", name.c_str());
        return nullptr;
    }
    auto slot = std::make_unique<TensorSlot>();
    slot->name = name;
    ITensor * raw = tensor.get();
    slot->tensor = std::move(tensor);
    tensor_index_[name] = tensors_.size();
    tensors_.push_back(std::move(slot));
    return raw;
}

ITensor * Graph::AddWrappedTensor(std::unique_ptr<ITensor> tensor) {
    ITensor * raw = AddTensor(std::move(tensor));
    if (raw && !tensor_index_.empty()) {
        tensors_.back()->attached = true;
    }
    return raw;
}

bool Graph::AttachTensor(const std::string & name, std::unique_ptr<ITensor> tensor) {
    auto it = tensor_index_.find(name);
    if (it == tensor_index_.end()) {
        return false;
    }
    if (bound_) {
        ADLA_LOG_ERROR("ADLA-graph: AttachTensor after Bind: %s\n", name.c_str());
        return false;
    }
    tensors_[it->second]->tensor = std::move(tensor);
    tensors_[it->second]->attached = true;
    tensors_[it->second]->supplied = true;
    return true;
}

bool Graph::SetTensorView(const std::string & name, const std::string & parent,
                          int32_t row_offset, uint64_t offset_bytes) {
    if (bound_) {
        return false;
    }
    auto it = tensor_index_.find(name);
    auto pit = tensor_index_.find(parent);
    if (it == tensor_index_.end() || pit == tensor_index_.end() || name == parent ||
        parent.empty()) {
        ADLA_LOG_ERROR("ADLA-graph: bad view '%s' -> '%s'\n", name.c_str(), parent.c_str());
        return false;
    }
    if (row_offset < 0) {
        return false;
    }
    TensorSlot & slot = *tensors_[it->second];
    slot.view_parent = parent;
    slot.view_row_offset = row_offset;
    slot.view_offset = offset_bytes;
    return true;
}

IComputeNode * Graph::AddNode(std::unique_ptr<IComputeNode> node) {
    if (!node) {
        return nullptr;
    }
    const std::string name = node->name();
    if (!name_ok(name)) {
        return nullptr;
    }
    if (node_index_.count(name)) {
        ADLA_LOG_ERROR("ADLA-graph: duplicate node '%s'\n", name.c_str());
        return nullptr;
    }
    auto slot = std::make_unique<NodeSlot>();
    slot->name = name;
    IComputeNode * raw = node.get();
    slot->node = std::move(node);
    node_index_[name] = nodes_.size();
    node_ptr_index_[raw] = nodes_.size();
    nodes_.push_back(std::move(slot));
    return raw;
}

void Graph::AddIo(GraphIo io, bool is_input) {
    (is_input ? inputs_ : outputs_).push_back(std::move(io));
}

bool Graph::SetNodeCfg(const std::string & node, const void * blob, size_t size) {
    auto it = node_index_.find(node);
    if (it == node_index_.end()) {
        return false;
    }
    NodeSlot & slot = *nodes_[it->second];
    if (size == 0 || blob == nullptr) {
        slot.cfg.clear();
    } else {
        slot.cfg.assign((const uint8_t *) blob, (const uint8_t *) blob + size);
    }
    return true;
}

bool Graph::AddBinding(const std::string & node, const std::string & port,
                       const std::string & tensor, int32_t batch, int32_t phase,
                       int32_t buffer) {
    auto nit = node_index_.find(node);
    if (nit == node_index_.end()) {
        ADLA_LOG_ERROR("ADLA-graph: binding for unknown node '%s'\n", node.c_str());
        return false;
    }
    if (!tensor_index_.count(tensor)) {
        ADLA_LOG_ERROR("ADLA-graph: binding for unknown tensor '%s'\n", tensor.c_str());
        return false;
    }
    if (phase < 0) {
        ADLA_LOG_ERROR("ADLA-graph: negative binding phase %d for node '%s'\n", (int) phase,
                     node.c_str());
        return false;
    }
    BindingSlot b;
    b.node = nit->second;
    b.port = port;
    b.tensor = tensor;
    b.batch = batch;
    b.phase = phase;
    b.buffer = buffer;
    bindings_.push_back(std::move(b));
    return true;
}

bool Graph::AddExtraBinding(const std::string & node, const std::string & port,
                            const std::string & tensor, const std::string & rows,
                            int32_t row_bytes) {
    if (node_index_.find(node) == node_index_.end()) {
        ADLA_LOG_ERROR("ADLA-graph: extra binding for unknown node '%s'\n", node.c_str());
        return false;
    }
    if (!tensor_index_.count(tensor)) {
        ADLA_LOG_ERROR("ADLA-graph: extra binding for unknown tensor '%s'\n", tensor.c_str());
        return false;
    }
    if (port.empty()) {
        ADLA_LOG_ERROR("ADLA-graph: extra binding of node '%s' has no port\n", node.c_str());
        return false;
    }
    if (!name_ok(port)) {
        return false;
    }
    if (row_bytes < 0) {
        ADLA_LOG_ERROR("ADLA-graph: extra binding of node '%s' has negative row_bytes\n",
                       node.c_str());
        return false;
    }
    if (!rows.empty() && !tensor_index_.count(rows)) {
        ADLA_LOG_ERROR("ADLA-graph: extra binding for unknown rows tensor '%s'\n", rows.c_str());
        return false;
    }
    ExtraBinding extra;
    extra.node = node;
    extra.port = port;
    extra.tensor = tensor;
    extra.rows = rows;
    extra.row_bytes = row_bytes;
    extra_bindings_.push_back(std::move(extra));
    return true;
}

bool Graph::AppendToOrder(size_t node_index) {
    if (node_index >= nodes_.size()) {
        return false;
    }
    if (std::find(order_.begin(), order_.end(), node_index) != order_.end()) {
        return false;
    }
    order_.push_back(node_index);
    return true;
}

bool Graph::SetOrder(std::vector<size_t> order) {
    if (order.size() != nodes_.size()) {
        ADLA_LOG_ERROR("ADLA-graph: order has %zu entries for %zu nodes\n", order.size(),
                     nodes_.size());
        return false;
    }
    std::vector<size_t> seen = order;
    std::sort(seen.begin(), seen.end());
    for (size_t i = 0; i < seen.size(); i++) {
        if (seen[i] != i) {
            ADLA_LOG_ERROR("ADLA-graph: order is not a permutation of the nodes\n");
            return false;
        }
    }
    order_ = std::move(order);
    return true;
}

bool Graph::AppendStep(size_t node_index, int32_t phase, int32_t batch) {
    if (node_index >= nodes_.size()) {
        ADLA_LOG_ERROR("ADLA-graph: step for unknown node index %zu\n", node_index);
        return false;
    }
    if (phase < 0) {
        ADLA_LOG_ERROR("ADLA-graph: negative step phase %d\n", (int) phase);
        return false;
    }
    if (batch < 0) {
        ADLA_LOG_ERROR("ADLA-graph: negative step batch %d\n", (int) batch);
        return false;
    }
    Step step;
    step.node = nodes_[node_index]->node.get();
    step.phase = phase;
    step.batch = batch;
    steps_.push_back(step);
    return true;
}

// Resolve the bindings of one node for one phase set: every binding of the node
// whose phase is 0 or @p phase, with the phase specific binding overriding the
// every-phase one for the same port, batch and buffer. Keeps the port/buffer
// resolution of Bind() in one place, so a rebind applies the same checks.
bool Graph::BuildNodeBindings(size_t node_index, std::vector<TensorBinding> & bindings) {
    bindings.clear();
    NodeSlot & slot = *nodes_[node_index];
    IComputeNode * node = slot.node.get();
    const size_t nports = node->port_count();

    // port index -> buffer index -> bindings (all phases)
    using BufferList = std::vector<BindingSlot *>;
    std::vector<std::vector<BufferList>> per_port(nports);
    for (BindingSlot & b : bindings_) {
        if (b.node != node_index) {
            continue;
        }
        size_t p = nports;
        for (size_t i = 0; i < nports; i++) {
            if (node->port(i).name == b.port) {
                p = i;
                break;
            }
        }
        if (p == nports) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' has no port '%s'\n", slot.name.c_str(),
                         b.port.c_str());
            return false;
        }
        while (per_port[p].size() <= (size_t) b.buffer) {
            per_port[p].emplace_back();
        }
        per_port[p][(size_t) b.buffer].push_back(&b);
    }

    for (size_t p = 0; p < nports; p++) {
        const PortDesc & port = node->port(p);
        bool bound_any = false;
        for (size_t buf = 0; buf < per_port[p].size(); buf++) {
            for (BindingSlot * b : per_port[p][buf]) {
                ITensor * t = tensors_[tensor_index_.at(b->tensor)]->tensor.get();
                if (!t) {
                    ADLA_LOG_ERROR("ADLA-graph: tensor '%s' has no region\n",
                                 b->tensor.c_str());
                    return false;
                }
                TensorNegotiateRequest req;
                if (!node->NegotiateIOTensor(port.name, req)) {
                    ADLA_LOG_ERROR("ADLA-graph: node '%s' has no answer for port '%s'\n",
                                   slot.name.c_str(), port.name.c_str());
                    return false;
                }
                if (t->type() != port.type && port.type != TensorDataType::Blob) {
                    // the node decides: a positive score for the tensor type means
                    // it can convert, zero means the pairing is refused
                    const size_t dt = (size_t) t->type();
                    if (dt >= (size_t) kTensorDataTypeCount || req.tensor_type[dt] <= 0) {
                        ADLA_LOG_ERROR(
                            "ADLA-graph: port '%s' wants type %d, '%s' is %d (score %d)\n",
                            port.name.c_str(), (int) port.type, b->tensor.c_str(),
                            (int) t->type(),
                            dt < (size_t) kTensorDataTypeCount ? req.tensor_type[dt] : 0);
                        return false;
                    }
                }
                if (!tensor_access_allows_alloc(req.access_type, t->alloc_type(), t->role())) {
                    ADLA_LOG_ERROR(
                        "ADLA-graph: node '%s' port '%s' cannot access '%s' "
                        "(access 0x%x, alloc %d, role %d)\n",
                        slot.name.c_str(), port.name.c_str(), b->tensor.c_str(),
                        req.access_type, (int) t->alloc_type(), (int) t->role());
                    return false;
                }
                TensorBinding tb;
                tb.port = port.name.c_str();
                tb.tensor = t;
                tb.batch = b->batch;
                tb.buffer = b->buffer;
                tb.phase = b->phase;
                bindings.push_back(tb);
                bound_any = true;
            }
        }
        if (!bound_any && has_attr(port.attrs, PortAttr::Required)) {
            ADLA_LOG_ERROR("ADLA-graph: required port '%s' of node '%s' unbound\n",
                         port.name.c_str(), slot.name.c_str());
            return false;
        }
    }

    // Non-IO bindings ride in the same BindPorts call. The tensor role tells the
    // node what each one is: Aux is the destination region, AuxRows the row index.
    // No concrete node type is known here; a node that does not take them fails its
    // own BindPorts.
    for (const ExtraBinding & extra : extra_bindings_) {
        if (extra.node != slot.name) {
            continue;
        }
        // The port string is the node's association key: an artifact port name for
        // an artifact node, a node defined aux key for a CPU node. The node validates it.
        ITensor * dest = Find(extra.tensor);
        if (!dest) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' extra binding names no region '%s'\n",
                           slot.name.c_str(), extra.tensor.c_str());
            return false;
        }
        if (dest->role() != TensorRole::Aux) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' extra dest '%s' is not an Aux tensor\n",
                           slot.name.c_str(), extra.tensor.c_str());
            return false;
        }
        TensorBinding tb;
        tb.port = extra.port.c_str();
        tb.tensor = dest;
        bindings.push_back(tb);
        if (!extra.rows.empty()) {
            ITensor * rows = Find(extra.rows);
            if (!rows) {
                ADLA_LOG_ERROR("ADLA-graph: node '%s' extra binding names no rows region '%s'\n",
                               slot.name.c_str(), extra.rows.c_str());
                return false;
            }
            if (rows->role() != TensorRole::AuxRows) {
                ADLA_LOG_ERROR("ADLA-graph: node '%s' rows tensor '%s' is not an AuxRows tensor\n",
                               slot.name.c_str(), extra.rows.c_str());
                return false;
            }
            TensorBinding rb = tb;
            rb.tensor = rows;
            bindings.push_back(rb);
        }
    }
    return true;
}

bool Graph::Prepare() {
    if (prepared_) {
        return true;
    }
    for (size_t idx = 0; idx < nodes_.size(); idx++) {
        NodeSlot & slot = *nodes_[idx];
        NodeCfg cfg;
        cfg.blob = slot.cfg.empty() ? nullptr : slot.cfg.data();
        cfg.size = slot.cfg.size();
        if (!slot.node->Init(cfg)) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' Init failed\n", slot.name.c_str());
            return false;
        }
    }
    prepared_ = true;
    return true;
}

// Sum the dtype scores of every node that binds a tensor and pick the largest
// total. Ties prefer the type declared by the node port tables; a tensor no
// node answers for keeps the port-derived fallback (Aux F16, AuxRows I32).
bool Graph::NegotiateTensorTypes() {
    if (!prepared_ && !Prepare()) {
        return false;
    }
    type_negotiations_.clear();
    std::map<std::string, std::vector<int32_t>> totals;
    // The fallback type on a tie comes from the node port declarations, not
    // from the plan: a plan only says which tensors are wired.
    std::map<std::string, TensorDataType> preferred;
    for (const BindingSlot & b : bindings_) {
        if (b.port.empty() || b.node >= nodes_.size()) {
            continue;
        }
        IComputeNode * node = nodes_[b.node]->node.get();
        if (node == nullptr) {
            continue;
        }
        TensorNegotiateRequest req;
        if (!node->NegotiateIOTensor(b.port, req)) {
            continue;
        }
        const auto it = tensor_index_.find(b.tensor);
        if (it == tensor_index_.end()) {
            continue;
        }
        for (size_t p = 0; p < node->port_count(); p++) {
            if (node->port(p).name == b.port) {
                preferred.emplace(b.tensor, node->port(p).type);
                break;
            }
        }
        std::vector<int32_t> & sum = totals[b.tensor];
        if (sum.empty()) {
            sum.assign((size_t) kTensorDataTypeCount, 0);
        }
        for (size_t d = 0; d < (size_t) kTensorDataTypeCount; d++) {
            sum[d] += req.tensor_type[d];
        }
    }
    // A view root has no port of its own; inherit the preferred type of a child.
    for (size_t pass = 0; pass < tensors_.size(); pass++) {
        bool changed = false;
        for (auto & slot : tensors_) {
            if (preferred.count(slot->name) || slot->view_parent.empty()) {
                continue;
            }
            const auto pit = preferred.find(slot->view_parent);
            if (pit != preferred.end()) {
                preferred.emplace(slot->name, pit->second);
                changed = true;
            }
        }
        if (!changed) {
            break;
        }
    }
    for (const auto & [name, idx] : tensor_index_) {
        const ITensor * t = tensors_[idx]->tensor.get();
        TensorDataType declared = TensorDataType::F32;
        const auto pit = preferred.find(name);
        if (pit != preferred.end()) {
            declared = pit->second;
        } else if (t != nullptr && t->role() == TensorRole::AuxRows) {
            declared = TensorDataType::I32;  // row indices are always I32
        } else if (t != nullptr && t->role() == TensorRole::Aux) {
            declared = TensorDataType::F16;  // unbound Aux is a KV/cache region
        }
        TensorTypeNegotiation neg;
        neg.scores.assign((size_t) kTensorDataTypeCount, 0);
        const auto it = totals.find(name);
        if (it != totals.end()) {
            neg.scores = it->second;
        }
        int32_t best = 0;
        size_t best_d = (size_t) declared;
        for (size_t d = 0; d < (size_t) kTensorDataTypeCount; d++) {
            const int32_t sc = neg.scores[d];
            if (sc > best) {
                best = sc;
                best_d = d;
            } else if (sc == best && sc > 0 && d == (size_t) declared) {
                best_d = d;
            }
        }
        if (best > 0) {
            neg.type = (TensorDataType) best_d;
            neg.total = best;
            neg.negotiated = true;
        } else {
            neg.type = declared;
            neg.total = 0;
            neg.negotiated = false;
        }
        type_negotiations_.emplace(name, std::move(neg));
    }
    return true;
}

const Graph::TensorTypeNegotiation * Graph::tensor_type_negotiation(
        const std::string & tensor) const {
    const auto it = type_negotiations_.find(tensor);
    return it == type_negotiations_.end() ? nullptr : &it->second;
}

TensorDataType Graph::negotiated_tensor_type(const std::string & tensor) const {
    const auto it = type_negotiations_.find(tensor);
    if (it != type_negotiations_.end()) {
        return it->second.type;
    }
    const ITensor * t = Find(tensor);
    return t ? t->type() : TensorDataType::F32;
}

// Intersect every binding's access_type mask, then pick the allocator for each
// tensor root: Cpu (HostTensor) or DmaBuf (DmaTensor). Views inherit the root's
// choice. NPU nodes report kTensorAccessDmaBuf, so they only accept DmaBuf; CPU
// nodes report kTensorAccessEvery, so they accept whatever the other bindings
// require. The allocator is a runtime result: Cpu when every binding accepts
// it, DmaBuf only when an NPU binding requires it. The plan does not store it.
bool Graph::NegotiateTensorAccess() {
    if (!prepared_ && !Prepare()) {
        return false;
    }
    access_negotiations_.clear();
    access_negotiated_ = false;

    auto root_name = [&](const std::string & name) -> std::string {
        std::string cur = name;
        for (size_t guard = 0; guard <= tensors_.size(); guard++) {
            const auto it = tensor_index_.find(cur);
            if (it == tensor_index_.end()) {
                return std::string();
            }
            const TensorSlot & slot = *tensors_[it->second];
            if (slot.view_parent.empty()) {
                return cur;
            }
            cur = slot.view_parent;
        }
        return std::string();
    };

    // Port bindings and extra bindings both express access: an extra binding
    // writes the node output into a destination region (the V cache is written
    // by AdlaNode this way), so the destination must see the node's access mask.
    struct AccessBinding {
        size_t      node;
        std::string port;
        std::string tensor;
        uint32_t    access;
    };
    std::vector<AccessBinding> access_bindings;
    std::map<std::string, std::vector<size_t>> root_bindings;
    std::map<std::string, std::vector<size_t>> direct_bindings;
    auto add_access = [&](size_t node, const std::string & port, const std::string & tensor,
                          uint32_t access) {
        const std::string root = root_name(tensor);
        if (root.empty()) {
            return false;
        }
        const size_t ai = access_bindings.size();
        access_bindings.push_back({ node, port, tensor, access });
        root_bindings[root].push_back(ai);
        direct_bindings[tensor].push_back(ai);
        return true;
    };
    for (size_t i = 0; i < bindings_.size(); i++) {
        const BindingSlot & b = bindings_[i];
        if (b.port.empty() || b.tensor.empty() || b.node >= nodes_.size()) {
            continue;
        }
        IComputeNode * node = nodes_[b.node]->node.get();
        if (!node) {
            continue;
        }
        if (tensor_index_.find(b.tensor) == tensor_index_.end()) {
            continue;
        }
        TensorNegotiateRequest req;
        if (!node->NegotiateIOTensor(b.port, req)) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' has no access answer for port '%s'\n",
                           nodes_[b.node]->name.c_str(), b.port.c_str());
            return false;
        }
        if (!add_access(b.node, b.port, b.tensor, req.access_type)) {
            ADLA_LOG_ERROR("ADLA-graph: access negotiation: tensor '%s' has no root\n",
                           b.tensor.c_str());
            return false;
        }
    }
    for (const ExtraBinding & e : extra_bindings_) {
        if (e.node.empty() || e.port.empty() || e.tensor.empty()) {
            continue;
        }
        const auto nit = node_index_.find(e.node);
        if (nit == node_index_.end() || nit->second >= nodes_.size()) {
            ADLA_LOG_ERROR("ADLA-graph: extra binding node '%s' not found\n", e.node.c_str());
            return false;
        }
        if (tensor_index_.find(e.tensor) == tensor_index_.end()) {
            ADLA_LOG_ERROR("ADLA-graph: extra binding tensor '%s' not found\n",
                           e.tensor.c_str());
            return false;
        }
        IComputeNode * node = nodes_[nit->second]->node.get();
        if (!node) {
            continue;
        }
        // Extra ports are not always regular ports (a CPU node's cache write),
        // so a missing answer means the CPU access mask.
        uint32_t access = kTensorAccessEvery;
        TensorNegotiateRequest req;
        if (node->NegotiateIOTensor(e.port, req)) {
            access = req.access_type;
        }
        if (!add_access(nit->second, e.port, e.tensor, access)) {
            return false;
        }
    }

    // First pass: choose the allocator for every root.
    std::map<std::string, TensorAccessNegotiation> root_results;
    for (const auto & [name, idx] : tensor_index_) {
        const TensorSlot & slot = *tensors_[idx];
        if (!slot.view_parent.empty() || !slot.tensor) {
            continue;
        }
        ITensor * t = slot.tensor.get();
        TensorAccessNegotiation neg;
        neg.alloc = t->alloc_type();
        const bool owned = tensor_role_owned(t->role()) && !slot.supplied;
        const auto rit = root_bindings.find(name);
        const bool has_bindings = rit != root_bindings.end() && !rit->second.empty();
        if (!has_bindings) {
            // No node reads or writes the root: Aux/AuxRows stay host; other
            // regions keep their declared kind (Cpu is the only fallback).
            if (owned && tensor_role_aux(t->role())) {
                neg.alloc = TensorAllocType::Cpu;
            } else if (owned && t->alloc_type() != TensorAllocType::DmaBuf &&
                       t->alloc_type() != TensorAllocType::Cpu) {
                neg.alloc = TensorAllocType::Cpu;
            }
            root_results.emplace(name, std::move(neg));
            continue;
        }
        uint32_t common = ~0u;
        for (size_t bi : rit->second) {
            common &= access_bindings[bi].access;
        }
        neg.common_access = common;
        neg.negotiated = true;
        if (!owned) {
            neg.supplied = true;
            neg.alloc = t->alloc_type();
            for (size_t bi : rit->second) {
                const AccessBinding & b = access_bindings[bi];
                if (!tensor_access_allows_alloc(b.access, neg.alloc, t->role())) {
                    ADLA_LOG_ERROR(
                        "ADLA-graph: supplied tensor '%s' (%s) is not accessible by node '%s' "
                        "port '%s' (access 0x%x, alloc %d)\n",
                        name.c_str(), t->role() == TensorRole::Const ? "Const" : "external",
                        nodes_[b.node]->name.c_str(), b.port.c_str(), b.access,
                        (int) neg.alloc);
                    return false;
                }
            }
        } else {
            const bool cpu_ok = tensor_access_allows(common, TensorAllocType::Cpu);
            const bool dma_ok = tensor_access_allows(common, TensorAllocType::DmaBuf);
            TensorAllocType chosen = TensorAllocType::Cpu;
            if (tensor_role_aux(t->role())) {
                // Aux/AuxRows without a non-CPU consumer stay host.
                if (cpu_ok) {
                    chosen = TensorAllocType::Cpu;
                } else if (dma_ok) {
                    chosen = TensorAllocType::DmaBuf;
                } else {
                    ADLA_LOG_ERROR(
                        "ADLA-graph: Aux tensor '%s' has no allocator accepted by all bindings "
                        "(common access 0x%x)\n", name.c_str(), common);
                    return false;
                }
            } else {
                if (cpu_ok) {
                    chosen = TensorAllocType::Cpu;
                } else if (dma_ok) {
                    chosen = TensorAllocType::DmaBuf;
                } else {
                    ADLA_LOG_ERROR(
                        "ADLA-graph: tensor '%s' has no allocator accepted by all bindings "
                        "(common access 0x%x); NPU bindings need 0x110000 and CPU bindings "
                        "0x111111\n", name.c_str(), common);
                    return false;
                }
            }
            neg.alloc = chosen;
        }
        root_results.emplace(name, std::move(neg));
    }

    // Second pass: add each tensor's direct port records; views inherit the root.
    for (const auto & [name, idx] : tensor_index_) {
        const TensorSlot & slot = *tensors_[idx];
        const std::string root = slot.view_parent.empty() ? name : root_name(name);
        const auto rit = root_results.find(root);
        if (rit == root_results.end()) {
            continue;
        }
        TensorAccessNegotiation neg = rit->second;
        neg.ports.clear();
        const auto dit = direct_bindings.find(name);
        if (dit != direct_bindings.end()) {
            const ITensor * root_t = tensors_[tensor_index_.at(root)]->tensor.get();
            for (size_t bi : dit->second) {
                const AccessBinding & b = access_bindings[bi];
                PortAccessNegotiation pa;
                pa.node = nodes_[b.node]->name;
                pa.port = b.port;
                pa.access_type = b.access;
                pa.accepts_alloc = root_t != nullptr &&
                                   tensor_access_allows_alloc(pa.access_type, neg.alloc,
                                                              root_t->role());
                neg.ports.push_back(std::move(pa));
            }
        }
        access_negotiations_[name] = std::move(neg);
    }
    access_negotiated_ = true;
    return true;
}

const Graph::TensorAccessNegotiation * Graph::tensor_access_negotiation(
        const std::string & tensor) const {
    const auto it = access_negotiations_.find(tensor);
    return it == access_negotiations_.end() ? nullptr : &it->second;
}

TensorAllocType Graph::negotiated_tensor_alloc(const std::string & tensor) const {
    const auto it = access_negotiations_.find(tensor);
    if (it != access_negotiations_.end()) {
        return it->second.alloc;
    }
    const ITensor * t = Find(tensor);
    return t ? t->alloc_type() : TensorAllocType::Cpu;
}

bool Graph::AllocateTensors() {
    if (!prepared_ && !Prepare()) {
        return false;
    }
    if (!access_negotiated_ && !NegotiateTensorAccess()) {
        return false;
    }

    std::set<std::string> allocated;
    for (const auto & slot : tensors_) {
        if (slot->supplied) {
            allocated.insert(slot->name);
        }
    }
    // Roots first: every graph-owned root gets HostTensor or DmaTensor with the
    // negotiated dtype. Const/External/State regions are supplied outside.
    for (auto & slot : tensors_) {
        if (!slot->view_parent.empty() || slot->supplied) {
            continue;
        }
        ITensor * old = slot->tensor.get();
        if (!old) {
            continue;
        }
        const TensorRole role = old->role();
        if (!tensor_role_freed_by_graph(role)) {
            continue;
        }
        if (role == TensorRole::State) {
            continue;
        }
        const TensorDataType dtype = negotiated_tensor_type(slot->name);
        const std::vector<int32_t> shape = old->shape();
        const size_t bytes = tensor_byte_size(dtype, shape);
        if (bytes == 0) {
            ADLA_LOG_ERROR("ADLA-graph: tensor '%s' has an empty region\n", slot->name.c_str());
            return false;
        }
        const TensorAccessNegotiation * an = tensor_access_negotiation(slot->name);
        const bool dma = an != nullptr && an->alloc == TensorAllocType::DmaBuf;
        std::unique_ptr<ITensor> region;
        if (dma) {
            region = DmaTensor::Open(slot->name, dtype, shape, role, -1, bytes);
            if (!region) {
                ADLA_LOG_ERROR("ADLA-graph: dmabuf allocation failed for tensor '%s'\n",
                               slot->name.c_str());
                return false;
            }
        } else {
            region = std::make_unique<HostTensor>(slot->name, dtype, shape, role);
        }
        if (role == TensorRole::Aux && dma && region->region() != nullptr) {
            // Aux regions (the KV cache pool) are read by the NPU in tiles that
            // may include not-yet-written rows; zero them so mask padding sees a
            // finite zero instead of stale dmabuf data.
            std::memset(region->region(), 0, bytes);
        }
        if (!AttachTensor(slot->name, std::move(region))) {
            return false;
        }
        allocated.insert(slot->name);
    }
    // Views after their parents; a view inherits the parent's allocation kind.
    size_t pending = 0;
    for (const auto & slot : tensors_) {
        if (!slot->view_parent.empty() && !slot->supplied) {
            pending++;
        }
    }
    while (pending > 0) {
        bool progress = false;
        for (auto & slot : tensors_) {
            if (slot->view_parent.empty() || allocated.count(slot->name)) {
                continue;
            }
            if (!allocated.count(slot->view_parent)) {
                continue;
            }
            auto pit = tensor_index_.find(slot->view_parent);
            if (pit == tensor_index_.end()) {
                return false;
            }
            ITensor * parent = tensors_[pit->second]->tensor.get();
            ITensor * old = slot->tensor.get();
            if (!parent || !old) {
                return false;
            }
            const TensorDataType dtype = parent->type();
            const std::vector<int32_t> & pshape = parent->shape();
            const size_t elem = tensor_element_size(dtype);
            size_t row_bytes = 0;
            if (pshape.size() >= 2) {
                size_t elems = 1;
                for (size_t d = 1; d < pshape.size(); d++) {
                    if (pshape[d] <= 0) {
                        return false;
                    }
                    elems *= (size_t) pshape[d];
                }
                row_bytes = elems * elem;
            }
            const size_t offset = slot->view_row_offset > 0
                                      ? (size_t) slot->view_row_offset * row_bytes
                                      : (size_t) slot->view_offset;
            const size_t bytes = tensor_byte_size(dtype, old->shape());
            if (bytes == 0 || offset > parent->bytes() || offset + bytes > parent->bytes()) {
                ADLA_LOG_ERROR("ADLA-graph: view '%s' lies outside parent '%s'\n",
                               slot->name.c_str(), slot->view_parent.c_str());
                return false;
            }
            if (parent->alloc_type() == TensorAllocType::DmaBuf && (offset & 63u) != 0) {
                ADLA_LOG_ERROR("ADLA-graph: dmabuf view '%s' offset %zu is not 64B aligned\n",
                               slot->name.c_str(), offset);
                return false;
            }
            auto view = std::make_unique<PoolSliceTensor>(slot->name, dtype, old->shape(),
                                                          old->role(), parent, offset);
            if (!AttachTensor(slot->name, std::move(view))) {
                return false;
            }
            allocated.insert(slot->name);
            pending--;
            progress = true;
        }
        if (!progress) {
            ADLA_LOG_ERROR("ADLA-graph: unresolved tensor view(s) after allocation\n");
            return false;
        }
    }
    return true;
}

bool Graph::Bind() {
    if (bound_) {
        return true;
    }
    if (nodes_.empty()) {
        ADLA_LOG_ERROR("ADLA-graph: Bind with no nodes\n");
        return false;
    }
    // A step graph runs nodes from steps_, not from order; an order graph keeps
    // the previous behavior, order is one entry per node.
    std::vector<size_t> bind_order;
    std::unordered_map<size_t, int32_t> first_phase;
    if (steps_.empty()) {
        if (order_.empty()) {
            for (size_t i = 0; i < nodes_.size(); i++) {
                order_.push_back(i);
            }
        }
        if (order_.size() != nodes_.size()) {
            ADLA_LOG_ERROR("ADLA-graph: order does not cover every node\n");
            return false;
        }
        bind_order = order_;
    } else {
        std::vector<bool> seen(nodes_.size(), false);
        for (const Step & step : steps_) {
            if (!step.node) {
                ADLA_LOG_ERROR("ADLA-graph: step with no node\n");
                return false;
            }
            const auto it = node_ptr_index_.find(step.node);
            if (it == node_ptr_index_.end()) {
                ADLA_LOG_ERROR("ADLA-graph: step for a node outside the graph\n");
                return false;
            }
            const size_t idx = it->second;
            if (!seen[idx]) {
                seen[idx] = true;
                bind_order.push_back(idx);
            }
        }
        // nodes the program never runs are still initialized and bound once
        for (size_t i = 0; i < nodes_.size(); i++) {
            if (!seen[i]) {
                bind_order.push_back(i);
            }
        }
    }

    // Init every node first, so its port table exists before binding.
    if (!Prepare()) {
        return false;
    }

    faulted_ = false;
    batch_mask_.clear();
    for (size_t idx : bind_order) {
        NodeSlot & slot = *nodes_[idx];
        std::vector<TensorBinding> bindings;
        if (!BuildNodeBindings(idx, bindings)) {
            return false;
        }
        if (!slot.node->BindPorts(bindings)) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' BindPorts failed\n", slot.name.c_str());
            return false;
        }
        slot.batches.clear();
        slot.node->QueryBatch(slot.batches);
        for (int32_t b : slot.batches) {
            batch_mask_[b] += 1;
        }
        node_batches_.push_back(slot.batches);
    }

    order_ptr_.clear();
    for (size_t idx : bind_order) {
        order_ptr_.push_back(nodes_[idx]->node.get());
    }
    bound_ = true;
    batch_ = 0;
    return true;
}

bool Graph::Finalize() {
    if (!bound_ || !name_ok(model_.empty() ? std::string("graph") : model_)) {
        return false;
    }
    finalized_ = true;
    return true;
}

ITensor * Graph::Find(const std::string & name) {
    auto it = tensor_index_.find(name);
    return it == tensor_index_.end() ? nullptr : tensors_[it->second]->tensor.get();
}

const ITensor * Graph::Find(const std::string & name) const {
    auto it = tensor_index_.find(name);
    return it == tensor_index_.end() ? nullptr : tensors_[it->second]->tensor.get();
}

IComputeNode * Graph::FindNode(const std::string & name) {
    auto it = node_index_.find(name);
    return it == node_index_.end() ? nullptr : nodes_[it->second]->node.get();
}

bool Graph::SupportsBatch(int32_t batch) const {
    if (!bound_) {
        return false;
    }
    // -1 means dynamic: any batch works for that node, not only the -1 bucket
    for (const std::vector<int32_t> & list : node_batches_) {
        bool ok = false;
        for (int32_t b : list) {
            if (b == batch || b == -1) {
                ok = true;
                break;
            }
        }
        if (!ok) {
            return false;
        }
    }
    return true;
}

void Graph::QueryBatches(std::vector<int32_t> & batches) const {
    batches.clear();
    std::vector<size_t> selected;
    if (steps_.empty()) {
        selected.reserve(nodes_.size());
        for (size_t i = 0; i < nodes_.size(); i++) {
            selected.push_back(i);
        }
    } else {
        for (const Step & st : steps_) {
            if (st.batch != 0 || st.node == nullptr) {
                continue;
            }
            const auto it = node_ptr_index_.find(st.node);
            if (it != node_ptr_index_.end()) {
                selected.push_back(it->second);
            }
        }
    }
    bool have = false;
    std::vector<int32_t> common;
    for (size_t ni : selected) {
        if (ni >= node_batches_.size()) {
            continue;
        }
        const std::vector<int32_t> & list = node_batches_[ni];
        bool fixed = false;
        for (int32_t b : list) {
            if (b > 0) {
                fixed = true;
                break;
            }
        }
        if (!fixed) {
            continue;   // dynamic node: any batch
        }
        std::vector<int32_t> next;
        for (int32_t b : list) {
            if (b <= 0) {
                continue;
            }
            if (!have || std::find(common.begin(), common.end(), b) != common.end()) {
                next.push_back(b);
            }
        }
        std::sort(next.begin(), next.end());
        next.erase(std::unique(next.begin(), next.end()), next.end());
        common = std::move(next);
        have = true;
    }
    if (have) {
        batches = std::move(common);
    }
}

bool Graph::ChangeBatch(int32_t batch) {
    if (!bound_) {
        return false;
    }
    if (batch == batch_) {
        return true;
    }
    if (!SupportsBatch(batch)) {
        ADLA_LOG_ERROR("ADLA-graph: batch %d is not covered by every node\n", (int) batch);
        return false;
    }
    for (IComputeNode * node : order_ptr_) {
        if (!node->ChangeBatch(batch)) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' refused batch %d\n",
                         node->name().c_str(), (int) batch);
            return false;
        }
    }
    batch_ = batch;
    return true;
}

// ---------------------------------------------------------------------------
// Serialization. The flatbuffer carries the wiring only: tensor descriptions,
// ports, per batch and per phase bindings, node cfg bytes, the order and the steps.
// ---------------------------------------------------------------------------

std::string Graph::SerializeToString(const std::string & digest) const {
    flatbuffers::FlatBufferBuilder fbb;

    std::vector<flatbuffers::Offset<fb::Tensor>> tensors;
    tensors.reserve(tensors_.size());
    for (const auto & slot : tensors_) {
        const ITensor * t = slot->tensor.get();
        auto name = fbb.CreateString(slot->name);
        std::vector<int32_t> shape = !slot->plan_shape.empty()
                                         ? slot->plan_shape
                                         : (t ? t->shape() : std::vector<int32_t>());
        auto sh = fbb.CreateVector(shape);
        auto parent = slot->view_parent.empty() ? 0 : fbb.CreateString(slot->view_parent);
        fb::TensorBuilder tb(fbb);
        tb.add_name(name);
        tb.add_role(t ? to_fb_role(t->role()) : fb::TensorKind_Buffer);
        tb.add_shape(sh);
        tb.add_parent(parent);
        tb.add_view_row_offset(slot->view_row_offset);
        tb.add_offset(slot->view_offset);
        tensors.push_back(tb.Finish());
    }

    std::vector<flatbuffers::Offset<fb::Node>> nodes;
    nodes.reserve(nodes_.size());
    for (const auto & slot : nodes_) {
        const IComputeNode * n = slot->node.get();
        std::vector<flatbuffers::Offset<fb::Binding>> binds;
        for (const BindingSlot & b : bindings_) {
            if (nodes_[b.node]->name != slot->name) {
                continue;
            }
            auto bp = fbb.CreateString(b.port);
            auto bt = fbb.CreateString(b.tensor);
            fb::BindingBuilder bb(fbb);
            bb.add_port(bp);
            bb.add_tensor(bt);
            bb.add_batch(b.batch);
            bb.add_phase(b.phase);
            binds.push_back(bb.Finish());
        }
        auto nn = fbb.CreateString(slot->name);
        auto ne = fbb.CreateString(slot->executor);
        auto nc = fbb.CreateVector(slot->cfg);
        auto nb = fbb.CreateVector(binds);
        fb::NodeBuilder nbld(fbb);
        nbld.add_name(nn);
        nbld.add_executor(ne);
        nbld.add_cfg(nc);
        nbld.add_bindings(nb);
        nodes.push_back(nbld.Finish());
    }

    std::vector<uint32_t> order(order_.begin(), order_.end());
    std::vector<flatbuffers::Offset<fb::ExtraBinding>> extras;
    extras.reserve(extra_bindings_.size());
    for (const ExtraBinding & extra : extra_bindings_) {
        auto en = fbb.CreateString(extra.node);
        auto ep = fbb.CreateString(extra.port);
        auto et = fbb.CreateString(extra.tensor);
        auto er = fbb.CreateString(extra.rows);
        fb::ExtraBindingBuilder eb(fbb);
        eb.add_node(en);
        eb.add_port(ep);
        eb.add_tensor(et);
        eb.add_rows(er);
        eb.add_row_bytes(extra.row_bytes);
        extras.push_back(eb.Finish());
    }
    std::vector<flatbuffers::Offset<fb::Step>> steps;
    steps.reserve(steps_.size());
    for (const Step & step : steps_) {
        const auto it = node_ptr_index_.find(step.node);
        if (it == node_ptr_index_.end()) {
            ADLA_LOG_ERROR("ADLA-graph: step for a node outside the graph\n");
            return std::string();
        }
        fb::StepBuilder sb(fbb);
        sb.add_node((uint32_t) it->second);
        sb.add_phase(step.phase);
        sb.add_batch(step.batch);
        steps.push_back(sb.Finish());
    }
    std::vector<flatbuffers::Offset<fb::Io>> ios;
    for (const GraphIo & io : inputs_) {
        auto tn = fbb.CreateString(io.tensor_name);
        auto en = fbb.CreateString(io.external_name);
        fb::IoBuilder ib(fbb);
        ib.add_tensor(tn);
        ib.add_external(en);
        ib.add_required(io.required);
        ib.add_is_input(true);
        ib.add_kind(to_fb_io_kind(io.kind));
        ib.add_count(io.count);
        ios.push_back(ib.Finish());
    }
    for (const GraphIo & io : outputs_) {
        auto tn = fbb.CreateString(io.tensor_name);
        auto en = fbb.CreateString(io.external_name);
        fb::IoBuilder ib(fbb);
        ib.add_tensor(tn);
        ib.add_external(en);
        ib.add_required(io.required);
        ib.add_is_input(false);
        ib.add_kind(to_fb_io_kind(io.kind));
        ib.add_count(io.count);
        ios.push_back(ib.Finish());
    }

    auto g_tensors = fbb.CreateVector(tensors);
    auto g_nodes = fbb.CreateVector(nodes);
    auto g_order = fbb.CreateVector(order);
    auto g_steps = fbb.CreateVector(steps);
    auto g_io = fbb.CreateVector(ios);
    auto g_extra = fbb.CreateVector(extras);
    fb::GraphBuilder gb(fbb);
    gb.add_version(plan_version_);
    gb.add_tensors(g_tensors);
    gb.add_nodes(g_nodes);
    gb.add_order(g_order);
    gb.add_steps(g_steps);
    gb.add_io(g_io);
    gb.add_extra(g_extra);
    gb.add_recurrent(recurrent_);
    gb.add_tail_start(tail_start_);
    auto graph = gb.Finish();

    auto model = fbb.CreateString(model_);
    auto digest_off = fbb.CreateString(digest);
    fb::PlanBuilder pb(fbb);
    pb.add_version(plan_version_);
    pb.add_model(model);
    pb.add_digest(digest_off);
    pb.add_graph(graph);
    fb::FinishPlanBuffer(fbb, pb.Finish());
    return std::string((const char *) fbb.GetBufferPointer(), fbb.GetSize());
}

bool Graph::SavePlan(const std::string & path) const {
    const std::string bytes = SerializeToString(PlanDigest());
    if (bytes.empty()) {
        return false;
    }
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        ADLA_LOG_ERROR("ADLA-graph: cannot write plan '%s'\n", path.c_str());
        return false;
    }
    f.write(bytes.data(), (std::streamsize) bytes.size());
    return f.good();
}

// ---------------------------------------------------------------------------
// Deserialization: rebuild the graph from plan bytes, then Bind.
// ---------------------------------------------------------------------------

namespace {
// Deserialization rejection: the line number is the only thing needed to find the
// guard that fired, and it is cheap enough to keep in the build.
bool plan_fail(int line) {
    ADLA_LOG_ERROR("ADLA-graph: plan rejected at graph.cpp:%d\n", line);
    return false;
}
}  // namespace

bool Graph::DeserializeFromString(const std::string & bytes) {
    if (bytes.empty()) {
        return plan_fail(__LINE__);
    }
    const fb::Plan * plan = fb::GetPlan(bytes.data());
    if (!plan || !plan->graph()) {
        ADLA_LOG_ERROR("ADLA-graph: plan parse failed\n");
        return plan_fail(__LINE__);
    }
    Reset();
    plan_version_ = plan->version();
    model_ = plan->model() ? plan->model()->str() : std::string();
    const fb::Graph * g = plan->graph();
    recurrent_ = g->recurrent();
    tail_start_ = g->tail_start();

    if (g->tensors()) {
        for (const fb::Tensor * t : *g->tensors()) {
            if (!t || !t->name()) {
                return plan_fail(__LINE__);
            }
            std::vector<int32_t> shape;
            if (t->shape()) {
                shape.assign(t->shape()->begin(), t->shape()->end());
            }
            if (shape.empty()) {
                ADLA_LOG_ERROR("ADLA-graph: plan tensor '%s' has no shape\n",
                             t->name()->c_str());
                return plan_fail(__LINE__);
            }
            const std::vector<int32_t> plan_shape = shape;
            if (!plan_shape_resolve(shape, ubatch_, ctx_)) {
                ADLA_LOG_ERROR(
                             "ADLA-graph: tensor '%s' keeps a shape placeholder (scope %d/%d)\n",
                             t->name()->c_str(), (int) ubatch_, (int) ctx_);
                return plan_fail(__LINE__);
            }
            // The runtime type negotiation sets the real type; the placeholder
            // starts as F32 and the port table supplies the fallback.
            const TensorDataType type = TensorDataType::F32;
            const TensorRole role = from_fb_role(t->role());
            const std::string parent = t->parent() ? t->parent()->str() : std::string();
            // The region is materialized by AllocateTensors() or AttachTensor();
            // the allocator is negotiated at run time, not read from the plan.
            const TensorAllocType alloc = role == TensorRole::Const ? TensorAllocType::Const
                                                                    : TensorAllocType::Cpu;
            std::unique_ptr<ITensor> tensor = std::make_unique<WrappedTensor>(
                t->name()->str(), type, shape, role, nullptr, alloc);
            if (!AddWrappedTensor(std::move(tensor))) {
                ADLA_LOG_ERROR("ADLA-graph: plan tensor '%s' rejected\n",
                             t->name()->c_str());
                return plan_fail(__LINE__);
            }
            tensors_.back()->plan_shape = plan_shape;
            if (!parent.empty()) {
                TensorSlot & slot = *tensors_.back();
                slot.view_parent = parent;
                slot.view_row_offset = t->view_row_offset();
                slot.view_offset = t->offset();
            }
        }
    }

    if (g->nodes()) {
        for (const fb::Node * n : *g->nodes()) {
            if (!n || !n->name() || !n->executor()) {
                return plan_fail(__LINE__);
            }
            const std::string exec = n->executor()->str();
            const auto it = factory_map().find(exec);
            if (it == factory_map().end()) {
                ADLA_LOG_ERROR("ADLA-graph: plan node '%s' has no factory for '%s'\n",
                             n->name()->c_str(), exec.c_str());
                return plan_fail(__LINE__);
            }
            std::unique_ptr<IComputeNode> node = it->second(n->name()->str());
            if (!node) {
                return plan_fail(__LINE__);
            }
            if (!AddNode(std::move(node))) {
                ADLA_LOG_ERROR("ADLA-graph: plan node '%s' rejected\n",
                             n->name()->c_str());
                return plan_fail(__LINE__);
            }
            nodes_.back()->executor = exec;
            if (n->cfg() && n->cfg()->size() > 0) {
                if (!SetNodeCfg(n->name()->str(), n->cfg()->data(), n->cfg()->size())) {
                    return plan_fail(__LINE__);
                }
            }
            if (n->bindings()) {
                for (const fb::Binding * b : *n->bindings()) {
                    if (!b || !b->port() || !b->tensor()) {
                        return plan_fail(__LINE__);
                    }
                    if (!AddBinding(n->name()->str(), b->port()->str(), b->tensor()->str(),
                                    b->batch(), b->phase(), 0)) {
                        return plan_fail(__LINE__);
                    }
                }
            }
        }
    }

    if (g->order()) {
        std::vector<size_t> order;
        for (uint32_t idx : *g->order()) {
            order.push_back((size_t) idx);
        }
        if (!order.empty() && !SetOrder(order)) {
            return plan_fail(__LINE__);
        }
    }

    if (g->steps()) {
        for (const fb::Step * step : *g->steps()) {
            if (!step) {
                return plan_fail(__LINE__);
            }
            if (!AppendStep((size_t) step->node(), step->phase(), step->batch())) {
                return plan_fail(__LINE__);
            }
        }
    }

    if (g->extra()) {
        for (const fb::ExtraBinding * extra : *g->extra()) {
            if (!extra || !extra->node() || !extra->port() || !extra->tensor()) {
                return plan_fail(__LINE__);
            }
            const std::string rows = extra->rows() ? extra->rows()->str() : std::string();
            if (!AddExtraBinding(extra->node()->str(), extra->port()->str(),
                                 extra->tensor()->str(), rows, extra->row_bytes())) {
                ADLA_LOG_ERROR("ADLA-graph: plan extra binding rejected\n");
                return plan_fail(__LINE__);
            }
        }
    }


    if (g->io()) {
        for (const fb::Io * io : *g->io()) {
            if (!io || !io->tensor()) {
                return plan_fail(__LINE__);
            }
            GraphIo entry;
            entry.tensor_name = io->tensor()->str();
            entry.external_name = io->external() ? io->external()->str() : std::string();
            entry.required = io->required();
            entry.kind = from_fb_io_kind(io->kind());
            entry.count = io->count();
            AddIo(entry, io->is_input());
        }
    }
    return true;  // unbound: the caller attaches its regions, then calls Bind()
}

bool Graph::LoadPlan(const std::string & path, const ExternalTensorFn & external) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        ADLA_LOG_ERROR("ADLA-graph: cannot open plan '%s'\n", path.c_str());
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string bytes = ss.str();
    // the digest in the file must match the graph it carries
    const fb::Plan * plan = fb::GetPlan(bytes.data());
    if (!plan || !plan->graph() || !plan->digest() || !plan->model()) {
        ADLA_LOG_ERROR("ADLA-graph: plan header invalid (plan=%p)\n", (const void *) plan);
        return false;
    }
    const std::string want = plan->digest()->str();
    if (!DeserializeFromString(bytes)) {
        ADLA_LOG_ERROR("ADLA-graph: plan body rejected\n");
        return false;
    }
    if (external) {
        for (auto & slot : tensors_) {
            if (slot->supplied) {
                continue;
            }
            std::unique_ptr<ITensor> t = external(slot->name);
            if (t && !AttachTensor(slot->name, std::move(t))) {
                ADLA_LOG_ERROR("ADLA-graph: external attach for '%s' failed\n",
                               slot->name.c_str());
                return false;
            }
        }
    }
    if (!Prepare()) {
        ADLA_LOG_ERROR("ADLA-graph: plan Prepare failed\n");
        return false;
    }
    if (!NegotiateTensorTypes()) {
        ADLA_LOG_ERROR("ADLA-graph: plan type negotiation failed\n");
        return false;
    }
    if (!NegotiateTensorAccess()) {
        ADLA_LOG_ERROR("ADLA-graph: plan access negotiation failed\n");
        return false;
    }
    if (!AllocateTensors()) {
        ADLA_LOG_ERROR("ADLA-graph: plan tensor allocation failed\n");
        return false;
    }
    if (!Bind()) {
        ADLA_LOG_ERROR("ADLA-graph: plan Bind failed\n");
        return false;
    }
    const std::string got = PlanDigest();
    if (!want.empty() && want != got) {
        ADLA_LOG_ERROR("ADLA-graph: plan digest mismatch (%s != %s)\n", want.c_str(),
                     got.c_str());
        return false;
    }
    finalized_ = true;
    return true;
}


bool Graph::SetNodeExecutor(const std::string & node, const std::string & executor) {
    auto it = node_index_.find(node);
    if (it == node_index_.end() || executor.empty()) {
        return false;
    }
    nodes_[it->second]->executor = executor;
    return true;
}

void Graph::RegisterFactory(const std::string & executor, NodeFactory factory) {
    factory_map()[executor] = std::move(factory);
}

}  // namespace ggml_adla::graph
