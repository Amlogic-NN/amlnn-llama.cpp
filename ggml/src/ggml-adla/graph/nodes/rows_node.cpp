// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

// Row index node: positions in, KV cache rows out (see rows_node.h).

#include "rows_node.h"

#include "plan_shape.h"

#include "ggml-adla-log.h"

#include <cmath>
#include <climits>
#include <cstring>

namespace ggml_adla::graph {

namespace {

constexpr size_t   kPortPos  = 0;
constexpr size_t   kPortRows = 1;

// Same score table as AdlaNode: the node converts nothing, but the negotiation
// must answer the same way for the graph's dtype score check.
int int_rank(TensorDataType t) {
    switch (t) {
        case TensorDataType::U8:
        case TensorDataType::I8:  return 0;
        case TensorDataType::U16:
        case TensorDataType::I16: return 1;
        case TensorDataType::U32:
        case TensorDataType::I32: return 2;
        case TensorDataType::U64:
        case TensorDataType::I64: return 3;
        default:                  return -1;
    }
}

bool is_unsigned(TensorDataType t) {
    return t == TensorDataType::U8 || t == TensorDataType::U16 ||
           t == TensorDataType::U32 || t == TensorDataType::U64;
}

bool is_float(TensorDataType t) {
    return t == TensorDataType::F16 || t == TensorDataType::F32;
}

int conv_steps(TensorDataType from, TensorDataType to) {
    if (from == to) {
        return 0;
    }
    if (from == TensorDataType::Blob || to == TensorDataType::Blob ||
        from == TensorDataType::BF16 || to == TensorDataType::BF16) {
        return -1;
    }
    if (is_float(from) && is_float(to)) {
        return 1;
    }
    const int rf = int_rank(from);
    const int rt = int_rank(to);
    if (rf >= 0 && rt >= 0) {
        if (rf == rt || is_unsigned(from) != is_unsigned(to)) {
            return -1;
        }
        return rt > rf ? rt - rf : -1;
    }
    if (rf >= 0 && is_float(to)) {
        return (2 - rf) + 2;
    }
    return -1;
}

int conversion_score(TensorDataType from, TensorDataType to) {
    if (from == to) {
        return 100;
    }
    const int steps = conv_steps(from, to);
    if (steps < 0) {
        return 0;
    }
    return (int) (100.0 * std::ldexp(1.0, -steps));
}

}  // namespace

RowsNode::RowsNode(std::string name) : name_(std::move(name)) {}

RowsNode::~RowsNode() = default;

bool RowsNode::Init(const NodeCfg &) {
    if (state_ != NodeState::Created && state_ != NodeState::Fault) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' Init in state %s\n", name_.c_str(),
                       node_state_name(state_));
        return false;
    }
    ports_.clear();
    PortDesc p;
    p.name = "pos";
    p.dir = PortDirection::Input;
    p.role = TensorRole::Input;
    p.type = TensorDataType::I32;
    p.shape = { kPlanShapeM };
    p.attrs = PortAttr::Required;
    ports_.push_back(std::move(p));
    p.name = "rows";
    p.dir = PortDirection::Output;
    p.role = TensorRole::Output;
    p.type = TensorDataType::I32;
    p.shape = { kPlanShapeM };
    ports_.push_back(std::move(p));
    pos_binds_.clear();
    rows_binds_.clear();
    return mark_initialized();
}

bool RowsNode::NegotiateIOTensor(const std::string & tensor_name, TensorNegotiateRequest & req) {
    for (const PortDesc & p : ports_) {
        if (p.name != tensor_name) {
            continue;
        }
        req.access_type = kTensorAccessEvery;
        req.slice_align = 0;
        req.max_buffers = 1;
        for (size_t d = 0; d < (size_t) kTensorDataTypeCount; d++) {
            req.tensor_type[d] = conversion_score(p.type, (TensorDataType) d);
        }
        return true;
    }
    return false;
}

bool RowsNode::BindPorts(std::vector<TensorBinding> & bindings) {
    if (state_ != NodeState::Initialized && state_ != NodeState::Bound) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' BindPorts in state %s\n", name_.c_str(),
                       node_state_name(state_));
        return false;
    }
    pos_binds_.clear();
    rows_binds_.clear();
    for (const TensorBinding & b : bindings) {
        if (b.port == nullptr || b.tensor == nullptr) {
            continue;
        }
        size_t idx = ports_.size();
        for (size_t i = 0; i < ports_.size(); i++) {
            if (ports_[i].name == b.port) {
                idx = i;
                break;
            }
        }
        if (idx == ports_.size()) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' has no port '%s'\n", name_.c_str(), b.port);
            mark_fault();
            return false;
        }
        if (b.tensor->type() != ports_[idx].type) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' port '%s' wants I32, tensor is %d\n",
                           name_.c_str(), b.port, (int) b.tensor->type());
            mark_fault();
            return false;
        }
        Bound bound;
        bound.phase = b.phase;
        bound.batch = b.batch;
        bound.tensor = TensorRef(b.tensor);
        if (idx == kPortPos) {
            pos_binds_.push_back(std::move(bound));
        } else {
            rows_binds_.push_back(std::move(bound));
        }
    }
    if (pos_binds_.empty() || rows_binds_.empty()) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' needs both pos and rows\n", name_.c_str());
        mark_fault();
        return false;
    }
    return mark_bound(1);
}

const RowsNode::Bound * RowsNode::choose(const std::vector<Bound> & list, int32_t phase,
                                         int32_t batch) {
    const Bound * best = nullptr;
    int best_rank = INT32_MAX;
    for (const Bound & b : list) {
        const int pr = b.phase == phase ? 0 : (b.phase == 0 ? 1 : -1);
        if (pr < 0) continue;
        int br = -1;
        if (batch > 0) {
            br = b.batch == batch ? 0 : (b.batch == 0 ? 1 : -1);
        } else {
            br = b.batch == 0 ? 0 : -1;
        }
        if (br < 0) continue;
        const int rank = pr * 10 + br;
        if (rank < best_rank) {
            best_rank = rank;
            best = &b;
        }
    }
    return best;
}

void RowsNode::UnbindPorts() {
    pos_binds_.clear();
    rows_binds_.clear();
    batch_ = 0;
    if (state_ != NodeState::Fault) {
        state_ = NodeState::Initialized;
    }
}

int RowsNode::QueryBatch(std::vector<int32_t> & batches) const {
    batches = { -1 };  // any token count
    return 1;
}

bool RowsNode::ChangeBatch(int32_t batch) {
    if (state_ != NodeState::Initialized && state_ != NodeState::Bound) {
        return false;
    }
    if (batch <= 0) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' ChangeBatch %d\n", name_.c_str(), (int) batch);
        return false;
    }
    batch_ = batch;
    return true;
}

bool RowsNode::Run(const RunExtents & extents) {
    if (!begin_run()) {
        return false;
    }
    const int32_t run_batch = extents.batch > 0 ? extents.batch : batch_;
    const Bound * pb = choose(pos_binds_, extents.phase, run_batch);
    const Bound * rb = choose(rows_binds_, extents.phase, run_batch);
    ITensor * pos_t = pb ? pb->tensor.get() : nullptr;
    ITensor * rows_t = rb ? rb->tensor.get() : nullptr;
    if (!pos_t || !rows_t) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' Run without bound ports for phase %d\n",
                       name_.c_str(), (int) extents.phase);
        mark_fault();
        return false;
    }
    const int32_t * src = (const int32_t *) pos_t->begin_read(extents.gen);
    if (!src) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' pos read refused\n", name_.c_str());
        mark_fault();
        return false;
    }
    int32_t * dst = (int32_t *) rows_t->begin_write(extents.gen);
    if (!dst) {
        pos_t->end_readwrite();
        ADLA_LOG_ERROR("ADLA-graph: node '%s' rows write refused\n", name_.c_str());
        mark_fault();
        return false;
    }
    // One row per token. With M-RoPE the pos tensor is 4 sections back to back,
    // the token positions are the first n entries; the cache row of token t is
    // its position while the cache stays compact.
    const size_t n = rows_t->elements();
    const size_t have = pos_t->elements();
    bool ok = have >= n && n > 0;
    if (!ok) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' rows holds %zu int32, pos holds %zu\n",
                       name_.c_str(), n, have);
    }
    for (size_t t = 0; ok && t < n; t++) {
        const int32_t row = src[t];
        if (row < 0) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' position %lld of token %zu is negative\n",
                           name_.c_str(), (long long) row, t);
            ok = false;
            break;
        }
        dst[t] = row;
    }
    rows_t->end_readwrite();
    pos_t->end_readwrite();
    if (!ok) {
        mark_fault();
        return false;
    }
    return true;
}

void RowsNode::ExportStateTensors(std::vector<ITensor *> & out) {
    (void) out;
}

void RowsNode::Reset() {
    pos_binds_.clear();
    rows_binds_.clear();
    ports_.clear();
    batch_ = 0;
    state_ = NodeState::Created;
}

}  // namespace ggml_adla::graph
