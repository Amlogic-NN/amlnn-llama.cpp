// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

// Row gather node: select F16 hidden rows into the LM head input (see gather_node.h).

#include "gather_node.h"

#include "ggml-adla-log.h"

#include <climits>
#include <cmath>
#include <cstring>

namespace ggml_adla::graph {

namespace {

constexpr size_t kPortSrc = 0;
constexpr size_t kPortIds = 1;
constexpr size_t kPortDst = 2;

int conversion_score(TensorDataType want, TensorDataType got) {
    return want == got ? 100 : 0;
}

}  // namespace

GatherNode::GatherNode(std::string name) : name_(std::move(name)) {}

GatherNode::~GatherNode() = default;

bool GatherNode::Init(const NodeCfg & cfg) {
    if (state_ != NodeState::Created && state_ != NodeState::Fault) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' Init in state %s\n", name_.c_str(),
                       node_state_name(state_));
        return false;
    }
    if (cfg.blob != nullptr && cfg.size > 0) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' GatherNode takes no cfg\n", name_.c_str());
        return false;
    }
    ports_.clear();
    PortDesc p;
    p.name = "src";
    p.dir = PortDirection::Input;
    p.role = TensorRole::Input;
    p.type = TensorDataType::F16;
    p.attrs = PortAttr::Required;
    ports_.push_back(std::move(p));
    p.name = "ids";
    p.dir = PortDirection::Input;
    p.role = TensorRole::Input;
    p.type = TensorDataType::I32;
    p.attrs = PortAttr::Required;
    ports_.push_back(std::move(p));
    p.name = "dst";
    p.dir = PortDirection::Output;
    p.role = TensorRole::Output;
    p.type = TensorDataType::F16;
    p.attrs = PortAttr::Required;
    ports_.push_back(std::move(p));
    src_binds_.clear();
    ids_binds_.clear();
    dst_binds_.clear();
    batch_ = 0;
    return mark_initialized();
}

bool GatherNode::NegotiateIOTensor(const std::string & tensor_name,
                                   TensorNegotiateRequest & req) {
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

bool GatherNode::BindPorts(std::vector<TensorBinding> & bindings) {
    if (state_ != NodeState::Initialized && state_ != NodeState::Bound) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' BindPorts in state %s\n", name_.c_str(),
                       node_state_name(state_));
        return false;
    }
    src_binds_.clear();
    ids_binds_.clear();
    dst_binds_.clear();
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
            ADLA_LOG_ERROR("ADLA-graph: node '%s' port '%s' type %d != %d\n", name_.c_str(),
                           b.port, (int) b.tensor->type(), (int) ports_[idx].type);
            mark_fault();
            return false;
        }
        Bound bound;
        bound.phase = b.phase;
        bound.batch = b.batch;
        bound.tensor = TensorRef(b.tensor);
        if (idx == kPortSrc) {
            src_binds_.push_back(std::move(bound));
        } else if (idx == kPortIds) {
            ids_binds_.push_back(std::move(bound));
        } else {
            dst_binds_.push_back(std::move(bound));
        }
    }
    if (src_binds_.empty() || ids_binds_.empty() || dst_binds_.empty()) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' needs src, ids and dst\n", name_.c_str());
        mark_fault();
        return false;
    }
    return mark_bound(batch_);
}

const GatherNode::Bound * GatherNode::choose(const std::vector<Bound> & list, int32_t phase,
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

void GatherNode::UnbindPorts() {
    src_binds_.clear();
    ids_binds_.clear();
    dst_binds_.clear();
    batch_ = 0;
    if (state_ != NodeState::Fault) {
        state_ = NodeState::Initialized;
    }
}

int GatherNode::QueryBatch(std::vector<int32_t> & batches) const {
    batches = { -1 };  // any token count
    return 1;
}

bool GatherNode::ChangeBatch(int32_t batch) {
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

bool GatherNode::Run(const RunExtents & extents) {
    if (!begin_run()) {
        return false;
    }
    const int32_t run_batch = extents.batch > 0 ? extents.batch : batch_;
    const Bound * sb = choose(src_binds_, extents.phase, run_batch);
    const Bound * ib = choose(ids_binds_, extents.phase, run_batch);
    const Bound * db = choose(dst_binds_, extents.phase, run_batch);
    ITensor * src = sb ? sb->tensor.get() : nullptr;
    ITensor * ids = ib ? ib->tensor.get() : nullptr;
    ITensor * dst = db ? db->tensor.get() : nullptr;
    if (!src || !ids || !dst) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' Run without bound ports\n", name_.c_str());
        mark_fault();
        return false;
    }
    const std::vector<int32_t> & sshape = src->shape();
    const std::vector<int32_t> & dshape = dst->shape();
    if (sshape.size() != 2 || dshape.size() != 2 || sshape[0] <= 0 || sshape[1] <= 0 ||
        dshape[0] != sshape[0]) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' gather needs [D,M] -> [D,N], got %zuD -> %zuD\n",
                       name_.c_str(), sshape.size(), dshape.size());
        mark_fault();
        return false;
    }
    const size_t dim = (size_t) sshape[0];
    const size_t rows = (size_t) sshape[1];
    const size_t n_out = ids->elements();
    if (n_out == 0 || dshape[1] != (int32_t) n_out) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' ids holds %zu, dst has %d rows\n",
                       name_.c_str(), n_out, (int) dshape[1]);
        mark_fault();
        return false;
    }
    const size_t row_bytes = dim * sizeof(uint16_t);
    const int32_t * ip = (const int32_t *) ids->begin_read(extents.gen);
    if (!ip) {
        mark_fault();
        return false;
    }
    for (size_t i = 0; i < n_out; i++) {
        if (ip[i] < 0 || (size_t) ip[i] >= rows) {
            ids->end_readwrite();
            ADLA_LOG_ERROR("ADLA-graph: node '%s' out_ids[%zu]=%d outside [0,%zu)\n",
                           name_.c_str(), i, (int) ip[i], rows);
            mark_fault();
            return false;
        }
    }
    const void * sp = src->begin_read(extents.gen);
    void * dp = sp ? dst->begin_write(extents.gen) : nullptr;
    if (!sp || !dp) {
        if (sp) src->end_readwrite();
        ids->end_readwrite();
        mark_fault();
        return false;
    }
    const uint8_t * s = (const uint8_t *) sp;
    uint8_t * d = (uint8_t *) dp;
    for (size_t i = 0; i < n_out; i++) {
        std::memcpy(d + i * row_bytes, s + (size_t) ip[i] * row_bytes, row_bytes);
    }
    dst->end_readwrite();
    src->end_readwrite();
    ids->end_readwrite();
    return true;
}

void GatherNode::ExportStateTensors(std::vector<ITensor *> & out) {
    (void) out;
}

void GatherNode::Reset() {
    UnbindPorts();
    ports_.clear();
    state_ = NodeState::Created;
}

}  // namespace ggml_adla::graph
