// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

// Token embedding lookup node: tokens -> f16 dmabuf rows (see embed_node.h).

#include "embed_node.h"

#include "kernel_neon_gather.h"
#include "ggml-adla-log.h"

#include "embed_node_generated.h"

#include <climits>
#include <cstring>

namespace ggml_adla::graph {

namespace {

constexpr size_t kPortTokens = 0;
constexpr size_t kPortEmbd = 1;

int conversion_score(TensorDataType from, TensorDataType to) {
    return from == to ? 100 : 0;
}

}  // namespace

std::vector<uint8_t> MakeEmbedCfg(const std::string & weight_name, float scale,
                                  int32_t n_threads) {
    flatbuffers::FlatBufferBuilder fbb;
    auto wn = fbb.CreateString(weight_name);
    ggml_adla::node::embed::EmbedCfgBuilder b(fbb);
    b.add_weight_name(wn);
    b.add_scale(scale);
    b.add_n_threads(n_threads);
    fbb.Finish(b.Finish());
    return std::vector<uint8_t>(fbb.GetBufferPointer(), fbb.GetBufferPointer() + fbb.GetSize());
}

EmbedNode::EmbedNode(std::string name) : name_(std::move(name)) {}

EmbedNode::~EmbedNode() = default;

bool EmbedNode::SetWeight(const void * data, int ggml_type, int64_t n_vocab, int64_t n_embd) {
    if (!data || n_vocab <= 0 || n_embd <= 0) {
        return false;
    }
    weight_data_ = data;
    weight_type_ = ggml_type;
    n_vocab_ = n_vocab;
    n_embd_ = n_embd;
    return true;
}

bool EmbedNode::Init(const NodeCfg & cfg) {
    if (state_ != NodeState::Created && state_ != NodeState::Fault) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' Init in state %s\n", name_.c_str(),
                       node_state_name(state_));
        return false;
    }
    scale_ = 1.0f;
    n_threads_ = 0;
    if (cfg.blob != nullptr && cfg.size > 0) {
        flatbuffers::Verifier verifier((const uint8_t *) cfg.blob, cfg.size);
        if (!ggml_adla::node::embed::VerifyEmbedCfgBuffer(verifier)) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' bad EmbedCfg\n", name_.c_str());
            return false;
        }
        const auto * ec = ggml_adla::node::embed::GetEmbedCfg(cfg.blob);
        scale_ = ec->scale();
        n_threads_ = ec->n_threads();
    }
    ports_.clear();
    PortDesc p;
    p.name = "tokens";
    p.dir = PortDirection::Input;
    p.role = TensorRole::Input;
    p.type = TensorDataType::I32;
    p.attrs = PortAttr::Required;
    ports_.push_back(std::move(p));
    p.name = "embd";
    p.dir = PortDirection::Output;
    p.role = TensorRole::Output;
    p.type = TensorDataType::F16;
    p.attrs = PortAttr::Required | PortAttr::F16;
    ports_.push_back(std::move(p));
    token_binds_.clear();
    embd_binds_.clear();
    return mark_initialized();
}

bool EmbedNode::NegotiateIOTensor(const std::string & tensor_name, TensorNegotiateRequest & req) {
    for (const PortDesc & p : ports_) {
        if (p.name != tensor_name) {
            continue;
        }
        req.access_type = kTensorAccessEvery;
        req.slice_align = 0;
        req.max_buffers = 1;
        for (size_t d = 0; d < (size_t) kTensorDataTypeCount; d++) {
            req.tensor_type[d] = 0;
        }
        req.tensor_type[(size_t) p.type] = 100;
        return true;
    }
    return false;
}

bool EmbedNode::BindPorts(std::vector<TensorBinding> & bindings) {
    if (state_ != NodeState::Initialized && state_ != NodeState::Bound) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' BindPorts in state %s\n", name_.c_str(),
                       node_state_name(state_));
        return false;
    }
    token_binds_.clear();
    embd_binds_.clear();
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
            ADLA_LOG_ERROR("ADLA-graph: node '%s' port '%s' wants type %d, got %d\n",
                           name_.c_str(), b.port, (int) ports_[idx].type,
                           (int) b.tensor->type());
            mark_fault();
            return false;
        }
        Bound bound;
        bound.phase = b.phase;
        bound.batch = b.batch;
        bound.tensor = TensorRef(b.tensor);
        if (idx == kPortTokens) {
            token_binds_.push_back(std::move(bound));
        } else {
            embd_binds_.push_back(std::move(bound));
        }
    }
    if (token_binds_.empty() || embd_binds_.empty()) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' needs tokens and embd\n", name_.c_str());
        mark_fault();
        return false;
    }
    return mark_bound(1);
}

const EmbedNode::Bound * EmbedNode::choose(const std::vector<Bound> & list, int32_t phase,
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

void EmbedNode::UnbindPorts() {
    token_binds_.clear();
    embd_binds_.clear();
    batch_ = 0;
    if (state_ != NodeState::Fault) {
        state_ = NodeState::Initialized;
    }
}

int EmbedNode::QueryBatch(std::vector<int32_t> & batches) const {
    batches = { -1 };
    return 1;
}

bool EmbedNode::ChangeBatch(int32_t batch) {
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

bool EmbedNode::Run(const RunExtents & extents) {
    if (!begin_run()) {
        return false;
    }
    const int32_t run_batch = extents.batch > 0 ? extents.batch : batch_;
    const Bound * tb = choose(token_binds_, extents.phase, run_batch);
    const Bound * eb = choose(embd_binds_, extents.phase, run_batch);
    ITensor * tokens = tb ? tb->tensor.get() : nullptr;
    ITensor * embd = eb ? eb->tensor.get() : nullptr;
    if (!tokens || !embd || !weight_data_ || weight_type_ < 0) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' Run without tokens/embd/weight\n", name_.c_str());
        mark_fault();
        return false;
    }
    const int64_t avail = (int64_t) tokens->elements();
    const int64_t n_tok =
        (extents.clip_to_batch && run_batch > 0) ? (int64_t) run_batch : avail;
    const std::vector<int32_t> & eshape = embd->shape();
    if (n_tok <= 0 || n_tok > avail || eshape.size() != 2 || eshape[0] != n_embd_ ||
        eshape[1] < n_tok) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' embd shape is not [n_embd=%lld, n_tok<=%lld]\n",
                       name_.c_str(), (long long) n_embd_, (long long) n_tok);
        mark_fault();
        return false;
    }
    const int32_t * ids = (const int32_t *) tokens->begin_read(extents.gen);
    if (!ids) {
        mark_fault();
        return false;
    }
    void * dst = embd->begin_write(extents.gen);
    if (!dst) {
        tokens->end_readwrite();
        mark_fault();
        return false;
    }
    const int rc = adla_gather_embed_f16(weight_data_, weight_type_, n_vocab_, n_embd_, ids,
                                         (int) n_tok, scale_, (adla_half *) dst, n_threads_);
    embd->end_readwrite();
    tokens->end_readwrite();
    if (rc != ADLA_GATHER_OK) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' embedding gather failed (rc=%d)\n", name_.c_str(),
                       rc);
        mark_fault();
        return false;
    }
    return true;
}

void EmbedNode::ExportStateTensors(std::vector<ITensor *> & out) {
    (void) out;
}

void EmbedNode::Reset() {
    UnbindPorts();
    weight_data_ = nullptr;
    weight_type_ = -1;
    n_vocab_ = 0;
    n_embd_ = 0;
    state_ = NodeState::Created;
}

}  // namespace ggml_adla::graph
