// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

// VLM/text prelude node: token lookup or packed embd split, then DS planes.

#include "embd_node.h"

#include "convert.h"
#include "kernel_neon_gather.h"
#include "ggml-adla-log.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>

namespace ggml_adla::graph {

namespace {

struct EmbdCfg {
    int32_t n_embd;
    int32_t n_ds;
    float   scale;
};

// v1 plans carry only n_embd and n_ds; scale defaults to 1.0.
struct EmbdCfgV1 {
    int32_t n_embd;
    int32_t n_ds;
};

uint16_t f32_to_f16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp == 0xFFu) {
        if (mant != 0) return (uint16_t) (sign | 0x7E00u);
        return (uint16_t) (sign | 0x7C00u);
    }
    int e = (int) exp - 127 + 15;
    if (e >= 31) return (uint16_t) (sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t) sign;
        mant |= 0x800000u;
        const int shift = 14 - e;
        uint32_t m = mant >> shift;
        if ((mant >> (shift - 1)) & 1u) m++;
        return (uint16_t) (sign | m);
    }
    uint32_t m = mant >> 13;
    if (mant & 0x1000u) {
        m++;
        if (m == 0x400u) {
            m = 0;
            e++;
            if (e >= 31) return (uint16_t) (sign | 0x7C00u);
        }
    }
    return (uint16_t) (sign | ((uint32_t) e << 10) | m);
}

}  // namespace

std::vector<uint8_t> MakeEmbdCfg(int32_t n_embd, int32_t n_ds, float scale) {
    EmbdCfg c{ n_embd, n_ds, scale };
    std::vector<uint8_t> out(sizeof(c));
    std::memcpy(out.data(), &c, sizeof(c));
    return out;
}

EmbdNode::EmbdNode(std::string name) : name_(std::move(name)) {}

EmbdNode::~EmbdNode() = default;

bool EmbdNode::SetWeight(const void * data, int ggml_type, int64_t n_vocab, int64_t n_embd) {
    if (!data || n_vocab <= 0 || n_embd <= 0 || n_embd != n_embd_) return false;
    weight_data_ = data;
    weight_type_ = ggml_type;
    n_vocab_ = n_vocab;
    n_embd_weight_ = n_embd;
    return true;
}

bool EmbdNode::Init(const NodeCfg & cfg) {
    if (state_ != NodeState::Created && state_ != NodeState::Fault) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' Init in state %s\n", name_.c_str(),
                       node_state_name(state_));
        return false;
    }
    n_embd_ = 0;
    n_ds_ = 0;
    n_embd_inp_ = 0;
    scale_ = 1.0f;
    if (cfg.blob == nullptr ||
        (cfg.size != sizeof(EmbdCfg) && cfg.size != sizeof(EmbdCfgV1))) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' bad EmbdCfg size %zu\n", name_.c_str(), cfg.size);
        mark_fault();
        return false;
    }
    EmbdCfg c{};
    if (cfg.size == sizeof(EmbdCfgV1)) {
        EmbdCfgV1 old{};
        std::memcpy(&old, cfg.blob, sizeof(old));
        c.n_embd = old.n_embd;
        c.n_ds = old.n_ds;
        c.scale = 1.0f;
    } else {
        std::memcpy(&c, cfg.blob, sizeof(c));
    }
    if (c.n_embd <= 0 || c.n_ds < 0 || !std::isfinite(c.scale)) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' bad EmbdCfg n_embd=%d n_ds=%d scale=%g\n",
                       name_.c_str(), c.n_embd, c.n_ds, (double) c.scale);
        mark_fault();
        return false;
    }
    n_embd_ = c.n_embd;
    n_ds_ = c.n_ds;
    n_embd_inp_ = n_embd_ * (1 + n_ds_);
    scale_ = c.scale;
    ports_.clear();
    PortDesc p;
    p.dir = PortDirection::Input;
    p.role = TensorRole::Input;
    p.attrs = PortAttr::Required;
    p.type = TensorDataType::I32;
    p.name = "tokens";
    ports_.push_back(p);
    p.type = TensorDataType::F32;
    p.name = "embd";
    ports_.push_back(p);
    p.type = TensorDataType::I32;
    p.name = "mode";
    ports_.push_back(p);
    p = PortDesc();
    p.dir = PortDirection::Input;
    p.role = TensorRole::Input;
    p.attrs = PortAttr::Optional;
    p.type = TensorDataType::F32;
    p.name = "mixed_embd";
    ports_.push_back(p);
    p.type = TensorDataType::I32;
    p.name = "mixed_tokens";
    ports_.push_back(p);
    p.type = TensorDataType::I64;
    p.name = "mixed_slots";
    ports_.push_back(p);
    p = PortDesc();
    p.dir = PortDirection::Output;
    p.role = TensorRole::Output;
    p.type = TensorDataType::F16;
    p.attrs = PortAttr::Required | PortAttr::F16;
    p.name = "hidden";
    ports_.push_back(p);
    for (int32_t i = 0; i < n_ds_; i++) {
        p.name = "ds" + std::to_string(i);
        ports_.push_back(p);
    }
    weight_data_ = nullptr;
    weight_type_ = -1;
    n_vocab_ = 0;
    n_embd_weight_ = 0;
    token_binds_.clear();
    embd_binds_.clear();
    mode_binds_.clear();
    mixed_embd_binds_.clear();
    mixed_tokens_binds_.clear();
    mixed_slots_binds_.clear();
    out_binds_.clear();
    return mark_initialized();
}

bool EmbdNode::NegotiateIOTensor(const std::string & tensor_name, TensorNegotiateRequest & req) {
    for (const PortDesc & p : ports_) {
        if (p.name != tensor_name) continue;
        req.access_type = kTensorAccessEvery;
        req.slice_align = 0;
        req.max_buffers = 1;
        for (size_t d = 0; d < (size_t) kTensorDataTypeCount; d++) req.tensor_type[d] = 0;
        req.tensor_type[(size_t) p.type] = 100;
        return true;
    }
    return false;
}

bool EmbdNode::BindPorts(std::vector<TensorBinding> & bindings) {
    if (state_ != NodeState::Initialized && state_ != NodeState::Bound) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' BindPorts in state %s\n", name_.c_str(),
                       node_state_name(state_));
        return false;
    }
    token_binds_.clear();
    embd_binds_.clear();
    mode_binds_.clear();
    mixed_embd_binds_.clear();
    mixed_tokens_binds_.clear();
    mixed_slots_binds_.clear();
    out_binds_.clear();
    for (const TensorBinding & b : bindings) {
        if (b.port == nullptr || b.tensor == nullptr) continue;
        bool known = false;
        for (const PortDesc & p : ports_) {
            if (p.name == b.port) { known = true; break; }
        }
        if (!known) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' has no port '%s'\n", name_.c_str(), b.port);
            mark_fault();
            return false;
        }
        Bound bound;
        bound.phase = b.phase;
        bound.batch = b.batch;
        bound.tensor = TensorRef(b.tensor);
        const std::string port = b.port;
        if (port == "tokens") token_binds_.push_back(std::move(bound));
        else if (port == "embd") embd_binds_.push_back(std::move(bound));
        else if (port == "mode") mode_binds_.push_back(std::move(bound));
        else if (port == "mixed_embd") mixed_embd_binds_.push_back(std::move(bound));
        else if (port == "mixed_tokens") mixed_tokens_binds_.push_back(std::move(bound));
        else if (port == "mixed_slots") mixed_slots_binds_.push_back(std::move(bound));
        else out_binds_[port].push_back(std::move(bound));
    }
    if (token_binds_.empty() || embd_binds_.empty() || mode_binds_.empty() ||
        out_binds_.find("hidden") == out_binds_.end()) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' needs tokens/embd/mode/hidden\n", name_.c_str());
        mark_fault();
        return false;
    }
    for (int32_t i = 0; i < n_ds_; i++) {
        const std::string n = "ds" + std::to_string(i);
        if (out_binds_.find(n) == out_binds_.end()) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' missing output '%s'\n", name_.c_str(), n.c_str());
            mark_fault();
            return false;
        }
    }
    return mark_bound(1);
}

const EmbdNode::Bound * EmbdNode::choose(const std::vector<Bound> & list, int32_t phase,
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

void EmbdNode::UnbindPorts() {
    token_binds_.clear();
    embd_binds_.clear();
    mode_binds_.clear();
    out_binds_.clear();
    batch_ = 0;
    if (state_ != NodeState::Fault) state_ = NodeState::Initialized;
}

int EmbdNode::QueryBatch(std::vector<int32_t> & batches) const {
    batches = { -1 };
    return 1;
}

bool EmbdNode::ChangeBatch(int32_t batch) {
    if (state_ != NodeState::Initialized && state_ != NodeState::Bound) return false;
    if (batch <= 0) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' ChangeBatch %d\n", name_.c_str(), (int) batch);
        return false;
    }
    batch_ = batch;
    return true;
}

bool EmbdNode::run_token(const RunExtents & extents, int32_t run_batch) {
    if (!weight_data_ || weight_type_ < 0 || n_vocab_ <= 0 || n_embd_weight_ != n_embd_) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' token mode without embedding weight\n",
                       name_.c_str());
        return false;
    }
    const Bound * tb = choose(token_binds_, extents.phase, run_batch);
    ITensor * tokens = tb ? tb->tensor.get() : nullptr;
    if (!tokens) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' Run without tokens input\n", name_.c_str());
        return false;
    }
    const std::vector<int32_t> & tshape = tokens->shape();
    if (tshape.empty()) {
        mark_fault();
        return false;
    }
    int32_t n_rows = (int32_t) tshape[0];
    if (run_batch > 0 && (extents.clip_to_batch || n_rows > run_batch)) {
        n_rows = std::min(n_rows, run_batch);
    }
    if (n_rows <= 0) {
        mark_fault();
        return false;
    }
    const int32_t * ids = (const int32_t *) tokens->begin_read(extents.gen);
    if (!ids) {
        mark_fault();
        return false;
    }
    bool ok = true;
    const auto write_plane = [&](const std::string & name, int plane) {
        const auto it = out_binds_.find(name);
        const Bound * ob = it == out_binds_.end() ? nullptr
                          : choose(it->second, extents.phase, run_batch);
        ITensor * out = ob ? ob->tensor.get() : nullptr;
        if (!out) { ADLA_LOG_ERROR("ADLA-graph: node '%s' missing output '%s' for batch %d\n", name_.c_str(), name.c_str(), run_batch); return false; }
        const std::vector<int32_t> & oshape = out->shape();
        if (oshape.size() != 2 || oshape[0] != n_embd_ || oshape[1] < n_rows) { ADLA_LOG_ERROR("ADLA-graph: node '%s' output '%s' shape mismatch rows=%d\n", name_.c_str(), name.c_str(), n_rows); return false; }
        if (plane == 0) {
            void * dst = out->begin_write(extents.gen);
            if (!dst) return false;
            const int rc = adla_gather_embed_f16(weight_data_, weight_type_, n_vocab_, n_embd_,
                                                 ids, (int) n_rows, scale_, (adla_half *) dst, 0);
            out->end_readwrite();
            if (rc != ADLA_GATHER_OK) return false;
        } else {
            void * dst = out->begin_write(extents.gen);
            if (!dst) return false;
            std::memset(dst, 0, (size_t) n_rows * (size_t) n_embd_ * sizeof(uint16_t));
            out->end_readwrite();
        }
        return true;
    };
    if (!write_plane("hidden", 0)) ok = false;
    for (int32_t i = 0; ok && i < n_ds_; i++) {
        if (!write_plane("ds" + std::to_string(i), 1 + i)) ok = false;
    }
    tokens->end_readwrite();
    return ok;
}

bool EmbdNode::run_embd(const RunExtents & extents, int32_t run_batch) {
    const Bound * eb = choose(embd_binds_, extents.phase, run_batch);
    ITensor * embd = eb ? eb->tensor.get() : nullptr;
    if (!embd) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' Run without embd input\n", name_.c_str());
        return false;
    }
    const std::vector<int32_t> & eshape = embd->shape();
    if (eshape.size() != 2 || eshape[0] != n_embd_inp_) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' embd shape is not [%d, M]\n",
                       name_.c_str(), (int) n_embd_inp_);
        return false;
    }
    int32_t n_rows = (int32_t) eshape[1];
    if (run_batch > 0 && (extents.clip_to_batch || n_rows > run_batch)) {
        n_rows = std::min(n_rows, run_batch);
    }
    if (n_rows <= 0) return false;
    const float * src = (const float *) embd->begin_read(extents.gen);
    if (!src) return false;
    bool ok = true;
    const auto write_plane = [&](const std::string & name, int plane) {
        const auto it = out_binds_.find(name);
        const Bound * ob = it == out_binds_.end() ? nullptr
                          : choose(it->second, extents.phase, run_batch);
        ITensor * out = ob ? ob->tensor.get() : nullptr;
        if (!out) { ADLA_LOG_ERROR("ADLA-graph: node '%s' missing output '%s' for batch %d\n", name_.c_str(), name.c_str(), run_batch); return false; }
        const std::vector<int32_t> & oshape = out->shape();
        if (oshape.size() != 2 || oshape[0] != n_embd_ || oshape[1] < n_rows) { ADLA_LOG_ERROR("ADLA-graph: node '%s' output '%s' shape mismatch rows=%d\n", name_.c_str(), name.c_str(), n_rows); return false; }
        uint16_t * dst = (uint16_t *) out->begin_write(extents.gen);
        if (!dst) return false;
        const float * p = src + (size_t) plane * (size_t) n_embd_;
        for (int32_t r = 0; r < n_rows; r++) {
            const float * srow = p + (size_t) r * (size_t) n_embd_inp_;
            uint16_t * drow = dst + (size_t) r * (size_t) n_embd_;
            for (int32_t c = 0; c < n_embd_; c++) drow[c] = f32_to_f16(srow[c]);
        }
        out->end_readwrite();
        return true;
    };
    if (!write_plane("hidden", 0)) ok = false;
    for (int32_t i = 0; ok && i < n_ds_; i++) {
        if (!write_plane("ds" + std::to_string(i), 1 + i)) ok = false;
    }
    embd->end_readwrite();
    return ok;
}

bool EmbdNode::run_mixed(const RunExtents & extents, int32_t run_batch) {
    const Bound * eb = choose(mixed_embd_binds_, extents.phase, run_batch);
    const Bound * tb = choose(mixed_tokens_binds_, extents.phase, run_batch);
    const Bound * sb = choose(mixed_slots_binds_, extents.phase, run_batch);
    ITensor * embd = eb ? eb->tensor.get() : nullptr;
    ITensor * mtok = tb ? tb->tensor.get() : nullptr;
    ITensor * mslot = sb ? sb->tensor.get() : nullptr;
    if (!embd || !mtok || !mslot) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' Run without mixed inputs\n", name_.c_str());
        return false;
    }
    const std::vector<int32_t> & eshape = embd->shape();
    int64_t n_rows = eshape.size() == 2 ? eshape[1] : 0;
    if (run_batch > 0 && n_rows > run_batch) {
        n_rows = run_batch;
    }
    if (n_rows <= 0 || eshape[0] != n_embd_) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' mixed embd shape is not [%d, rows]\n", name_.c_str(),
                       n_embd_);
        return false;
    }
    const float * src = (const float *) embd->begin_read(extents.gen);
    const int32_t * ids = (const int32_t *) mtok->begin_read(extents.gen);
    const int64_t * slots = (const int64_t *) mslot->begin_read(extents.gen);
    const size_t n_slots = mslot->elements() < (size_t) n_rows ? mslot->elements() : (size_t) n_rows;
    if (!src || !ids || !slots || !weight_data_ || weight_type_ < 0) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' mixed inputs/weight missing\n", name_.c_str());
        if (src) embd->begin_read(0);
        return false;
    }
    auto ob = [&](const char * name) -> const Bound * {
        auto it = out_binds_.find(name);
        return it == out_binds_.end() ? nullptr : choose(it->second, extents.phase, run_batch);
    };
    const Bound * hb = ob("hidden");
    ITensor * hidden = hb ? hb->tensor.get() : nullptr;
    if (!hidden || hidden->shape().size() != 2 || hidden->shape()[0] != n_embd_ ||
        hidden->shape()[1] < n_rows) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' mixed hidden output mismatch\n", name_.c_str());
        return false;
    }
    uint16_t * dst = (uint16_t *) hidden->begin_write(extents.gen);
    if (!dst) return false;
    const size_t n_el = (size_t) n_rows * (size_t) n_embd_;
    if (adla_convert(ADLA_DT_F32, ADLA_DT_F16, src, dst, n_el) != 0) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' mixed embd convert failed\n", name_.c_str());
        hidden->end_readwrite();
        return false;
    }
    std::vector<uint16_t> tmp((size_t) n_embd_);
    for (size_t j = 0; j < n_slots; j++) {
        const int64_t slot = slots[j];
        if (slot < 0) break;
        if (slot >= n_rows) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' mixed slot %lld out of range\n", name_.c_str(),
                           (long long) slot);
            hidden->end_readwrite();
            return false;
        }
        const int rc = adla_gather_embed_f16(weight_data_, weight_type_, n_vocab_, n_embd_, &ids[j],
                                             1, scale_, (adla_half *) tmp.data(), 0);
        if (rc != ADLA_GATHER_OK) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' mixed token gather failed (rc=%d)\n",
                           name_.c_str(), rc);
            hidden->end_readwrite();
            return false;
        }
        std::memcpy(dst + (size_t) slot * (size_t) n_embd_, tmp.data(),
                    (size_t) n_embd_ * sizeof(uint16_t));
    }
    hidden->end_readwrite();
    embd->end_readwrite();
    mtok->end_readwrite();
    mslot->end_readwrite();
    return true;
}

bool EmbdNode::Run(const RunExtents & extents) {
    if (!begin_run()) return false;
    const int32_t run_batch = extents.batch > 0 ? extents.batch : batch_;
    const Bound * mb = choose(mode_binds_, extents.phase, run_batch);
    ITensor * mode = mb ? mb->tensor.get() : nullptr;
    if (!mode || mode->shape().empty()) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' Run without mode input\n", name_.c_str());
        mark_fault();
        return false;
    }
    const int32_t * mp = (const int32_t *) mode->begin_read(extents.gen);
    if (!mp) {
        mark_fault();
        return false;
    }
    const int32_t m = mp[0];
    mode->end_readwrite();
    const bool ok = m == 2 ? run_mixed(extents, run_batch)
                           : (m != 0 ? run_embd(extents, run_batch) : run_token(extents, run_batch));
    if (!ok) mark_fault();
    return ok;
}

void EmbdNode::ExportStateTensors(std::vector<ITensor *> & out) {
    (void) out;
}

void EmbdNode::Reset() {
    UnbindPorts();
    n_embd_ = 0;
    n_ds_ = 0;
    n_embd_inp_ = 0;
    scale_ = 1.0f;
    weight_data_ = nullptr;
    weight_type_ = -1;
    n_vocab_ = 0;
    n_embd_weight_ = 0;
    state_ = NodeState::Created;
}

}  // namespace ggml_adla::graph
