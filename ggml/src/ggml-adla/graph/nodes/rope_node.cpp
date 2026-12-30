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

// CPU RoPE node: cfg parsing, port table and the call into the rope kernel.

#include "ggml-adla-log.h"

#include "rope_node.h"

#include "plan_shape.h"

#include "rope_node_generated.h"

#include <cmath>
#include <climits>
#include <cstring>
#include <vector>

namespace ggml_adla::graph {

namespace fr = ggml_adla::node::rope;

namespace {

// The CPU node accepts every region kind: the graph may hand a host buffer, a
// driver buffer or a dmabuf, the fence pair in tensor.h is all the node needs.

// Token count of a data port shape [head_dim, heads, n_tokens]. Any axis past
// the token axis must be 1: the kernel walks a contiguous 3D view only.
bool shape_tokens(const std::vector<int32_t> & shape, int64_t head_dim, int64_t heads,
                  int64_t * tokens) {
    if (tokens == nullptr || shape.size() < 2) {
        return false;
    }
    if (shape[0] != head_dim || shape[1] != heads) {
        return false;
    }
    for (size_t d = 3; d < shape.size(); d++) {
        if (shape[d] != 1) {
            return false;
        }
    }
    const int64_t n = shape.size() > 2 ? (int64_t) shape[2] : 1;
    if (n <= 0) {
        return false;
    }
    *tokens = n;
    return true;
}

// Token count of a head-major y shape [head_dim, n_tokens, heads].
bool shape_tokens_head_major(const std::vector<int32_t> & shape, int64_t head_dim,
                             int64_t heads, int64_t * tokens) {
    if (tokens == nullptr || shape.size() < 3) {
        return false;
    }
    if (shape[0] != head_dim || shape[2] != heads) {
        return false;
    }
    for (size_t d = 3; d < shape.size(); d++) {
        if (shape[d] != 1) {
            return false;
        }
    }
    const int64_t n = shape[1];
    if (n <= 0) {
        return false;
    }
    *tokens = n;
    return true;
}

}  // namespace
RopeNode::RopeNode(std::string name) : name_(std::move(name)) {}

RopeNode::~RopeNode() {
    if (plan_.cache) {
        adla_rope_cache_release(plan_.cache);
        plan_.cache = nullptr;
    }
    release_bindings();
}

void RopeNode::release_bindings() {
    bound_.clear();
    cache_binds_.clear();
    rows_binds_.clear();
}

bool RopeNode::mrope_pos() const {
    return mode_ == ADLA_ROPE_MODE_IMROPE || mode_ == ADLA_ROPE_MODE_VISION;
}

const RopeNode::BoundPort * RopeNode::choose(const std::vector<BoundPort> & list,
                                             int32_t phase, int32_t batch) {
    const BoundPort * best = nullptr;
    int best_rank = INT32_MAX;
    for (const BoundPort & b : list) {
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

ITensor * RopeNode::select_bound(size_t port, int32_t batch, int32_t phase) const {
    if (port >= bound_.size()) {
        return nullptr;
    }
    const BoundPort * b = choose(bound_[port], phase, batch);
    return b ? b->tensor.get() : nullptr;
}

bool RopeNode::Init(const NodeCfg & cfg) {
    if (plan_.cache) {
        adla_rope_cache_release(plan_.cache);
        plan_.cache = nullptr;
    }
    release_bindings();
    ports_.clear();
    plan_ = adla_rope_plan{};
    freq_factors_.clear();
    plan_ready_ = false;
    heads_ = 0;
    head_dim_ = 0;
    mode_ = 0;
    f16_in_ = false;
    f16_out_ = false;
    write_cache_ = false;
    cache_row_bytes_ = 0;
    out_head_major_ = false;

    if (!cfg.blob || cfg.size == 0) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' got empty cfg bytes\n", name_.c_str());
        mark_fault();
        return false;
    }

    const fr::RopeCfg * rc = flatbuffers::GetRoot<fr::RopeCfg>(cfg.blob);
    flatbuffers::Verifier verifier((const uint8_t *) cfg.blob, cfg.size);
    if (!verifier.VerifyTable(rc)) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' cfg is not a RopeCfg buffer\n", name_.c_str());
        mark_fault();
        return false;
    }

    mode_ = rc->mode();
    const int cfg_n_dims = rc->n_dims();
    const int cfg_n_ctx_orig = rc->n_ctx_orig();
    const float freq_base = rc->freq_base();
    const float freq_scale = rc->freq_scale();
    const float ext_factor = rc->ext_factor();
    const float attn_factor = rc->attn_factor();
    const float beta_fast = rc->beta_fast();
    const float beta_slow = rc->beta_slow();
    heads_ = rc->heads();
    head_dim_ = rc->head_dim();
    f16_in_ = rc->f16_in();
    f16_out_ = rc->f16_out();
    write_cache_ = rc->write_cache();
    const int32_t cfg_cache_row_stride = rc->cache_row_stride();
    const int32_t cfg_out_layout = rc->out_layout();

    if (cfg_out_layout != 0 && cfg_out_layout != 1) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' rope cfg out_layout %d is not 0 or 1\n",
                       name_.c_str(), (int) cfg_out_layout);
        mark_fault();
        return false;
    }
    if (write_cache_ && cfg_out_layout != 0) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' write_cache always writes token-major rows; "
                       "out_layout %d is not allowed\n", name_.c_str(), (int) cfg_out_layout);
        mark_fault();
        return false;
    }
    out_head_major_ = cfg_out_layout == 1;

    int sections[4] = { 0, 0, 0, 0 };
    const flatbuffers::Vector<int32_t> * cfg_sections = rc->sections();
    bool have_sections = false;
    if (cfg_sections) {
        // an empty vector is how a flatbuffers builder writes "no sections"
        if (cfg_sections->size() != 0 && cfg_sections->size() != 4) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' rope cfg has %u mrope sections, need 4\n",
                           name_.c_str(), (unsigned) cfg_sections->size());
            mark_fault();
            return false;
        }
        have_sections = cfg_sections->size() == 4;
        for (size_t i = 0; i < cfg_sections->size(); i++) {
            sections[i] = cfg_sections->Get((flatbuffers::uoffset_t) i);
        }
    }

    if (const flatbuffers::Vector<float> * ff = rc->freq_factors()) {
        if (ff->size() != 0) {
            freq_factors_.assign(ff->begin(), ff->end());
        }
    }

    const bool mrope = mode_ == ADLA_ROPE_MODE_IMROPE || mode_ == ADLA_ROPE_MODE_VISION;
    if (mrope && !have_sections) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' rope mode %d needs 4 mrope sections\n",
                       name_.c_str(), mode_);
        mark_fault();
        return false;
    }

    // The plan can only encode a sane rotation: reject the cfg values that would
    // produce a nan frequency table or a shape the kernel cannot walk.
    if (heads_ <= 0 || head_dim_ <= 0) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' rope cfg has no geometry (heads=%lld head_dim=%lld)\n",
                       name_.c_str(), (long long) heads_, (long long) head_dim_);
        mark_fault();
        return false;
    }
    if (heads_ > (int64_t) INT32_MAX || head_dim_ > (int64_t) INT32_MAX) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' rope geometry is out of range\n", name_.c_str());
        mark_fault();
        return false;
    }
    if (head_dim_ > ADLA_ROPE_MAX_HEAD_DIM) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' head_dim %lld exceeds the kernel limit %d\n",
                       name_.c_str(), (long long) head_dim_, ADLA_ROPE_MAX_HEAD_DIM);
        mark_fault();
        return false;
    }
    if (cfg_n_dims < 0 || cfg_n_dims > (int) head_dim_) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' n_dims %d is not in 0..%lld\n",
                       name_.c_str(), cfg_n_dims, (long long) head_dim_);
        mark_fault();
        return false;
    }
    if (!(freq_base > 0.0f)) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' freq_base %g is not positive\n",
                       name_.c_str(), (double) freq_base);
        mark_fault();
        return false;
    }
    if (!(freq_scale > 0.0f)) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' freq_scale %g is not positive\n",
                       name_.c_str(), (double) freq_scale);
        mark_fault();
        return false;
    }
    if (cfg_n_ctx_orig < 0) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' n_ctx_orig %d is negative\n",
                       name_.c_str(), cfg_n_ctx_orig);
        mark_fault();
        return false;
    }
    if (ext_factor != 0.0f && cfg_n_ctx_orig <= 0) {
        // the yaRN correction ramp divides by n_ctx_orig
        ADLA_LOG_ERROR("ADLA-graph: node '%s' ext_factor %g needs a positive n_ctx_orig\n",
                       name_.c_str(), (double) ext_factor);
        mark_fault();
        return false;
    }
    if (mrope) {
        const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
        if (sect_dims <= 0 || sect_dims > (int) head_dim_) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' mrope sections sum to %d, head_dim is %lld\n",
                           name_.c_str(), sect_dims, (long long) head_dim_);
            mark_fault();
            return false;
        }
    }

    // The cache row is head_dim * heads f16 values: it has to fit an int32 shape
    // axis and a row stride of at least one packed row.
    const int64_t row_elems = head_dim_ * heads_;
    if (row_elems <= 0 || row_elems > (int64_t) INT32_MAX) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' cache row head_dim*heads is out of range\n",
                       name_.c_str());
        mark_fault();
        return false;
    }
    if (write_cache_) {
        const int64_t packed_bytes = row_elems * (int64_t) sizeof(uint16_t);
        const int64_t stride = cfg_cache_row_stride > 0 ? (int64_t) cfg_cache_row_stride
                                                       : packed_bytes;
        if (cfg_cache_row_stride < 0 || stride < packed_bytes ||
            stride > (int64_t) INT32_MAX || (stride % 2) != 0) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' cache_row_stride %d is not a row stride for "
                           "%lld f16 values\n", name_.c_str(), (int) cfg_cache_row_stride,
                           (long long) row_elems);
            mark_fault();
            return false;
        }
        cache_row_bytes_ = (size_t) stride;
    }

    if (!freq_factors_.empty()) {
        const int rot = cfg_n_dims > 0 ? cfg_n_dims : (int) head_dim_;
        const int need_ff = (rot + 1) / 2;
        if ((int) freq_factors_.size() < need_ff) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' rope cfg has %zu freq_factors, needs %d\n",
                           name_.c_str(), freq_factors_.size(), need_ff);
            mark_fault();
            return false;
        }
    }

    // The plan is the compile time half of the node. n_tokens is only a
    // placeholder here: Init has no run, Run copies the plan with the count of
    // the tensor it was bound to.
    adla_rope_plan_init(&plan_, mode_, heads_, head_dim_, 1,
                        freq_base, freq_scale, ext_factor, attn_factor,
                        beta_fast, beta_slow, cfg_n_ctx_orig, cfg_n_dims,
                        have_sections ? sections : nullptr,
                        freq_factors_.empty() ? nullptr : freq_factors_.data());
    if (!adla_rope_supported(&plan_)) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' rope plan is not supported by the kernel "
                       "(mode=%d head_dim=%lld n_dims=%d)\n",
                       name_.c_str(), plan_.mode, (long long) plan_.head_dim, plan_.n_dims);
        mark_fault();
        return false;
    }
    plan_ready_ = true;

    const TensorDataType data_in = f16_in_ ? TensorDataType::F16 : TensorDataType::F32;
    const TensorDataType data_out = f16_out_ ? TensorDataType::F16 : TensorDataType::F32;
    const PortAttr data_attr = PortAttr::Required;

    ports_.reserve(kPortCount);

    PortDesc x;
    x.name = "x";
    x.dir = PortDirection::Input;
    x.role = TensorRole::Input;
    x.type = data_in;
    x.shape = { (int32_t) head_dim_, (int32_t) heads_, 1 };
    x.attrs = data_attr | (f16_in_ ? PortAttr::F16 : PortAttr::None);
    ports_.push_back(std::move(x));

    PortDesc pos;
    pos.name = "pos";
    pos.dir = PortDirection::Input;
    pos.role = TensorRole::Input;
    pos.type = TensorDataType::I32;
    // four mrope planes of one token back to back, one plane per mrope axis
    pos.shape = { mrope ? 4 : 1 };
    pos.attrs = PortAttr::Required;
    ports_.push_back(std::move(pos));

    if (!write_cache_) {
        PortDesc y;
        y.name = "y";
        y.dir = PortDirection::Output;
        y.role = TensorRole::Output;
        y.type = data_out;
        y.shape = out_head_major_
                      ? std::vector<int32_t>{ (int32_t) head_dim_, 1, (int32_t) heads_ }
                      : std::vector<int32_t>{ (int32_t) head_dim_, (int32_t) heads_, 1 };
        y.attrs = data_attr | (f16_out_ ? PortAttr::F16 : PortAttr::None);
        ports_.push_back(std::move(y));
    }

    if (!mark_initialized()) {
        mark_fault();
        return false;
    }
    // Resolve the shared sincos table once, here. VISION advances the theta
    // chains inline and uses no table. If the cache budget is full, Run falls
    // back to the legacy lazy path; Init itself still succeeds.
    if (plan_.mode != ADLA_ROPE_MODE_VISION) {
        plan_.cache = adla_rope_cache_acquire(&plan_);
    }
    return true;
}

bool RopeNode::NegotiateIOTensor(const std::string & tensor_name, TensorNegotiateRequest & req) {
    for (const PortDesc & p : ports_) {
        if (p.name != tensor_name) {
            continue;
        }
        req.access_type = kTensorAccessEvery;
        req.slice_align = 0;
        req.max_buffers = 1;
        // The node does no dtype conversion: only the port's own dtype scores.
        for (size_t d = 0; d < (size_t) kTensorDataTypeCount; d++) {
            req.tensor_type[d] = 0;
        }
        req.tensor_type[(size_t) p.type] = 100;
        return true;
    }
    return false;
}

bool RopeNode::BindPorts(std::vector<TensorBinding> & bindings) {
    if (state_ != NodeState::Initialized && state_ != NodeState::Bound) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' BindPorts in state %s\n", name_.c_str(),
                       node_state_name(state_));
        return false;
    }
    release_bindings();
    bound_.resize(ports_.size());

    for (const TensorBinding & b : bindings) {
        if (b.port == nullptr || b.tensor == nullptr) {
            continue;
        }
        // Non-IO bindings: write_cache mode takes the cache region (Aux) and the
        // per-token row index (AuxRows) outside the port table.
        const TensorRole role = b.tensor->role();
        if (tensor_role_aux(role)) {
            if (!write_cache_) {
                ADLA_LOG_ERROR("ADLA-graph: node '%s' got an Aux binding in plain mode\n",
                               name_.c_str());
                mark_fault();
                return false;
            }
            if (role == TensorRole::Aux) {
                for (const BoundPort & existing : cache_binds_) {
                    if (existing.phase == b.phase && existing.batch == b.batch) {
                        ADLA_LOG_ERROR("ADLA-graph: node '%s' got two Aux cache regions\n",
                                       name_.c_str());
                        mark_fault();
                        return false;
                    }
                }
                if (b.tensor->type() != TensorDataType::F16) {
                    ADLA_LOG_ERROR("ADLA-graph: node '%s' cache region is not F16\n",
                                   name_.c_str());
                    mark_fault();
                    return false;
                }
                const std::vector<int32_t> & shape = b.tensor->shape();
                bool shape_ok = shape.size() >= 2 &&
                                shape[0] == (int32_t) (head_dim_ * heads_);
                for (size_t d = 2; shape_ok && d < shape.size(); d++) {
                    shape_ok = shape[d] == 1;
                }
                if (!shape_ok) {
                    ADLA_LOG_ERROR("ADLA-graph: node '%s' cache region is not "
                                   "[head_dim*heads=%lld, n_ctx]\n", name_.c_str(),
                                   (long long) (head_dim_ * heads_));
                    mark_fault();
                    return false;
                }
                if (b.tensor->bytes() < cache_row_bytes_) {
                    ADLA_LOG_ERROR("ADLA-graph: node '%s' cache region is %zu bytes, a row needs %zu\n",
                                   name_.c_str(), b.tensor->bytes(), cache_row_bytes_);
                    mark_fault();
                    return false;
                }
                BoundPort cb;
                cb.phase = b.phase;
                cb.batch = b.batch;
                cb.tensor = TensorRef(b.tensor);
                cache_binds_.push_back(std::move(cb));
            } else {
                for (const BoundPort & existing : rows_binds_) {
                    if (existing.phase == b.phase && existing.batch == b.batch) {
                        ADLA_LOG_ERROR("ADLA-graph: node '%s' got two AuxRows tensors\n",
                                       name_.c_str());
                        mark_fault();
                        return false;
                    }
                }
                if (b.tensor->type() != TensorDataType::I32) {
                    ADLA_LOG_ERROR("ADLA-graph: node '%s' AuxRows tensor is not I32\n",
                                   name_.c_str());
                    mark_fault();
                    return false;
                }
                BoundPort rb;
                rb.phase = b.phase;
                rb.batch = b.batch;
                rb.tensor = TensorRef(b.tensor);
                rows_binds_.push_back(std::move(rb));
            }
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
        if (b.buffer > 0) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' port '%s' asked for one buffer, got %d\n",
                           name_.c_str(), b.port, (int) b.buffer);
            mark_fault();
            return false;
        }
        // The kernel runs the element type the plan was built with: a mismatch
        // is refused here, not converted.
        if (b.tensor->type() != ports_[idx].type) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' port '%s' wants dtype %d, tensor is %d\n",
                           name_.c_str(), b.port, (int) ports_[idx].type,
                           (int) b.tensor->type());
            mark_fault();
            return false;
        }
        if (idx == kPortPos) {
            const size_t need = mrope_pos() ? 4 : 1;
            if (b.tensor->elements() < need) {
                ADLA_LOG_ERROR("ADLA-graph: node '%s' pos tensor holds %zu int32, need at least %zu\n",
                               name_.c_str(), b.tensor->elements(), need);
                mark_fault();
                return false;
            }
        } else {
            int64_t tokens = 0;
            const bool head_major = idx == kPortY && out_head_major_;
            const bool shape_ok =
                head_major ? shape_tokens_head_major(b.tensor->shape(), head_dim_, heads_,
                                                     &tokens)
                           : shape_tokens(b.tensor->shape(), head_dim_, heads_, &tokens);
            if (!shape_ok) {
                ADLA_LOG_ERROR("ADLA-graph: node '%s' port '%s' shape is not %s\n",
                               name_.c_str(), b.port,
                               head_major ? "[head_dim, n_tokens, heads]"
                                          : "[head_dim, heads, n_tokens]");
                mark_fault();
                return false;
            }
            const size_t need_bytes = (size_t) tokens * (size_t) head_dim_ * (size_t) heads_ *
                                      tensor_element_size(ports_[idx].type);
            if (b.tensor->bytes() < need_bytes) {
                ADLA_LOG_ERROR("ADLA-graph: node '%s' port '%s' region is %zu bytes, need %zu\n",
                               name_.c_str(), b.port, b.tensor->bytes(), need_bytes);
                mark_fault();
                return false;
            }
        }
        for (const BoundPort & existing : bound_[idx]) {
            if (existing.phase == b.phase && existing.batch == b.batch) {
                ADLA_LOG_ERROR("ADLA-graph: node '%s' port '%s' given twice for phase %d batch %d\n",
                               name_.c_str(), b.port, (int) b.phase, (int) b.batch);
                mark_fault();
                return false;
            }
        }
        BoundPort bp;
        bp.phase = b.phase;
        bp.batch = b.batch;
        bp.tensor = TensorRef(b.tensor);
        bound_[idx].push_back(std::move(bp));
    }

    for (size_t i = 0; i < ports_.size(); i++) {
        if (has_attr(ports_[i].attrs, PortAttr::Required) && bound_[i].empty()) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' port '%s' not bound\n", name_.c_str(),
                           ports_[i].name.c_str());
            mark_fault();
            return false;
        }
    }

    if (write_cache_) {
        if (cache_binds_.empty() || rows_binds_.empty()) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' write_cache needs an Aux cache region and an "
                           "AuxRows index\n", name_.c_str());
            mark_fault();
            return false;
        }
    }
    // One ITensor cannot be read and written at the same time: its fence pair
    // would deadlock on the second begin_*. In-place rotation (and an x that is
    // the cache itself) is not offered.
    for (const BoundPort & bx : bound_[kPortX]) {
        if (write_cache_) {
            for (const BoundPort & cb : cache_binds_) {
                if (bx.tensor.get() == cb.tensor.get()) {
                    ADLA_LOG_ERROR("ADLA-graph: node '%s' binds x and the cache to the same tensor\n",
                                   name_.c_str());
                    mark_fault();
                    return false;
                }
            }
        } else {
            for (const BoundPort & by : bound_[kPortY]) {
                if (bx.tensor.get() == by.tensor.get()) {
                    ADLA_LOG_ERROR("ADLA-graph: node '%s' binds x and y to the same tensor\n",
                                   name_.c_str());
                    mark_fault();
                    return false;
                }
            }
        }
    }
    return mark_bound(1);
}

void RopeNode::UnbindPorts() {
    release_bindings();
    if (state_ == NodeState::Bound) {
        state_ = NodeState::Initialized;
    }
}

int RopeNode::QueryBatch(std::vector<int32_t> & batches) const {
    // dynamic: the token count is carried by the bound tensors of this run
    batches.assign(1, -1);
    return 1;
}

bool RopeNode::ChangeBatch(int32_t batch) {
    if (state_ != NodeState::Bound && state_ != NodeState::Initialized) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' ChangeBatch in state %s\n", name_.c_str(),
                       node_state_name(state_));
        return false;
    }
    if (batch <= 0) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' ChangeBatch to batch %d\n", name_.c_str(),
                       (int) batch);
        return false;
    }
    batch_ = batch;
    return true;
}

bool RopeNode::Run(const RunExtents & extents) {
    if (!begin_run()) {
        return false;
    }
    if (!plan_ready_) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' Run without a plan\n", name_.c_str());
        mark_fault();
        return false;
    }

    const int32_t run_batch = extents.batch > 0 ? extents.batch : (batch_ > 0 ? batch_ : 1);
    ITensor * xt = select_bound(kPortX, run_batch, extents.phase);
    ITensor * pt = select_bound(kPortPos, run_batch, extents.phase);
    const BoundPort * cb = write_cache_ ? choose(cache_binds_, extents.phase, run_batch) : nullptr;
    const BoundPort * rb = write_cache_ ? choose(rows_binds_, extents.phase, run_batch) : nullptr;
    ITensor * rows_t = rb ? rb->tensor.get() : nullptr;
    ITensor * ot = write_cache_ ? (cb ? cb->tensor.get() : nullptr)
                                : select_bound(kPortY, run_batch, extents.phase);
    if (!xt || !pt || !ot) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' has no tensor for phase %d batch %d "
                       "(x=%d pos=%d %s=%d)\n",
                       name_.c_str(), (int) extents.phase, (int) run_batch, xt != nullptr,
                       pt != nullptr, write_cache_ ? "cache" : "y", ot != nullptr);
        mark_fault();
        return false;
    }
    if (write_cache_ && (!rows_t || rows_t->elements() == 0)) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' write_cache has no AuxRows tensor\n",
                       name_.c_str());
        mark_fault();
        return false;
    }

    // Run geometry: the bound tensor of this batch, overridden by the token count
    // of the run when the graph supplies one. head_dim and heads never change.
    int64_t x_tokens = 0;
    if (!shape_tokens(xt->shape(), head_dim_, heads_, &x_tokens)) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' x shape changed under the plan\n", name_.c_str());
        mark_fault();
        return false;
    }
    int64_t run_tokens = x_tokens;
    if (extents.ports.size() > (size_t) kPortX && !extents.ports[kPortX].shape.empty()) {
        if (!shape_tokens(extents.ports[kPortX].shape, head_dim_, heads_, &run_tokens)) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' run x shape is not "
                           "[head_dim, heads, n_tokens]\n", name_.c_str());
            mark_fault();
            return false;
        }
    }
    if (extents.clip_to_batch && run_batch > 0) {
        run_tokens = run_batch;
    }
    if (run_tokens <= 0 || run_tokens > x_tokens) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' run asks %lld tokens, x holds %lld\n",
                       name_.c_str(), (long long) run_tokens, (long long) x_tokens);
        mark_fault();
        return false;
    }

    const size_t row_floats = (size_t) head_dim_ * (size_t) heads_;
    const size_t need_in = (size_t) run_tokens * row_floats *
                           tensor_element_size(ports_[kPortX].type);
    if (xt->bytes() < need_in) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' run needs %zu bytes, x holds %zu\n",
                       name_.c_str(), need_in, xt->bytes());
        mark_fault();
        return false;
    }

    if (!write_cache_) {
        int64_t y_tokens = 0;
        const bool y_ok = out_head_major_
                              ? shape_tokens_head_major(ot->shape(), head_dim_, heads_,
                                                        &y_tokens)
                              : shape_tokens(ot->shape(), head_dim_, heads_, &y_tokens);
        if (!y_ok) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' y shape changed under the plan\n",
                           name_.c_str());
            mark_fault();
            return false;
        }
        if (run_tokens > y_tokens) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' run writes %lld tokens, y holds %lld\n",
                           name_.c_str(), (long long) run_tokens, (long long) y_tokens);
            mark_fault();
            return false;
        }
        if (extents.ports.size() > (size_t) kPortY && !extents.ports[kPortY].shape.empty()) {
            int64_t want = 0;
            const bool ext_ok =
                out_head_major_
                    ? shape_tokens_head_major(extents.ports[kPortY].shape, head_dim_, heads_,
                                              &want)
                    : shape_tokens(extents.ports[kPortY].shape, head_dim_, heads_, &want);
            if (!ext_ok || want < run_tokens) {
                ADLA_LOG_ERROR("ADLA-graph: node '%s' run y shape cannot hold %lld tokens\n",
                               name_.c_str(), (long long) run_tokens);
                mark_fault();
                return false;
            }
        }
        const size_t need_out = (size_t) run_tokens * row_floats *
                                tensor_element_size(ports_[kPortY].type);
        if (ot->bytes() < need_out) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' run needs %zu bytes, y holds %zu\n",
                           name_.c_str(), need_out, ot->bytes());
            mark_fault();
            return false;
        }
    }

    const size_t planes = mrope_pos() ? 4 : 1;
    const size_t pos_need = (size_t) run_tokens * planes;
    // The mrope planes use the bound token count as stride. Keep that stride
    // for the read and compact the run rows below when the batch is clipped.
    const size_t pos_bound_need = mrope_pos() ? (size_t) x_tokens * planes : pos_need;
    if (pt->elements() < pos_bound_need) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' pos holds %zu int32, need %zu for %lld bound tokens\n",
                       name_.c_str(), pt->elements(), pos_bound_need, (long long) x_tokens);
        mark_fault();
        return false;
    }

    // No node lock is held while the fences are taken: the dmabuf fence of a
    // tensor is the only serialization this run needs.
    const void * src = xt->begin_read(extents.gen);
    if (src == nullptr) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' x cannot be read\n", name_.c_str());
        mark_fault();
        return false;
    }
    const int32_t * bound_pos = (const int32_t *) pt->begin_read(extents.gen);
    if (bound_pos == nullptr) {
        xt->end_readwrite();
        ADLA_LOG_ERROR("ADLA-graph: node '%s' pos cannot be read\n", name_.c_str());
        mark_fault();
        return false;
    }
    std::vector<int32_t> compact_pos;
    const int32_t * positions = bound_pos;
    if (mrope_pos() && run_tokens != x_tokens) {
        compact_pos.resize((size_t) run_tokens * 4u);
        for (int64_t t = 0; t < run_tokens; t++) {
            for (int p = 0; p < 4; p++) {
                compact_pos[(size_t) t + (size_t) p * (size_t) run_tokens] =
                    bound_pos[(size_t) t + (size_t) p * (size_t) x_tokens];
            }
        }
        positions = compact_pos.data();
    }
    const int32_t * rows_p = nullptr;
    if (write_cache_) {
        rows_p = (const int32_t *) rows_t->begin_read(extents.gen);
        if (rows_p == nullptr) {
            pt->end_readwrite();
            xt->end_readwrite();
            ADLA_LOG_ERROR("ADLA-graph: node '%s' AuxRows cannot be read\n", name_.c_str());
            mark_fault();
            return false;
        }
    }
    void * dst = ot->begin_write(extents.gen);
    if (dst == nullptr) {
        if (rows_p) {
            rows_t->end_readwrite();
        }
        pt->end_readwrite();
        xt->end_readwrite();
        ADLA_LOG_ERROR("ADLA-graph: node '%s' %s cannot be written\n", name_.c_str(),
                       write_cache_ ? "cache" : "y");
        mark_fault();
        return false;
    }

    adla_rope_plan plan = plan_;
    plan.head_dim = head_dim_;
    plan.n_head = heads_;
    plan.n_tokens = run_tokens;
    int rc = 0;
    if (write_cache_) {
        // The row index comes from the AuxRows tensor: row of token t is
        // rows[t], so the cache owner decides where the rows land.
        const std::vector<int32_t> & cshape = ot->shape();
        if (cshape.size() < 2 || cshape[1] <= 0) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' cache region is not [row_elems, rows]\n",
                           name_.c_str());
            rc = -1;
        } else if (rows_t->elements() < (size_t) run_tokens) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' AuxRows holds %zu int32, need %lld\n",
                           name_.c_str(), rows_t->elements(), (long long) run_tokens);
            rc = -1;
        } else {
            for (int64_t t = 0; t < run_tokens && rc == 0; t++) {
                const int32_t row = rows_p[t];
                const size_t packed = row_floats * sizeof(uint16_t);
                if (row < 0 || row >= cshape[1] ||
                    (size_t) row * cache_row_bytes_ + packed > ot->bytes()) {
                    ADLA_LOG_ERROR("ADLA-graph: node '%s' cache row %lld of token %lld is "
                                   "outside the %d rows / %zu bytes\n", name_.c_str(),
                                   (long long) row, (long long) t, (int) cshape[1],
                                   ot->bytes());
                    rc = -1;
                }
            }
            if (rc == 0) {
                rc = adla_rope_to_f16_rows(&plan, src, f16_in_ ? 1 : 0, dst,
                                           cache_row_bytes_, rows_p, 0,
                                           (const int32_t *) positions);
            }
        }
    } else if (out_head_major_) {
        rc = adla_rope_tensor_head_major(&plan, src, f16_in_ ? 1 : 0,
                                         dst, f16_out_ ? 1 : 0, (const int32_t *) positions);
    } else {
        rc = adla_rope_tensor(&plan, src, f16_in_ ? 1 : 0,
                              dst, f16_out_ ? 1 : 0, (const int32_t *) positions);
    }

    ot->end_readwrite();
    if (rows_p) {
        rows_t->end_readwrite();
    }
    pt->end_readwrite();
    xt->end_readwrite();

    if (rc != 0) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' rope kernel rejected the call (rc=%d)\n",
                       name_.c_str(), rc);
        mark_fault();
        return false;
    }
    return true;
}

void RopeNode::ExportStateTensors(std::vector<ITensor *> & out) {
    // A rope node has no state: nothing to export.
    (void) out;
}

void RopeNode::Reset() {
    if (plan_.cache) {
        adla_rope_cache_release(plan_.cache);
        plan_.cache = nullptr;
    }
    release_bindings();
    ports_.clear();
    plan_ = adla_rope_plan{};
    freq_factors_.clear();
    plan_ready_ = false;
    heads_ = 0;
    head_dim_ = 0;
    mode_ = 0;
    f16_in_ = false;
    f16_out_ = false;
    write_cache_ = false;
    cache_row_bytes_ = 0;
    out_head_major_ = false;
    batch_ = 0;
    state_ = NodeState::Created;
}

}  // namespace ggml_adla::graph
