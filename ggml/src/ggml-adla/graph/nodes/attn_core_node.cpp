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

// CPU attention core node: cfg parsing, port table, geometry and the call into
// the NEON attention kernel.

#include "ggml-adla-log.h"

#include "attn_core_node.h"

#include "cpu_attn_core_generated.h"

#include "convert.h"
#include "plan_shape.h"

#include <atomic>
#include <cmath>
#include <climits>
#include <cstring>
#include <utility>

namespace ggml_adla::graph {

namespace fa = ggml_adla::node::attn;

namespace {

// The CPU node accepts every region kind: the graph may hand a host buffer, a
// driver buffer or a dmabuf, the fence pair in tensor.h is all the node needs.

// Head dim bound of the kernel (ATTN_MAX_D in graph/runtime/kernel_neon_attn.c).
constexpr int32_t kMaxDHead = 1024;

// The first `rank` axes of a shape, with every trailing axis required to be 1
// (a ggml tensor is 4D even when the plan uses 3 axes).
bool read_axes(const std::vector<int32_t> & shape, size_t rank, int32_t * axes) {
    if (shape.size() < rank) {
        return false;
    }
    for (size_t i = 0; i < rank; i++) {
        axes[i] = shape[i];
    }
    for (size_t i = rank; i < shape.size(); i++) {
        if (shape[i] != 1) {
            return false;
        }
    }
    return true;
}

}  // namespace

AttnCoreNode::AttnCoreNode(std::string name) : name_(std::move(name)) {}

AttnCoreNode::~AttnCoreNode() {
    if (pool_held_) {
        AttnWorkerPool::instance().release();
        pool_held_ = false;
    }
    // Drop every reference the node held, so the tensors can be destroyed quietly.
    bound_.clear();
    current_.clear();
    ports_.clear();
}

// Parse and validate the AttnCoreCfg bytes. No tensor is touched: the cfg only
// carries the compile time hyper-parameters.
bool AttnCoreNode::parse_cfg(const NodeCfg & cfg, AttnCfg * out) const {
    if (out == nullptr) {
        return false;
    }
    if (cfg.blob == nullptr || cfg.size < sizeof(uint32_t)) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' got empty cfg bytes\n", name_.c_str());
        return false;
    }
    const fa::AttnCoreCfg * c = flatbuffers::GetRoot<fa::AttnCoreCfg>(cfg.blob);
    flatbuffers::Verifier verifier((const uint8_t *) cfg.blob, cfg.size);
    if (!verifier.VerifyTable(c)) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' cfg is not an AttnCoreCfg buffer\n", name_.c_str());
        return false;
    }
    AttnCfg v;
    v.n_head = c->n_head();
    v.n_head_kv = c->n_head_kv();
    v.d_head = c->d_head();
    v.scale = c->scale();
    v.q_f16 = c->q_f16();
    v.kv_f16 = c->kv_f16();
    v.out_f32 = c->out_f32();
    v.max_n_kv = c->max_n_kv();
    v.kv_layout = c->kv_layout();
    v.kv_row_bytes = c->kv_row_bytes();
    v.kv_pos = c->kv_pos();
    v.q_layout = c->q_layout();
    v.big_share = c->big_share();

    if (v.n_head <= 0) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' cfg has n_head %d, expected > 0\n",
                       name_.c_str(), (int) v.n_head);
        return false;
    }
    if (v.n_head_kv < 0 || (v.n_head_kv > 0 && v.n_head % v.n_head_kv != 0)) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' cfg has n_head %d / n_head_kv %d, "
                       "n_head_kv must divide n_head\n",
                       name_.c_str(), (int) v.n_head, (int) v.n_head_kv);
        return false;
    }
    if (v.d_head <= 0 || v.d_head > kMaxDHead) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' cfg has d_head %d, expected 1..%d\n",
                       name_.c_str(), (int) v.d_head, (int) kMaxDHead);
        return false;
    }
    if (!std::isfinite(v.scale)) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' cfg has a non finite scale\n", name_.c_str());
        return false;
    }
    if (v.max_n_kv < 0) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' cfg has max_n_kv %d, expected >= 0\n",
                       name_.c_str(), (int) v.max_n_kv);
        return false;
    }
    // KV cache layout: 1 reads token major cache rows, the row stride has to
    // hold at least one n_embd_k_gqa f16 row.
    if (v.kv_layout != 0 && v.kv_layout != 1) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' cfg has kv_layout %d, expected 0 or 1\n",
                       name_.c_str(), (int) v.kv_layout);
        return false;
    }
    if (v.kv_row_bytes < 0 || (v.kv_row_bytes % 2) != 0) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' cfg has kv_row_bytes %d, expected an even byte "
                       "count >= 0\n", name_.c_str(), (int) v.kv_row_bytes);
        return false;
    }
    if (v.kv_layout == 1 && v.n_head_kv > 0 && v.kv_row_bytes > 0) {
        const int64_t row_bytes = (int64_t) v.n_head_kv * (int64_t) v.d_head *
                                  (int64_t) sizeof(adla_attn_f16);
        if ((int64_t) v.kv_row_bytes < row_bytes) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' cfg has kv_row_bytes %d, a cache row of "
                           "n_embd_k_gqa %lld f16 values needs %lld\n", name_.c_str(),
                           (int) v.kv_row_bytes, (long long) (row_bytes / 2),
                           (long long) row_bytes);
            return false;
        }
    }
    if (v.q_layout != 0 && v.q_layout != 1) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' cfg has q_layout %d, expected 0 or 1\n",
                       name_.c_str(), (int) v.q_layout);
        return false;
    }
    if (!(v.big_share >= 0.0f && v.big_share <= 1.0f)) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' cfg has big_share %f, expected [0,1]\n",
                       name_.c_str(), (double) v.big_share);
        return false;
    }
    // The out row is n_head * d_head elements: the port shape is int32.
    if ((int64_t) v.n_head * (int64_t) v.d_head > (int64_t) INT32_MAX) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' cfg has n_head * d_head %lld, too large\n",
                       name_.c_str(), (long long) ((int64_t) v.n_head * (int64_t) v.d_head));
        return false;
    }
    *out = v;
    return true;
}

bool AttnCoreNode::Init(const NodeCfg & cfg) {
    if (state_ != NodeState::Created && state_ != NodeState::Fault) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' Init in state %s\n", name_.c_str(),
                       node_state_name(state_));
        return false;
    }
    // Defensive: a previous bind must have been released by Reset or UnbindPorts,
    // and a stale slot table would keep references the new cfg no longer owns.
    release_bindings();
    AttnCfg parsed;
    if (!parse_cfg(cfg, &parsed)) {
        mark_fault();
        return false;
    }
    cfg_ = parsed;
    cfg_ready_ = true;
    build_ports();
    if (!mark_initialized()) {
        return false;
    }
    if (!pool_held_) {
        pool_held_ = AttnWorkerPool::instance().acquire();
    }
    return true;
}

// The port table is fixed by the cfg: the run only changes the token counts and
// the KV window. n_q is the plan's ubatch placeholder and the KV bound is
// max_n_kv, or the context length placeholder when the cfg leaves it to the
// tensors. k/v carry 0 on the head axis when n_head_kv is 0: that axis is only
// known once a tensor is bound.
void AttnCoreNode::build_ports() {
    ports_.clear();
    ports_.reserve(kPortCount);

    const int32_t n_kv_ref = cfg_.max_n_kv > 0 ? cfg_.max_n_kv : kPlanShapeC;
    const TensorDataType q_type = cfg_.q_f16 ? TensorDataType::F16 : TensorDataType::F32;
    const TensorDataType kv_type = cfg_.kv_f16 ? TensorDataType::F16 : TensorDataType::F32;
    const TensorDataType out_type = cfg_.out_f32 ? TensorDataType::F32 : TensorDataType::F16;

    auto add = [&](const char * name, PortDirection dir, TensorRole role, TensorDataType type,
                   std::vector<int32_t> shape, PortAttr attrs) {
        PortDesc p;
        p.name = name;
        p.dir = dir;
        p.role = role;
        p.type = type;
        p.shape = std::move(shape);
        p.attrs = attrs;
        ports_.push_back(std::move(p));
    };

    if (cfg_.q_layout == 1) {
        // Token major: [d_head, n_head, n_q], the rope node output layout.
        add("q", PortDirection::Input, TensorRole::Input, q_type,
            { cfg_.d_head, cfg_.n_head, kPlanShapeM },
            PortAttr::Required | (cfg_.q_f16 ? PortAttr::F16 : PortAttr::None));
    } else {
        add("q", PortDirection::Input, TensorRole::Input, q_type,
            { cfg_.d_head, kPlanShapeM, cfg_.n_head },
            PortAttr::Required | (cfg_.q_f16 ? PortAttr::F16 : PortAttr::None));
    }
    if (cfg_.kv_layout == 1) {
        // Token major cache rows: [n_embd_k_gqa, kPlanShapeC], one row per
        // token, the kv head and its head_dim inside the row.
        const int32_t n_embd_kv = cfg_.n_head_kv > 0 ? cfg_.n_head_kv * cfg_.d_head : 0;
        add("k", PortDirection::Input, TensorRole::Input, kv_type,
            { n_embd_kv, kPlanShapeC }, PortAttr::Required | (cfg_.kv_f16 ? PortAttr::F16 : PortAttr::None));
        add("v", PortDirection::Input, TensorRole::Input, kv_type,
            { n_embd_kv, kPlanShapeC }, PortAttr::Required | (cfg_.kv_f16 ? PortAttr::F16 : PortAttr::None));
    } else {
        add("k", PortDirection::Input, TensorRole::Input, kv_type,
            { cfg_.d_head, n_kv_ref, cfg_.n_head_kv },
            PortAttr::Required | (cfg_.kv_f16 ? PortAttr::F16 : PortAttr::None));
        add("v", PortDirection::Input, TensorRole::Input, kv_type,
            { cfg_.d_head, n_kv_ref, cfg_.n_head_kv },
            PortAttr::Required | (cfg_.kv_f16 ? PortAttr::F16 : PortAttr::None));
    }
    add("mask", PortDirection::Input, TensorRole::Input, TensorDataType::F32,
        { n_kv_ref, kPlanShapeM }, PortAttr::Optional);
    add("out", PortDirection::Output, TensorRole::Output, out_type,
        { cfg_.n_head * cfg_.d_head, kPlanShapeM }, PortAttr::Required);
}

bool AttnCoreNode::NegotiateIOTensor(const std::string & tensor_name,
                                     TensorNegotiateRequest & req) {
    for (const PortDesc & p : ports_) {
        if (p.name != tensor_name) {
            continue;
        }
        req.access_type = kTensorAccessEvery;
        req.slice_align = 0;
        req.max_buffers = 1;
        // The core reads and writes both float widths directly: q through its f16
        // flag, k/v converted to f16 when f32, mask converted to f32 when f16, and
        // out written as f16 rows or f32 rows. Both score 100, so the graph can
        // pick the dtype of its neighbours and avoid a boundary conversion.
        for (size_t d = 0; d < (size_t) kTensorDataTypeCount; d++) {
            req.tensor_type[d] = 0;
        }
        req.tensor_type[(size_t) TensorDataType::F32] = 100;
        req.tensor_type[(size_t) TensorDataType::F16] = 100;
        (void) p;
        return true;
    }
    ADLA_LOG_ERROR("ADLA-graph: node '%s' has no port '%s'\n", name_.c_str(),
                   tensor_name.c_str());
    return false;
}

bool AttnCoreNode::BindPorts(std::vector<TensorBinding> & bindings) {
    bound_.assign(ports_.size(), std::vector<BoundPort>());
    current_.clear();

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
        const TensorDataType tt = b.tensor->type();
        if (tt != TensorDataType::F32 && tt != TensorDataType::F16) {
            // The core runs on f16 or f32; anything else has to be converted before
            // the node, not here.
            ADLA_LOG_ERROR("ADLA-graph: node '%s' port '%s' wants F16 or F32, tensor '%s' is "
                           "%d\n", name_.c_str(), ports_[idx].name.c_str(),
                           b.tensor->name().c_str(), (int) tt);
            mark_fault();
            return false;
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
    return mark_bound(1);
}

void AttnCoreNode::release_bindings() {
    // TensorRef releases its reference, so clearing the slots gives them back.
    bound_.clear();
    current_.clear();
}

void AttnCoreNode::UnbindPorts() {
    release_bindings();
    if (state_ != NodeState::Fault) {
        state_ = NodeState::Initialized;
    }
}

int AttnCoreNode::QueryBatch(std::vector<int32_t> & batches) const {
    batches.assign(1, -1);  // dynamic: the token count is the q port's n_q
    return 1;
}

bool AttnCoreNode::ChangeBatch(int32_t batch) {
    if (state_ != NodeState::Bound && state_ != NodeState::Initialized) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' ChangeBatch in state %s\n", name_.c_str(),
                       node_state_name(state_));
        return false;
    }
    if (batch <= 0) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' ChangeBatch(%d), expected a positive batch\n",
                       name_.c_str(), (int) batch);
        return false;
    }
    // One kernel for every token count: the batch only labels the run.
    batch_ = batch;
    return true;
}

ITensor * AttnCoreNode::bound(size_t port) const {
    if (port >= current_.size()) {
        return nullptr;
    }
    return current_[port];
}

// Visible interval of one mask row: first and last entry above the -inf
// threshold, with every entry between them also visible (one contiguous window).
// Returns false when the row is empty or the visible entries are not contiguous.
bool AttnCoreNode::mask_window(const float * mask, int32_t n, int32_t * first,
                               int32_t * count, bool * nonzero) {
    if (first == nullptr || count == nullptr || n <= 0) {
        return false;
    }
    int32_t lo = -1;
    int32_t hi = -1;
    bool nz = false;
    if (mask != nullptr) {
        for (int32_t j = 0; j < n; j++) {
            if (mask[j] > -1.0e30f) {
                if (lo < 0) {
                    lo = j;
                }
                hi = j;
                if (mask[j] != 0.0f) {
                    nz = true;
                }
            }
        }
        if (lo < 0) {
            return false;
        }
        for (int32_t j = lo; j <= hi; j++) {
            if (!(mask[j] > -1.0e30f)) {
                return false;  // a hole inside the window
            }
        }
    } else {
        lo = 0;
        hi = n - 1;
    }
    if (nonzero != nullptr) {
        *nonzero = nz;
    }
    *first = lo;
    *count = hi - lo + 1;
    return true;
}

bool AttnCoreNode::Run(const RunExtents & extents) {
    if (!begin_run()) {
        // The contract says a failed Run leaves the node in Fault; Reset is the
        // documented recovery from a scheduling error.
        mark_fault();
        return false;
    }
    if (!cfg_ready_) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' Run before Init\n", name_.c_str());
        mark_fault();
        return false;
    }
    current_.assign(ports_.size(), nullptr);
    for (size_t p = 0; p < ports_.size(); p++) {
        const BoundPort * best = nullptr;
        int best_rank = INT32_MAX;
        for (const BoundPort & b : bound_[p]) {
            const int pr = b.phase == extents.phase ? 0 : (b.phase == 0 ? 1 : -1);
            if (pr < 0) continue;
            int br = -1;
            if (extents.batch > 0) {
                br = b.batch == extents.batch ? 0 : (b.batch == 0 ? 1 : -1);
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
        if (!best) {
            if (has_attr(ports_[p].attrs, PortAttr::Required)) {
                ADLA_LOG_ERROR("ADLA-graph: node '%s' port '%s' has no binding for phase %d\n",
                               name_.c_str(), ports_[p].name.c_str(), (int) extents.phase);
                mark_fault();
                return false;
            }
            continue;
        }
        current_[p] = best->tensor.get();
    }

    ITensor * tq = bound(kPortQ);
    ITensor * tk = bound(kPortK);
    ITensor * tv = bound(kPortV);
    ITensor * tm = bound(kPortMask);
    ITensor * to = bound(kPortOut);
    if (tq == nullptr || tk == nullptr || tv == nullptr || to == nullptr) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' run without the required ports bound\n",
                       name_.c_str());
        mark_fault();
        return false;
    }
    auto is_float = [](TensorDataType t) {
        return t == TensorDataType::F16 || t == TensorDataType::F32;
    };
    if (!is_float(tq->type()) || !is_float(tk->type()) || !is_float(tv->type()) ||
        !is_float(to->type()) || (tm != nullptr && !is_float(tm->type()))) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' has a non float port tensor\n", name_.c_str());
        mark_fault();
        return false;
    }
    if (tk->type() != tv->type()) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' k and v dtypes differ (%d / %d)\n", name_.c_str(),
                       (int) tk->type(), (int) tv->type());
        mark_fault();
        return false;
    }
    const bool q_f16 = tq->type() == TensorDataType::F16;
    const bool out_f16 = to->type() == TensorDataType::F16;
    const bool k_f16 = tk->type() == TensorDataType::F16;
    const bool mask_f32 = tm == nullptr || tm->type() == TensorDataType::F32;

    // Per port geometry: the bound tensor is the geometry; the KV window comes
    // from the mask rows (mask index j is cache row j), no run offset is applied.
    auto extent_shape = [&](size_t port, ITensor * tensor, std::vector<int32_t> * shape) {
        *shape = tensor->shape();
        if (port < extents.ports.size() && !extents.ports[port].shape.empty()) {
            *shape = extents.ports[port].shape;
        }
    };
    std::vector<int32_t> q_shape, k_shape, v_shape, o_shape, m_shape;
    extent_shape(kPortQ, tq, &q_shape);
    extent_shape(kPortK, tk, &k_shape);
    extent_shape(kPortV, tv, &v_shape);
    extent_shape(kPortOut, to, &o_shape);
    if (tm != nullptr) {
        extent_shape(kPortMask, tm, &m_shape);
    }

    int32_t q_axes[3] = { 0, 0, 0 };
    int32_t k_axes[3] = { 0, 0, 0 };
    int32_t v_axes[3] = { 0, 0, 0 };
    int32_t o_axes[2] = { 0, 0 };
    int32_t m_axes[2] = { 0, 0 };
    const bool cache_layout = cfg_.kv_layout == 1;
    // Layout 0: k/v are [d, n_kv, n_head_kv]; layout 1: 2D [n_embd_k_gqa, n_kv]
    // cache rows, or 3D token-major [d, n_head_kv, n_kv] (the encoder plan).
    const bool kv3 = cache_layout && k_shape.size() >= 3 && v_shape.size() >= 3;
    const size_t k_rank = kv3 ? 3 : (cache_layout ? 2 : 3);
    if (!read_axes(q_shape, 3, q_axes) || !read_axes(k_shape, k_rank, k_axes) ||
        !read_axes(v_shape, k_rank, v_axes) || !read_axes(o_shape, 2, o_axes)) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' run has a port rank that is not q 3D and "
                       "out 2D\n", name_.c_str());
        mark_fault();
        return false;
    }
    if (tm != nullptr && !read_axes(m_shape, 2, m_axes)) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' run mask is not 2D [n_kv, n_q]\n",
                       name_.c_str());
        mark_fault();
        return false;
    }

    const int32_t n_head = cfg_.n_head;
    const int32_t d_head = cfg_.d_head;
    // Layout 0 q is [d, n_q, n_head]; layout 1 is token major [d, n_head, n_q].
    const int32_t q_heads = cfg_.q_layout == 1 ? q_axes[1] : q_axes[2];
    int32_t n_q = cfg_.q_layout == 1 ? q_axes[2] : q_axes[1];
    const int32_t n_kv = kv3 ? k_axes[2] : k_axes[1];
    int32_t n_head_kv = 0;
    size_t kv_row_stride = 0;
    size_t kv_head_stride = 0;
    size_t k_region_bytes = 0;
    size_t v_region_bytes = 0;
    if (cache_layout && kv3) {
        n_head_kv = cfg_.n_head_kv > 0 ? cfg_.n_head_kv : k_axes[1];
        if (n_kv <= 0 || n_head_kv <= 0 || k_axes[0] != d_head ||
            k_axes[1] != n_head_kv || v_axes[0] != d_head ||
            v_axes[1] != n_head_kv || v_axes[2] != n_kv) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' token-major k/v are [%d,%d,%d]/[%d,%d,%d], "
                           "expected [d_head=%d,n_head_kv=%d,n_kv>0]\n", name_.c_str(),
                           (int) k_axes[0], (int) k_axes[1], (int) k_axes[2],
                           (int) v_axes[0], (int) v_axes[1], (int) v_axes[2],
                           (int) d_head, (int) n_head_kv);
            mark_fault();
            return false;
        }
        const size_t packed_row = (size_t) n_head_kv * (size_t) d_head * sizeof(uint16_t);
        kv_row_stride = k_f16 && cfg_.kv_row_bytes > 0 ? (size_t) cfg_.kv_row_bytes
                                                       : packed_row;
        kv_head_stride = (size_t) d_head * sizeof(uint16_t);
        if (k_f16 && kv_row_stride < packed_row) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' cache row stride %zu is smaller than the "
                           "n_embd_k_gqa row\n", name_.c_str(), kv_row_stride);
            mark_fault();
            return false;
        }
        k_region_bytes = (size_t) n_kv * kv_row_stride;
        v_region_bytes = k_region_bytes;
    } else if (cache_layout) {
        if (cfg_.n_head_kv > 0) {
            n_head_kv = cfg_.n_head_kv;
        } else if (d_head > 0 && k_axes[0] > 0 && k_axes[0] % d_head == 0) {
            n_head_kv = k_axes[0] / d_head;
        }
        if (n_kv <= 0 || n_head_kv <= 0 || k_axes[0] != n_head_kv * d_head ||
            v_axes[0] != k_axes[0] || v_axes[1] != n_kv) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' cache k/v are [%d,%d]/[%d,%d], expected "
                           "[n_embd_k_gqa=%d,n_kv>0] for both\n", name_.c_str(),
                           (int) k_axes[0], (int) k_axes[1], (int) v_axes[0], (int) v_axes[1],
                           (int) (n_head_kv * d_head));
            mark_fault();
            return false;
        }
        const size_t packed_row = (size_t) n_head_kv * (size_t) d_head * sizeof(uint16_t);
        // F16 reads the cache in place; F32 is converted to a packed f16 scratch.
        kv_row_stride = k_f16 && cfg_.kv_row_bytes > 0 ? (size_t) cfg_.kv_row_bytes
                                                       : packed_row;
        kv_head_stride = (size_t) d_head * sizeof(uint16_t);
        if (k_f16 && kv_row_stride < packed_row) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' cache row stride %zu is smaller than the "
                           "n_embd_k_gqa row\n", name_.c_str(), kv_row_stride);
            mark_fault();
            return false;
        }
        const size_t elem = tensor_element_size(tk->type());
        const size_t row_read = k_f16 ? kv_row_stride : (size_t) k_axes[0] * elem;
        k_region_bytes = (size_t) n_kv * row_read;
        v_region_bytes = k_region_bytes;
    } else {
        n_head_kv = cfg_.n_head_kv > 0 ? cfg_.n_head_kv : k_axes[2];
        if (k_axes[0] != d_head || k_axes[2] != n_head_kv || n_kv <= 0 ||
            v_axes[0] != d_head || v_axes[1] != n_kv || v_axes[2] != n_head_kv) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' k/v are [%d,%d,%d]/[%d,%d,%d], expected "
                           "[d_head=%d,n_kv>0,n_head_kv=%d] for both\n",
                           name_.c_str(), (int) k_axes[0], (int) k_axes[1], (int) k_axes[2],
                           (int) v_axes[0], (int) v_axes[1], (int) v_axes[2], (int) d_head,
                           (int) n_head_kv);
            mark_fault();
            return false;
        }
        kv_row_stride = (size_t) d_head * sizeof(uint16_t);
        kv_head_stride = (size_t) n_kv * kv_row_stride;
        k_region_bytes = (size_t) n_kv * (size_t) n_head_kv * (size_t) d_head *
                         tensor_element_size(tk->type());
        v_region_bytes = k_region_bytes;
    }

    if (extents.clip_to_batch && extents.batch > 0) {
        if (extents.batch > n_q) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' ubatch %d exceeds q token extent %d\n",
                           name_.c_str(), (int) extents.batch, (int) n_q);
            mark_fault();
            return false;
        }
        n_q = extents.batch;
    }
    if (q_axes[0] != d_head || q_heads != n_head || n_q <= 0) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' q is [%d,%d,%d] (q_layout %d), expected "
                       "[d_head=%d, n_head=%d, n_q>0]\n", name_.c_str(), (int) q_axes[0],
                       (int) q_axes[1], (int) q_axes[2], (int) cfg_.q_layout, (int) d_head,
                       (int) n_head);
        mark_fault();
        return false;
    }
    if (n_head_kv <= 0 || n_head % n_head_kv != 0) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' has n_head %d / n_head_kv %d, n_head_kv must "
                       "divide n_head\n", name_.c_str(), (int) n_head, (int) n_head_kv);
        mark_fault();
        return false;
    }
    if (cfg_.max_n_kv > 0 && n_kv > cfg_.max_n_kv) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' run has n_kv %d, the cfg bounds the window at "
                       "%d\n", name_.c_str(), (int) n_kv, (int) cfg_.max_n_kv);
        mark_fault();
        return false;
    }
    if (o_axes[0] != n_head * d_head || o_axes[1] < n_q) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' out is [%d,%d], expected [%d,>=%d]\n",
                       name_.c_str(), (int) o_axes[0], (int) o_axes[1],
                       (int) (n_head * d_head), (int) n_q);
        mark_fault();
        return false;
    }
    const int32_t mask_rows = tm != nullptr ? m_axes[1] : 0;
    if (tm != nullptr) {
        if (m_axes[0] != n_kv || (mask_rows != 1 && mask_rows < n_q)) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' mask is [%d,%d], expected [n_kv=%d,1 or "
                           ">=n_q=%d]\n", name_.c_str(), (int) m_axes[0], (int) m_axes[1],
                           (int) n_kv, (int) n_q);
            mark_fault();
            return false;
        }
    }

    const size_t q_esz = q_f16 ? sizeof(uint16_t) : sizeof(float);
    size_t q_row_stride = 0;
    size_t q_head_stride = 0;
    if (cfg_.q_layout == 1) {
        // Token major [d, n_head, n_q]: heads inside a token, tokens outermost.
        q_head_stride = (size_t) d_head * q_esz;
        q_row_stride = (size_t) n_head * q_head_stride;
    } else {
        // [d, n_q, n_head]: head_dim fastest, then query token, then head.
        q_row_stride = (size_t) d_head * q_esz;
        q_head_stride = (size_t) n_q * q_row_stride;
    }
    const size_t mask_row_stride = mask_rows > 1 ? (size_t) n_kv * sizeof(float) : 0;

    const size_t q_need = (size_t) n_q * (size_t) n_head * (size_t) d_head * q_esz;
    const size_t out_esz = out_f16 ? sizeof(uint16_t) : sizeof(float);
    const size_t o_need = (size_t) n_q * (size_t) n_head * (size_t) d_head * out_esz;
    const size_t mask_esz = tm != nullptr ? tensor_element_size(tm->type()) : 0;
    const size_t m_need = (size_t) (mask_rows > 0 ? mask_rows : 1) * (size_t) n_kv * mask_esz;
    if (tq->bytes() < q_need || tk->bytes() < k_region_bytes || tv->bytes() < v_region_bytes ||
        to->bytes() < o_need || (tm != nullptr && tm->bytes() < m_need)) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' run region too small for its shape "
                       "(q %zu/%zu k %zu/%zu v %zu/%zu mask %zu/%zu out %zu/%zu)\n",
                       name_.c_str(), tq->bytes(), q_need, tk->bytes(), k_region_bytes,
                       tv->bytes(), v_region_bytes, tm ? tm->bytes() : (size_t) 0,
                       tm ? m_need : (size_t) 0, to->bytes(), o_need);
        mark_fault();
        return false;
    }

    // Fence every region for the duration of the call, then release all of them.
    struct Fences {
        std::vector<ITensor *> held;
        ~Fences() {
            for (ITensor * t : held) {
                t->end_readwrite();
            }
        }
        const uint8_t * read(ITensor * t, uint64_t gen) {
            const void * p = t->begin_read(gen);
            held.push_back(t);
            return (const uint8_t *) p;
        }
        uint8_t * write(ITensor * t, uint64_t gen) {
            void * p = t->begin_write(gen);
            held.push_back(t);
            return (uint8_t *) p;
        }
    } fences;

    const uint8_t * q_base = fences.read(tq, extents.gen);
    const uint8_t * k_base = fences.read(tk, extents.gen);
    const uint8_t * v_base = fences.read(tv, extents.gen);
    const uint8_t * m_base = tm != nullptr ? fences.read(tm, extents.gen) : nullptr;
    uint8_t * o_base = fences.write(to, extents.gen);
    if (q_base == nullptr || k_base == nullptr || v_base == nullptr || o_base == nullptr ||
        (tm != nullptr && m_base == nullptr)) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' cannot access a binding region\n",
                       name_.c_str());
        mark_fault();
        return false;
    }

    // f32 K/V: convert to a packed f16 scratch the core reads.
    std::vector<adla_attn_f16> k_scratch, v_scratch;
    const uint8_t * k_ptr = k_base;
    const uint8_t * v_ptr = v_base;
    if (!k_f16) {
        const size_t elems = (size_t) n_kv * (size_t) n_head_kv * (size_t) d_head;
        k_scratch.resize(elems);
        v_scratch.resize(elems);
        if (adla_convert(ADLA_DT_F32, ADLA_DT_F16, k_base, k_scratch.data(), elems) != 0 ||
            adla_convert(ADLA_DT_F32, ADLA_DT_F16, v_base, v_scratch.data(), elems) != 0) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' f32 k/v conversion failed\n", name_.c_str());
            mark_fault();
            return false;
        }
        k_ptr = (const uint8_t *) k_scratch.data();
        v_ptr = (const uint8_t *) v_scratch.data();
    }

    // f16 mask: the scan and the core work on f32.
    std::vector<float> mask_scratch;
    const float * mask = nullptr;
    if (tm != nullptr) {
        if (mask_f32) {
            mask = (const float *) m_base;
        } else {
            const size_t elems = (size_t) (mask_rows > 0 ? mask_rows : 1) * (size_t) n_kv;
            mask_scratch.resize(elems);
            if (adla_convert(ADLA_DT_F16, ADLA_DT_F32, m_base, mask_scratch.data(), elems) != 0) {
                ADLA_LOG_ERROR("ADLA-graph: node '%s' f16 mask conversion failed\n",
                               name_.c_str());
                mark_fault();
                return false;
            }
            mask = mask_scratch.data();
        }
    }

    // The KV window comes from the mask: mask index j is cache row j and the
    // visible entries must form one contiguous interval [first, first+count).
    // Without a mask the whole region is visible from row 0.
    int32_t n_kv_valid = n_kv;
    int32_t first_row = 0;
    const int32_t * n_q_valid = nullptr;
    const int32_t * q_first = nullptr;
    std::vector<uint8_t> mask_nonzero;
    if (tm != nullptr) {
        mask_nonzero.assign((size_t) n_q, 0);
        if (mask_rows == 1) {
            int32_t f = 0, cnt = 0;
            bool nz = false;
            if (!mask_window(mask, n_kv, &f, &cnt, &nz) || cnt <= 0) {
                ADLA_LOG_ERROR("ADLA-graph: node '%s' mask row 0 is not one contiguous visible "
                               "window\n", name_.c_str());
                mark_fault();
                return false;
            }
            first_row = f;
            n_kv_valid = cnt;
            for (int32_t t = 0; t < n_q; t++) {
                mask_nonzero[(size_t) t] = nz ? 1 : 0;
            }
        } else {
            n_q_valid_.assign((size_t) n_q, 0);
            q_first_.assign((size_t) n_q, 0);
            for (int32_t t = 0; t < n_q; t++) {
                int32_t f = 0, cnt = 0;
                bool nz = false;
                if (!mask_window(mask + (size_t) t * (size_t) n_kv, n_kv, &f, &cnt, &nz) ||
                    cnt <= 0) {
                    ADLA_LOG_ERROR("ADLA-graph: node '%s' mask row %d is not one contiguous "
                                   "visible window\n", name_.c_str(), (int) t);
                    mark_fault();
                    return false;
                }
                q_first_[(size_t) t] = f;
                n_q_valid_[(size_t) t] = cnt;
                mask_nonzero[(size_t) t] = nz ? 1 : 0;
            }
            n_q_valid = n_q_valid_.data();
            q_first = q_first_.data();
            n_kv_valid = n_kv;  // per-row counts replace this in the loop
            first_row = q_first[0];
        }
    }

    adla_attn_cfg c;
    std::memset(&c, 0, sizeof(c));
    c.n_head = n_head;
    c.n_head_kv = n_head_kv;
    c.d_head = d_head;
    c.n_kv = n_kv;
    c.n_kv_valid = n_q_valid != nullptr ? n_q_valid[0] : n_kv_valid;
    c.kv_row_stride = kv_row_stride;
    c.kv_head_stride = kv_head_stride;
    c.q_head_stride = q_head_stride;
    c.scale = cfg_.scale;
    c.q_f16 = q_f16 ? 1 : 0;
    c.threads = 0;
    c.n_q = n_q;
    c.q_row_stride = q_row_stride;
    c.mask_row_stride = mask_row_stride;
    c.n_q_valid = nullptr;
    if (!adla_attn_cfg_ok(&c)) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' geometry refused by the attention core "
                       "(n_q=%d n_kv=%d valid=%d d=%d heads=%d/%d)\n", name_.c_str(),
                       (int) n_q, (int) n_kv, (int) c.n_kv_valid, (int) d_head, (int) n_head,
                       (int) n_head_kv);
        mark_fault();
        return false;
    }

    // Uniform-window prefill (all rows start at cache row 0) can use the
    // arbitrary-Q engines; SWA rows with different first cache rows keep the
    // per-row path, which walks only the visible interval. Masked K never
    // enters the dot product either way.
    bool uniform_zero = first_row == 0;
    if (q_first != nullptr) {
        for (int32_t t = 0; t < n_q; t++) {
            if (q_first[(size_t) t] != 0) {
                uniform_zero = false;
                break;
            }
        }
    }
    const int32_t multi_n = uniform_zero ? n_q : 0;
    bool multi_mask_nonzero = false;
    for (int32_t t = 0; t < multi_n; t++) {
        if (!mask_nonzero.empty() && mask_nonzero[(size_t) t]) {
            multi_mask_nonzero = true;
            break;
        }
    }
    const float * multi_mask =
        (mask != nullptr && multi_mask_nonzero) ? mask : nullptr;
    bool did_multi = false;
    int32_t per_row_start = 0;
    AttnWorkerPool &pool = AttnWorkerPool::instance();
    const bool pool_ok = pool_held_ && pool.active();
    const int pool_workers = pool_ok ? pool.worker_count() : 0;
    std::atomic<int> task_err{0};
    adla_attn_f16 *pool_out16 = out_f16 ? (adla_attn_f16 *) o_base : nullptr;
    float *pool_out32 = out_f16 ? nullptr : (float *) o_base;

    // Prefill: one task per (kv head, query block), split between A78 and A55
    // by cfg_.big_share. The persistent pool already pinned its workers.
    if (pool_ok && multi_n > 1 && n_q_valid != nullptr) {
        const int qblk = adla_attn_fa_qblock_tokens(n_head, n_head_kv);
        int32_t max_valid = 0;
        for (int32_t t = 0; t < multi_n; t++) {
            if (n_q_valid[(size_t) t] > max_valid) max_valid = n_q_valid[(size_t) t];
        }
        if (qblk > 0) {
            adla_attn_cfg tc = c;
            tc.n_q = multi_n;
            tc.n_kv_valid = max_valid;
            tc.n_q_valid = n_q_valid;
            std::vector<AttnWorkerTask> tasks;
            tasks.reserve((size_t) n_head_kv * (size_t) ((multi_n + qblk - 1) / qblk));
            for (int hk = 0; hk < n_head_kv; hk++) {
                for (int32_t t0 = 0; t0 < multi_n; t0 += qblk) {
                    const int32_t ntok = (multi_n - t0 < qblk) ? (multi_n - t0) : qblk;
                    double cost = 0.0;
                    for (int32_t tt = 0; tt < ntok; tt++) cost += n_q_valid[(size_t) (t0 + tt)];
                    tasks.push_back(AttnWorkerTask{
                        [tc, hk, t0, ntok, q_base, k_ptr, v_ptr, multi_mask, n_q_valid,
                         pool_out16, pool_out32, &task_err](int wid) {
                            (void) wid;
                            int rc = adla_attn_fa_task(&tc, hk, (int) t0, (int) ntok, q_base,
                                                       k_ptr, v_ptr, multi_mask, n_q_valid,
                                                       pool_out16, pool_out32);
                            if (rc != 0) task_err.store(rc);
                        },
                        cost,
                    });
                }
            }
            if (!tasks.empty()) {
                did_multi = pool.run(tasks, (double) cfg_.big_share, false);
                if (did_multi) per_row_start = n_q;
            }
        }
    }

    if (!did_multi && multi_n > 1 && n_q_valid != nullptr) {
        int32_t max_valid = 0;
        for (int32_t t = 0; t < multi_n; t++) {
            if (n_q_valid[(size_t) t] > max_valid) max_valid = n_q_valid[(size_t) t];
        }
        adla_attn_cfg multi = c;
        multi.n_q = multi_n;
        multi.n_kv_valid = max_valid;
        multi.n_q_valid = n_q_valid;
        int rc = 0;
        if (out_f16) {
            decode_out32_.assign((size_t) multi_n * (size_t) n_head * (size_t) d_head, 0.0f);
            rc = adla_attn_forward(&multi, q_base, k_ptr, v_ptr, multi_mask,
                                   (adla_attn_f16 *) o_base, decode_out32_.data());
        } else {
            // The portable/host path always stores an f16 row; keep a scratch
            // destination even when the real output is f32.
            decode_out16_.assign((size_t) multi_n * (size_t) n_head * (size_t) d_head, 0);
            rc = adla_attn_forward(&multi, q_base, k_ptr, v_ptr, multi_mask,
                                   decode_out16_.data(), (float *) o_base);
        }
        did_multi = rc == 0;
        if (did_multi) per_row_start = n_q;
    }

    // Q=1 decode: all big cores, one task per KV head (its full GQA group).
    if (!did_multi && pool_ok && n_q == 1 && n_head_kv > 0) {
        const float * single_mask =
            (mask != nullptr && !mask_nonzero.empty() && mask_nonzero[0]) ? mask : nullptr;
        int32_t first = first_row;
        int32_t cnt = n_kv_valid;
        if (n_q_valid != nullptr) {
            first = q_first[0];
            cnt = n_q_valid[0];
        }
        if (cnt > 0) {
            const int32_t G = n_head / n_head_kv;
            adla_attn_cfg tc = c;
            tc.n_q = 1;
            tc.n_kv_valid = cnt;
            tc.n_q_valid = nullptr;
            decode_vbuf_.resize((size_t) pool_workers);
            const int nbig = pool.big_worker_count();
            const int chunks = nbig > 0 ? (n_head_kv < nbig ? n_head_kv : nbig) : 0;
            std::vector<AttnWorkerTask> tasks;
            tasks.reserve((size_t) (chunks > 0 ? chunks : 0));
            for (int ci = 0; ci < chunks; ci++) {
                const int hk0 = (int) ((int64_t) n_head_kv * ci / chunks);
                const int hk1 = (int) ((int64_t) n_head_kv * (ci + 1) / chunks);
                if (hk1 <= hk0) continue;
                tasks.push_back(AttnWorkerTask{
                    [this, tc, hk0, hk1, G, first, cnt, q_base, k_ptr, v_ptr, single_mask,
                     pool_out16, pool_out32, &task_err](int wid) {
                        if (wid < 0 || (size_t) wid >= decode_vbuf_.size()) {
                            task_err.store(-1);
                            return;
                        }
                        std::vector<adla_attn_f16> &vb = decode_vbuf_[(size_t) wid];
                        vb.resize((size_t) cnt * (size_t) tc.d_head);
                        for (int hk = hk0; hk < hk1; hk++) {
                            int rc = adla_attn_decode_group(
                                &tc, hk, G, q_base, k_ptr, v_ptr, single_mask, (int) first,
                                (int) cnt, pool_out16, pool_out32, vb.data());
                            if (rc != 0) {
                                task_err.store(rc);
                                break;
                            }
                        }
                    },
                    (double) cnt * (double) G * (double) (hk1 - hk0),
                });
            }
            if (!tasks.empty()) {
                did_multi = pool.run(tasks, 1.0, true);
                if (did_multi) per_row_start = n_q;
            }
        }
    }
    if (task_err.load() != 0) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' pooled attention task failed (rc=%d)\n",
                       name_.c_str(), task_err.load());
        mark_fault();
        return false;
    }

    uint8_t * out_ptr = o_base;
    decode_out16_.resize((size_t) n_head * (size_t) d_head);
    for (int32_t t = per_row_start; t < n_q; t++) {
        adla_attn_cfg row = c;
        row.n_q = 1;
        const int32_t f = q_first != nullptr ? q_first[(size_t) t] : first_row;
        const int32_t cnt = n_q_valid != nullptr ? n_q_valid[(size_t) t] : n_kv_valid;
        row.n_kv = cnt;
        row.n_kv_valid = cnt;
        row.mask_row_stride = 0;
        row.q_row_stride = q_row_stride;
        // The visible interval is contiguous and the window is already cut to
        // it; an all-zero window needs no per-score mask add.
        const bool row_mask_nonzero =
            mask != nullptr && !mask_nonzero.empty() && mask_nonzero[(size_t) t] != 0;
        const float * row_mask =
            row_mask_nonzero
                ? mask + (mask_rows > 1 ? (size_t) t * (size_t) n_kv : (size_t) 0) +
                      (size_t) f
                : nullptr;
        const uint8_t * row_k = k_ptr + (size_t) f * kv_row_stride;
        const uint8_t * row_v = v_ptr + (size_t) f * kv_row_stride;
        int rc = 0;
        if (out_f16) {
            adla_attn_f16 * row_out =
                (adla_attn_f16 *) (out_ptr + (size_t) t * (size_t) n_head * (size_t) d_head *
                                                sizeof(uint16_t));
            rc = adla_attn_forward(&row, q_base + (size_t) t * q_row_stride, row_k, row_v,
                                   row_mask, row_out, nullptr);
        } else {
            float * row_out = (float *) (out_ptr + (size_t) t * (size_t) n_head * (size_t) d_head *
                                                  sizeof(float));
            rc = adla_attn_forward(&row, q_base + (size_t) t * q_row_stride, row_k, row_v,
                                   row_mask, decode_out16_.data(), row_out);
        }
        if (rc != 0) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' attention core failed on query row %d (rc=%d)\n",
                           name_.c_str(), (int) t, rc);
            mark_fault();
            return false;
        }
    }

    return true;
}

void AttnCoreNode::ExportStateTensors(std::vector<ITensor *> & out) {
    // No state: every value the node writes is the output of the run.
    (void) out;
}

void AttnCoreNode::Reset() {
    if (pool_held_) {
        AttnWorkerPool::instance().release();
        pool_held_ = false;
    }
    release_bindings();
    // The port table came from the cfg: with the cfg gone it goes too.
    ports_.clear();
    cfg_ = AttnCfg();
    cfg_ready_ = false;
    n_q_valid_.clear();
    q_first_.clear();
    decode_out16_.clear();
    decode_out32_.clear();
    decode_vbuf_.clear();
    batch_ = 0;
    state_ = NodeState::Created;
}

}  // namespace ggml_adla::graph
