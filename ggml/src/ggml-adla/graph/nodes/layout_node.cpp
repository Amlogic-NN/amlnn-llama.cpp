// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

// NEON layout node: copy, dtype conversion and 2-D transpose (see layout_node.h).

#include "layout_node.h"

#include "convert.h"
#include "ggml-adla-log.h"

#include "layout_node_generated.h"

#include <climits>
#include <cmath>
#include <cstring>

#if defined(__aarch64__) || defined(__ARM_NEON)
#  include <arm_neon.h>
#  define ADLA_LAYOUT_NEON 1
#else
#  define ADLA_LAYOUT_NEON 0
#endif

namespace ggml_adla::graph {

namespace {

constexpr size_t kPortSrc = 0;
constexpr size_t kPortDst = 1;

int conversion_score(TensorDataType from, TensorDataType to) {
    if (from == to) {
        return 100;
    }
    if ((from == TensorDataType::F16 && to == TensorDataType::F32) ||
        (from == TensorDataType::F32 && to == TensorDataType::F16)) {
        return 50;
    }
    return 0;
}

bool is_float_type(TensorDataType t) {
    return t == TensorDataType::F16 || t == TensorDataType::F32;
}

// Transpose dst[col * rows + row] = src[row * cols + col].
// F16 transpose moves 16-bit lanes only; no value ever becomes F32.
void transpose_f16_scalar(const uint16_t * src, uint16_t * dst, size_t rows, size_t cols) {
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
}

void transpose_f16(const uint16_t * src, uint16_t * dst, size_t rows, size_t cols) {
#if ADLA_LAYOUT_NEON
    size_t r = 0;
    for (; r + 4 <= rows; r += 4) {
        size_t c = 0;
        for (; c + 4 <= cols; c += 4) {
            const uint16x4_t r0 = vld1_u16(src + (r + 0) * cols + c);
            const uint16x4_t r1 = vld1_u16(src + (r + 1) * cols + c);
            const uint16x4_t r2 = vld1_u16(src + (r + 2) * cols + c);
            const uint16x4_t r3 = vld1_u16(src + (r + 3) * cols + c);
            const uint16x4_t t0 = vtrn1_u16(r0, r1);
            const uint16x4_t t1 = vtrn2_u16(r0, r1);
            const uint16x4_t t2 = vtrn1_u16(r2, r3);
            const uint16x4_t t3 = vtrn2_u16(r2, r3);
            const uint32x2_t u0 = vreinterpret_u32_u16(t0);
            const uint32x2_t u2 = vreinterpret_u32_u16(t2);
            const uint32x2_t u1 = vreinterpret_u32_u16(t1);
            const uint32x2_t u3 = vreinterpret_u32_u16(t3);
            const uint32x2_t c0 = vtrn1_u32(u0, u2);
            const uint32x2_t c2 = vtrn2_u32(u0, u2);
            const uint32x2_t c1 = vtrn1_u32(u1, u3);
            const uint32x2_t c3 = vtrn2_u32(u1, u3);
            vst1_u16(dst + (c + 0) * rows + r, vreinterpret_u16_u32(c0));
            vst1_u16(dst + (c + 1) * rows + r, vreinterpret_u16_u32(c1));
            vst1_u16(dst + (c + 2) * rows + r, vreinterpret_u16_u32(c2));
            vst1_u16(dst + (c + 3) * rows + r, vreinterpret_u16_u32(c3));
        }
        for (; c < cols; c++) {
            for (size_t rr = 0; rr < 4; rr++) {
                dst[c * rows + r + rr] = src[(r + rr) * cols + c];
            }
        }
    }
    for (; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
#else
    transpose_f16_scalar(src, dst, rows, cols);
#endif
}

void transpose_f32_scalar(const float * src, float * dst, size_t rows, size_t cols) {
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
}

void transpose_f32(const float * src, float * dst, size_t rows, size_t cols) {
#if ADLA_LAYOUT_NEON
    size_t r = 0;
    for (; r + 4 <= rows; r += 4) {
        size_t c = 0;
        for (; c + 4 <= cols; c += 4) {
            const float * s0 = src + (r + 0) * cols + c;
            const float * s1 = src + (r + 1) * cols + c;
            const float * s2 = src + (r + 2) * cols + c;
            const float * s3 = src + (r + 3) * cols + c;
            const float32x4_t r0 = vld1q_f32(s0);
            const float32x4_t r1 = vld1q_f32(s1);
            const float32x4_t r2 = vld1q_f32(s2);
            const float32x4_t r3 = vld1q_f32(s3);
            const float32x4_t t0 = vtrn1q_f32(r0, r1);
            const float32x4_t t1 = vtrn2q_f32(r0, r1);
            const float32x4_t t2 = vtrn1q_f32(r2, r3);
            const float32x4_t t3 = vtrn2q_f32(r2, r3);
            const float32x4_t c0 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
            const float32x4_t c2 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
            const float32x4_t c1 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
            const float32x4_t c3 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
            vst1q_f32(dst + (c + 0) * rows + r, c0);
            vst1q_f32(dst + (c + 1) * rows + r, c1);
            vst1q_f32(dst + (c + 2) * rows + r, c2);
            vst1q_f32(dst + (c + 3) * rows + r, c3);
        }
        for (; c < cols; c++) {
            for (size_t rr = 0; rr < 4; rr++) {
                dst[c * rows + r + rr] = src[(r + rr) * cols + c];
            }
        }
    }
    for (; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
#else
    transpose_f32_scalar(src, dst, rows, cols);
#endif
}

bool transpose_tensor(ITensor * src, ITensor * dst, const std::vector<int32_t> & sshape,
                      const std::vector<int32_t> & dshape, uint64_t gen) {
    if (sshape.size() != 2 || dshape.size() != 2) {
        ADLA_LOG_ERROR("ADLA-layout: transpose needs 2-D tensors, got %zu and %zu dims\n",
                       sshape.size(), dshape.size());
        return false;
    }
    const size_t rows = (size_t) sshape[1];
    const size_t cols = (size_t) sshape[0];
    if (rows == 0 || cols == 0 || (size_t) dshape[0] != rows || (size_t) dshape[1] != cols) {
        ADLA_LOG_ERROR("ADLA-layout: transpose geometry [%d,%d] -> [%d,%d]\n", (int) sshape[0],
                       (int) sshape[1], (int) dshape[0], (int) dshape[1]);
        return false;
    }
    const TensorDataType st = src->type();
    const TensorDataType dt = dst->type();
    if (!is_float_type(st) || !is_float_type(dt)) {
        ADLA_LOG_ERROR("ADLA-layout: transpose supports F16/F32 only, got %d -> %d\n", (int) st,
                       (int) dt);
        return false;
    }
    const void * sp = src->begin_read(gen);
    if (!sp) {
        return false;
    }
    // F16 -> F16 stays in 16-bit lanes: no F32 staging and no value conversion.
    if (st == TensorDataType::F16 && dt == TensorDataType::F16) {
        uint16_t * dp = (uint16_t *) dst->begin_write(gen);
        bool ok = dp != nullptr;
        if (dp) {
            transpose_f16((const uint16_t *) sp, dp, rows, cols);
            dst->end_readwrite();
        }
        src->end_readwrite();
        return ok;
    }
    const size_t elems = rows * cols;
    bool ok = true;
    std::vector<float> f32_in;
    std::vector<float> f32_out;
    if (st == TensorDataType::F16) {
        f32_in.resize(elems);
        if (adla_convert(ADLA_DT_F16, ADLA_DT_F32, sp, f32_in.data(), elems) != 0) {
            ok = false;
        }
        sp = f32_in.data();
    }
    if (ok) {
        if (dt == TensorDataType::F32) {
            float * dp = (float *) dst->begin_write(gen);
            if (!dp) {
                ok = false;
            } else {
                transpose_f32((const float *) sp, dp, rows, cols);
                dst->end_readwrite();
            }
        } else {
            f32_out.resize(elems);
            transpose_f32((const float *) sp, f32_out.data(), rows, cols);
            void * dp = dst->begin_write(gen);
            if (!dp) {
                ok = false;
            } else {
                ok = adla_convert(ADLA_DT_F32, ADLA_DT_F16, f32_out.data(), dp, elems) == 0;
                dst->end_readwrite();
            }
        }
    }
    src->end_readwrite();
    return ok;
}

// Compact transpose for the FA mask: the source is query-major [C, Nmax] and
// only the first `rows` queries are written to a compact KV-major [C, rows]
// destination at the start of the [Nmax, C] tensor.
bool transpose_compact_tensor(ITensor * src, ITensor * dst, size_t rows, size_t cols,
                              uint64_t gen) {
    if (!src || !dst || rows == 0 || cols == 0 ||
        (src->type() != TensorDataType::F32 && src->type() != TensorDataType::F16) ||
        (dst->type() != TensorDataType::F32 && dst->type() != TensorDataType::F16)) {
        return false;
    }
    const void * sp = src->begin_read(gen);
    if (!sp) {
        return false;
    }
    const size_t elems = rows * cols;
    std::vector<float> f32_in, f32_out(elems);
    const float * src32 = nullptr;
    if (src->type() == TensorDataType::F32) {
        src32 = (const float *) sp;
    } else {
        f32_in.resize(elems);
        if (adla_convert(ADLA_DT_F16, ADLA_DT_F32, sp, f32_in.data(), elems) != 0) {
            src->end_readwrite();
            return false;
        }
        src32 = f32_in.data();
    }
    transpose_f32(src32, f32_out.data(), rows, cols);
    src->end_readwrite();
    void * dp = dst->begin_write(gen);
    if (!dp) {
        return false;
    }
    bool ok = true;
    if (dst->type() == TensorDataType::F32) {
        std::memcpy(dp, f32_out.data(), elems * sizeof(float));
    } else {
        ok = adla_convert(ADLA_DT_F32, ADLA_DT_F16, f32_out.data(), dp, elems) == 0;
    }
    dst->end_readwrite();
    return ok;
}

void transpose_same_type(const void * sp, void * dp, size_t rows, size_t cols,
                         size_t elem_size) {
    const uint8_t * s = (const uint8_t *) sp;
    uint8_t * d = (uint8_t *) dp;
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            std::memcpy(d + (c * rows + r) * elem_size,
                        s + (r * cols + c) * elem_size, elem_size);
        }
    }
}

}  // namespace

std::vector<uint8_t> MakeLayoutCfg(bool transpose) {
    flatbuffers::FlatBufferBuilder fbb;
    ggml_adla::node::layout::LayoutCfgBuilder b(fbb);
    b.add_transpose(transpose);
    fbb.Finish(b.Finish());
    return std::vector<uint8_t>(fbb.GetBufferPointer(), fbb.GetBufferPointer() + fbb.GetSize());
}

LayoutNode::LayoutNode(std::string name) : name_(std::move(name)) {}

LayoutNode::~LayoutNode() = default;

bool LayoutNode::Init(const NodeCfg & cfg) {
    if (state_ != NodeState::Created && state_ != NodeState::Fault) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' Init in state %s\n", name_.c_str(),
                       node_state_name(state_));
        return false;
    }
    transpose_ = false;
    if (cfg.blob != nullptr && cfg.size > 0) {
        flatbuffers::Verifier verifier((const uint8_t *) cfg.blob, cfg.size);
        if (!ggml_adla::node::layout::VerifyLayoutCfgBuffer(verifier)) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' bad LayoutCfg\n", name_.c_str());
            return false;
        }
        const auto * lc = ggml_adla::node::layout::GetLayoutCfg(cfg.blob);
        transpose_ = lc->transpose();
    }
    ports_.clear();
    PortDesc p;
    p.name = "src";
    p.dir = PortDirection::Input;
    p.role = TensorRole::Input;
    p.type = TensorDataType::F32;
    p.attrs = PortAttr::Required;
    ports_.push_back(std::move(p));
    p.name = "dst";
    p.dir = PortDirection::Output;
    p.role = TensorRole::Output;
    p.type = TensorDataType::F32;
    p.attrs = PortAttr::Required;
    ports_.push_back(std::move(p));
    src_binds_.clear();
    dst_binds_.clear();
    return mark_initialized();
}

bool LayoutNode::NegotiateIOTensor(const std::string & tensor_name, TensorNegotiateRequest & req) {
    for (const PortDesc & p : ports_) {
        if (p.name != tensor_name) {
            continue;
        }
        req.access_type = kTensorAccessEvery;
        req.slice_align = 0;
        req.max_buffers = 1;
        for (size_t d = 0; d < (size_t) kTensorDataTypeCount; d++) {
            req.tensor_type[d] = 100;
        }
        return true;
    }
    return false;
}

bool LayoutNode::BindPorts(std::vector<TensorBinding> & bindings) {
    if (state_ != NodeState::Initialized && state_ != NodeState::Bound) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' BindPorts in state %s\n", name_.c_str(),
                       node_state_name(state_));
        return false;
    }
    src_binds_.clear();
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
        Bound bound;
        bound.phase = b.phase;
        bound.batch = b.batch;
        bound.tensor = TensorRef(b.tensor);
        if (idx == kPortSrc) {
            src_binds_.push_back(std::move(bound));
        } else {
            dst_binds_.push_back(std::move(bound));
        }
    }
    if (src_binds_.empty() || dst_binds_.empty()) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' needs src and dst\n", name_.c_str());
        mark_fault();
        return false;
    }
    return mark_bound(1);
}

const LayoutNode::Bound * LayoutNode::choose(const std::vector<Bound> & list, int32_t phase,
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

void LayoutNode::UnbindPorts() {
    src_binds_.clear();
    dst_binds_.clear();
    batch_ = 0;
    if (state_ != NodeState::Fault) {
        state_ = NodeState::Initialized;
    }
}

int LayoutNode::QueryBatch(std::vector<int32_t> & batches) const {
    batches = { -1 };
    return 1;
}

bool LayoutNode::ChangeBatch(int32_t batch) {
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

bool LayoutNode::Run(const RunExtents & extents) {
    if (!begin_run()) {
        return false;
    }
    const int32_t run_batch = extents.batch > 0 ? extents.batch : batch_;
    const Bound * sb = choose(src_binds_, extents.phase, run_batch);
    const Bound * db = choose(dst_binds_, extents.phase, run_batch);
    ITensor * src = sb ? sb->tensor.get() : nullptr;
    ITensor * dst = db ? db->tensor.get() : nullptr;
    if (!src || !dst) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' Run without bound ports\n", name_.c_str());
        mark_fault();
        return false;
    }
    const std::vector<int32_t> & sshape = src->shape();
    const std::vector<int32_t> & dshape = dst->shape();
    const bool float_pair = is_float_type(src->type()) && is_float_type(dst->type());
    const bool compact_transpose =
        transpose_ && float_pair && extents.clip_to_batch && run_batch > 0 &&
        sshape.size() == 2 && dshape.size() == 2 &&
        (size_t) run_batch < (size_t) sshape[1] &&
        (size_t) dshape[0] == (size_t) sshape[1] &&
        (size_t) dshape[1] == (size_t) sshape[0];
    if (transpose_) {
        if (compact_transpose) {
            if (!transpose_compact_tensor(src, dst, (size_t) run_batch, (size_t) sshape[0],
                                          extents.gen)) {
                mark_fault();
                return false;
            }
        } else if (float_pair) {
            if (!transpose_tensor(src, dst, sshape, dshape, extents.gen)) {
                mark_fault();
                return false;
            }
        } else if (src->type() == dst->type() && sshape.size() == 2 && dshape.size() == 2 &&
                   (size_t) dshape[0] == (size_t) sshape[1] &&
                   (size_t) dshape[1] == (size_t) sshape[0]) {
            const size_t rows = (size_t) sshape[1];
            const size_t cols = (size_t) sshape[0];
            const size_t es = tensor_element_size(src->type());
            const void * sp = src->begin_read(extents.gen);
            void * dp = sp ? dst->begin_write(extents.gen) : nullptr;
            if (!sp || !dp) {
                if (sp) src->end_readwrite();
                mark_fault();
                return false;
            }
            transpose_same_type(sp, dp, rows, cols, es);
            dst->end_readwrite();
            src->end_readwrite();
        } else {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' transpose needs F16/F32 or equal shapes, got %d -> %d\n",
                           name_.c_str(), (int) src->type(), (int) dst->type());
            mark_fault();
            return false;
        }
    } else {
        if (sshape != dshape) {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' copy shape mismatch %zud -> %zud\n",
                           name_.c_str(), sshape.size(), dshape.size());
            mark_fault();
            return false;
        }
        const size_t elems = src->elements();
        const void * sp = src->begin_read(extents.gen);
        if (!sp) {
            mark_fault();
            return false;
        }
        bool ok = true;
        if (src->type() == dst->type()) {
            void * dp = dst->begin_write(extents.gen);
            if (!dp) {
                ok = false;
            } else {
                std::memcpy(dp, sp, src->bytes());
                dst->end_readwrite();
            }
        } else if (float_pair) {
            void * dp = dst->begin_write(extents.gen);
            if (!dp) {
                ok = false;
            } else {
                ok = adla_convert((adla_dtype) src->type(), (adla_dtype) dst->type(), sp, dp,
                                  elems) == 0;
                dst->end_readwrite();
            }
        } else {
            ADLA_LOG_ERROR("ADLA-graph: node '%s' only converts F16/F32, got %d -> %d\n",
                           name_.c_str(), (int) src->type(), (int) dst->type());
            ok = false;
        }
        src->end_readwrite();
        if (!ok) {
            mark_fault();
            return false;
        }
    }
    return true;
}

void LayoutNode::ExportStateTensors(std::vector<ITensor *> & out) {
    (void) out;
}

void LayoutNode::Reset() {
    UnbindPorts();
    state_ = NodeState::Created;
}

}  // namespace ggml_adla::graph
