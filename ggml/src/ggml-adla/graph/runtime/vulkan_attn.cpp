// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

/*
 * vulkan_attn.cpp - Vulkan attention-core sink for the ADLA backend.
 *
 * See vulkan_attn.h for the design overview. This file is deliberately
 * self-contained: it only uses the public ggml / ggml-backend APIs so the ADLA
 * backend never links or interacts with the Vulkan loader directly. The
 * libggml-vulkan.so backend is discovered through the process-wide backend
 * registry (GGML_BACKEND_PATH / exe dir) just like any other backend.
 */
#include "vulkan_attn.h"
#include "ggml-adla-log.h"

#include "ggml-backend.h"
#include "ggml-impl.h"
#include "ggml.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// The Vulkan backend is compiled into this library (ggml-adla/CMakeLists.txt)
// and is deliberately not exported through the dynamic-backend protocol. Its
// reg function keeps the usual extern "C" symbol so the dlopened library can
// resolve it internally.
extern "C" ggml_backend_reg_t ggml_backend_vk_reg();

namespace adla_vk {

// ---------------------------------------------------------------------------
// env controls
// ---------------------------------------------------------------------------

static bool env_bool(const char * name, bool def) {
    const char * v = getenv(name);
    if (!v || !v[0]) return def;
    return v[0] == '1' || v[0] == 'y' || v[0] == 'Y' || strcmp(v, "on") == 0;
}

// The attention core is NEON by default: GGML_ADLA_VK_ATTN=1 opts the Vulkan sink
// in (it computes only the AttentionCore, at ~13x/25x the NEON cost). Defaulting
// to Vulkan made an exported VK_ICD_FILENAMES silently trade the attention core
// away, which is what the q3 sink regression recipe used to do.
bool vk_attn_enabled() { return env_bool("GGML_ADLA_VK_ATTN", false); }

// ---------------------------------------------------------------------------
// graph topology helpers
// ---------------------------------------------------------------------------

// ops that alias (or copy) data and are therefore transparent when we walk a
// source chain down to its base leaf tensor.
static bool is_view_like_op(enum ggml_op op) {
    return op == GGML_OP_VIEW      ||
           op == GGML_OP_PERMUTE     ||
           op == GGML_OP_TRANSPOSE   ||
           op == GGML_OP_RESHAPE     ||
           op == GGML_OP_CONT;
}

// The base (leaf) tensor of a view/reshape chain.
static ggml_tensor * chain_base(ggml_tensor * t) {
    while (t && is_view_like_op(t->op) && t->src[0]) t = t->src[0];
    return t;
}

// Collect the op chain from top down to stop (exclusive). top must be a
// view-like chain over stop. Returns false when the chain is not view-only.
static bool collect_chain(ggml_tensor * top, ggml_tensor * stop,
                          std::vector<ggml_tensor *> & ops) {
    ops.clear();
    ggml_tensor * t = top;
    while (t != stop) {
        if (!t || !is_view_like_op(t->op) || !t->src[0]) return false;
        ops.push_back(t);
        t = t->src[0];
    }
    // ops were collected top->leaf; replication applies them bottom-up
    std::reverse(ops.begin(), ops.end());
    return true;
}

// GGML_LOG_* are available via ggml-impl.h included above; every log line
// below carries an "ADLA-vk:" prefix.

// Parse the layer id out of a cache leaf name ("cache_k_l3" -> 3).
static int cache_leaf_layer(const ggml_tensor * t, const char * prefix) {
    if (!t || t->op != GGML_OP_NONE) return -1;
    const size_t plen = strlen(prefix);
    if (strncmp(t->name, prefix, plen) != 0) return -1;
    return atoi(t->name + plen);
}

// BFS over view/reshape-only consumers of leaf looking for a SET_ROWS node
// that writes into the cache (there can be a small chain of reshape/views
// between the leaf and the SET_ROWS dst).
static ggml_tensor * find_cache_set_rows(
        ggml_tensor * leaf,
        const std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> & consumers,
        ggml_tensor ** idxs_out) {
    std::deque<ggml_tensor *> frontier;
    std::unordered_set<const ggml_tensor *> seen;
    frontier.push_back(leaf);
    seen.insert(leaf);
    while (!frontier.empty()) {
        ggml_tensor * f = frontier.front();
        frontier.pop_front();
        auto it = consumers.find(f);
        if (it == consumers.end()) continue;
        for (ggml_tensor * c : it->second) {
            if (c->op == GGML_OP_SET_ROWS) {
                // ggml_set_rows(ctx, dst, values, idxs): idxs live at src[1]
                if (idxs_out) *idxs_out = c->src[1];
                return c;
            }
            if (c->op == GGML_OP_VIEW || c->op == GGML_OP_RESHAPE) {
                if (seen.insert(c).second) frontier.push_back(c);
            }
        }
    }
    return nullptr;
}

// Does t's dependency DAG reach target (bounded BFS)? Used to pair the
// attn_output.weight MUL_MAT with its kqv source.
static bool dag_reaches(ggml_tensor * t, const ggml_tensor * target) {
    std::deque<ggml_tensor *> frontier;
    std::unordered_set<const ggml_tensor *> seen;
    frontier.push_back(t);
    seen.insert(t);
    while (!frontier.empty()) {
        ggml_tensor * f = frontier.front();
        frontier.pop_front();
        if (f == target) return true;
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            ggml_tensor * src = f->src[s];
            if (src && seen.insert(src).second) frontier.push_back(src);
        }
    }
    return false;
}


// ---------------------------------------------------------------------------
// detection
// ---------------------------------------------------------------------------

std::vector<attn_vk_block> detect_attn_vk_blocks(const ggml_cgraph * cgraph) {
    std::vector<attn_vk_block> blocks;
    if (!cgraph || cgraph->n_nodes <= 0) {
        return blocks;
    }

    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> consumers;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * n = cgraph->nodes[i];
        if (!n) continue;
        for (int s = 0; s < GGML_MAX_SRC && n->src[s]; s++) {
            consumers[n->src[s]].push_back(n);
        }
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * kq = cgraph->nodes[i];
        if (!kq || kq->op != GGML_OP_MUL_MAT || !kq->src[0] || !kq->src[1]) continue;

        ggml_tensor * k_leaf = chain_base(kq->src[0]);
        const int il = cache_leaf_layer(k_leaf, "cache_k_l");
        if (il < 0) continue;

        attn_vk_block b;
        b.il     = il;
        b.kq     = kq;
        b.q_src  = kq->src[1];
        b.k_leaf = k_leaf;

        // single-sequence cache layout only (n_stream must be 1)
        if (k_leaf->ne[2] != 1) continue;

        // GQA broadcast sanity: src1 heads must be a multiple of src0 heads
        if (kq->src[0]->ne[2] <= 0 || kq->src[1]->ne[2] % kq->src[0]->ne[2] != 0) continue;

        // softmax (masked)
        ggml_tensor * soft = nullptr;
        auto it = consumers.find(kq);
        if (it != consumers.end()) {
            for (ggml_tensor * c : it->second) {
                if (c->op == GGML_OP_SOFT_MAX) { soft = c; break; }
            }
        }
        if (!soft || !soft->src[1]) continue;
        b.soft = soft;
        b.mask = soft->src[1];

        // kqv
        ggml_tensor * kqv = nullptr;
        it = consumers.find(soft);
        if (it != consumers.end()) {
            for (ggml_tensor * c : it->second) {
                if (c->op == GGML_OP_MUL_MAT) { kqv = c; break; }
            }
        }
        if (!kqv || !kqv->src[0]) continue;
        ggml_tensor * v_leaf = chain_base(kqv->src[0]);
        if (cache_leaf_layer(v_leaf, "cache_v_l") != il) continue;
        b.kqv    = kqv;
        b.v_leaf = v_leaf;

        // attn_output projection
        ggml_tensor * wo_mm = nullptr;
        {
            char wn[64];
            snprintf(wn, sizeof(wn), "blk.%d.attn_output.weight", il);
            for (int j = 0; j < cgraph->n_nodes && !wo_mm; j++) {
                ggml_tensor * n = cgraph->nodes[j];
                if (!n || n->op != GGML_OP_MUL_MAT || !n->src[0] || !n->src[1]) continue;
                if (strcmp(n->src[0]->name, wn) != 0) continue;
                if (dag_reaches(n->src[1], kqv)) wo_mm = n;
            }
        }
        if (!wo_mm) continue;
        b.wo_mm = wo_mm;
        b.wo_in = wo_mm->src[1]; // PRE-Wo activation (exported by the folded form)
        // Qwen3.5 gate-in-graph form: the Wo activation is
        // mul(attn_pregate, sigmoid(gate)) and the consuming NPU graph rebuilds
        // that gating itself, so the attention core ends one op earlier - at the
        // PRE-gate activation, which is also what the NEON core produces. The
        // chain below is then view-only again (the gate MUL is not).
        if (b.wo_in->op == GGML_OP_MUL && b.wo_in->src[0] && b.wo_in->src[1] &&
            b.wo_in->src[1]->op == GGML_OP_UNARY &&
            ggml_get_unary_op(b.wo_in->src[1]) == GGML_UNARY_OP_SIGMOID) {
            b.wo_in = b.wo_in->src[0];
        }

        // bias add (optional)
        it = consumers.find(wo_mm);
        if (it != consumers.end()) {
            for (ggml_tensor * c : it->second) {
                if (c->op != GGML_OP_ADD) continue;
                ggml_tensor * other = nullptr;
                if (c->src[0] == wo_mm) other = c->src[1];
                else if (c->src[1] == wo_mm) other = c->src[0];
                if (!other) continue;
                // bias add only when the other operand is a model leaf (a real
                // bias parameter) of the projection width. The shape test alone
                // is not enough: at M=1 the residual operand of the ffn_inp ADD
                // is also a plain 1d vector of n_embd, so the residual ADD was
                // misdetected as a bias add (prefill M>1 was unaffected because
                // the residual operand then has ne[1] = M).
                if (other->op != GGML_OP_NONE) continue;
                if (other->ne[1] != 1 || other->ne[2] != 1 || other->ne[3] != 1) continue;
                if (other->ne[0] != wo_mm->ne[0]) continue;
                if (!ggml_is_contiguous(other)) continue;
                b.wo_add = c;
                b.bias = other;
                break;
            }
        }
        b.out = b.wo_add ? b.wo_add : wo_mm;

        // The mini graph replicates the k/v/out chains as views over the device
        // mirrors, so a block is only usable when all three chains are
        // view-only. Rejecting the block here (instead of failing at run time)
        // keeps it on the plain CPU path: a run-time failure makes the caller
        // re-run the slice, and that fallback path does not reproduce the CPU
        // result for every model (Qwen3.5 gated full-attention layers).
        {
            std::vector<ggml_tensor *> tmp;
            const char * why = nullptr;
            if (!collect_chain(b.kq->src[0], b.k_leaf, tmp))       why = "k chain";
            else if (!collect_chain(b.kqv->src[0], b.v_leaf, tmp)) why = "v chain";
            else if (!collect_chain(b.wo_in, b.kqv, tmp))          why = "out chain";
            if (why) {
                (void) why;
                continue;
            }
        }

        // cache write nodes (required for the device-side mirror)
        b.set_k  = find_cache_set_rows(k_leaf, consumers, &b.k_idxs);
        b.set_v  = find_cache_set_rows(v_leaf, consumers, &b.v_idxs);
        if (!b.set_k || !b.k_idxs || !b.set_v) continue;
        if (b.k_idxs->type != GGML_TYPE_I64) continue;

        // the terminal node must still be computed by the CPU fallback as well
        // (it feeds the rest of the graph), so the sink only replaces the core
        if (!b.out || b.out->op == GGML_OP_NONE) continue;

        // max node index among the excluded nodes
        int last = -1;
        for (int j = 0; j < cgraph->n_nodes; j++) {
            ggml_tensor * n = cgraph->nodes[j];
            if (n == kq || n == soft || n == kqv || n == wo_mm || n == b.wo_add) last = j;
        }
        b.last_full = last;
        b.last      = last;
        // collect the intermediate nodes of the replicated chains so the CPU
        // slice can skip them (they are recomputed inside the mini-graph)
        collect_chain(kq->src[0], k_leaf, b.chain_k);
        collect_chain(kqv->src[0], v_leaf, b.chain_v);
        collect_chain(b.wo_in, kqv, b.chain_out);
        // pre-Wo event index: the last node the sink still owns when the
        // consuming pair graph folded this Wo (the sink then stops at wo_in and
        // leaves the Wo MUL_MAT to that graph). Every chain_out node sits before
        // wo_mm, so this index is strictly smaller than last_full.
        for (int j = 0; j < cgraph->n_nodes; j++) {
            ggml_tensor * n = cgraph->nodes[j];
            if (!n) continue;
            if (n == kq || n == soft || n == kqv) { b.last_pre_wo = j; continue; }
            for (ggml_tensor * c : b.chain_out) if (n == c) { b.last_pre_wo = j; break; }
        }

        blocks.push_back(b);
    }
    return blocks;
}

// ---------------------------------------------------------------------------
// tensor copy helpers
// ---------------------------------------------------------------------------

// Copy the logical elements of src (any strides) into a contiguous buffer
// dst of the same type - used for the small per-call q/mask/bias uploads.
static bool copy_tensor_linear_contig(const ggml_tensor * src, uint8_t * dst) {
    const size_t esz = ggml_type_size(src->type) / ggml_blck_size(src->type);
    const uint8_t * s = (const uint8_t *) src->data;
    const int64_t n0 = src->ne[0];
    const int64_t n1 = src->ne[1];
    const int64_t n2 = src->ne[2];
    const int64_t n3 = src->ne[3];
    const size_t nb0 = src->nb[0];
    const size_t nb1 = src->nb[1];
    const size_t nb2 = src->nb[2];
    const size_t nb3 = src->nb[3];
    (void) nb0;
    size_t o = 0;
    for (int64_t i3 = 0; i3 < n3; i3++) {
        const size_t b3 = i3*nb3;
        for (int64_t i2 = 0; i2 < n2; i2++) {
            const size_t b2 = b3 + i2*nb2;
            for (int64_t i1 = 0; i1 < n1; i1++) {
                const size_t b1 = b2 + i1*nb1;
                if (n0 > 0) {
                    memcpy(dst + o, s + b1, n0*esz);
                    o += n0*esz;
                }
            }
        }
    }
    return true;
}

// Upload src's logical content into device tensor dst (same type/ne).
static bool upload_linear(ggml_tensor * dst, const ggml_tensor * src) {
    if (!src || !dst || src->type != dst->type) return false;
    for (int d = 0; d < 4; d++) if (src->ne[d] != dst->ne[d]) return false;
    const size_t nbytes = ggml_nelements(src) * (ggml_type_size(src->type) / ggml_blck_size(src->type));
    if (nbytes == 0) return true;
    if (ggml_is_contiguous(src)) {
        ggml_backend_tensor_set(dst, src->data, 0, nbytes);
        return true;
    }
    std::vector<uint8_t> tmp(nbytes);
    if (!copy_tensor_linear_contig(src, tmp.data())) return false;
    ggml_backend_tensor_set(dst, tmp.data(), 0, nbytes);
    return true;
}

// Rebuild a graph view/permute/cont chain on top of our own (device-resident)
// base tensor, mirroring the ops of the delivered graph exactly (ne/nb/offs).
// Returns nullptr on any mismatch - the caller falls back to CPU.
static ggml_tensor * replicate_chain(
        ggml_context * scratch,
        const std::vector<ggml_tensor *> & ops,
        ggml_tensor * base) {
    for (ggml_tensor * o : ops) {
        ggml_tensor * r = nullptr;
        switch (o->op) {
            case GGML_OP_VIEW:
                r = ggml_view_4d(scratch, base,
                                 o->ne[0], o->ne[1], o->ne[2], o->ne[3],
                                 o->nb[1], o->nb[2], o->nb[3], o->view_offs);
                break;
            case GGML_OP_TRANSPOSE:
                r = ggml_transpose(scratch, base);
                break;
            case GGML_OP_PERMUTE: {
                // derive the axis mapping from the element counts: ggml_permute
                // fills ne[axis[i]] = a->ne[i], so the output dim that carries
                // a->ne[i] identifies axis[i]. Size-1 dims can resolve to any
                // unused slot of the same count-1 - with ne verified after this
                // only ever permutes among size-1 dims, which is layout-inert.
                const int64_t src_ne[4] = { base->ne[0], base->ne[1], base->ne[2], base->ne[3] };
                bool used[4] = { false, false, false, false };
                int axis[4] = { 0, 0, 0, 0 };
                bool ok = true;
                for (int s = 0; s < 4 && ok; s++) {
                    bool found = false;
                    for (int d = 0; d < 4; d++) {
                        if (!used[d] && o->ne[d] == src_ne[s]) { axis[s] = d; used[d] = true; found = true; break; }
                    }
                    ok = found;
                }
                if (!ok) return nullptr;
                r = ggml_permute(scratch, base, axis[0], axis[1], axis[2], axis[3]);
                break;
            }
            case GGML_OP_RESHAPE: {
                if (!ggml_is_contiguous(base)) return nullptr;
                r = ggml_reshape(scratch, base, o);
                break;
            }
            case GGML_OP_CONT:
                // the graph's CONT carries its target shape (ggml_cont_2d/3d/4d
                // bake the reshape into the op), so replicate with the same ne
                r = ggml_cont_4d(scratch, base, o->ne[0], o->ne[1], o->ne[2], o->ne[3]);
                break;
            default:
                return nullptr;
        }
        if (!r) {
            return nullptr;
        }
        for (int d = 0; d < 4; d++) {
            if (r->ne[d] != o->ne[d]) {
                return nullptr;
            }
        }
        base = r;
    }
    return base;
}


// ---------------------------------------------------------------------------
// runner
// ---------------------------------------------------------------------------

runner::~runner() {
    if (!tried_ || !ok_) return;
    for (auto & kv : layers_) {
        layer_state & st = kv.second;
        ggml_backend_buffer_free(st.buf_k);
        ggml_free(st.ctx_k);
        ggml_backend_buffer_free(st.buf_v);
        ggml_free(st.ctx_v);
        ggml_backend_buffer_free(st.buf_wo);
        ggml_free(st.ctx_wo);
    }
    if (mask_buf_) ggml_backend_buffer_free(mask_buf_);
    if (mask_ctx_) ggml_free(mask_ctx_);
    if (backend_) ggml_backend_free(backend_);
}

bool runner::init_once() {
    if (tried_) return ok_;
    tried_ = true;

    if (!vk_attn_enabled()) return false;

    // The Vulkan backend is compiled into this library (see the ggml-adla
    // CMakeLists.txt) and is NOT registered as a process-wide device, so llama
    // never sees a second GPU. Use its reg function directly instead.
    ggml_backend_reg_t reg = ggml_backend_vk_reg();
    if (!reg) {
        ADLA_LOG_WARN("ADLA-vk: Vulkan backend init failed - attention sink disabled\n");
        return false;
    }
    const size_t n_devs = ggml_backend_reg_dev_count(reg);
    if (n_devs == 0) {
        ADLA_LOG_WARN("ADLA-vk: no Vulkan devices - attention sink disabled\n");
        return false;
    }
    ggml_backend_dev_t d = ggml_backend_reg_dev_get(reg, 0);
    ggml_backend_t b = d ? ggml_backend_dev_init(d, nullptr) : nullptr;
    if (!b || !d) {
        ADLA_LOG_WARN("ADLA-vk: Vulkan backend init failed - attention sink disabled\n");
        return false;
    }
    dev_      = d;
    backend_  = b;
    buft_     = ggml_backend_dev_buffer_type(d);
    dev_name_ = ggml_backend_dev_name(d);

    ADLA_LOG_INFO("ADLA-vk: attention sink enabled on device \"%s\"\n", dev_name_.c_str());
    ok_ = true;
    return true;
}

runner::layer_state & runner::state_for(int il) {
    auto it = layers_.find(il);
    if (it == layers_.end()) {
        it = layers_.emplace(il, layer_state{}).first;
    }
    return it->second;
}

bool runner::available(int il) {
    (void) il;
    std::lock_guard<std::mutex> lock(mtx_);
    return init_once();
}

// Allocate a device mirror of a host tensor in a fresh context. The context
// is kept alive together with the buffer: the tensor structs live in the
// context memory, so both must be freed as a pair (see layer_state).
// ggml_backend_alloc_ctx_tensors_from_buft is required here: the manual
// buft_alloc_buffer + init_tensor path never attaches the buffer to the
// tensor, so later ggml_backend_tensor_set/memset asserts on tensor->buffer.
static ggml_tensor * alloc_mirror(ggml_backend_buffer_type_t buft, const ggml_tensor * src,
                                  ggml_context ** ctx_out, ggml_backend_buffer_t * buf_out) {
    ggml_init_params sp = { (size_t) 1 << 20, nullptr, true }; // no_alloc
    ggml_context * ctx = ggml_init(sp);
    if (!ctx) return nullptr;

    ggml_tensor * t = ggml_new_tensor_4d(ctx, src->type, src->ne[0], src->ne[1],
                                         src->ne[2], src->ne[3]);
    if (!t) {
        ggml_free(ctx);
        return nullptr;
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (!buf) {
        ggml_free(ctx);
        return nullptr;
    }
    *ctx_out = ctx;
    *buf_out = buf;
    return t;
}

bool runner::ensure_cache(const attn_vk_block & block, layer_state & st) {
    // Mirror capacity: the read region (n_kv) grows with the KV cache usage;
    // sizing the mirror to the full kv cache would waste device memory, so we
    // allocate for n_kv (rounded up to 64) and grow on demand.
    int64_t cap = block.kq->ne[0];
    if (cap < 64) cap = 64;
    cap = std::min<int64_t>(cap, block.k_leaf->ne[1]);
    int64_t cells = st.vk_k ? st.vk_k->ne[1] : 0;
    if (st.vk_k && cells >= cap) return true;

    if (st.vk_k) { // grow: drop the old mirror, keep the cell accounting
        ggml_backend_buffer_free(st.buf_k);
        ggml_free(st.ctx_k);
        ggml_backend_buffer_free(st.buf_v);
        ggml_free(st.ctx_v);
        st.buf_k = st.buf_v = nullptr;
        st.ctx_k = st.ctx_v = nullptr;
        st.vk_k = st.vk_v = nullptr;
    }

    ggml_tensor * mk = alloc_mirror(buft_, block.k_leaf, &st.ctx_k, &st.buf_k);
    if (!mk) return false;
    ggml_backend_tensor_memset(mk, 0, 0, ggml_backend_buft_get_alloc_size(buft_, mk));
    st.vk_k = mk;
    st.cells_uploaded = 0;

    ggml_tensor * mv = alloc_mirror(buft_, block.v_leaf, &st.ctx_v, &st.buf_v);
    if (!mv) {
        ggml_backend_buffer_free(st.buf_k);
        ggml_free(st.ctx_k);
        st.buf_k = nullptr;
        st.ctx_k = nullptr;
        st.vk_k  = nullptr;
        return false;
    }
    ggml_backend_tensor_memset(mv, 0, 0, ggml_backend_buft_get_alloc_size(buft_, mv));
    st.vk_v = mv;

    return true;
}

bool runner::ensure_wo(const attn_vk_block & block, layer_state & st) {
    if (st.vk_wo) return true;

    ggml_tensor * w = block.wo_mm->src[0];
    ggml_tensor * mw = alloc_mirror(buft_, w, &st.ctx_wo, &st.buf_wo);
    if (!mw) return false;
    const size_t nbytes = ggml_nbytes(w);
    ggml_backend_tensor_set(mw, w->data, 0, nbytes);
    st.vk_wo = mw;
    return true;
}
// Upload the cache cells written by this call into the device mirrors.
bool runner::sync_cache(const attn_vk_block & block, layer_state & st) {
    const int64_t * idxs = (const int64_t *) block.k_idxs->data;
    const int64_t M = block.k_idxs->ne[0];
    if (!idxs || M < 0) return false;
    if (M == 0) return true; // nothing written this call

    const size_t krow = ggml_row_size(block.k_leaf->type, block.k_leaf->ne[0]);
    const size_t vrow = ggml_row_size(block.v_leaf->type, block.v_leaf->ne[0]);
    const int64_t kv_size = block.k_leaf->ne[1];

    // append-only check: cells == [cells_uploaded, cells_uploaded+M)
    bool full = false;
    {
        bool append = true;
        for (int64_t i = 0; i < M; i++) {
            if (idxs[i] != st.cells_uploaded + i) { append = false; break; }
        }
        full = !append;
    }

    if (full) {
        // re-upload the whole read region [0, n_kv) - covers eviction,
        // rollover and out-of-band cell moves
        const int64_t n_kv = block.kq->ne[0];
        const int64_t cap  = st.vk_k ? st.vk_k->ne[1] : 0;
        const int64_t rows = std::min<int64_t>(n_kv, std::min<int64_t>(cap, kv_size));
        if (rows > 0) {
            ggml_backend_tensor_set(st.vk_k, block.k_leaf->data, 0, rows*krow);
            ggml_backend_tensor_set(st.vk_v, block.v_leaf->data, 0, rows*vrow);
        }
    } else {
        const int64_t off = st.cells_uploaded;
        ggml_backend_tensor_set(st.vk_k, (const uint8_t *) block.k_leaf->data + off*krow, off*krow, M*krow);
        ggml_backend_tensor_set(st.vk_v, (const uint8_t *) block.v_leaf->data + off*vrow, off*vrow, M*vrow);
    }

    st.cells_uploaded = 0;
    for (int64_t i = 0; i < M; i++) st.cells_uploaded = std::max(st.cells_uploaded, idxs[i] + 1);
    return true;
}

// Keep the shared mask mirror in sync with the host causal mask leaf. The
// mask is [n_kv, M, 1, 1] F32 (dim0 = kv positions, dim1 = query tokens), so
// growing n_kv re-lays out the whole buffer and the content for a given
// (n_kv, M) is deterministic. One mirror is shared across all layers; it is
// (re)allocated and fully uploaded only when shape or source leaf changes.
// Note: the whole-graph decode reuses one persistent mask leaf whose CONTENT
// advances with the current position each token, so the mirror must be
// refreshed every call even when pointer and shape are unchanged (stale
// mirror => newer KV positions stay -inf and attention silently drops
// recently written cache rows).
bool runner::ensure_mask(const ggml_tensor * mask_src) {
    if (!mask_src || !backend_ || !buft_) return false;
    const int64_t n_kv = mask_src->ne[0];
    const int64_t M    = mask_src->ne[1];
    const bool same = mask_leaf_ == mask_src && mask_mirror_ &&
                      mask_mirror_->ne[0] == n_kv && mask_mirror_->ne[1] == M;
    if (same) {
        const size_t nbytes = ggml_nbytes(mask_mirror_);
        ggml_backend_tensor_set(mask_mirror_, mask_src->data, 0, nbytes);
        return true;
    }
    if (mask_buf_) { ggml_backend_buffer_free(mask_buf_); mask_buf_ = nullptr; }
    if (mask_ctx_) { ggml_free(mask_ctx_); mask_ctx_ = nullptr; }
    ggml_init_params sp = { (size_t) 1 << 20, nullptr, true };
    ggml_context * ctx = ggml_init(sp);
    if (!ctx) return false;
    ggml_tensor * m = ggml_new_tensor_4d(ctx, mask_src->type, n_kv, M,
                                             mask_src->ne[2], mask_src->ne[3]);
    if (!m) { ggml_free(ctx); return false; }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft_);
    if (!buf) { ggml_free(ctx); return false; }
    mask_mirror_ = m;
    mask_ctx_    = ctx;
    mask_buf_    = buf;
    mask_leaf_   = mask_src;
    const size_t nbytes = ggml_nbytes(m);
    ggml_backend_tensor_set(mask_mirror_, mask_src->data, 0, nbytes);
    return true;
}
// Build one layer's attention core (kq -> softmax -> kqv -> wo [+ bias]) into
// `ctx`. compute_attn uses it on the device mirrors.
struct mini_graph {
    ggml_tensor * k_chain = nullptr;
    ggml_tensor * v_chain = nullptr;
    ggml_tensor * out     = nullptr;
    ggml_tensor * q       = nullptr;
    ggml_tensor * mask    = nullptr;
    ggml_tensor * bias    = nullptr;
    ggml_tensor * kq      = nullptr;
    ggml_tensor * soft    = nullptr;
    ggml_tensor * kqv     = nullptr;
    ggml_tensor * wo_out  = nullptr;
    ggml_tensor * final   = nullptr;
};

static bool build_mini_graph(ggml_context * ctx, const attn_vk_block & block,
                             ggml_tensor * k_base, ggml_tensor * v_base, ggml_tensor * wo_base,
                             const ggml_tensor * q_src, ggml_tensor * mask_base,
                             const ggml_tensor * bias_src, mini_graph & g) {
    g.q = ggml_new_tensor_4d(ctx, q_src->type, q_src->ne[0], q_src->ne[1], q_src->ne[2], q_src->ne[3]);
    // mask_base is a device-tensor mirror shared across layers (see
    // runner::ensure_mask); it is used in place with no upload here.
    g.mask = mask_base;
    if (bias_src) {
        g.bias = ggml_new_tensor_1d(ctx, bias_src->type, bias_src->ne[0]);
    }
    if (!g.q || !g.mask || (bias_src && !g.bias)) {
        ADLA_LOG_WARN("ADLA-vk: layer %d: mini graph: tensor create failed (q=%d mask=%d bias=%d)\n",
                      block.il, g.q != nullptr, g.mask != nullptr, g.bias != nullptr);
        return false;
    }

    std::vector<ggml_tensor *> kops;
    if (!collect_chain(block.kq->src[0], block.k_leaf, kops)) {
        ADLA_LOG_WARN("ADLA-vk: layer %d: mini graph: k chain collect failed (src=%s leaf=%s)\n",
                      block.il, block.kq->src[0]->name, block.k_leaf->name);
        return false;
    }
    g.k_chain = replicate_chain(ctx, kops, k_base);
    if (!g.k_chain) {
        ADLA_LOG_WARN("ADLA-vk: layer %d: mini graph: k chain replicate failed (%zu ops)\n",
                      block.il, kops.size());
        return false;
    }

    // Follow the graph's accumulation precision instead of forcing F32: llama
    // sets F32 for kq only, kqv and the attn_output projection use the graph
    // default. Forcing F32 there made the sink differ from the CPU attention
    // by ~1% per layer, which the layer stack then amplified into a different
    // token stream.
    g.kq = ggml_mul_mat(ctx, g.k_chain, g.q);
    ggml_mul_mat_set_prec(g.kq, (enum ggml_prec) block.kq->op_params[0]);

    float scale    = 0.0f;
    float max_bias = 0.0f;
    memcpy(&scale,    &block.soft->op_params[0], sizeof(float));
    memcpy(&max_bias, &block.soft->op_params[1], sizeof(float));
    g.soft = ggml_soft_max_ext(ctx, g.kq, g.mask, scale, max_bias);

    std::vector<ggml_tensor *> vops;
    if (!collect_chain(block.kqv->src[0], block.v_leaf, vops)) {
        ADLA_LOG_WARN("ADLA-vk: layer %d: mini graph: v chain collect failed (src=%s leaf=%s)\n",
                      block.il, block.kqv->src[0]->name, block.v_leaf->name);
        return false;
    }
    g.v_chain = replicate_chain(ctx, vops, v_base);
    if (!g.v_chain) {
        ADLA_LOG_WARN("ADLA-vk: layer %d: mini graph: v chain replicate failed (%zu ops)\n",
                      block.il, vops.size());
        return false;
    }

    g.kqv = ggml_mul_mat(ctx, g.v_chain, g.soft);
    ggml_mul_mat_set_prec(g.kqv, (enum ggml_prec) block.kqv->op_params[0]);

    std::vector<ggml_tensor *> oops;
    if (!collect_chain(block.wo_in, block.kqv, oops)) {
        ADLA_LOG_WARN("ADLA-vk: layer %d: mini graph: out chain collect failed (src=%s)\n",
                      block.il, block.wo_in->name);
        return false;
    }
    g.out = replicate_chain(ctx, oops, g.kqv);
    if (!g.out) {
        ADLA_LOG_WARN("ADLA-vk: layer %d: mini graph: out chain replicate failed (%zu ops)\n",
                      block.il, oops.size());
        return false;
    }

    // Folded Wo: the consuming pair graph bakes the Wo FC and rebuilds the
    // residual ADD itself, so the sink stops at the pre-Wo activation (the same
    // values, one op earlier) and the caller writes that tensor back. wo_base is
    // not even allocated for this form.
    if (block.wo_folded) {
        if (!ggml_is_contiguous(g.out)) {
            ADLA_LOG_WARN("ADLA-vk: layer %d: mini graph: folded Wo export %s not contiguous\n",
                          block.il, g.out->name);
            return false;
        }
        g.final = g.out;
        return true;
    }

    g.wo_out = ggml_mul_mat(ctx, wo_base, g.out);
    ggml_mul_mat_set_prec(g.wo_out, (enum ggml_prec) block.wo_mm->op_params[0]);
    g.final = g.wo_out;
    if (g.bias) g.final = ggml_add(ctx, g.wo_out, g.bias);
    return true;
}

bool runner::compute_attn(const attn_vk_block & block, layer_state & st) {
    ggml_init_params sp = { (size_t) 1 << 22, nullptr, true }; // no_alloc
    ggml_context * scratch = ggml_init(sp);
    if (!scratch) return false;

    // ---- build the mini graph on the device mirrors. The mask is the
    //      shared runner mirror (ensure_mask keeps it exactly [n_kv, M, 1, 1]
    //      and up to date), used in place with no per-layer upload.
    mini_graph mg_vk;
    if (!build_mini_graph(scratch, block, st.vk_k, st.vk_v, st.vk_wo,
                          block.q_src, mask_mirror_, block.bias, mg_vk)) {
        ADLA_LOG_WARN("ADLA-vk: layer %d: mini graph build failed\n", block.il);
        ggml_free(scratch);
        return false;
    }
    ggml_tensor * q_vk     = mg_vk.q;
    ggml_tensor * bias_vk  = mg_vk.bias;
    ggml_tensor * final_vk = mg_vk.final;

    // ---- allocate device buffers for the scratch tensors
    ggml_backend_buffer_t sbuf = ggml_backend_alloc_ctx_tensors_from_buft(scratch, buft_);
    if (!sbuf) { ADLA_LOG_WARN("ADLA-vk: layer %d: scratch alloc failed\n", block.il); ggml_free(scratch); return false; }

    // ---- upload inputs
    if (!upload_linear(q_vk, block.q_src))    { ADLA_LOG_WARN("ADLA-vk: layer %d: q upload failed\n", block.il); ggml_backend_buffer_free(sbuf); ggml_free(scratch); return false; }
    // mask lives in the shared runner mirror (ensure_mask), no per-call upload
    if (bias_vk && !upload_linear(bias_vk, block.bias)) { ADLA_LOG_WARN("ADLA-vk: layer %d: bias upload failed\n", block.il); ggml_backend_buffer_free(sbuf); ggml_free(scratch); return false; }

    // ---- build the mini graph and run it
    ggml_cgraph * mg = ggml_new_graph(scratch);
    if (!mg) { ADLA_LOG_WARN("ADLA-vk: layer %d: new graph failed\n", block.il); ggml_backend_buffer_free(sbuf); ggml_free(scratch); return false; }
    ggml_build_forward_expand(mg, final_vk);

    const enum ggml_status gs = ggml_backend_graph_compute(backend_, mg);
    if (gs != GGML_STATUS_SUCCESS) {
        ADLA_LOG_WARN("ADLA-vk: layer %d: vk graph_compute failed (%d) - falling back to CPU\n", block.il, (int)gs);
        ggml_backend_buffer_free(sbuf);
        ggml_free(scratch);
        return false;
    }

    // ---- write the result back into the graph tensor this form exports: the
    //      post-Wo attn_out normally, the PRE-Wo activation when the consuming
    //      layer graph folded the Wo FC (wo_in). Same values, one op earlier.
    ggml_tensor * dst = (block.wo_folded && block.wo_in) ? block.wo_in : block.out;
    void * dst_data = block.dst_override ? block.dst_override : (dst ? dst->data : nullptr);
    if (dst && dst_data && ggml_nbytes(final_vk) == ggml_nbytes(dst)) {
        ggml_backend_tensor_get(final_vk, dst_data, 0, ggml_nbytes(final_vk));
    } else {
        ADLA_LOG_WARN("ADLA-vk: layer %d: output size mismatch - falling back to CPU\n", block.il);
        ggml_backend_buffer_free(sbuf);
        ggml_free(scratch);
        return false;
    }

    ggml_backend_buffer_free(sbuf);
    ggml_free(scratch);
    return true;
}
bool runner::run_block(const attn_vk_block & block, const ggml_cgraph * cgraph) {
    std::lock_guard<std::mutex> lock(mtx_);
    GGML_UNUSED(cgraph);
    if (!init_once()) return false;

    layer_state & st = state_for(block.il);

    if (!ensure_cache(block, st)) return false;
    // folded Wo: the mini graph ends at wo_in, no device Wo copy is needed
    if (!block.wo_folded && !ensure_wo(block, st)) return false;
    if (!sync_cache(block, st))  return false;
    if (!ensure_mask(block.mask)) return false;
    return compute_attn(block, st);
}

} // namespace adla_vk
