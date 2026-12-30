// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

// Model-agnostic plan execution. The plan's Graph.io entries are the only ggml
// boundary: they name the ggml inputs/outputs and the generic pack rule of each
// input. There is no manifest, no model program and no model switch.
#include "plan_runtime.h"

#include "ggml_graph_bridge.h"
#include "ggml-adla-log.h"

#include "executor.h"
#include "graph.h"
#include "embed_node.h"
#include "embd_node.h"
#include "fa_npu_node.h"
#include "plan.h"
#include "runtime/runtime_api.h"

#include "ggml-adla.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>


namespace {

namespace gg = ggml_adla::graph;

bool file_readable(const std::string & path) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        return false;
    }
    fclose(f);
    return true;
}

ggml_tensor * find_tensor(ggml_cgraph * g, const std::string & name);

std::string find_plan(ggml_cgraph * g) {
    const std::string dir = adla_graph_runtime_output_dir();
    if (dir.empty()) {
        return std::string();
    }
    std::string prefix = dir;
    if (prefix.back() != '/') {
        prefix.push_back('/');
    }
    const std::string model = adla_graph_runtime_model_name();
    // One backbone model has exactly one production plan. The plan itself
    // handles token and embd preludes; never split by filename.
    if (!model.empty() && file_readable(prefix + model + ".plan")) {
        return prefix + model + ".plan";
    }
    if (file_readable(prefix + "graph.plan")) {
        return prefix + "graph.plan";
    }
    return std::string();
}

// llama.cpp builds the cgraph with input tensors only as node sources (n_leafs
// is 0), so walk node sources and view chains.
struct FindCtx {
    const char * name = nullptr;
    ggml_tensor * hit = nullptr;
    std::vector<const ggml_tensor *> seen;
};

void find_walk(FindCtx & fc, ggml_tensor * t, int depth) {
    if (!t || fc.hit || depth > 64) {
        return;
    }
    for (const ggml_tensor * s : fc.seen) {
        if (s == t) {
            return;
        }
    }
    fc.seen.push_back(t);
    if (t->name[0] && std::strcmp(t->name, fc.name) == 0) {
        fc.hit = t;
        return;
    }
    for (int i = 0; i < GGML_MAX_SRC && t->src[i]; i++) {
        find_walk(fc, t->src[i], depth + 1);
        if (fc.hit) {
            return;
        }
    }
    if (t->view_src) {
        find_walk(fc, t->view_src, depth + 1);
    }
}

ggml_tensor * find_tensor(ggml_cgraph * g, const std::string & name) {
    if (name.empty()) {
        return nullptr;
    }
    FindCtx fc;
    fc.name = name.c_str();
    for (int i = 0; i < g->n_leafs && !fc.hit; i++) {
        find_walk(fc, g->leafs[i], 0);
    }
    for (int i = 0; i < g->n_nodes && !fc.hit; i++) {
        find_walk(fc, g->nodes[i], 0);
    }
    return fc.hit;
}

// Model output tensor named by the plan. ggml renames result_embd to
// result_embd_pooled when pooling is NONE (same tensor); accept that alias.
ggml_tensor * find_plan_output(ggml_cgraph * g, const std::string & external) {
    ggml_tensor * out = find_tensor(g, external);
    if (!out && external == "result_embd") {
        out = find_tensor(g, "result_embd_pooled");
    }
    return out;
}

int32_t node_index_of(ggml_cgraph * g, const ggml_tensor * t) {
    if (!g || !t) return -1;
    for (int32_t i = 0; i < g->n_nodes; i++) {
        if (g->nodes[i] == t) return i;
    }
    return -1;
}

struct PlanRuntime {
    std::string plan_path;
    std::vector<gg::GraphIo> inputs;
    std::vector<gg::GraphIo> outputs;
    std::vector<int32_t> batches;
    int32_t loaded_m = 0;
    int32_t loaded_ctx = 0;
    std::unique_ptr<gg::Executor> executor;

    std::vector<int32_t> tokens;
    std::vector<int32_t> pos;
    std::vector<int32_t> rows;
    std::vector<int32_t> out_ids;
    std::vector<int32_t> mode;
    std::map<std::string, std::vector<float>> masks;

    int kv_fd = -1;
    void * kv_base = nullptr;
    size_t kv_bytes = 0;

    void reset_state() {
        executor.reset();
        inputs.clear();
        outputs.clear();
        batches.clear();
        loaded_m = 0;
        loaded_ctx = 0;
        plan_path.clear();
        tokens.clear();
        pos.clear();
        rows.clear();
        out_ids.clear();
        mode.clear();
        masks.clear();
        kv_fd = -1;
        kv_base = nullptr;
        kv_bytes = 0;
        gg::Graph::Instance().Reset();
    }

    const gg::GraphIo * input_of(gg::IoKind kind) const {
        for (const gg::GraphIo & io : inputs) {
            if (io.kind == kind) {
                return &io;
            }
        }
        return nullptr;
    }

    int32_t max_batch() const {
        if (!tokens.empty()) {
            return (int32_t) tokens.size();
        }
        int32_t max_b = 0;
        for (int32_t b : batches) {
            max_b = std::max(max_b, b);
        }
        if (max_b == 0) {
            const gg::GraphIo * pos_io = input_of(gg::IoKind::Pos);
            if (pos_io && !pos.empty()) {
                const int32_t planes = pos_io->count > 0 ? pos_io->count : 1;
                max_b = (int32_t) (pos.size() / (size_t) planes);
            } else if (!rows.empty()) {
                max_b = (int32_t) rows.size();
            } else if (!out_ids.empty()) {
                max_b = (int32_t) out_ids.size();
            }
        }
        return max_b;
    }

    // The plan's token extent can come from the Tokens input, from Pos when
    // Tokens is absent, or from a 2-D external Tensor ({n_embd, M}). The first
    // form is the historical decoder path; the latter two are the generic
    // Graph.io Tensor boundary used by embd-only plans.
    int32_t infer_actual_m(ggml_cgraph * g, const std::vector<gg::GraphIo> & list,
                           std::string * err) const {
        for (const gg::GraphIo & io : list) {
            if (io.kind == gg::IoKind::Tokens) {
                ggml_tensor * t = find_tensor(g, io.external_name);
                if (!t || t->type != GGML_TYPE_I32 || t->ne[0] <= 0) {
                    if (err) *err = "ggml token input named by the plan is missing";
                    return 0;
                }
                return (int32_t) t->ne[0];
            }
        }
        for (const gg::GraphIo & io : list) {
            if (io.kind == gg::IoKind::Pos) {
                ggml_tensor * t = find_tensor(g, io.external_name);
                const int32_t planes = io.count > 0 ? io.count : 1;
                if (!t || t->type != GGML_TYPE_I32 || t->ne[0] <= 0 ||
                    t->ne[0] % planes != 0) {
                    if (err) *err = "ggml pos input named by the plan is missing";
                    return 0;
                }
                return (int32_t) (t->ne[0] / planes);
            }
        }
        for (const gg::GraphIo & io : list) {
            if (io.kind != gg::IoKind::Tensor) {
                continue;
            }
            ggml_tensor * t = find_tensor(g, io.external_name);
            if (!t) {
                if (err) *err = "ggml tensor input named by the plan is missing";
                return 0;
            }
            const int nd = ggml_n_dims(t);
            if (nd == 2 && t->ne[1] > 0) {
                return (int32_t) t->ne[1];
            }
            if (nd == 1 && t->ne[0] > 0) {
                return (int32_t) t->ne[0];
            }
            if (err) *err = "Tensor-only plan needs a Pos input or a 1-D/2-D Tensor input";
            return 0;
        }
        if (err) *err = "plan inputs need Tokens, Pos or Tensor";
        return 0;
    }

    int32_t bucket_for(int32_t m) const {
        for (int32_t b : batches) {
            if (b >= m) {
                return b;
            }
        }
        if (batches.empty() && m > 0 && m <= max_batch()) {
            // Every node is dynamic. A fixed encoder plan still has its
            // max-batch input tensors, so run the full bucket; a dynamic plan
            // was resolved to this m at load time (max_batch == m).
            return max_batch() > m ? max_batch() : m;
        }
        return 0;
    }

    bool load_plan(const std::string & path, ggml_cgraph * g, int32_t scope_m, int32_t ctx,
                   std::string * err) {
        // Safety rule: a plan load may replace the one loaded plan. Unload the
        // old plan completely first: executor, every node's Release/Reset,
        // all DMABUF and malloc regions, and all state caches. Never use the
        // plan filename as a resource namespace.
        reset_state();
        std::vector<gg::PlanIo> plan_io;
        if (!gg::ReadPlanIo(path, &plan_io, err)) {
            return false;
        }
        std::vector<gg::GraphIo> in_list;
        for (const gg::PlanIo & p : plan_io) {
            if (p.is_input) {
                in_list.push_back(p.io);
            }
        }
        const gg::GraphIo * tok_io = nullptr;
        const gg::GraphIo * pos_io = nullptr;
        const gg::GraphIo * kv_io = nullptr;
        for (const gg::GraphIo & io : in_list) {
            if (io.kind == gg::IoKind::Tokens) {
                tok_io = &io;
            } else if (io.kind == gg::IoKind::Pos) {
                pos_io = &io;
            } else if (io.kind == gg::IoKind::KvPool) {
                kv_io = &io;
            }
        }
        if (!tok_io && !pos_io) {
            bool has_tensor = false;
            for (const gg::GraphIo & io : in_list) {
                if (io.kind == gg::IoKind::Tensor) {
                    has_tensor = true;
                    break;
                }
            }
            if (!has_tensor) {
                *err = "plan inputs need Tokens, Pos or Tensor";
                return false;
            }
        }
        ggml_tensor * gtok = tok_io ? find_tensor(g, tok_io->external_name) : nullptr;
        if (tok_io && tok_io->required &&
            (!gtok || gtok->type != GGML_TYPE_I32 || gtok->ne[0] <= 0)) {
            *err = "ggml token input named by the plan is missing";
            return false;
        }
        if (gtok && (gtok->type != GGML_TYPE_I32 || gtok->ne[0] <= 0)) {
            *err = "ggml token input named by the plan is malformed";
            return false;
        }
        ggml_tensor * cache = kv_io ? find_tensor(g, kv_io->external_name) : nullptr;
        if (kv_io && (!cache || cache->type != GGML_TYPE_F16 || cache->ne[1] <= 0)) {
            *err = "ggml KV input named by the plan is missing or not F16";
            return false;
        }
        int32_t auto_m = 0;
        int32_t auto_ctx = 0;
        if (kv_io) {
            auto_m = 1;
            auto_ctx = (int32_t) cache->ne[1];
        } else {
            auto_m = infer_actual_m(g, in_list, err);
            if (auto_m <= 0) {
                return false;
            }
            auto_ctx = auto_m;
        }
        if (scope_m <= 0) scope_m = auto_m;
        if (ctx <= 0) ctx = auto_ctx;
        if (scope_m != auto_m || ctx != auto_ctx) {
            *err = "plan shape scope does not match the ggml graph";
            return false;
        }
        if (kv_io) {
            if (!cache->buffer ||
                !ggml_backend_adla_buffer_dmabuf(cache->buffer, &kv_fd, &kv_base, &kv_bytes)) {
                *err = "ggml KV cache is not an ADLA dmabuf";
                return false;
            }
            if (cache->data != kv_base) {
                *err = "ggml KV cache is not at the dmabuf base";
                return false;
            }
        } else {
            kv_fd = -1;
            kv_base = nullptr;
            kv_bytes = 0;
        }

        gg::Graph & graph = gg::Graph::Instance();
        graph.Reset();
        masks.clear();
        graph.SetShapeScope(scope_m, ctx);

        auto attach = [&](const std::string & name) -> std::unique_ptr<gg::ITensor> {
            const gg::GraphIo * io = nullptr;
            for (const gg::GraphIo & x : in_list) {
                if (x.tensor_name == name && x.kind != gg::IoKind::Weight) {
                    io = &x;
                    break;
                }
            }
            if (!io) {
                return nullptr;
            }
            gg::ITensor * pt = graph.Find(name);
            if (!pt) {
                return nullptr;
            }
            const std::vector<int32_t> shape = pt->shape();
            const size_t n = pt->elements();
            switch (io->kind) {
                case gg::IoKind::Tokens:
                    tokens.assign(n, 0);
                    return std::make_unique<gg::WrappedTensor>(
                        "tokens", gg::TensorDataType::I32, shape, gg::TensorRole::External,
                        tokens.data(), gg::TensorAllocType::Cpu);
                case gg::IoKind::Pos:
                    pos.assign(n, 0);
                    return std::make_unique<gg::WrappedTensor>(
                        "pos", gg::TensorDataType::I32, shape, gg::TensorRole::Input,
                        pos.data(), gg::TensorAllocType::Cpu);
                case gg::IoKind::Rows:
                    rows.assign(n, 0);
                    return std::make_unique<gg::WrappedTensor>(
                        "rows", gg::TensorDataType::I32, shape, gg::TensorRole::AuxRows,
                        rows.data(), gg::TensorAllocType::Cpu);
                case gg::IoKind::Mask: {
                    std::vector<float> & buf = masks[io->tensor_name];
                    buf.assign(n, -INFINITY);
                    return std::make_unique<gg::WrappedTensor>(
                        "mask_in", gg::TensorDataType::F32, shape, gg::TensorRole::External,
                        buf.data(), gg::TensorAllocType::Cpu);
                }
                case gg::IoKind::OutIds:
                    out_ids.assign(n, 0);
                    return std::make_unique<gg::WrappedTensor>(
                        "out_ids", gg::TensorDataType::I32, shape, gg::TensorRole::External,
                        out_ids.data(), gg::TensorAllocType::Cpu);
                case gg::IoKind::Mode:
                    mode.assign(n, 0);
                    return std::make_unique<gg::WrappedTensor>(
                        "mode", gg::TensorDataType::I32, shape, gg::TensorRole::Input,
                        mode.data(), gg::TensorAllocType::Cpu);
                case gg::IoKind::KvPool: {
                    const size_t need = gg::tensor_byte_size(gg::TensorDataType::F16, shape);
                    if (need == 0 || need != kv_bytes) {
                        return nullptr;
                    }
                    return gg::DmaTensor::Borrow("kv_cache_pool", gg::TensorDataType::F16,
                                                 shape, gg::TensorRole::Aux, kv_fd, kv_base,
                                                 kv_bytes);
                }
                case gg::IoKind::Tensor:
                case gg::IoKind::Weight:
                    break;
            }
            return nullptr;
        };

        if (!graph.LoadPlan(path, attach)) {
            *err = "plan load failed";
            graph.Reset();
            return false;
        }
        inputs = graph.inputs();
        outputs = graph.outputs();
        // Tensor inputs are filled by the generic bridge; the graph owns their
        // storage so the allocator can negotiate Host/DmaBuf from the bindings.
        for (const gg::GraphIo & io : inputs) {
            if (io.kind != gg::IoKind::Tensor) {
                continue;
            }
            gg::ITensor * pt = graph.Find(io.tensor_name);
            if (!pt || pt->role() != gg::TensorRole::Input) {
                *err = "plan Tensor input is not graph-owned (role Input): " + io.tensor_name;
                graph.Reset();
                return false;
            }
        }
        batches.clear();
        graph.QueryBatches(batches);
        const int32_t max_b = max_batch();
        batches.erase(std::remove_if(batches.begin(), batches.end(),
                                     [max_b](int32_t b) { return b <= 0 || b > max_b; }),
                      batches.end());

        // Weight inputs are not graph tensors: bind the raw ggml weight to the
        // node the IO entry names.
        for (const gg::GraphIo & io : inputs) {
            if (io.kind != gg::IoKind::Weight) {
                continue;
            }
            ggml_tensor * wt = find_tensor(g, io.external_name);
            gg::IComputeNode * node = graph.FindNode(io.tensor_name);
            gg::EmbedNode * embed = dynamic_cast<gg::EmbedNode *>(node);
            gg::EmbdNode * embd = dynamic_cast<gg::EmbdNode *>(node);
            // Embed/Embd read the ggml weight rows directly, so the buffer must be
            // host visible (GGUF mmap or a host weight buffer), never a device-only
            // buffer.
            if (!wt || !wt->data || !wt->buffer || !ggml_backend_buffer_is_host(wt->buffer) ||
                (!embed && !embd)) {
                *err = "plan weight input is not host-visible or target node is not embed/embd";
                graph.Reset();
                return false;
            }
            const bool ok = embed ? embed->SetWeight(wt->data, (int) wt->type, wt->ne[1],
                                                      wt->ne[0])
                                  : embd->SetWeight(wt->data, (int) wt->type, wt->ne[1],
                                                     wt->ne[0]);
            if (!ok) {
                *err = "plan weight rejected by node";
                graph.Reset();
                return false;
            }
        }

        executor = std::make_unique<gg::Executor>();
        if (!executor->Attach(&graph)) {
            *err = "executor attach failed";
            executor.reset();
            return false;
        }
        plan_path = path;
        loaded_m = scope_m;
        loaded_ctx = ctx;
        return true;
    }

    bool fill_mask_input(ggml_cgraph * g, const gg::GraphIo & io, int32_t actual_m,
                         int32_t ctx) {
        ggml_tensor * in_mask = find_tensor(g, io.external_name);
        auto it = masks.find(io.tensor_name);
        if (!in_mask || it == masks.end() || in_mask->ne[0] <= 0 ||
            in_mask->ne[1] != actual_m ||
            (in_mask->type != GGML_TYPE_F32 && in_mask->type != GGML_TYPE_F16)) {
            ADLA_LOG_ERROR("ADLA-plan: mask malformed M=%d\n", (int) actual_m);
            return false;
        }
        std::vector<float> & dst = it->second;
        if (ctx <= 0 || dst.size() < (size_t) actual_m * (size_t) ctx) {
            ADLA_LOG_ERROR("ADLA-plan: mask ctx=%d dst=%zu M=%d\n", (int) ctx, dst.size(),
                           (int) actual_m);
            return false;
        }
        const int64_t src_kv = in_mask->ne[0];
        const int32_t n_kv = (int32_t) std::min<int64_t>(src_kv, ctx);
        const size_t mask_elem = ggml_element_size(in_mask);
        std::vector<uint8_t> raw((size_t) src_kv * (size_t) actual_m * mask_elem);
        ggml_backend_tensor_get(in_mask, raw.data(), 0, raw.size());
        std::fill(dst.begin(), dst.end(), -INFINITY);
        for (int32_t q = 0; q < actual_m; q++) {
            for (int32_t j = 0; j < n_kv; j++) {
                const size_t off = ((size_t) q * (size_t) src_kv + (size_t) j) * mask_elem;
                float v;
                if (in_mask->type == GGML_TYPE_F32) {
                    std::memcpy(&v, raw.data() + off, sizeof(float));
                } else {
                    uint16_t h;
                    std::memcpy(&h, raw.data() + off, sizeof(uint16_t));
                    v = ggml_fp16_to_fp32((ggml_fp16_t) h);
                }
                dst[(size_t) q * (size_t) ctx + (size_t) j] = v;
            }
        }
        const int32_t max_b = (int32_t) (dst.size() / (size_t) ctx);
        for (int32_t q = actual_m; q < max_b; q++) {
            std::memcpy(&dst[(size_t) q * (size_t) ctx],
                        &dst[(size_t) (actual_m - 1) * (size_t) ctx],
                        (size_t) n_kv * sizeof(float));
        }
        return true;
    }

    bool fill_token_mask_input(ggml_cgraph * g, const gg::GraphIo & io, int32_t t,
                               int32_t actual_m, int32_t ctx) {
        ggml_tensor * in_mask = find_tensor(g, io.external_name);
        auto it = masks.find(io.tensor_name);
        if (!in_mask || it == masks.end() || in_mask->ne[0] <= 0 ||
            in_mask->ne[1] != actual_m ||
            (in_mask->type != GGML_TYPE_F32 && in_mask->type != GGML_TYPE_F16)) {
            return false;
        }
        std::vector<float> & dst = it->second;
        const int64_t src_kv = in_mask->ne[0];
        const int32_t n_kv = (int32_t) std::min<int64_t>(src_kv, ctx);
        if (ctx <= 0 || n_kv <= 0 || dst.size() < (size_t) actual_m * (size_t) ctx) {
            return false;
        }
        const size_t mask_elem = ggml_element_size(in_mask);
        std::vector<uint8_t> raw((size_t) src_kv * mask_elem);
        const size_t off_row = (size_t) t * (size_t) src_kv * mask_elem;
        ggml_backend_tensor_get(in_mask, raw.data(), off_row, raw.size());
        std::fill(dst.begin(), dst.end(), -INFINITY);
        for (int32_t j = 0; j < n_kv; j++) {
            const size_t off = (size_t) j * mask_elem;
            float v;
            if (in_mask->type == GGML_TYPE_F32) {
                std::memcpy(&v, raw.data() + off, sizeof(float));
            } else {
                uint16_t h;
                std::memcpy(&h, raw.data() + off, sizeof(uint16_t));
                v = ggml_fp16_to_fp32((ggml_fp16_t) h);
            }
            dst[(size_t) j] = v;
        }
        return true;
    }

    // The selected prelude output is renamed by the model: Qwen3.5 uses
    // model.input_embed, Gemma uses inp_scaled, others keep embd.
    ggml_tensor * selected_prelude(ggml_cgraph * g) const {
        ggml_tensor * sel = find_tensor(g, "model.input_embed");
        if (!sel) sel = find_tensor(g, "inp_scaled");
        if (!sel) sel = find_tensor(g, "embd");
        return sel;
    }

    // Selected prelude branch: 0 token, 1 raw embedding, 2 mixed.
    int32_t prelude_mode(ggml_cgraph * g) const {
        // A mixed ubatch has fewer token rows than total rows. This also
        // works when the selected output tensor name is overwritten by a model.
        ggml_tensor * mtok = find_tensor(g, "inp_mixed_tokens");
        ggml_tensor * itok = find_tensor(g, "inp_tokens");
        if (mtok && itok && mtok->ne[0] < itok->ne[0]) return 2;
        ggml_tensor * sel = selected_prelude(g);
        for (int d = 0; sel && d < 8; d++) {
            if (sel->op == GGML_OP_MUL || sel->op == GGML_OP_SCALE) {
                sel = sel->src[0];
            } else if (sel->op == GGML_OP_CONT || sel->op == GGML_OP_VIEW ||
                       sel->op == GGML_OP_RESHAPE) {
                sel = sel->view_src ? sel->view_src : sel->src[0];
            } else {
                break;
            }
        }
        if (sel && sel->op == GGML_OP_SET_ROWS) return 2;
        if (sel && sel->op == GGML_OP_GET_ROWS) return 0;
        // Raw embeddings select the input tensor directly. Qwen3.5 renames
        // inp_embd to model.input_embed, so inp_embd may not be findable by name
        // even though it is the selected prelude (leaf op NONE).
        if (sel && sel->op == GGML_OP_NONE) return 1;
        // Qwen3VL selects its prelude with ggml_build_forward_select; the
        // selected view hides the GET_ROWS op, so use the presence of the raw
        // inputs to tell token from raw-embedding batches.
        ggml_tensor * iembd = find_tensor(g, "inp_embd");
        if (iembd && !itok) return 1;
        if (itok && !iembd) return 0;
        return 1;
    }

    bool fill_embd_tail_input(gg::Graph & gr, ggml_cgraph * g, int32_t t) {
        ggml_tensor * src = find_tensor(g, "model.input_embed");
        if (!src) src = find_tensor(g, "embd");
        if (!src) src = find_tensor(g, "inp_embd");
        gg::ITensor * dst = gr.Find("embd");
        if (!src || !dst || src->type != GGML_TYPE_F32 || src->ne[1] <= t ||
            dst->type() != gg::TensorDataType::F32 || dst->shape().empty()) {
            return false;
        }
        const int64_t n_embd = dst->shape()[0];
        if (src->ne[0] != n_embd) return false;
        uint8_t * dp = (uint8_t *) dst->begin_write(0);
        if (!dp) return false;
        ggml_backend_tensor_get(src, dp, (size_t) t * (size_t) n_embd * sizeof(float),
                                (size_t) n_embd * sizeof(float));
        dst->end_readwrite();
        return true;
    }

    bool fill_inputs(ggml_cgraph * g, int32_t actual_m, int32_t ctx, int32_t n_outputs,
                     int32_t * active_outputs) {
        const gg::GraphIo * tok_io = input_of(gg::IoKind::Tokens);
        const gg::GraphIo * pos_io = input_of(gg::IoKind::Pos);
        const gg::GraphIo * rows_io = input_of(gg::IoKind::Rows);
        const gg::GraphIo * out_io = input_of(gg::IoKind::OutIds);
        const gg::GraphIo * mode_io = input_of(gg::IoKind::Mode);
        ggml_tensor * inp_tokens = find_tensor(g, tok_io ? tok_io->external_name : "");
        ggml_tensor * inp_pos = pos_io ? find_tensor(g, pos_io->external_name) : nullptr;
        ggml_tensor * in_rows = rows_io ? find_tensor(g, rows_io->external_name) : nullptr;
        ggml_tensor * in_out_ids = find_tensor(g, out_io ? out_io->external_name : "");
        const int32_t max_b = max_batch();
        if (max_b <= 0 || actual_m <= 0 || actual_m > max_b) {
            ADLA_LOG_ERROR("ADLA-plan: bad batch M=%d max=%d\n", (int) actual_m, (int) max_b);
            return false;
        }
        if (tok_io && tok_io->required && !inp_tokens) {
            return false;
        }
        if (inp_tokens && (inp_tokens->type != GGML_TYPE_I32 || inp_tokens->ne[0] < actual_m)) {
            return false;
        }
        if (mode_io && !mode.empty()) {
            mode[0] = prelude_mode(g);
        }
        // Pos is one plane for NORMAL/NEOX and four planes for Qwen3.5 IMROPE.
        // The plan carries the plane count in GraphIo.count, or its pos tensor
        // is 4 x the token extent. The ggml inp_pos is plane-major with
        // actual_m stride, the plan tensor uses the plan max-batch stride.
        int32_t pos_planes = 1;
        if (pos_io && pos_io->count > 0) {
            pos_planes = pos_io->count;
        } else if (pos_io && pos.size() == (size_t) 4 * (size_t) max_b) {
            pos_planes = 4;
        }
        if (pos_planes != 1 && pos_planes != 4) {
            ADLA_LOG_ERROR("ADLA-plan: unsupported Pos plane count %d\n", (int) pos_planes);
            return false;
        }
        if (pos_io && pos.size() < (size_t) pos_planes * (size_t) max_b) {
            ADLA_LOG_ERROR("ADLA-plan: plan pos tensor holds %zu int32, need %zu for %zu tokens\n",
                           pos.size(), (size_t) pos_planes * (size_t) max_b, (size_t) max_b);
            return false;
        }
        if (!rows.empty() && rows.size() < (size_t) max_b) {
            return false;
        }
        if (inp_pos && (inp_pos->type != GGML_TYPE_I32 ||
                        inp_pos->ne[0] < (int64_t) actual_m * pos_planes)) {
            return false;
        }
        if (in_rows && (in_rows->type != GGML_TYPE_I64 || in_rows->ne[0] < actual_m)) {
            return false;
        }
        // A prefill ubatch that carries no output row has an empty out_ids
        // tensor (ne[0] == 0) or no out_ids at all. Run LMH on the last row as a
        // dummy; llama.cpp ignores result_output for that ubatch.
        const int64_t out_count = in_out_ids ? in_out_ids->ne[0] : 0;
        if (in_out_ids && in_out_ids->type != GGML_TYPE_I32) {
            return false;
        }
        if (out_count > (int64_t) n_outputs) {
            return false;  // more output rows than the plan's one-row LMH tail
        }
        const int32_t n_out = (int32_t) out_count;

        std::vector<int32_t> tok((size_t) actual_m);
        std::vector<int32_t> p((size_t) actual_m);
        std::vector<int32_t> p_raw((size_t) actual_m * (size_t) pos_planes);
        std::vector<int64_t> kidx((size_t) actual_m);
        std::vector<int32_t> oid((size_t) std::max(1, n_outputs));
        if (inp_tokens) {
            ggml_backend_tensor_get(inp_tokens, tok.data(), 0,
                                    (size_t) actual_m * sizeof(int32_t));
        }
        if (inp_pos) {
            ggml_backend_tensor_get(inp_pos, p_raw.data(), 0,
                                    (size_t) actual_m * (size_t) pos_planes * sizeof(int32_t));
        } else {
            for (int32_t pl = 0; pl < pos_planes; pl++) {
                for (int32_t i = 0; i < actual_m; i++) {
                    p_raw[(size_t) pl * actual_m + (size_t) i] = (pl == 3) ? 0 : i;
                }
            }
        }
        for (int32_t i = 0; i < actual_m; i++) p[(size_t) i] = p_raw[(size_t) i];
        if (in_rows) {
            ggml_backend_tensor_get(in_rows, kidx.data(), 0,
                                    (size_t) actual_m * sizeof(int64_t));
            for (int32_t i = 0; i < actual_m; i++) {
                if (kidx[(size_t) i] < 0 || kidx[(size_t) i] >= ctx) {
                    ADLA_LOG_ERROR("ADLA-plan: row index[%d]=%lld outside [0,%d)\n", (int) i,
                                   (long long) kidx[(size_t) i], (int) ctx);
                    return false;
                }
            }
        } else {
            for (int32_t i = 0; i < actual_m; i++) kidx[(size_t) i] = i;
        }
        if (n_out > 0) {
            ggml_backend_tensor_get(in_out_ids, oid.data(), 0,
                                    (size_t) n_out * sizeof(int32_t));
        }

        const int32_t pad_token = tok.empty() ? 0 : tok[(size_t) (actual_m - 1)];
        const int32_t pad_row = (int32_t) kidx[(size_t) (actual_m - 1)];
        for (int32_t i = 0; i < max_b; i++) {
            if (!tokens.empty()) {
                if (i < actual_m) {
                    tokens[(size_t) i] = tok[(size_t) i];
                } else {
                    tokens[(size_t) i] = pad_token;
                }
            }
            if (!rows.empty()) {
                rows[(size_t) i] = (int32_t) ((i < actual_m) ? kidx[(size_t) i] : pad_row);
            }
            if (!pos.empty()) {
                for (int32_t pl = 0; pl < pos_planes; pl++) {
                    const int32_t src = (i < actual_m) ? i : (actual_m - 1);
                    pos[(size_t) pl * (size_t) max_b + (size_t) i] =
                        p_raw[(size_t) pl * (size_t) actual_m + (size_t) src];
                }
            }
        }
        for (int32_t i = 0; i < (int32_t) out_ids.size(); i++) {
            out_ids[(size_t) i] = (i < n_out) ? oid[(size_t) i] : (actual_m - 1);
        }
        *active_outputs = n_out;
        for (const gg::GraphIo & io : inputs) {
            if (io.kind == gg::IoKind::Mask && !fill_mask_input(g, io, actual_m, ctx)) {
                return false;
            }
        }
        return true;
    }

    // One decode-shaped step of a prefill ubatch. Qwen3.5 GDN groups are
    // recurrent: a padded M=64 run would advance the state with pad tokens, so
    // a GDN plan runs the non-64 tail token by token (M=1), exactly like the old
    // engine's chunk + decode tail. The plan tensors stay max-batch shaped; the
    // first row carries this token, the KV row comes from attn_inp_k_idxs.
    bool fill_token_inputs(ggml_cgraph * g, int32_t t, int32_t actual_m, int32_t ctx) {
        const gg::GraphIo * tok_io = input_of(gg::IoKind::Tokens);
        const gg::GraphIo * pos_io = input_of(gg::IoKind::Pos);
        const gg::GraphIo * rows_io = input_of(gg::IoKind::Rows);
        ggml_tensor * inp_tokens = find_tensor(g, tok_io ? tok_io->external_name : "");
        ggml_tensor * inp_pos = pos_io ? find_tensor(g, pos_io->external_name) : nullptr;
        ggml_tensor * in_rows = rows_io ? find_tensor(g, rows_io->external_name) : nullptr;
        if (!inp_tokens || inp_tokens->type != GGML_TYPE_I32 || inp_tokens->ne[0] <= t) {
            return false;
        }
        int32_t pos_planes = 1;
        if (pos_io && pos_io->count > 0) {
            pos_planes = pos_io->count;
        } else if (pos_io && !tokens.empty() &&
                   pos.size() == (size_t) 4 * tokens.size()) {
            pos_planes = 4;
        }
        if (pos_planes != 1 && pos_planes != 4) {
            return false;
        }
        if (inp_pos && (inp_pos->type != GGML_TYPE_I32 ||
                        inp_pos->ne[0] < (int64_t) actual_m * pos_planes)) {
            return false;
        }
        if (in_rows && (in_rows->type != GGML_TYPE_I64 || in_rows->ne[0] <= t)) {
            return false;
        }

        int32_t tok = 0;
        ggml_backend_tensor_get(inp_tokens, &tok, (size_t) t * sizeof(int32_t), sizeof(int32_t));
        std::vector<int32_t> p_raw((size_t) actual_m * (size_t) pos_planes, 0);
        if (inp_pos) {
            ggml_backend_tensor_get(inp_pos, p_raw.data(), 0,
                                    p_raw.size() * sizeof(int32_t));
        } else {
            for (int32_t pl = 0; pl < pos_planes; pl++) {
                for (int32_t i = 0; i < actual_m; i++) {
                    p_raw[(size_t) pl * actual_m + (size_t) i] = (pl == 3) ? 0 : i;
                }
            }
        }
        int64_t kidx = (int64_t) t;
        if (in_rows) {
            ggml_backend_tensor_get(in_rows, &kidx, (size_t) t * sizeof(int64_t),
                                    sizeof(int64_t));
            if (kidx < 0 || kidx >= ctx) {
                ADLA_LOG_ERROR("ADLA-plan: row index[%d]=%lld outside [0,%d)\n", (int) t,
                               (long long) kidx, (int) ctx);
                return false;
            }
        }
        const int32_t max_b = (int32_t) tokens.size();
        if (!tokens.empty()) tokens[0] = tok;
        if (!pos.empty()) {
            for (int32_t pl = 0; pl < pos_planes; pl++) {
                pos[(size_t) pl * (size_t) max_b] = p_raw[(size_t) pl * actual_m + (size_t) t];
            }
        }
        if (!rows.empty()) rows[0] = (int32_t) kidx;
        std::fill(out_ids.begin(), out_ids.end(), 0);
        for (const gg::GraphIo & io : inputs) {
            if (io.kind == gg::IoKind::Mask &&
                !fill_token_mask_input(g, io, t, actual_m, ctx)) {
                return false;
            }
        }
        return true;
    }

    // A new sequence starts at position 0. The old engine detects this from the
    // ggml state canary row; the plan owns its GDN state, so it zeroes the S/cS
    // pairs here before the first token runs.
    bool new_sequence_start(ggml_cgraph * g) const {
        const gg::GraphIo * pos_io = input_of(gg::IoKind::Pos);
        ggml_tensor * inp_pos = pos_io ? find_tensor(g, pos_io->external_name) : nullptr;
        if (!inp_pos || inp_pos->type != GGML_TYPE_I32 || inp_pos->ne[0] <= 0) {
            return false;
        }
        int32_t p0 = 0;
        ggml_backend_tensor_get(inp_pos, &p0, 0, sizeof(int32_t));
        return p0 == 0;
    }

    int32_t output_row(ggml_tensor * in_out_ids, int32_t actual_m) const {
        if (!in_out_ids || in_out_ids->type != GGML_TYPE_I32 ||
            in_out_ids->ne[0] <= 0) {
            return actual_m - 1;
        }
        int32_t row = actual_m - 1;
        ggml_backend_tensor_get(in_out_ids, &row, 0, sizeof(int32_t));
        if (row < 0 || row >= actual_m) {
            return actual_m - 1;
        }
        return row;
    }

    // llama-perplexity asks for logits of every token in the ubatch, but the
    // LMH artifact has one row. Run the layer/MLP prefix once, then gather and
    // run LMH row by row into the ggml result_output tensor.
    bool run_multi_logits(ggml_cgraph * g, int32_t actual_m, int32_t bucket,
                          bool new_sequence, int64_t out_count, ggml_tensor * in_out_ids) {
        gg::Graph & graph = gg::Graph::Instance();
        const std::vector<gg::Step> & steps = graph.steps();
        int32_t gather_step = -1;
        int32_t lmh_step = -1;
        for (size_t i = 0; i < steps.size(); i++) {
            const std::string & name = steps[i].node->name();
            if (name == "gather") gather_step = (int32_t) i;
            if (name == "lmh") lmh_step = (int32_t) i;
        }
        if (gather_step < 0 || lmh_step <= gather_step) {
            ADLA_LOG_ERROR("ADLA-plan: multi-output logits need gather/lmh steps\n");
            return false;
        }
        std::vector<int32_t> oid((size_t) out_count);
        ggml_backend_tensor_get(in_out_ids, oid.data(), 0,
                                (size_t) out_count * sizeof(int32_t));
        ggml_tensor * out = find_plan_output(g, "result_output");
        gg::ITensor * logits = graph.Find("logits");
        if (!out || !logits || out->type != GGML_TYPE_F32 && out->type != GGML_TYPE_F16) {
            ADLA_LOG_ERROR("ADLA-plan: multi-output result_output is missing or has a bad type\n");
            return false;
        }
        const int64_t vocab = out->ne[0];
        if (vocab <= 0 || logits->elements() != (size_t) vocab ||
            out->ne[1] < out_count) {
            ADLA_LOG_ERROR("ADLA-plan: multi-output shape mismatch: out=[%lld,%lld] "
                           "plan_logits=%zu\n", (long long) out->ne[0],
                           (long long) out->ne[1], logits->elements());
            return false;
        }
        executor->SetBridge(nullptr);
        if (!executor->Run(bucket, actual_m, gather_step, new_sequence, 0, false)) {
            ADLA_LOG_ERROR("ADLA-plan: multi-output prefix run failed M=%d\n", (int) actual_m);
            return false;
        }
        for (int64_t j = 0; j < out_count; j++) {
            out_ids[0] = oid[(size_t) j];
            if (!executor->Run(1, 1, lmh_step + 1, false, gather_step, false)) {
                ADLA_LOG_ERROR("ADLA-plan: multi-output LMH run failed row=%lld\n",
                               (long long) j);
                return false;
            }
            const void * lp = logits->begin_read(0);
            if (!lp) {
                return false;
            }
            if (out->type == GGML_TYPE_F32) {
                float * d = (float *) out->data + (size_t) j * (size_t) vocab;
                if (logits->type() == gg::TensorDataType::F16) {
                    const uint16_t * s = (const uint16_t *) lp;
                    for (int64_t i = 0; i < vocab; i++) {
                        d[i] = ggml_fp16_to_fp32((ggml_fp16_t) s[i]);
                    }
                } else if (logits->type() == gg::TensorDataType::F32) {
                    std::memcpy(d, lp, (size_t) vocab * sizeof(float));
                } else {
                    logits->end_readwrite();
                    return false;
                }
            } else {
                uint16_t * d = (uint16_t *) out->data + (size_t) j * (size_t) vocab;
                if (logits->type() == gg::TensorDataType::F16) {
                    std::memcpy(d, lp, (size_t) vocab * sizeof(uint16_t));
                } else if (logits->type() == gg::TensorDataType::F32) {
                    const float * s = (const float *) lp;
                    for (int64_t i = 0; i < vocab; i++) {
                        d[i] = ggml_fp32_to_fp16(s[i]);
                    }
                } else {
                    logits->end_readwrite();
                    return false;
                }
            }
            logits->end_readwrite();
        }
        return true;
    }

    adla_exec_result execute(ggml_cgraph * g, int32_t * handled_nodes) {
        if (handled_nodes) *handled_nodes = 0;
        const std::string path = find_plan(g);
        if (path.empty()) {
            ADLA_LOG_ERROR("ADLA-plan: no plan (<output_dir>/<model>.plan)\n");
            return ADLA_EXEC_FAILED;
        }
        gg::Graph & graph = gg::Graph::Instance();
        if (path != plan_path || !executor) {
            std::string err;
            if (!load_plan(path, g, 0, 0, &err)) {
                ADLA_LOG_ERROR("ADLA-plan: '%s': %s\n", path.c_str(), err.c_str());
                reset_state();
                return ADLA_EXEC_FAILED;
            }
        }
        const gg::GraphIo * tok_io = input_of(gg::IoKind::Tokens);
        const gg::GraphIo * kv_io = input_of(gg::IoKind::KvPool);
        std::string m_err;
        const int32_t actual_m = infer_actual_m(g, inputs, &m_err);
        if (actual_m <= 0) {
            ADLA_LOG_ERROR("ADLA-plan: cannot determine token extent for plan '%s': %s\n",
                           path.c_str(), m_err.c_str());
            return ADLA_EXEC_FAILED;
        }
        int32_t ctx = actual_m;
        if (kv_io) {
            ggml_tensor * cache_k = find_tensor(g, kv_io->external_name);
            if (!cache_k) {
                ADLA_LOG_ERROR("ADLA-plan: KV input named by plan '%s' is missing\n", path.c_str());
                return ADLA_EXEC_FAILED;
            }
            ctx = (int32_t) cache_k->ne[1];
        }
        const int32_t scope_m = kv_io ? 1 : actual_m;
        if (ctx != loaded_ctx || scope_m != loaded_m) {
            std::string err;
            if (!load_plan(path, g, scope_m, ctx, &err)) {
                ADLA_LOG_ERROR("ADLA-plan: '%s': %s\n", path.c_str(), err.c_str());
                reset_state();
                return ADLA_EXEC_FAILED;
            }
            // load_plan unloaded and rebuilt the graph: refresh input pointers.
            tok_io = input_of(gg::IoKind::Tokens);
            kv_io = input_of(gg::IoKind::KvPool);
        }
        // A fixed encoder plan pads M to its max batch. A dynamic encoder plan
        // resolves M to actual_m when loaded, so its mask rows are actual_m wide.
        int32_t fill_ctx = ctx;
        if (!kv_io) {
            fill_ctx = std::max(fill_ctx, max_batch());
        }
        const int32_t bucket = bucket_for(actual_m);
        if (actual_m <= 0 || actual_m > max_batch()) {
            ADLA_LOG_ERROR("ADLA-plan: M=%d exceeds plan max batch %d; lower -ub to a "
                           "compiled bucket (Qwen3.5 GDN groups compile M=1/64)\n",
                           (int) actual_m, (int) max_batch());
            return ADLA_EXEC_FAILED;
        }
        if (bucket <= 0) {
            ADLA_LOG_ERROR("ADLA-plan: M=%d has no supported bucket in plan '%s' (max %d); "
                           "lower -ub to a compiled bucket (Qwen3.5 GDN groups compile M=1/64)\n",
                           (int) actual_m, path.c_str(), (int) max_batch());
            return ADLA_EXEC_FAILED;
        }
        // FA slices read up to the largest BN for the Q bucket. Requiring C to
        // be a multiple of that BN keeps every slice grid inside the KV cache.
        int32_t fa_ctx_multiple = 0;
        for (const gg::Step & st : graph.steps()) {
            gg::FaNpuNode * fa = dynamic_cast<gg::FaNpuNode *>(st.node);
            if (fa != nullptr) {
                const int32_t need = fa->max_bn_for_batch(bucket);
                if (need > fa_ctx_multiple) {
                    fa_ctx_multiple = need;
                }
            }
        }
        if (fa_ctx_multiple > 0 && ctx % fa_ctx_multiple != 0) {
            ADLA_LOG_ERROR("ADLA-plan: FA ctx=%d must be a multiple of BN=%d for M=%d "
                           "(bucket=%d); use a compatible -c\n", (int) ctx,
                           (int) fa_ctx_multiple, (int) actual_m, (int) bucket);
            reset_state();
            return ADLA_EXEC_FAILED;
        }
        const bool new_sequence = new_sequence_start(g);
        if (new_sequence) {
            ADLA_LOG_INFO("ADLA-plan: new sequence at position 0\n");
        }
        const int32_t n_outputs = (int32_t) out_ids.size();
        const gg::GraphIo * out_io0 = input_of(gg::IoKind::OutIds);
        ggml_tensor * in_out_ids0 = find_tensor(g, out_io0 ? out_io0->external_name : "");
        const int64_t out_count0 = in_out_ids0 ? in_out_ids0->ne[0] : 0;
        // A recurrent plan cannot pad a partial prefill batch: the state would
        // consume the pad tokens. Run the tail one token at a time, the same
        // split the old engine uses (M=64 chunks + M=1 tail).
        const bool recurrent = graph.recurrent();
        const bool token_tail = recurrent && tok_io && actual_m > 1 && actual_m != bucket;
        int32_t active_outputs = 0;
        int32_t tail_step = -1;
        int32_t tail_out = actual_m - 1;
        int32_t tail_mode = 0;
        if (token_tail) {
            // Tail rows run one at a time; the prelude branch is still the
            // selected one (tokens for text, raw embeddings for image chunks).
            tail_mode = prelude_mode(g);
            if (!mode.empty()) {
                mode[0] = tail_mode;
            }
            if (tail_mode == 2) {
                ADLA_LOG_ERROR("ADLA-plan: mixed prelude tail is not supported M=%d\n",
                               (int) actual_m);
                reset_state();
                return ADLA_EXEC_FAILED;
            }
            // A prompt-only prefill ubatch has no output row (result_output is
            // zero-sized); only write logits when llama asked for one.
            const gg::GraphIo * out_io = input_of(gg::IoKind::OutIds);
            ggml_tensor * in_out_ids = find_tensor(g, out_io ? out_io->external_name : "");
            const int64_t out_count = in_out_ids ? in_out_ids->ne[0] : 0;
            std::fill(out_ids.begin(), out_ids.end(), 0);
            active_outputs = out_count > 0 ? 1 : 0;
            tail_step = graph.tail_start();
            if (tail_step <= 0 || tail_step >= (int32_t) graph.steps().size()) {
                tail_step = -1;
            }
            tail_out = output_row(in_out_ids, actual_m);
        } else if (!fill_inputs(g, actual_m, fill_ctx,
                                out_count0 > n_outputs ? (int32_t) out_count0 : n_outputs,
                                &active_outputs)) {
            ADLA_LOG_ERROR("ADLA-plan: inputs missing or malformed for M=%d\n", (int) actual_m);
            reset_state();
            return ADLA_EXEC_FAILED;
        }
        if (!token_tail && out_count0 > n_outputs && in_out_ids0) {
            const bool ok = run_multi_logits(g, actual_m, bucket, new_sequence,
                                             out_count0, in_out_ids0);
            if (!ok) {
                reset_state();
                return ADLA_EXEC_FAILED;
            }
            if (handled_nodes) *handled_nodes = g->n_nodes;
            return ADLA_EXEC_OK;
        }
        gg::GgmlGraphBridge bridge(graph);
        ggml_context * dummy_ctx = nullptr;
        // Generic Graph.io Tensor inputs are read by the executor's bridge.
        // The graph owns the destination tensor, so the allocator negotiates
        // Host or DmaBuf from the node bindings and the bridge copies the ggml
        // tensor (F32/F16 conversion included) into it before the run.
        for (const gg::GraphIo & io : inputs) {
            if (io.kind != gg::IoKind::Tensor) {
                continue;
            }
            if (io.external_name == "inp_embd" && !mode.empty() && mode[0] != 1) {
                // Token-only (or mixed) prelude leaves the optional embd branch
                // unselected; it can be a non-contiguous graph view.
                continue;
            }
            if (token_tail && tail_mode == 1 && io.external_name == "inp_embd") {
                continue; // filled row by row below
            }
            ggml_tensor * src = find_tensor(g, io.external_name);
            if (io.external_name == "inp_embd" && mode.size() && mode[0] == 1) {
                // In the raw-embd path the selected input tensor is renamed by
                // llama-graph; inp_embd can be an unselected branch leaf.
                bool has_mixed = false;
                for (const gg::GraphIo & mi : inputs) {
                    if (mi.tensor_name == "mixed_embd") {
                        has_mixed = true;
                    }
                }
                ggml_tensor * sel = selected_prelude(g);
                if (sel && has_mixed) {
                    src = sel;
                } else if (!src && sel) {
                    // The selected tensor is inp_embd renamed to model.input_embed.
                    src = sel;
                }
            }
            if (!src && !io.required) {
                // Optional dual-mode prelude input; the token path uses it only
                // when present.
                continue;
            }
            if (!src || (src->type != GGML_TYPE_F32 && src->type != GGML_TYPE_F16 &&
                         src->type != GGML_TYPE_I32 && src->type != GGML_TYPE_I64)) {
                ADLA_LOG_ERROR("ADLA-plan: Tensor input '%s' (%s) is missing or has a bad type\n",
                               io.tensor_name.c_str(), io.external_name.c_str());
                return ADLA_EXEC_FAILED;
            }
            if (!ggml_is_contiguous(src)) {
                ADLA_LOG_ERROR("ADLA-plan: Tensor input '%s' (%s) is not contiguous\n",
                               io.tensor_name.c_str(), io.external_name.c_str());
                return ADLA_EXEC_FAILED;
            }
            if (src->type == GGML_TYPE_F32 || src->type == GGML_TYPE_F16) {
                bridge.AddInput(io.external_name, src);
                continue;
            }
            // Integer Tensor inputs carry the mixed prelude index arrays
            // (inp_mixed_tokens / inp_mixed_slots). They are graph-owned; copy
            // padded rows and mark unused slots with -1 so the node can stop.
            gg::ITensor * dst = graph.Find(io.tensor_name);
            if (!dst || dst->role() != gg::TensorRole::Input) {
                ADLA_LOG_ERROR("ADLA-plan: integer Tensor input '%s' is not graph-owned\n",
                               io.tensor_name.c_str());
                return ADLA_EXEC_FAILED;
            }
            const size_t dst_bytes = dst->bytes();
            const size_t src_bytes = ggml_nbytes(src);
            const bool slots = io.external_name == "inp_mixed_slots";
            uint8_t * dp = (uint8_t *) dst->begin_write(0);
            if (!dp) {
                return ADLA_EXEC_FAILED;
            }
            if (slots) {
                std::memset(dp, 0xFF, dst_bytes);   // all -1
            } else {
                std::memset(dp, 0, dst_bytes);
            }
            const size_t n = std::min(dst_bytes, src_bytes);
            if (n > 0) {
                ggml_backend_tensor_get(src, dp, 0, n);
            }
            dst->end_readwrite();
        }
        const bool has_out_ids = input_of(gg::IoKind::OutIds) != nullptr;
        int32_t tail_start = 0;
        for (const gg::GraphIo & io : outputs) {
            gg::ITensor * gt = graph.Find(io.tensor_name);
            ggml_tensor * out = find_plan_output(g, io.external_name);
            const bool prefix_out = gt && out &&
                (io.external_name == "result_embd" || io.external_name == "result_embd_pooled") &&
                ggml_nelements(out) > 0 && ggml_nelements(out) <= (int64_t) gt->elements();
            const bool size_ok = gt && out &&
                (ggml_nelements(out) == (int64_t) gt->elements() || prefix_out);
            if (size_ok) {
                bridge.AddOutput(io.external_name, out);
                const int32_t idx = node_index_of(g, out);
                if (idx >= 0) {
                    tail_start = std::max(tail_start, idx + 1);
                }
            } else if (has_out_ids && active_outputs == 0 && gt) {
                // A prefill ubatch without an output row still runs the LMH tail.
                // Give the bridge a scratch destination so the graph output has
                // somewhere to land; llama.cpp does not read it.
                if (!dummy_ctx) {
                    ggml_init_params dp = { (size_t) gt->elements() * sizeof(float) +
                                            (size_t) 4u * 1024u * 1024u,
                                            nullptr, false };
                    dummy_ctx = ggml_init(dp);
                    if (!dummy_ctx) {
                        ADLA_LOG_ERROR("ADLA-plan: dummy output context failed\n");
                        reset_state();
                        return ADLA_EXEC_FAILED;
                    }
                }
                ggml_tensor * dummy = ggml_new_tensor_1d(dummy_ctx, GGML_TYPE_F32,
                                                        gt->elements());
                if (!dummy) {
                    ADLA_LOG_ERROR("ADLA-plan: dummy output tensor failed\n");
                    ggml_free(dummy_ctx);
                    reset_state();
                    return ADLA_EXEC_FAILED;
                }
                bridge.AddOutput(io.external_name, dummy);
            } else if (io.required && (active_outputs > 0 || !has_out_ids)) {
                ADLA_LOG_ERROR("ADLA-plan: required output '%s' (%s) missing or wrong size: "
                               "ggml=%p elements=%lld plan=%zu\n",
                               io.tensor_name.c_str(), io.external_name.c_str(),
                               (const void *) out,
                               out ? (long long) ggml_nelements(out) : -1LL,
                               gt ? gt->elements() : (size_t) 0);
                if (dummy_ctx) ggml_free(dummy_ctx);
                reset_state();
                return ADLA_EXEC_FAILED;
            }
        }
        // The plan ends at its output tensor. Any cgraph nodes after that
        // node are ggml's tail (pooling, sampling) and run outside the plan.
        int32_t handled = g->n_nodes;
        if (!(has_out_ids && active_outputs == 0) && tail_start > 0) {
            handled = std::min(tail_start, g->n_nodes);
        }
        executor->SetBridge(&bridge);
        bool run_ok = true;
        if (token_tail) {
            for (int32_t t = 0; t < actual_m && run_ok; t++) {
                if (!fill_token_inputs(g, t, actual_m, fill_ctx)) {
                    ADLA_LOG_ERROR("ADLA-plan: token inputs missing or malformed at t=%d M=%d\n",
                                   (int) t, (int) actual_m);
                    run_ok = false;
                    break;
                }
                if (tail_mode == 1 && !fill_embd_tail_input(graph, g, t)) {
                    ADLA_LOG_ERROR("ADLA-plan: embd tail row missing at t=%d M=%d\n",
                                   (int) t, (int) actual_m);
                    run_ok = false;
                    break;
                }
                const bool full = tail_step < 0 || t == tail_out;
                if (!executor->Run(1, 1, full ? -1 : tail_step,
                                   new_sequence && t == 0)) {
                    ADLA_LOG_ERROR("ADLA-plan: graph token run failed at t=%d M=%d B=1 C=%d\n",
                                   (int) t, (int) actual_m, (int) ctx);
                    run_ok = false;
                    break;
                }
            }
        } else {
            run_ok = executor->Run(bucket, actual_m, -1, new_sequence);
        }
        if (!run_ok) {
            ADLA_LOG_ERROR("ADLA-plan: graph run failed M=%d B=%d C=%d\n", (int) actual_m,
                           (int) bucket, (int) ctx);
            if (dummy_ctx) ggml_free(dummy_ctx);
            return ADLA_EXEC_FAILED;
        }
        if (dummy_ctx) {
            ggml_free(dummy_ctx);
            dummy_ctx = nullptr;
        }
        if (handled_nodes) *handled_nodes = handled;
        return ADLA_EXEC_OK;
    }
};

PlanRuntime & runtime() {
    static PlanRuntime r;
    return r;
}

}  // namespace

adla_exec_result adla_graph_plan_execute(ggml_cgraph * g, int32_t * handled_nodes) {
    return runtime().execute(g, handled_nodes);
}

void adla_graph_plan_shutdown() {
    runtime().reset_state();
    gg::Graph::Shutdown();
}
