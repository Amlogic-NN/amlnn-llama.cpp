// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

// ggml bridge for the model-agnostic graph Executor.
//
// The graph keeps no ggml type. This bridge maps a named graph IO tensor to a
// ggml tensor and converts F16/F32 on the way, so the lmhead result (external
// "result_output") is written back into the ggml result tensor the model graph
// already uses.

#ifndef ADLA_GRAPH_GGML_BRIDGE_H
#define ADLA_GRAPH_GGML_BRIDGE_H

#include "executor.h"
#include "graph.h"
#include "tensor.h"
#include "ggml.h"

#include <algorithm>
#include <cstring>
#include <map>

namespace ggml_adla::graph {

// Runtime graph context C: the KV cache capacity, not the current mask length.
// In llama.cpp this is llama_n_ctx_seq(ctx) and equals the ne[1] of cache_k_l /
// cache_v_l (the KV tensors are [n_embd, kv_size, n_stream]). The
// attn_inp_kq_mask ne[0] is the current n_kv (used length padded to 256), which
// can be smaller than the capacity; do not use it for C.
inline int32_t graph_ctx_from_ggml_cache(const ggml_tensor * cache_k) {
    return cache_k != nullptr ? (int32_t) cache_k->ne[1] : 0;
}

class GgmlGraphBridge final : public IGraphBridge {
public:
    explicit GgmlGraphBridge(Graph & graph) : graph_(graph) {}

    void AddInput(const std::string & external_name, ggml_tensor * tensor) {
        inputs_[external_name] = tensor;
    }
    void AddOutput(const std::string & external_name, ggml_tensor * tensor) {
        outputs_[external_name] = tensor;
    }

    bool Read(const GraphIo & io, void * dst, size_t bytes) override {
        auto it = inputs_.find(io.external_name);
        if (it == inputs_.end()) {
            return !io.required;
        }
        return copy_in(it->second, io, dst, bytes);
    }

    bool Write(const GraphIo & io, const void * src, size_t bytes) override {
        auto it = outputs_.find(io.external_name);
        if (it == outputs_.end()) {
            return !io.required;
        }
        return copy_out(it->second, io, src, bytes);
    }

    bool SyncIn(const GraphIo &) override { return true; }
    bool SyncOut(const GraphIo &) override { return true; }

private:
    bool copy_in(ggml_tensor * src, const GraphIo & io, void * dst, size_t bytes) {
        ITensor * graph_t = graph_.Find(io.tensor_name);
        if (src == nullptr || graph_t == nullptr || dst == nullptr) {
            return false;
        }
        const size_t elem = (size_t) tensor_element_size(graph_t->type());
        if (elem == 0 || bytes % elem != 0) {
            return false;
        }
        const size_t need = bytes / elem;
        const size_t avail = (size_t) ggml_nelements(src);
        if (need == 0 || avail == 0) {
            return false;
        }
        // A dynamic-M plan tensor is max-batch sized; the ggml input only has
        // the current M rows. Copy what is present; rows beyond M are not read.
        const size_t n = std::min(need, avail);
        switch (src->type) {
            case GGML_TYPE_F32: {
                const float * s = (const float *) ggml_get_data(src);
                if (graph_t->type() == TensorDataType::F16) {
                    uint16_t * d = (uint16_t *) dst;
                    for (size_t i = 0; i < n; i++) {
                        d[i] = ggml_fp32_to_fp16(s[i]);
                    }
                    return true;
                }
                if (graph_t->type() == TensorDataType::F32) {
                    std::memcpy(dst, s, n * sizeof(float));
                    return true;
                }
                return false;
            }
            case GGML_TYPE_F16: {
                const uint16_t * s = (const uint16_t *) ggml_get_data(src);
                if (graph_t->type() == TensorDataType::F16) {
                    std::memcpy(dst, s, n * sizeof(uint16_t));
                    return true;
                }
                if (graph_t->type() == TensorDataType::F32) {
                    float * d = (float *) dst;
                    for (size_t i = 0; i < n; i++) {
                        d[i] = ggml_fp16_to_fp32((ggml_fp16_t) s[i]);
                    }
                    return true;
                }
                return false;
            }
            default:
                return false;
        }
    }

    bool copy_out(ggml_tensor * dst, const GraphIo & io, const void * src, size_t bytes) {
        ITensor * graph_t = graph_.Find(io.tensor_name);
        if (dst == nullptr || graph_t == nullptr || src == nullptr) {
            return false;
        }
        const size_t elem = (size_t) tensor_element_size(graph_t->type());
        if (elem == 0 || bytes % elem != 0) {
            return false;
        }
        size_t n = bytes / elem;
        if (ggml_nelements(dst) < (int64_t) n) {
            // A fixed-batch encoder plan pads result_embd to the artifact
            // bucket; the ggml output holds only the real rows. Copy that prefix.
            if (io.external_name != "result_embd" && io.external_name != "result_embd_pooled") {
                return false;
            }
            n = (size_t) ggml_nelements(dst);
        }
        switch (dst->type) {
            case GGML_TYPE_F32: {
                float * d = (float *) ggml_get_data(dst);
                if (graph_t->type() == TensorDataType::F16) {
                    const uint16_t * s = (const uint16_t *) src;
                    for (size_t i = 0; i < n; i++) {
                        d[i] = ggml_fp16_to_fp32((ggml_fp16_t) s[i]);
                    }
                    return true;
                }
                if (graph_t->type() == TensorDataType::F32) {
                    std::memcpy(d, src, n * sizeof(float));
                    return true;
                }
                return false;
            }
            case GGML_TYPE_F16: {
                uint16_t * d = (uint16_t *) ggml_get_data(dst);
                if (graph_t->type() == TensorDataType::F16) {
                    std::memcpy(d, src, n * sizeof(uint16_t));
                    return true;
                }
                if (graph_t->type() == TensorDataType::F32) {
                    const float * s = (const float *) src;
                    for (size_t i = 0; i < n; i++) {
                        d[i] = ggml_fp32_to_fp16(s[i]);
                    }
                    return true;
                }
                return false;
            }
            default:
                return false;
        }
    }

    Graph & graph_;
    std::map<std::string, ggml_tensor *> inputs_;
    std::map<std::string, ggml_tensor *> outputs_;
};

}  // namespace ggml_adla::graph

#endif
