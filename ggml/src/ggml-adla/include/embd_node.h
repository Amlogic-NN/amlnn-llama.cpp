// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

// VLM/text prelude node: token lookup or packed embd split, then DS planes.
#ifndef ADLA_GRAPH_EMBD_NODE_H
#define ADLA_GRAPH_EMBD_NODE_H

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "node.h"
#include "tensor.h"

namespace ggml_adla::graph {

std::vector<uint8_t> MakeEmbdCfg(int32_t n_embd, int32_t n_ds, float scale = 1.0f);

class EmbdNode final : public IComputeNode {
public:
    explicit EmbdNode(std::string name = std::string());
    ~EmbdNode() override;

    // Token path weight, owned by ggml; supplied by the plan runtime.
    bool SetWeight(const void * data, int ggml_type, int64_t n_vocab, int64_t n_embd);
    bool has_weight() const { return weight_data_ != nullptr; }
    bool token_path_enabled() const { return n_vocab_ > 0 && n_embd_ > 0; }

    const std::string & name() const override { return name_; }
    size_t port_count() const override { return ports_.size(); }
    const PortDesc & port(size_t index) const override { return ports_[index]; }

    bool Init(const NodeCfg & cfg) override;
    bool NegotiateIOTensor(const std::string & tensor_name, TensorNegotiateRequest & req) override;
    bool BindPorts(std::vector<TensorBinding> & bindings) override;
    void UnbindPorts() override;
    int  QueryBatch(std::vector<int32_t> & batches) const override;
    bool ChangeBatch(int32_t batch) override;
    bool Run(const RunExtents & extents) override;
    void ExportStateTensors(std::vector<ITensor *> & out) override;
    void Reset() override;

private:
    struct Bound {
        int32_t   phase = 0;
        int32_t   batch = 0;
        TensorRef tensor;
    };
    static const Bound * choose(const std::vector<Bound> & list, int32_t phase, int32_t batch);
    bool run_token(const RunExtents & extents, int32_t run_batch);
    bool run_embd(const RunExtents & extents, int32_t run_batch);
    bool run_mixed(const RunExtents & extents, int32_t run_batch);

    std::string name_;
    int32_t n_embd_ = 0;
    int32_t n_ds_ = 0;
    int32_t n_embd_inp_ = 0;
    float   scale_ = 1.0f;
    std::vector<PortDesc> ports_;
    std::vector<Bound> token_binds_;
    std::vector<Bound> embd_binds_;
    std::vector<Bound> mode_binds_;
    std::vector<Bound> mixed_embd_binds_;
    std::vector<Bound> mixed_tokens_binds_;
    std::vector<Bound> mixed_slots_binds_;
    std::map<std::string, std::vector<Bound>> out_binds_;
    int32_t batch_ = 0;

    const void * weight_data_ = nullptr;
    int          weight_type_ = -1;
    int64_t      n_vocab_ = 0;
    int64_t      n_embd_weight_ = 0;
};

}  // namespace ggml_adla::graph

#endif  // ADLA_GRAPH_EMBD_NODE_H
