// SPDX-License-Identifier: MIT
/*
 * Copyright (c) 2026 The ggml authors
 * Portions Copyright (c) 2026 Amlogic, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

// Token embedding lookup node (NEON gather).
//
// The node reads token ids from the graph input (the ggml inp_tokens tensor,
// wrapped as a graph tensor), reads the quantized token embedding table directly
// from the ggml weight pointer, and writes f16 token-major rows into the output
// dmabuf. No ggml GET_ROWS op and no CPU staging are involved.
#ifndef ADLA_GRAPH_EMBED_NODE_H
#define ADLA_GRAPH_EMBED_NODE_H

#include <cstdint>
#include <string>
#include <vector>

#include "node.h"
#include "tensor.h"

namespace ggml_adla::graph {

std::vector<uint8_t> MakeEmbedCfg(const std::string & weight_name, float scale = 1.0f,
                                  int32_t n_threads = 0);

class EmbedNode final : public IComputeNode {
public:
    explicit EmbedNode(std::string name = std::string());
    ~EmbedNode() override;

    // The model adapter resolves the ggml weight (name, data, ggml type, dims)
    // and hands it to the node. data stays owned by ggml; ggml_type is the
    // integer GGML_TYPE_* value used by kernel_neon_gather.
    bool SetWeight(const void * data, int ggml_type, int64_t n_vocab, int64_t n_embd);
    bool has_weight() const { return weight_data_ != nullptr; }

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
    std::string            name_;
    std::vector<PortDesc>  ports_;
    float                  scale_ = 1.0f;
    int32_t                n_threads_ = 0;
    const void *           weight_data_ = nullptr;
    int                    weight_type_ = -1;
    int64_t                n_vocab_ = 0;
    int64_t                n_embd_ = 0;
    std::vector<Bound>     token_binds_;
    std::vector<Bound>     embd_binds_;
};

}  // namespace ggml_adla::graph

#endif  // ADLA_GRAPH_EMBED_NODE_H
