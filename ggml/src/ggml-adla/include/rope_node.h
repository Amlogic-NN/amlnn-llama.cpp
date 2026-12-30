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


// CPU RoPE compute node of the ggml-adla inference graph.
//
// @file rope_node.h
// @brief Rotary position embedding on the CPU, through the existing NEON kernel.
//
// The node owns one rotation of one tensor. It reuses the model kernel
// (graph/runtime/kernel_rope.h): Init builds the compile time plan from the
// RopeCfg flatbuffer, resolves the process-wide shared sincos table for the
// plan's parameters, Run copies the plan with the token count of the run and
// calls adla_rope_tensor() (plain mode) or adla_rope_to_f16_rows() (write_cache).
// Run reads the table directly; no parameter hash lookup happens there.
//
// Lifecycle: Created -Init(cfg)-> Initialized -BindPorts-> Bound -Run-> Bound.
// UnbindPorts() drops the references and goes back to Initialized, Reset() goes
// back to Created. Init is legal before any tensor exists: the cfg carries the
// geometry of one token, the token count arrives with the binding.
//
// Compile time vs run time
//   - The cfg (RopeCfg, rope_node.fbs) carries the hyper-parameters: mode,
//     rotated dims, frequency base/scale, yaRN factors, mrope sections, the
//     heads/head_dim geometry and the element type. They are baked into the plan
//     by Init and never read again.
//   - The token positions are a run time value and arrive through the "pos"
//     port. The same node rotates any token count (QueryBatch reports -1).
//
// Layout contract (determined from the kernel, graph/runtime/kernel_rope.cpp)
//
//   x is a contiguous tensor of shape [head_dim, heads, n_tokens] in ggml order:
//   ne[0] = head_dim varies fastest, then the head, then the token. Token t
//   starts at t * head_dim * heads and head h of it at h * head_dim from there;
//   this is the AdlaNode q_normed / k_normed layout the kernel reads.
//
//   y follows RopeCfg.out_layout: 0 = token major [head_dim, heads, n_tokens]
//   (same as x); 1 = head major [head_dim, n_tokens, heads], where head h starts
//   at h * n_tokens * head_dim and token t of it at t * head_dim. The head-major
//   form is the NPU FlashAttention Q buffer layout [1,H=n_head,W=n_tokens,C=d],
//   so Q-RoPE can write it directly without a transpose. write_cache always
//   writes token-major cache rows and ignores out_layout.
//
//   pos is I32. NORMAL/NEOX: n_tokens positions. IMROPE/VISION: the four mrope
//   position planes back to back with plane stride n_tokens, i.e. 4 * n_tokens
//   int32 values (same check as the engine: pos->ne[0] >= 4 * n_tokens).
//
// KV cache write mode (RopeCfg.write_cache)
//
//   The node rotates x and writes the f16 rows into a token major KV cache
//   instead of y, which is the fused rope + SET_ROWS path of the engine
//   (adla_rope_to_f16_rows). A cache row is head_dim * heads f16 values, head
//   major inside the row; the cache stays token major. Token t of the run lands
//   at cache + rows[t] * cache_row_stride. cache_row_stride defaults to the
//   packed row size, head_dim * heads * 2 bytes. The kernel writes f16 only, so
//   the cache is always F16 and a bound tensor of another type is refused.
//
// Ports (in order): x (input), pos (input, I32), y (output) in the plain mode;
//   x (input), pos (input, I32) in the write_cache mode.
//   x: dtype F32 or F16 from RopeCfg.f16_in, shape [head_dim, heads, n_tokens].
//   y: dtype F32 or F16 from RopeCfg.f16_out, shape [head_dim, heads, n_tokens]
//      (out_layout 0) or [head_dim, n_tokens, heads] (out_layout 1). The
//      reference shape at Init uses n_tokens = 1 because the count is dynamic.
//   pos : I32, shape [1] (NORMAL/NEOX) or [4] (IMROPE/VISION) for one token.
//
// write_cache mode: the rotated rows go straight into a graph owned KV cache. The
// cache region and the per-token row index are NOT ports of this node; they arrive
// through BindPorts as non-IO bindings with tensor roles Aux (the F16 cache,
// [head_dim * heads, kPlanShapeC], the negative context placeholder keeps the plan
// ctx agnostic) and AuxRows (I32 [n], the cache row of each token).
//
// Batching: the graph may bind one tensor per batch size for a port (the
// prefill and the decode region of the same port), with batch 0 meaning "any
// batch". Run() selects the tensor of its batch, else the batch 0 tensor, and
// takes the token count from the bound shape unless RunExtents overrides it
// (the other dimensions must not change). ChangeBatch only records the batch.
//
// Differences from the artifact nodes, on purpose:
//   - No dtype conversion. The kernel runs f32 or f16 as the cfg says, so
//     BindPorts refuses a bound tensor whose element type differs from the port
//     type and NegotiateIOTensor scores only that port type (100). The graph
//     must place a matching tensor.
//   - x and the output tensor must be different tensors: the fence pair of one
//     ITensor cannot be read and written at the same time.
//   - write_cache mode takes the cache region from the Aux binding and the row of
//     each token from the AuxRows binding; RunExtents offsets are not used.
#ifndef ADLA_GRAPH_NODES_ROPE_NODE_H
#define ADLA_GRAPH_NODES_ROPE_NODE_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "node.h"
#include "tensor.h"

// adla_rope_plan, adla_rope_plan_init(), adla_rope_supported(),
// adla_rope_tensor(): the kernel this node reuses.
#include "kernel_rope.h"

namespace ggml_adla::graph {

/**
 * @brief CPU RoPE node: one rope tensor per run through the NEON kernel.
 *
 * Init parses the RopeCfg bytes, fills the port table and builds the plan.
 * BindPorts takes one reference per bound tensor. Run rotates x into y (or into
 * the KV cache rows in the write_cache mode) using the positions of the pos
 * port. The node keeps no state between runs.
 */
class RopeNode final : public IComputeNode {
public:
    /**
     * @brief Build an unconfigured rope node.
     * @param name Node name used in the logs; an empty name is refused by the graph.
     */
    explicit RopeNode(std::string name = std::string());
    ~RopeNode() override;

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
    // Plain mode ports: x, pos, y. Write mode ports: x, pos; the cache and the
    // row index come in as Aux / AuxRows bindings.
    enum PortIndex : size_t {
        kPortX = 0,
        kPortPos = 1,
        kPortY = 2,
        kPortCount = 3,
    };

    // One bound tensor and the phase/batch it serves (0 = every phase/batch).
    struct BoundPort {
        int32_t   phase = 0;
        int32_t   batch = 0;
        TensorRef tensor;
    };
    static const BoundPort * choose(const std::vector<BoundPort> & list, int32_t phase,
                                    int32_t batch);

    // Drop every reference the node holds and clear the slots.
    void release_bindings();
    // The tensor of one port for this run: exact phase/batch first, then 0.
    ITensor * select_bound(size_t port, int32_t batch, int32_t phase) const;
    // True when the position port carries the four mrope planes.
    bool mrope_pos() const;

    std::string                        name_;
    std::vector<PortDesc>              ports_;
    // one slot per port; usually one tensor, more when the graph binds one per batch
    std::vector<std::vector<BoundPort>> bound_;
    // write_cache mode: the KV cache regions and per-token row indices, per phase
    std::vector<BoundPort> cache_binds_;
    std::vector<BoundPort> rows_binds_;
    // Compile time rotation plan. Run copies it and sets the run's token count.
    adla_rope_plan plan_{};
    int64_t        heads_ = 0;
    int64_t        head_dim_ = 0;
    int            mode_ = 0;
    bool           f16_in_ = false;
    bool           f16_out_ = false;
    bool           plan_ready_ = false;
    // write_cache mode and the resolved byte stride of one cache row
    bool           write_cache_ = false;
    size_t         cache_row_bytes_ = 0;
    // Optional proportional-rope frequency divisors (gemma4 global layers).
    // Owned here so plan_.freq_factors and the cache key stay stable.
    std::vector<float> freq_factors_;
    // plain mode y layout: false = token major [head_dim, heads, n], true =
    // head major [head_dim, n, heads] (the NPU FA Q buffer layout)
    bool           out_head_major_ = false;
};

}  // namespace ggml_adla::graph

#endif  // ADLA_GRAPH_NODES_ROPE_NODE_H
