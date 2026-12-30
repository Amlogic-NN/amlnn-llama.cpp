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


// CPU attention core node of the ggml-adla inference graph.
//
// @file attn_core_node.h
// @brief Scaled dot product attention (decode and prefill) on the CPU, through
//        the existing NEON kernel.
//
// The node owns one attention operation: q, k, v and the optional mask in, the
// attention output out. It reuses graph/runtime/kernel_neon_attn.h and writes no
// arithmetic of its own. Init parses the AttnCoreCfg flatbuffer (heads, head dim,
// scale, dtypes, KV window bound) and builds the port table; Run derives the
// geometry from the bound tensors and from RunExtents, builds an adla_attn_cfg
// and calls adla_attn_forward(), the same entry point the engine's attention
// hook uses (models/engine.cpp, adla_attn_run_hook_arbq).
//
// Lifecycle: Created -Init(cfg)-> Initialized -BindPorts-> Bound -Run-> Bound.
// UnbindPorts() drops the references and goes back to Initialized, Reset() goes
// back to Created and is legal from Fault too. Init touches no tensor: the token
// counts and the KV window are run time values.
//
// Compile time vs run time
//   - AttnCoreCfg (cpu_attn_core.fbs) carries n_head, n_head_kv, d_head, scale,
//     the default dtypes, kv_layout, kv_row_bytes and q_layout. Init bakes them
//     into the node.
//   - The geometry arrives with the bound tensors: n_q from q, n_kv from k/v, and
//     the KV window from the mask rows. The token count and the window may change
//     on every run. QueryBatch reports -1 (dynamic), ChangeBatch accepts any
//     positive batch.
//
// Layout contract (current Qwen3 wiring)
//
//   Every tensor is ggml contiguous, ne[0] is the fastest axis:
//
//     q    q_layout 0: [d_head, n_q, n_head]        head major (FA Q buffer)
//          q_layout 1: [d_head, n_head, n_q]        token major
//     k/v  kv_layout 0: [d_head, n_kv, n_head_kv]  head major
//          kv_layout 1: [n_embd_kv, n_kv]           token major cache rows
//     mask [n_kv, n_q] additive (ne[1]==1 broadcasts one row)
//     out  [n_head * d_head, n_q]                  token major rows, f32 or f16
//
//   Qwen3 uses q_layout 0 and kv_layout 1: Q-RoPE writes the head-major Q buffer
//   [d, n_q, n_head] (head h at h * n_q * d_head, token t at h * n_q * d_head +
//   t * d_head), so the kernel reads it directly with q_row_stride = d_head * 2
//   and q_head_stride = n_q * d_head * 2. The KV cache stays token major: row j
//   holds kv head hk at hk * d_head + d, kv_row_stride = 2048, kv_head_stride =
//   d_head * 2. K-RoPE writes the cache rows; V lands in the cache through the
//   AdlaNode Aux/offset path. No transpose node exists between RoPE and attention.
//
//   The out row of one query token holds the heads back to back, each head
//   d_head values: out[t * n_head * d_head + h * d_head + d]. That is the
//   [row][head][dim] order the layer artifact consumes as attn_out_1.
//
// Mask and KV window
//
//   The mask is additive: visible entries are > -1e30 (normally 0.0f), masked
//   entries are -inf/-1e30 or less. mask index j is cache row j. Each row must
//   have one contiguous visible interval [first, first+count); the node scans
//   the row, passes the window base (k/v pointer + first * kv_row_stride) and a
//   shifted mask row to the kernel's unchanged decode kernel. A broadcast mask
//   (ne[1]==1) gives one window for every query; a per-query mask (ne[1]==n_q)
//   gives one window per row. A row with a hole or no visible entry makes Run
//   fail (Fault): there is no CPU fallback in this node. With no mask bound the
//   full KV region is visible from row 0.
//
// Decode vs prefill
//
//   The bound out tensor may be F16 or F32: the kernel writes f16 rows directly
//   when out is F16 (out16) and f32 rows when out is F32 (out32). The node calls
//   the kernel once per query row with n_q == 1 (the exact arbitrary-Q form), so
//   prefill staging stays at one head. q and k/v may be F16 or F32: q sets the
//   kernel q_f16 flag per run; F32 K/V is converted to a packed f16 scratch and
//   F16 mask to f32 inside the node. k and v must have the same dtype.
//
// Ports, in order (the order is part of the contract)
//
//   0 q    input,  required. F32 or F16. q_layout 0: [d_head, n_q, n_head],
//          q_layout 1: [d_head, n_head, n_q].
//   1 k    input,  required. F32 or F16. kv_layout 0: [d_head, n_kv, n_head_kv],
//          kv_layout 1: [n_embd_k_gqa, n_kv].
//   2 v    input,  required. Same dtype and shape as k.
//   3 mask input,  optional. F32 or F16 (converted to f32), [n_kv, n_q]
//          (ne[1] may be 1), additive.
//   4 out  output, required. F32 or F16, [n_head * d_head, n_q].
//
//   The reference shapes use kPlanShapeM (-8192) for n_q and kPlanShapeC (-16384)
//   for the KV bound. For kv_layout 1 the k/v reference shape is
//   [n_embd_k_gqa, kPlanShapeC].
//
// Differences from the artifact nodes, on purpose
//   - The node is a CPU node and accepts both float widths on every port; it
//     converts internally where the NEON kernel needs one width (F32 K/V, F16
//     mask) and scores both 100 in NegotiateIOTensor.
//   - No state: ExportStateTensors writes nothing, a run overwrites out entirely.
#ifndef ADLA_GRAPH_NODES_ATTN_CORE_NODE_H
#define ADLA_GRAPH_NODES_ATTN_CORE_NODE_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "kernel_neon_attn.h"

#include "attn_worker_pool.h"

#include "node.h"
#include "tensor.h"

namespace ggml_adla::graph {

/**
 * @brief CPU attention core: one scaled dot product attention per run.
 *
 * Init parses the AttnCoreCfg bytes, validates it against what the NEON core can
 * run, fills the port table and marks the node initialized; the first Init in
 * the process also starts the shared worker pool, and each node holds one pool
 * reference until Reset/destruction. BindPorts takes one reference per bound
 * tensor. Run derives n_q, n_kv, the window and the strides from the bound
 * tensors and dispatches tasks: uniform-window prefill is split over the A78 and
 * A55 workers by cfg.big_share, Q=1 decode goes to the A78 workers only, and
 * non-uniform windows keep the per-row OMP path. The node keeps no tensor state
 * between runs.
 */
class AttnCoreNode final : public IComputeNode {
public:
    /**
     * @brief Build an unconfigured attention core node.
     * @param name Node name used in the logs; an empty name is refused by the graph.
     */
    explicit AttnCoreNode(std::string name = std::string());
    ~AttnCoreNode() override;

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
    // Port order: q, k, v, mask, out.
    enum PortIndex : size_t {
        kPortQ = 0,
        kPortK = 1,
        kPortV = 2,
        kPortMask = 3,
        kPortOut = 4,
        kPortCount = 5,
    };

    // Hyper-parameters of the plan, parsed from the AttnCoreCfg flatbuffer.
    struct AttnCfg {
        int32_t n_head = 0;      // query heads
        int32_t n_head_kv = 0;   // kv heads, 0 = derive from the k/v tensors
        int32_t d_head = 0;      // head dim
        float   scale = 0.0f;    // softmax scale
        bool    q_f16 = false;   // q port dtype
        bool    kv_f16 = true;   // k/v port dtype (the core only reads f16 KV)
        bool    out_f32 = true;  // out port dtype (the core writes f32 rows)
        int32_t max_n_kv = 0;    // KV window bound, 0 = from the tensors
        int32_t kv_layout = 0;   // 0 = [d, n_kv, hk], 1 = token major cache rows
        int32_t kv_row_bytes = 0;  // cache row stride for kv_layout 1, 0 = derive
        bool    kv_pos = false;  // deprecated: the KV window now comes from the mask
        int32_t q_layout = 0;    // 0 = [d, n_q, n_head], 1 = token major [d, n_head, n_q]
        float   big_share = 0.55f;  // prefill work share for the big cores
    };

    // One bound tensor. With max_buffers == 1 and a dynamic batch list the graph
    // binds one tensor per port; batch is 0 when the tensor serves every batch.
    struct BoundPort {
        int32_t   phase = 0;
        int32_t   batch = 0;
        TensorRef tensor;
    };

    // Visible interval of one mask row: first and last entry above the -inf
    // threshold, with every entry between them also visible. Returns false when
    // the row is empty or the visible entries are not one contiguous window.
    static bool mask_window(const float * mask, int32_t n, int32_t * first,
                            int32_t * count, bool * nonzero = nullptr);
    bool parse_cfg(const NodeCfg & cfg, AttnCfg * out) const;
    void build_ports();
    ITensor * bound(size_t port) const;
    // Drop the references and clear the slots, then leave the state to the caller.
    void release_bindings();

    std::string           name_;
    std::vector<PortDesc> ports_;
    std::vector<std::vector<BoundPort>> bound_;  // all phase bindings per port
    std::vector<ITensor *> current_;             // selected set for the current Run

    AttnCfg cfg_;
    bool    cfg_ready_ = false;

    // Per-run scratch: the per-row valid counts for the mask form with one row
    // per query, and the f16 destination that selects the decode kernel.
    std::vector<int32_t>          n_q_valid_;
    std::vector<int32_t>          q_first_;  // per-row first visible cache row
    std::vector<adla_attn_f16>    decode_out16_;
    std::vector<float>            decode_out32_;
    // Decode V staging scratch, one buffer per pool worker id.
    std::vector<std::vector<adla_attn_f16>> decode_vbuf_;
    bool                          pool_held_ = false;
};

}  // namespace ggml_adla::graph

#endif  // ADLA_GRAPH_NODES_ATTN_CORE_NODE_H
