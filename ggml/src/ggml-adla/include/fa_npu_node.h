// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

// NPU flash-attention node (direct-bind, geometry derived from the artifact).
//
// FaNpuNode derives from ggml_adla::graph::AdlaNode. The artifact is a
// multi-subgraph ADLA with one subgraph per (M, BN) pair:
//   M  = Q batch (input batch size)
//   BN = KV slice length of one FA graph call
// H, H_kv, D, the Q batch list and the available BN set are derived at Init from
// the probed subgraph port shapes; the cfg only carries the artifact, optional
// scale and KV capacity bound.
//
// External ports (ggml order, ne[0] fastest):
//   q    input  F16  [D, M, H]            head-major FA Q buffer (Q-RoPE output)
//   k    input  F16  [H_kv*D, N_cache]    token-major KV cache rows
//   v    input  F16  [H_kv*D, N_cache]    same as k
//   mask input  F16  [M, N_cache]         KV-major additive mask (memory j*M+t;
//                                         visible = finite and > -65504;
//                                         masked = -inf, -65504 or NaN)
//   out  output F16  [H*D, M]             token-major rows (same bytes as the
//                                         artifact out [1,M,H,D])
// All external tensors are dmabufs. Negotiate accepts only the artifact port type
// (score 100); conversion types are rejected (score 0). The node binds every
// port itself and does no dtype conversion, staging or copy of graph IO.
//
// m/l/o state: each state tensor owns a pair of driver-allocated amlnn_dma_memory
// buffers (in/out). A Run zeroes both buffers, then per KV slice binds the pair;
// after each slice the in/out roles are swapped (no unbind, no copy). After the
// last slice all six state buffers are zeroed before Run returns. State is not
// exposed as a graph port.
//
// BN selection (internal): given the artifact BNs for M, use the largest BN for
// full slices while the remaining context length is greater than the largest
// BN; the final tail uses the smallest artifact BN >= the remainder (so the tail
// is padded with masked rows). Example with BN {64,128,256}: N=1000 -> 256x4;
// N=895 -> 256x3 + 128; N=192 -> 256; N=120 -> 128. Each slice may therefore
// use a different (M, BN) subgraph. After every select_subgraph the node rebinds
// all ports (q,k,v,mask,out and all six state ports) without unbind/register.
// Pools are registered once at Bind; unbind happens only in AdlaNode::artifact_close.
#ifndef ADLA_GRAPH_FA_NPU_NODE_H
#define ADLA_GRAPH_FA_NPU_NODE_H

#include <cstdint>
#include <memory>
#include <map>
#include <string>
#include <vector>

#include "adla_node.h"
#include "node.h"
#include "tensor.h"

namespace ggml_adla::graph {

// Host side description of the FaNpuCfg flatbuffer (fa_npu_node.fbs).
struct FaNpuCfg {
    std::string          artifact;
    std::vector<uint8_t> hash;
    float                scale = 0.0f;   // 0 = 1/sqrt(D) derived from artifact
    int32_t              max_n_kv = 0;   // 0 = from the bound tensors
};

std::vector<uint8_t> make_fa_npu_cfg(const FaNpuCfg & cfg);

class FaNpuNode final : public AdlaNode {
public:
    explicit FaNpuNode(std::string name = std::string());
    ~FaNpuNode() override;

    size_t port_count() const override;
    const PortDesc & port(size_t index) const override;

    bool Init(const NodeCfg & cfg) override;
    bool NegotiateIOTensor(const std::string & tensor_name, TensorNegotiateRequest & req) override;
    bool BindPorts(std::vector<TensorBinding> & bindings) override;
    void UnbindPorts() override;
    int  QueryBatch(std::vector<int32_t> & batches) const override;
    int32_t max_bn_for_batch(int32_t batch) const;
    bool ChangeBatch(int32_t batch) override;
    bool Run(const RunExtents & extents) override;
    void Reset() override;

private:
    struct ExtInfo;
    struct ExtBinding;
    struct Meta;
    struct StatePair;
    struct StatePairs;
    struct Impl;

    enum ExtPort : size_t {
        kExtQ = 0,
        kExtK = 1,
        kExtV = 2,
        kExtMask = 3,
        kExtOut = 4,
        kExtCount = 5,
    };


    bool on_cfg(const NodeCfg & cfg) override;
    bool aux_bindings_are_ports() const override { return true; }
    bool uses_direct_binding() const override { return true; }
    bool derive_artifact_meta();
    bool build_ext_ports();
    bool select_ext_bindings(int32_t phase, int32_t batch);
    bool alloc_state_pairs();
    int  find_subgraph(int32_t M, int32_t BN) const;
    std::vector<int32_t> bns_for_m(int32_t M) const;
private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace ggml_adla::graph

#endif  // ADLA_GRAPH_FA_NPU_NODE_H
