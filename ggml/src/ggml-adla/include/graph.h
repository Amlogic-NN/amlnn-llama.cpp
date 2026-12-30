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


// Inference graph of the ggml-adla backend.
//
// One instance per process. It owns every tensor region, every node, the
// execution order or the multi phase step program, and it owns the plan: on x86
// the graph is built next to the ADLA compile and saved as
// <gguf name>_<hash>.plan; on the board the plan is verified, loaded and
// deserialized, so the board never runs the detection path.
//
// The plan carries everything a run needs: tensor descriptions, node ports,
// per-batch and per-phase bindings, node configuration as flatbuffer unions
// (artifact names included), the node order and the steps. Nothing is resolved by
// probing the disk.
#ifndef ADLA_GRAPH_GRAPH_H
#define ADLA_GRAPH_GRAPH_H

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "node.h"
#include "tensor.h"

namespace ggml_adla::graph {

// A plan name ends up in a map key and in a file name, so it is capped. An
// artifact name of this model family is about 120 characters.
constexpr size_t kMaxNameLength = 256;

// Graph input or output: tensor name inside the graph, name the ggml side knows.
// The kind is the generic pack/borrow rule for an input crossing the ggml
// boundary; Tensor means the bridge reads it directly.
enum class IoKind : uint8_t {
    Tensor = 0,
    Tokens = 1,
    Pos = 2,
    Mask = 3,
    Rows = 4,
    OutIds = 5,
    KvPool = 6,
    Weight = 7,
    Mode = 8,
};

struct GraphIo {
    std::string tensor_name;
    std::string external_name;
    bool        required = true;
    IoKind      kind = IoKind::Tensor;
    int32_t     count = 0;
};

// A non-IO tensor bound to a node outside its artifact port table. The graph
// delivers it through BindPorts: tensor has role Aux (destination region) and
// rows has role AuxRows (per-token row index). The port names one of the node's
// ports, and IComputeNode stays untouched.
struct ExtraBinding {
    std::string node;
    std::string port;
    std::string tensor;
    std::string rows;
    int32_t     row_bytes = 0;
};

// One entry of the execution program: run one node with one phase binding. A node
// may appear in several steps, once per phase it needs a different port set for.
struct Step {
    IComputeNode * node = nullptr;
    int32_t        phase = 0;
    int32_t        batch = 0;
};

// Node factory, used when a plan is loaded: the plan names the executor, the
// factory builds the empty node, then Init binds it to the plan's tensors and cfg
// bytes. The factories are registered by the model implementation files at their
// init, so a model owns its node types.
// The factory receives the name the plan gives the node, so a model type can
// build several nodes of the same executor tag.
using NodeFactory = std::function<std::unique_ptr<IComputeNode>(const std::string & name)>;

class Graph {
public:
    static Graph & Instance();
    static void    Shutdown();

    Graph();
    ~Graph();
    Graph(const Graph &) = delete;
    Graph & operator=(const Graph &) = delete;

    // Build stage -----------------------------------------------------------
    ITensor * AddTensor(std::unique_ptr<ITensor> tensor);
    // Hand a region the graph must not free (weights, kv cache) to the graph.
    ITensor * AddWrappedTensor(std::unique_ptr<ITensor> tensor);
    // Declare that tensor is a view of another tensor: row_offset selects a row
    // of a 2-D parent (offset = row_offset * parent_row_bytes) or offset_bytes
    // selects a fixed byte offset when row_offset is 0. The region is allocated
    // when LoadPlan materializes the plan, or by the caller before Bind.
    bool SetTensorView(const std::string & name, const std::string & parent,
                       int32_t row_offset = 0, uint64_t offset_bytes = 0);
    IComputeNode * AddNode(std::unique_ptr<IComputeNode> node);
    void AddIo(GraphIo io, bool is_input);

    // Bind one port to a tensor for a batch (0 = every batch) and a phase
    // (0 = every phase of the node, N = only phase N; for the same port a phase
    // specific binding overrides the every-phase one). buffer selects one of
    // several regions a port may need (max_buffers from the negotiation).
    bool AddBinding(const std::string & node, const std::string & port,
                    const std::string & tensor, int32_t batch = 0, int32_t phase = 0,
                    int32_t buffer = 0);

    // A non-IO binding: tensor is the Aux destination region for the port output,
    // rows the AuxRows per-token index (may be empty). Delivered with the normal
    // bindings at Bind time; row_bytes 0 derives the row width from the dest shape.
    bool AddExtraBinding(const std::string & node, const std::string & port,
                         const std::string & tensor, const std::string & rows = std::string(),
                         int32_t row_bytes = 0);
    const std::vector<ExtraBinding> & extra_bindings() const { return extra_bindings_; }

    // Data type negation: every node that binds a tensor answers with a score per
    // dtype (TensorNegotiateRequest::tensor_type). The graph sums the scores of all
    // bindings of one tensor and picks the dtype with the largest total; ties go to
    // the tensor's declared type. Regions are then allocated with that dtype, so a
    // conversion is only needed when no cheaper common type exists.
    struct TensorTypeNegotiation {
        TensorDataType       type = TensorDataType::F32;  // chosen dtype
        int32_t              total = 0;                   // its summed score
        std::vector<int32_t> scores;                      // per dtype sum
        bool                 negotiated = false;          // false = declared type kept
    };
    // Ensure every node is prepared and resolve the dtype of every bound tensor.
    bool NegotiateTensorTypes();
    const TensorTypeNegotiation * tensor_type_negotiation(const std::string & tensor) const;
    // Chosen dtype for one tensor, or its declared type when it has no answer.
    TensorDataType negotiated_tensor_type(const std::string & tensor) const;
    const std::map<std::string, TensorTypeNegotiation> & tensor_type_negotiations() const {
        return type_negotiations_;
    }

    // Allocator negotiation: every node reports which TensorAllocType values it
    // can access; the graph ANDs the access masks of all bindings of a tensor,
    // checks each graph allocator (Cpu, DmaBuf) with (mask & allocator) > 0, and
    // picks the allocator for the root (views inherit it). NPU nodes report
    // kTensorAccessDmaBuf (0x110000), CPU nodes kTensorAccessEvery (0x111111).
    // A binding whose mask accepts no graph allocator fails the negotiation.
    struct PortAccessNegotiation {
        std::string node;
        std::string port;
        uint32_t    access_type = 0;
        bool        accepts_alloc = false;
    };
    struct TensorAccessNegotiation {
        TensorAllocType alloc = TensorAllocType::Cpu;  // chosen or supplied allocator
        uint32_t        common_access = 0;             // AND of the effective masks
        bool            negotiated = false;            // at least one binding answered
        bool            supplied = false;              // region comes from outside the graph
        std::vector<PortAccessNegotiation> ports;      // bindings that touch this tensor
    };
    bool NegotiateTensorAccess();
    const TensorAccessNegotiation * tensor_access_negotiation(const std::string & tensor) const;
    // Chosen allocator for one tensor, or its declared alloc when unbound.
    TensorAllocType negotiated_tensor_alloc(const std::string & tensor) const;
    const std::map<std::string, TensorAccessNegotiation> & tensor_access_negotiations() const {
        return access_negotiations_;
    }

    // Node configuration bytes (the nested flatbuffer a node parses itself). The
    // graph keeps a copy, so the caller's buffer may die.
    bool SetNodeCfg(const std::string & node, const void * blob, size_t size);

    // The executor tag of a node: the plan stores it and LoadPlan looks the
    // factory up by it. A model sets it when it builds the node.
    bool SetNodeExecutor(const std::string & node, const std::string & executor);

    // Attach a region the plan declared but the graph cannot allocate (a dmabuf
    // the runtime owns, a ggml kv cache). Must happen before Bind.
    bool AttachTensor(const std::string & name, std::unique_ptr<ITensor> tensor);

    bool AppendToOrder(size_t node_index);
    bool SetOrder(std::vector<size_t> order);

    // Append one program step: run nodes[node_index] with the bindings of phase.
    // A step graph may name a node several times, so order is not used for it.
    // BindPorts receives all phase bindings at once; the node chooses the set
    // for RunExtents::phase inside Run().
    bool AppendStep(size_t node_index, int32_t phase = 0, int32_t batch = 0);
    const std::vector<Step> & steps() const { return steps_; }

    // Execution policy of the plan (see graph_schema.fbs): a recurrent plan
    // runs actual tokens for a partial ubatch instead of padding to a bucket,
    // and tail_start is the first step of the output tail block (0 = none).
    void SetRecurrent(bool value) { recurrent_ = value; }
    bool recurrent() const { return recurrent_; }
    void SetTailStart(int32_t step) { tail_start_ = step; }
    int32_t tail_start() const { return tail_start_; }

    // Build the nodes out of the plan, then for each node: Init(cfg), negotiate
    // every IO tensor, allocate or wrap the region it needs, BindPorts. Fails on a
    // duplicate or over-long name, an unbound required port, a negotiation the
    // graph cannot satisfy, or a node step that returns false.
    // Init every node without binding anything: a node learns its ports, its
    // artifact and its real I/O here, which the caller needs before it can attach
    // the regions the plan cannot allocate. Bind() calls this internally.
    bool Prepare();
    // Allocate graph-owned tensors/views. Called by LoadPlan after Prepare,
    // NegotiateTensorTypes and NegotiateTensorAccess: each root is HostTensor or
    // DmaTensor from the negotiated allocator and dtype; Aux/AuxRows roots without
    // a dmabuf consumer stay host; views inherit their parent's region.
    bool AllocateTensors();

    bool Bind();
    // Freeze the description so it can be saved as a plan.
    bool Finalize();

    bool bound() const { return bound_; }
    bool finalized() const { return finalized_; }
    // A failed phase bind stops the run; a recovered graph is built again with Reset.
    bool faulted() const { return faulted_; }

    // Runtime ---------------------------------------------------------------
    ITensor * Find(const std::string & name);
    const ITensor * Find(const std::string & name) const;
    IComputeNode * FindNode(const std::string & name);

    const std::vector<IComputeNode *> & order() const { return order_ptr_; }
    const std::vector<GraphIo> & inputs() const { return inputs_; }
    const std::vector<GraphIo> & outputs() const { return outputs_; }

    // Switch every node to this batch. Returns false if a node does not support
    // it, after leaving that node untouched.
    bool ChangeBatch(int32_t batch);
    int32_t batch() const { return batch_; }
    bool SupportsBatch(int32_t batch) const;
    // Batches a graph-level run may use: intersection of the fixed QueryBatch
    // lists of nodes that run at the graph batch (step batch 0 or order graph).
    // Empty means every node is dynamic and the caller chooses the batch.
    void QueryBatches(std::vector<int32_t> & batches) const;

    // Plan ------------------------------------------------------------------
    // <dir>/<gguf base name>_<digest>.plan. The digest covers the serialized
    // graph only: it is cheap, and the artifact bytes are already bound to the
    // plan by the per-node hash check at Init.
    std::string PlanDigest() const;
    static std::string PlanPath(const std::string & dir, const std::string & gguf_path,
                                const std::string & digest);
    // Shape scope for the placeholders of the plan (kPlanShapeM, kPlanShapeC,
    // kPlanShapeCEven). Set before DeserializeFromString; a plan that still holds
    // a placeholder after this scope is refused.
    void SetShapeScope(int32_t ubatch, int32_t ctx) { ubatch_ = ubatch; ctx_ = ctx; }

    // The flatbuffer bytes: what SavePlan writes and PlanDigest hashes.
    std::string SerializeToString(const std::string & digest = std::string()) const;
    // Rebuild the graph from plan bytes: factory per executor tag, tensors from
    // the recorded shapes. Leaves the graph unbound so the caller can attach the
    // regions the plan cannot allocate (dmabuf, ggml kv cache), then Bind.
    bool DeserializeFromString(const std::string & bytes);
    bool SavePlan(const std::string & path) const;
    // The caller may supply a region for a plan tensor before Bind. The function
    // returns nullptr for graph-owned tensors; an attached tensor is not
    // allocated by LoadPlan (e.g. an Input wrapping a ggml pointer, or an
    // External KV view).
    using ExternalTensorFn = std::function<std::unique_ptr<ITensor>(const std::string &)>;
    // Loads tensors, nodes (through the registered factories), bindings and
    // order, then Bind()s them. No model and no detection involved.
    bool LoadPlan(const std::string & path, const ExternalTensorFn & external = {});

    static void RegisterFactory(const std::string & executor, NodeFactory factory);

    // Model identity --------------------------------------------------------
    void SetModelName(std::string name) { model_ = std::move(name); }
    const std::string & model_name() const { return model_; }

    uint64_t next_generation() { return ++generation_; }
    uint64_t generation() const { return generation_; }
    uint32_t plan_version() const { return plan_version_; }

    void Reset();

private:
    struct TensorSlot;
    struct NodeSlot;
    struct BindingSlot;

    // Resolve all bindings of one node (every phase) into node bindings.
    bool BuildNodeBindings(size_t node_index, std::vector<TensorBinding> & bindings);
    // Deliver the extra bindings of one node: resolve the tensors by name and call


    std::vector<std::unique_ptr<TensorSlot>> tensors_;
    std::vector<std::unique_ptr<NodeSlot>>   nodes_;
    std::vector<BindingSlot>                 bindings_;
    std::vector<ExtraBinding>                extra_bindings_;
    std::map<std::string, TensorTypeNegotiation> type_negotiations_;
    std::map<std::string, TensorAccessNegotiation> access_negotiations_;
    bool                                     access_negotiated_ = false;
    std::vector<size_t>                      order_;
    std::vector<IComputeNode *>              order_ptr_;
    std::vector<Step>                        steps_;
    std::vector<GraphIo>                     inputs_;
    std::vector<GraphIo>                     outputs_;
    std::unordered_map<std::string, size_t>  tensor_index_;
    std::unordered_map<std::string, size_t>  node_index_;
    std::unordered_map<const IComputeNode *, size_t> node_ptr_index_;
    std::vector<std::string> node_executors_;  // executor tag per node slot
    std::unordered_map<int32_t, int32_t>     batch_mask_;  // batch -> node count
    // per node batch list from QueryBatch, filled at Bind: -1 covers every batch
    std::vector<std::vector<int32_t>>        node_batches_;
    std::string                              model_;
    uint64_t                                 generation_ = 0;
    uint32_t                                 plan_version_ = 1;
    int32_t                                  batch_ = 0;
    int32_t                                  ubatch_ = 0;   // shape scope for the plan
    int32_t                                  ctx_ = 0;
    bool                                     bound_ = false;
    bool                                     finalized_ = false;
    bool                                     prepared_ = false;
    bool                                     faulted_ = false;
    bool                                     recurrent_ = false;
    int32_t                                  tail_start_ = 0;
};

}  // namespace ggml_adla::graph

#endif
