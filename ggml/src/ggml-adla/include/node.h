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


// Compute node of the ggml-adla inference graph.
//
/**
 * @file node.h
 * @brief The compute node contract of the graph engine.
 *
 * A node is a closed state machine. It owns one piece of work (an ADLA artifact
 * run, a NEON kernel, a copy, a conversion) and it owns its own batch switching:
 * an ADLA node swaps the prefill artifact for the decode one, an attention node
 * swaps the Q>1 kernel for the Q=1 kernel. The graph only asks which batches are
 * supported and then calls ChangeBatch; it never looks inside.
 *
 * Lifecycle: [Created] -Init(cfg)-> [Initialized] -BindPorts-> [Bound] (runnable).
 * UnbindPorts() undoes BindPorts, Reset() undoes everything and is legal at any
 * moment, including from Fault. Shapes are negotiated between Init and BindPorts,
 * because the context length and the ubatch are run time values.
 *
 * Data is not the graph's business during a run: the node reads and writes the
 * regions through its bindings. How it moves data (in place, private copy,
 * conversion) follows from the bound tensor types and stays inside the node.
 */
#ifndef ADLA_GRAPH_NODE_H
#define ADLA_GRAPH_NODE_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "tensor.h"

namespace ggml_adla::graph {

/** Direction of a port as seen from the node. */
enum class PortDirection : int32_t {
    Input = 0,
    Output = 1,
    InOut = 2,
};

/** Port flags. Combine them with operator|, test with has_attr(). */
enum class PortAttr : uint32_t {
    None = 0,
    Required = 1u << 0,
    Optional = 1u << 1,
    Persistent = 1u << 2,  // content survives a run (kv cache, recurrent state)
    RowRange = 1u << 3,    // node consumes a row range chosen at run time
    F16 = 1u << 4,         // port is f16 on purpose
};

constexpr PortAttr operator|(PortAttr a, PortAttr b) {
    return static_cast<PortAttr>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}

constexpr bool has_attr(PortAttr value, PortAttr bit) {
    return (static_cast<uint32_t>(value) & static_cast<uint32_t>(bit)) != 0;
}

/** Lifecycle state of a node. See the lifecycle note at the top of this file. */
enum class NodeState : int32_t {
    Created = 0,   // object built, nothing bound
    Initialized,   // Init accepted the cfg, staging decided
    Bound,         // BindPorts accepted the tensors, the node can run
    Fault,         // Init, Negotiate, BindPorts or Run failed, Reset recovers
};

constexpr const char * node_state_name(NodeState state) {
    switch (state) {
        case NodeState::Created:     return "created";
        case NodeState::Initialized: return "initialized";
        case NodeState::Bound:       return "bound";
        case NodeState::Fault:       return "fault";
    }
    return "?";
}

/** One port of a node: the binding key, its direction, dtype and reference shape. */
struct PortDesc {
    std::string          name;   // binding key, unique inside the node
    PortDirection        dir = PortDirection::Input;
    TensorRole           role = TensorRole::Buffer;
    TensorDataType       type = TensorDataType::F32;
    std::vector<int32_t> shape;  // stable shape for the reference batch
    PortAttr             attrs = PortAttr::Required;
};

/**
 * @brief One port/tensor pair handed to IComputeNode::BindPorts.
 *
 * @c batch 0 means the tensor serves every batch; otherwise it serves that batch
 * only, which is how the prefill and the decode buffers of one port arrive in the
 * same call. @c buffer selects one of the regions requested by
 * TensorNegotiateRequest::max_buffers.
 */
struct TensorBinding {
    const char * port = nullptr;
    ITensor *    tensor = nullptr;
    int32_t      batch = 0;
    int32_t      buffer = 0;
    int32_t      phase = 0;  // 0 = every phase; N = only phase N
};

/**
 * @brief Node configuration bytes.
 *
 * The raw bytes of the nested flatbuffer the plan carries (see graph_schema.fbs,
 * NpuCfg for an artifact node). The executor name tells the node which table to
 * parse, and it parses it itself; the engine only passes the bytes through.
 * Artifact names and hashes live in there and are never resolved by probing the
 * disk.
 */
struct NodeCfg {
    const void * blob = nullptr;  // nested flatbuffer, owned by the plan
    size_t       size = 0;
};

/** Per-run geometry of one port. Only shapes may change; KV rows come from AuxRows. */
struct PortExtent {
    std::vector<int32_t> shape;
};

/** Per-run geometry of every port, in port() order. */
struct RunExtents {
    uint64_t                gen = 0;
    int32_t                 batch = 0;
    int32_t                 n_tokens = 0; // actual tokens in this run; 0 = batch
    int32_t                 phase = 0;  // phase selected for this step
    // Set by Executor for a max-batch plan: CPU nodes clip geometry to batch;
    // direct node tests keep the bound tensor shapes.
    bool                    clip_to_batch = false;
    // First token of a new sequence. Nodes with recurrent state zero it inside
    // Run; the graph only calls Run and never reaches into a node's state.
    bool                    new_sequence = false;
    std::vector<PortExtent> ports;      // one entry per port, ports() order
};

/**
 * @brief The node's answer for one IO tensor during negotiation.
 *
 * @c access_type is a bit mask over TensorAllocType: the graph ANDs the masks of
 * all bindings of a tensor and accepts a graph allocator when
 * @c (mask & TensorAllocType) != 0. NPU nodes that directly read/write a region
 * answer kTensorAccessDmaBuf (0x110000); CPU (NEON) nodes answer
 * kTensorAccessEvery (0x111111). Const weights are supplied outside this rule.
 * @c tensor_type is a score per TensorDataType: 100 means "use the port type, no
 * conversion", a lower value is a conversion the node can do, 0 refuses the pair.
 * @c slice_align is the pointer alignment the node needs and @c max_buffers is how
 * many regions it wants for that port (0 or 1 means one).
 */
struct TensorNegotiateRequest {
    int32_t  tensor_type[kTensorDataTypeCount] = {};
    uint32_t access_type = 0;
    int32_t  slice_align = 0;
    int32_t  max_buffers = 1;
};

/**
 * @brief One unit of work in the graph.
 *
 * The graph owns the nodes and only talks to them through this interface: it
 * never looks at a concrete type, never touches a region during a run, and never
 * decides a batch on its own. The contract is locked: a new node type is a new
 * implementation, not a new interface.
 *
 * @par Lifecycle
 * @verbatim
 * Created --Init(cfg)--> Initialized --BindPorts(bindings)--> Bound --Run()--> Bound
 *    ^                        |                                  |
 *    +------ Reset() ---------+----------- UnbindPorts() --------+
 * @endverbatim
 * Init, BindPorts and Run may move the node to Fault on failure; Reset() is legal
 * from any state, including Fault, and is the reverse of Init.
 *
 * @par Order the engine uses
 * @li name() and the port table are read first,
 * @li Init() parses the cfg and decides the staging,
 * @li NegotiateIOTensor() is asked per IO tensor, between Init and BindPorts,
 * @li BindPorts() takes one reference per tensor and makes the node runnable,
 * @li QueryBatch() reports the supported batches, ChangeBatch() switches to one,
 * @li Run() executes, ExportStateTensors() exposes the node owned state,
 * @li UnbindPorts() or Reset() takes it all down.
 *
 * @note Shapes arrive at run time (context length, ubatch), so a node must not
 * cache a shape it was bound with as its final geometry: use RunExtents.
 * @note The node owns its data movement and its conversion; the engine neither
 * copies nor reorders anything during a run.
 */
class IComputeNode {
public:
    /** @brief Destructor. A node releases every tensor reference it still holds. */
    virtual ~IComputeNode();

    /**
     * @brief Node name, unique inside the graph.
     * @return The name the graph uses in its logs and in the plan.
     * @pre Set before the node is added to the graph; an empty name is refused.
     */
    virtual const std::string & name() const = 0;

    /**
     * @brief Number of ports the node exposes.
     * @return The port count. The graph asks this once, after Init, and then reads
     *         port() for every index below it.
     */
    virtual size_t port_count() const = 0;

    /**
     * @brief Description of one port.
     * @param index Port index, below port_count().
     * @return The port description: name (the binding key), direction, dtype and
     *         the reference shape.
     * @pre index < port_count().
     */
    virtual const PortDesc & port(size_t index) const = 0;

    /**
     * @brief Parse the cfg and prepare the node.
     *
     * The node parses its own cfg table, opens what it needs (an artifact, a kernel
     * selection), decides the staging and allocates the state it owns. No tensor is
     * bound yet: the shapes depend on the run.
     *
     * @param cfg Configuration bytes from the plan. The blob is owned by the plan
     *            and stays valid for the lifetime of the node.
     * @return true on success; false moves the node to NodeState::Fault.
     * @pre The node is in NodeState::Created (or Fault, after Reset()).
     * @post On success the node is in NodeState::Initialized and the port table is
     *       final.
     * @note Owns no tensor, so it is fine to call before any region exists.
     */
    virtual bool Init(const NodeCfg & cfg) = 0;

    /**
     * @brief Score the tensor this port could take.
     *
     * The graph uses the answer to pick the region and the dtype: it intersects
     * TensorNegotiateRequest::access_type with what it can allocate, and it reads
     * TensorNegotiateRequest::tensor_type as a score per dtype (100 for the port
     * type, lower for a conversion the node can do, 0 to refuse the pair).
     *
     * @param tensor_name Name of the port the tensor would bind to.
     * @param req Answer to fill in.
     * @return true when the port exists and the answer is filled; false when the
     *         node does not know the port.
     * @pre The node is in NodeState::Initialized.
     */
    virtual bool NegotiateIOTensor(const std::string & tensor_name, TensorNegotiateRequest & req) = 0;

    /**
     * @brief Bind the resolved regions.
     *
     * Every bound tensor takes one reference, released by UnbindPorts() or by the
     * destructor. A required port that is missing fails the call. The graph passes
     * every phase binding at once; TensorBinding::phase selects the set the node
     * uses for a given RunExtents::phase.
     *
     * @param bindings Port/tensor pairs (all phases) the graph resolved.
     * @return true when the node is runnable; false moves it to NodeState::Fault.
     * @pre The node is in NodeState::Initialized (or Bound, to rebind).
     * @post On success the node is in NodeState::Bound.
     */
    virtual bool BindPorts(std::vector<TensorBinding> & bindings) = 0;

    /**
     * @brief Drop the port bindings and their references.
     * @pre None: callable in any state.
     * @post The node is in NodeState::Initialized (or still Fault, which Reset
     *       clears).
     */
    virtual void UnbindPorts() = 0;

    /**
     * @brief Batches the node can run.
     *
     * Asked after BindPorts() and again after ChangeBatch(). A listed batch is
     * supported exactly; @c -1 means dynamic, any batch works (a NEON attention
     * core reports @c [1,-1] for its decode form and its ABRQ prefill form). A
     * batch that is neither listed nor covered by @c -1 is a scheduling error.
     *
     * @param batches Output list, replaced by the call.
     * @return Number of entries written, or -1 when the node cannot be asked yet.
     * @pre The node is in NodeState::Bound.
     */
    virtual int QueryBatch(std::vector<int32_t> & batches) const = 0;

    /**
     * @brief Switch to one supported batch.
     *
     * Swaps the artifact or the kernel, re-points the ports to the tensors bound for
     * that batch and re-checks the shapes. The graph calls this before the run that
     * needs the new batch, never in the middle of one.
     *
     * @param batch Batch to switch to, one of the values QueryBatch() reported.
     * @return true on success; false leaves the node on its previous batch.
     * @pre The node is in NodeState::Bound.
     */
    virtual bool ChangeBatch(int32_t batch) = 0;

    /**
     * @brief Execute once.
     *
     * The node reads and writes the regions through its bindings; the engine does
     * not copy, convert or reorder anything. The geometry of this run is in
     * @p extents, so two runs may differ in shape as long as the binding allows it.
     *
     * @param extents Batch and per-port geometry of this run.
     * @return true on success; false moves the node to NodeState::Fault.
     * @pre The node is in NodeState::Bound and every required port is bound.
     * @post The output ports hold the result; state ports hold the new state.
     */
    virtual bool Run(const RunExtents & extents) = 0;

    /**
     * @brief Expose the tensors the node owns.
     *
     * The state a node keeps (kv cache, GDN S/cS) belongs to the node, not to the
     * plan: this call hands out its tensors so the graph can see them. The regions
     * stay the node's property and the pointers stay valid until Reset().
     *
     * @param out Output list, appended to by the call.
     * @note A node that owns no state writes nothing.
     */
    virtual void ExportStateTensors(std::vector<ITensor *> & out) = 0;

    /**
     * @brief Tear the node down to NodeState::Created.
     *
     * Releases the port bindings, the state it owns and everything Init acquired.
     * Legal in any state, including Fault, which is how a failed node is recovered.
     *
     * @pre None.
     * @post NodeState::Created, no ports, no state.
     */
    virtual void Reset() = 0;

    /** @brief Current lifecycle state. */
    NodeState state() const { return state_; }

    /** @brief Batch the node is switched to, 0 before the first ChangeBatch(). */
    int32_t batch() const { return batch_; }

protected:
    ///@{
    /** @name State machine helpers
     *  For the implementation only: they check the transition and report a wrong
     *  order instead of letting it pass.
     */
    /** @brief Created -> Initialized. */
    bool mark_initialized();
    /** @brief Initialized -> Bound with the batch that was bound. */
    bool mark_bound(int32_t batch);
    /** @brief Check that a run is legal (Bound). */
    bool begin_run();
    /** @brief Move to Fault after a failed step. */
    void mark_fault();
    ///@}

    NodeState state_ = NodeState::Created;
    int32_t   batch_ = 0;
};

}  // namespace ggml_adla::graph

#endif
