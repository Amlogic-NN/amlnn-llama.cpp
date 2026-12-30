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


// Base class for the nodes that run one ADLA artifact.
//
// Inheritance path of an NPU node:
//
//     IComputeNode -> AdlaNode -> AdlaGDNNode  (model side)
//                             \-> LayerfNode   (model side)
//
// AdlaNode owns what every artifact node shares: the artifact name and hash from
// the plan, the runner handle, the batch to subgraph mapping and the port fences.
// The model side only implements the port table and the parsing of its own cfg
// bytes (NpuCfg).
//
// AdlaNode owns the artifact session itself (nnsdk context, subgraph table, dma-buf
// binding), so a model only supplies its port table and its cfg parsing. The nnsdk
// entry points stay inside adla_node.cpp.
#ifndef ADLA_GRAPH_ADLA_NODE_H
#define ADLA_GRAPH_ADLA_NODE_H

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "nnsdk2.h"

#include "convert.h"

#include "node.h"
#include "tensor.h"

namespace ggml_adla::graph {

class AdlaNode : public IComputeNode {
public:
    /**
     * @brief Build an artifact node.
     * @param name Node name; the factory passes the name the plan gives it. An empty
     *             name is refused when the graph adds the node.
     */
    explicit AdlaNode(std::string name = std::string());
    ~AdlaNode() override;

    const std::string & name() const override;
    size_t port_count() const override;
    const PortDesc & port(size_t index) const override;
    const std::string & artifact() const;

    // Bounded memcpy: copy src into dst at a byte offset inside dst. A zero byte
    // count is a no-op; an offset outside dst is refused.
    static bool copy_region(void * dst, size_t dst_bytes, size_t offset, const void * src,
                            size_t bytes);

    bool Init(const NodeCfg & cfg) override;
    bool NegotiateIOTensor(const std::string & tensor_name, TensorNegotiateRequest & req) override;
    bool BindPorts(std::vector<TensorBinding> & bindings) override;
    void UnbindPorts() override;
    int  QueryBatch(std::vector<int32_t> & batches) const override;
    bool ChangeBatch(int32_t batch) override;
    // Select a specific subgraph by index. For nodes whose subgraph key is not
    // the batch token count (e.g. a 2-D (M, BN) FA grid). Like ChangeBatch, this
    // only selects the function; the next Run binds its ports over the old ones.
    bool SelectSubgraphById(int32_t index);
    bool Run(const RunExtents & extents) override;
    void ExportStateTensors(std::vector<ITensor *> & out) override;
    void Reset() override;

protected:
    struct ConvertIo;
    struct PortRegion;
    struct OffsetCopyState;
    struct DirectPool;
    struct DirectRegion;
    struct PhasePortBinding;
    struct PhaseAuxGroup;
    struct SubgraphIo;
    struct StateIo;
    struct Impl;
    Impl & adla_state() const;

    // Parse the cfg bytes. The default reads the NpuCfg an artifact node always has
    // (artifact, hash, state ports); a derived type overrides it to keep more.
    virtual bool on_cfg(const NodeCfg & cfg);

    // Artifact session. AdlaNode owns the whole lifecycle: open with the hash
    // check, read the subgraph table, bind the port regions as dma-buf, run one
    // subgraph, close.
    // CRC32 of the artifact against the digest from the plan. Empty = no check.
    static bool verify_file_digest(const std::string & path, const std::vector<uint8_t> & want);

    // Hooks for a derived node that parses its own cfg.
    void set_artifact(std::string artifact);
    void set_artifact_hash(std::vector<uint8_t> hash);
    // Ports the artifact keeps as state: the graph must not see them as ports.
    void set_state_tensors(std::vector<std::string> names);
    // Custom operators the artifact's graph carries (NpuCfg.custom_ops).
    void set_custom_ops(std::vector<std::string> names);
    // GGML_ADLA_OUTPUT_DIR + the artifact name from the cfg
    std::string artifact_path() const;

protected:
public:
    /** @brief Number of functions (batch sizes) the artifact carries. */
    size_t subgraph_count() const;

    /** @brief Token extent of every function, as the probe derived it. */
    const std::vector<uint32_t> & subgraph_tokens() const;

    /**
     * @brief CRC32 of a file, 4 bytes; empty when the file cannot be read.
     *
     * A utility, not node state: the plan binds the artifact by this value and the
     * tools build the same value into a cfg.
     */
    static std::vector<uint8_t> file_digest(const std::string & path);

protected:
    // Reference for a bound port region: the graph owns the dmabuf, the node only
    // keeps it alive while the artifact may touch it.
    const std::vector<TensorRef> & bound_ports() const;
    // Bumped when a batch switch changed the bound subgraph, so the caller knows the
    // artifacts I/O changed (the regions themselves stay the graph's).
    uint64_t io_revision() const;
    size_t   io_count() const;
    int      io_fd(size_t index) const;

    bool artifact_open();
    // Register NpuCfg.custom_ops with the session; a refusal is not fatal.
    bool register_custom_ops();
    int  subgraph_for_batch(int32_t batch) const;
    // Fills subgraph_tokens_ from the probed port shapes (see the .cpp).
    void derive_tokens();
    // Fills ports_ from the artifact I/O: that table is what the graph sees through
    // port_count()/port(i), so the probe is the only source of it.
    void build_ports();
    // amlnn_tensor_type -> graph dtype; false when the SDK type has no counterpart.
    static bool tensor_data_type_of(int32_t sdk_type, TensorDataType * out);
    bool artifact_query_subgraphs();
    bool artifact_bind(const std::vector<ITensor *> & ports);
    bool artifact_run(int subgraph);
    void artifact_close();
    void release_state_io();
    std::vector<ITensor *> ports_of_slots() const;
    // Holds the driver allocated state for the run: that memory has no fence, so the
    // node is the only thing that can keep an outside access off it. Dmabuf ports are
    // not locked: their fence is issued by begin_read/begin_write itself.
    bool lock_state();
    void unlock_state();
    bool convert_inputs();
    bool convert_outputs();

    bool apply_offset_copies(const RunExtents & extents);
    // BindPorts step: take the dest slice_offset as the V buffer base and find the
    // already registered fd handle (no per-run registration).
    void prepare_offset_binding(OffsetCopyState & copy);
    // Run step: bind the output port into the pool at base_offset + rows[0] *
    // row_bytes; a later run may bind the same index again (overrides the old one).
    bool try_bind_offset_output(const amlnn_tensor_attr & at, ITensor * port_tensor,
                                size_t port_index);
    bool update_offset_binds();
    bool read_rows_contiguous(ITensor * rows, size_t n_rows, size_t row_bytes,
                              const ITensor * dest, int32_t * first_row);
    void reset_offset_binds();
    // True when Aux-role tensors are ordinary IO ports (FaNpuNode's K/V cache
    // views are shared with the write path, so they carry role Aux).
    virtual bool aux_bindings_are_ports() const { return false; }
    // True when the node binds its ports itself (no standard artifact_bind).
    virtual bool uses_direct_binding() const { return false; }
    // Bindings/helpers: BindPorts registers every distinct dmabuf fd once. Run
    // selects a phase set, computes the offset inside the fd and binds it; the
    // same fd can be bound any number of times.
    bool register_direct_pool(ITensor * t, int * fd, size_t * span, size_t * base_offset);
    bool register_binding_dmabufs(const std::vector<TensorBinding> & bindings);
    bool bind_direct_pool_port(const char * port_name, int fd, size_t offset, bool input);
    bool select_phase_bindings(int32_t phase, int32_t batch);
    bool build_offset_copies(int32_t phase, int32_t batch);
    bool tensor_dmabuf_offset(const ITensor * t, int * fd, size_t * base_offset) const;
    bool alloc_direct_region(size_t bytes, void ** ptr, void ** handle = nullptr);
    bool bind_direct_region_port(const char * port_name, void * ptr, void * handle, bool input);
    void release_direct_resources();
    OffsetCopyState * offset_copy_for_port(size_t port_index);
    // True when tensor is one of the regions bound to this node's own ports.
    bool dest_is_bound_port(const ITensor * tensor) const;

    void set_name(std::string name);

private:
    std::unique_ptr<Impl> impl_;

};

// AdlaGDNNode (nodes/gdn_node.h) derives from AdlaNode: it detects and owns the
// S/cS state ports, allocates node-owned State pairs and swaps input/output
// bindings after every Run, so the next Run reads the state the last one wrote.

}  // namespace ggml_adla::graph

#endif
