// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

/*
 * vulkan_attn.h - run the per-layer attention core on a Vulkan device
 *                      (Mali GPU) from inside the ADLA backend.
 *
 * The ADLA backend receives the whole transformer graph. The MLP blocks and
 * the Q/K/V projections run on the NPU (nnsdk), everything else runs on a CPU
 * fallback. This module adds a third executor: the per-layer attention core
 * (kq MUL_MAT -> masked softmax -> kqv MUL_MAT -> attn_output projection ->
 * bias add) is packed into a small graph and computed on an independent
 * "Vulkan" backend found through the public ggml-backend device registry.
 * When the consuming layer graph folds the Wo projection, the mini graph stops
 * at the pre-Wo activation instead and the sink writes that tensor back; the
 * layer graph owns the Wo FC.
 *
 * The K/V cache is managed by the Vulkan side: each layer keeps device-resident
 * mirrors of the llama cache tensors (cache_k_l<il>, cache_v_l<il>). Every
 * graph call only uploads the cache cells written by that call (they are
 * reported by the I64 k_idxs/v_idxs tensors of the graph's SET_ROWS nodes);
 * append-only workloads therefore never re-upload stale rows. When cells are
 * reused (eviction/rollover), the whole read region is re-uploaded so the mirror
 * stays correct.
 *
 * All MUL_MATs in the sink run with GGML_PREC_F32 accumulation. Any failure
 * disables the sink for the current block and the caller falls back to the
 * CPU path, preserving current behavior.
 *
 * Runtime env:
 *   GGML_ADLA_VK_ATTN       (default 0)  enable the Vulkan attention sink
 *
 * The ADLA backend keeps its NNSDK flow untouched; this module only consumes
 * the public ggml-backend API (no Vulkan headers, no linking against the
 * Vulkan loader).
 */
#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

struct ggml_backend;
struct ggml_backend_device;
struct ggml_backend_buffer_type;
struct ggml_backend_buffer;
struct ggml_cgraph;
struct ggml_context;
struct ggml_tensor;

namespace adla_vk {

// One recognized per-layer attention core in a delivered cgraph.
// All pointers belong to the cgraph being computed.
struct attn_vk_block {
    int il = -1;                    // layer id parsed from the cache leaf name

    ggml_tensor * kq     = nullptr; // MUL_MAT  (k cache view x q), GQA broadcast
    ggml_tensor * soft   = nullptr; // SOFT_MAX (kq, mask) - scale/max_bias in op_params
    ggml_tensor * kqv    = nullptr; // MUL_MAT  (v_cont x soft)
    ggml_tensor * wo_mm  = nullptr; // MUL_MAT  attn_output.weight
    ggml_tensor * wo_add = nullptr; // ADD(bias) - may be null
    ggml_tensor * wo_in  = nullptr; // wo_mm->src[1]: PRE-Wo attention activation

    ggml_tensor * k_leaf = nullptr; // cache_k_l<il> leaf
    ggml_tensor * v_leaf = nullptr; // cache_v_l<il> leaf
    ggml_tensor * q_src  = nullptr; // kq->src[1] (permuted q view)
    ggml_tensor * mask   = nullptr; // soft->src[1] (F32 mask)
    ggml_tensor * bias   = nullptr; // wo_add src bias leaf (may be null)
    ggml_tensor * set_k  = nullptr; // SET_ROWS that wrote the K cache
    ggml_tensor * k_idxs = nullptr; // I64 cells written by set_k (M entries)
    ggml_tensor * set_v  = nullptr; // SET_ROWS that wrote the V cache
    ggml_tensor * v_idxs = nullptr; // I64 rows written by set_v (may be per-head)

    ggml_tensor * out    = nullptr; // terminal node whose data we write back
    // Destination override: the port-owned f32 scratch the core result is
    // written into (the attention core hands its value to the NPU region, so it
    // does not need a ggml tensor). Null keeps the graph tensor.
    void * dst_override  = nullptr;

    // All intermediate nodes of the replicated chains (k-view chain, v chain
    // incl. CONT, kqv->wo chain incl. CONT). These are recomputed inside the
    // mini-graph, so the CPU slice may (and should) skip them too.
    std::vector<ggml_tensor *> chain_k;  // kq->src[0] .. k_leaf (views only)
    std::vector<ggml_tensor *> chain_v;  // kqv->src[0] .. v_leaf (incl. CONT)
    std::vector<ggml_tensor *> chain_out; // wo_mm->src[1] .. kqv (incl. CONT)

    // Event index of this block (max node index it still owns). last is the
    // effective one: the caller picks last_full, or last_pre_wo when the
    // consuming pair graph folded this Wo (wo_folded) and the sink therefore
    // stops at wo_in. last_pre_wo is strictly smaller than the Wo MUL_MAT, so
    // the pair graph's own event (which ends on that MUL_MAT) runs after this
    // one and reads the tensor this block wrote.
    int last         = -1;
    int last_full    = -1;          // kq..wo_mm/wo_add
    int last_pre_wo  = -1;          // kq..chain_out top (wo_in)
    bool wo_folded   = false;       // consuming pair graph bakes the Wo FC
};

// Scan a delivered graph for attention-core blocks (one per layer present).
// Blocks that cannot be fully matched (unexpected topology) are skipped and
// simply keep running on the CPU fallback.
std::vector<attn_vk_block> detect_attn_vk_blocks(const ggml_cgraph * cgraph);

// Persistent per-ADLA-context Vulkan sink runner.
class runner {
public:
    ~runner();

    // Lazily finds and initializes the Vulkan device. Returns true when the
    // sink is usable for the given layer (device found + layer enabled).
    bool available(int il);

    // Name of the selected Vulkan device (empty until initialized).
    const char * device_name() const { return dev_name_.c_str(); }

    // Run one layer's attention core on the Vulkan device.
    // Returns false on failure (caller reverts to the CPU path).
    bool run_block(const attn_vk_block & block, const ggml_cgraph * cgraph);

private:
    struct layer_state {
        ggml_tensor * vk_k  = nullptr; // device mirror of cache_k_l<il>
        ggml_tensor * vk_v  = nullptr; // device mirror of cache_v_l<il>
        ggml_tensor * vk_wo = nullptr; // device copy of attn_output.weight
        struct ggml_context * ctx_k  = nullptr; // owning ctx of vk_k (kept alive with buf_k)
        struct ggml_context * ctx_v  = nullptr; // owning ctx of vk_v (kept alive with buf_v)
        struct ggml_context * ctx_wo = nullptr; // owning ctx of vk_wo (kept alive with buf_wo)
        struct ggml_backend_buffer * buf_k  = nullptr;
        struct ggml_backend_buffer * buf_v  = nullptr;
        struct ggml_backend_buffer * buf_wo = nullptr;
        int64_t cells_uploaded = 0;    // cells written into the mirror so far
    };

    bool init_once();
    layer_state & state_for(int il);
    bool ensure_cache(const attn_vk_block & block, layer_state & st);
    bool ensure_wo(const attn_vk_block & block, layer_state & st);
    bool sync_cache(const attn_vk_block & block, layer_state & st);
    bool compute_attn(const attn_vk_block & block, layer_state & st);

    // The causal attention mask [n_kv, M, 1, 1] is identical across layers,
    // so one shared device mirror is kept for the whole runner; it is
    // (re)allocated and fully uploaded only when the shape or the source leaf
    // changes (the content for a fixed (n_kv, M) is deterministic).
    bool ensure_mask(const ggml_tensor * mask_src);

    struct ggml_tensor         * mask_mirror_ = nullptr;
    struct ggml_context        * mask_ctx_    = nullptr;
    struct ggml_backend_buffer * mask_buf_    = nullptr;
    const ggml_tensor          * mask_leaf_   = nullptr; // identity of source leaf

    std::mutex mtx_;

    bool tried_ = false;
    bool ok_    = false;

    struct ggml_backend        * backend_ = nullptr;

    struct ggml_backend_device * dev_    = nullptr;
    struct ggml_backend_buffer_type * buft_ = nullptr;
    std::string dev_name_;

    std::unordered_map<int, layer_state> layers_;
};

bool vk_attn_enabled();

} // namespace adla_vk
