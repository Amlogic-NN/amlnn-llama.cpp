// SPDX-License-Identifier: MIT
/*
 * Copyright (c) 2026 The ggml authors
 * Portions Copyright (c) 2026 Amlogic, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without limitation the rights to
 * use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <mutex>

// nnsdk2 runtime (amlnn_* C API). The header itself is pure C declarations so
// it is safe to include on host builds; only the .so is absent there.
#include "nnsdk2.h"

// ggml_type for the direct-output destination struct below.
#include "ggml.h"

// Patch bucket ladder of the vision tower (shared with the builder).
#include "ggml-adla-vision-buckets.h"

// Minimal ADLA runtime handle used by the transformer-specific APIs. We do
// not need the full adla_runtime.h, only the opaque handle type for casts.
struct ADLA_INPUT_ARGS;
typedef void * ADLA_HANDLE;

// Whether the NPU runtime is usable in this process. This is true only when
// libnnsdk.so could be dlopen'd (i.e. on the aarch64 target board). On host
// builds it stays false and the backend falls back to CPU execution.
bool adla_runtime_available();

// Loaded on first use. Loads libnnsdk.so once and returns whether it succeeded.
bool adla_runtime_load();

// ---------------------------------------------------------------------------
// nnsdk2 inference session
//
// Wraps the amlnn_init/query/inputs_set/run/outputs_get/destroy lifecycle for
// a single compiled .adla model. One session per (n_ctx, n_batch) compiled
// binary; sessions are cached by the backend across graph_compute calls.
//
// DMA mode: allocates DMA buffers for input/output via amlnn_alloc_dma_mem
// and binds them with amlnn_bind_dma_mem. The NPU reads/writes directly to
// these CPU-accessible buffers, eliminating the kernel copy overhead of the
// amlnn_inputs_set/amlnn_outputs_get path.
// ---------------------------------------------------------------------------

struct adla_runtime_session {
    void *     nn_ctx = nullptr;          // amlnn context handle
    uint32_t   n_input  = 0;
    uint32_t   n_output = 0;
    std::vector<amlnn_tensor_attr>  input_attrs;
    std::vector<amlnn_tensor_attr>  output_attrs;

    // Last submodel actually selected on this session (-1 = unselected).
    // Restored when nn_ctx re-opens (the SDK default subgraph is NOT subgraph 0
    // on the current nnsdk, so re-selection on reopen matters).
    int32_t  active_subgraph = -1;
    uint32_t subgraph_count  = 0;  // AMLNN_QUERY_SUBGRAPH_NUM result (0 = unknown)
    // Token extent of every subgraph, in subgraph order, read from
    // AMLNN_QUERY_INPUT_ATTR after selecting each one. Filled on demand so the
    // runtime does not have to be told the ladder it was built with.
    std::vector<uint32_t> token_sizes;

    // Stored for re-opening; attrs above are preserved.
    std::string model_path;

    // Private-context mode (the vision tower): allocate I/O through
    // amlnn_alloc_dma_mem instead of the shared dma-buf pool, because nothing
    // else can see this context and the pool exists only to share across them.
    bool dma_internal_only = false;

    // Serializes nn_ctx destroy/reopen.
    std::mutex ctx_lock;

    // ---- DMA state (may be released independently of nn_ctx) ----
    // Per-index DMA: every input/output tensor of the loaded .adla binary gets
    // its own amlnn_dma_memory buffer (mem.index = tensor index), so
    // multi-input/multi-output graphs are fully supported (single in/out
    // models use index 0). dma_in_cap[out_cap][i] tracks the allocated byte
    // size of buffer i; dma_fits_current() compares it against the active
    // subgraph's size_with_stride per index.
    // Slots whose buffer is a caller-owned dmabuf (role-shared regions).
    // Registered BEFORE ensure_dma_bound(), so dma_alloc_bind() never allocates
    // a pooled buffer for them; -1 means "use the pool". The registration
    // survives release_dma() (it is the caller's intent, not the allocation).
    struct dma_ext_slot {
        int      fd    = -1;
        uint32_t bytes = 0;
    };
    std::vector<dma_ext_slot> dma_in_ext;
    std::vector<dma_ext_slot> dma_out_ext;

    std::vector<amlnn_dma_memory> dma_inputs;
    std::vector<amlnn_dma_memory> dma_outputs;
    std::vector<amlnn_dma_config> dma_cfg_in;
    std::vector<amlnn_dma_config> dma_cfg_out;
    std::vector<uint32_t>         dma_in_cap;
    std::vector<uint32_t>         dma_out_cap;
    // Per slot: the bound fd belongs to the caller (a role region), so
    // release_dma() must not hand it back to the dmabuf pool.
    std::vector<uint8_t>          dma_in_owned;
    std::vector<uint8_t>          dma_out_owned;
    // Max-shaped DMA plan: a model whose subgraphs have different I/O counts
    // and sizes (the row-chunked encoder switches pre/attn/post per layer)
    // would otherwise free + re-allocate DMA on every switch, which costs a
    // full model re-activation per switch (measured ~100 ms). With a plan the
    // buffers are allocated once for the largest slot of every subgraph and a
    // switch only re-binds.
    void dma_plan_max(uint32_t n_in, uint32_t n_out,
                      const std::vector<uint32_t> & in_bytes,
                      const std::vector<uint32_t> & out_bytes);
    bool    dma_planned   = false;
    uint32_t dma_plan_in  = 0, dma_plan_out = 0;
    std::vector<uint32_t> dma_plan_in_bytes, dma_plan_out_bytes;

    bool    dma_allocated = false;        // DMA memory has been allocated
    // Pooled lends a role region replaced; released once the new bind is live.
    std::vector<std::pair<int, uint32_t>> dma_pending_release;
    void dma_release_pending();

    bool    dma_bound     = false;        // DMA memory is currently bound
    // Subgraph the live bindings were made for (-1 = none). A select drops the
    // driver bindings, so a run whose target differs must not reuse them.
    int32_t dma_bound_for = -1;
    // A select drops the driver mappings; the next bind pass unbinds once more
    // so it never writes over a half-live mapping set.
    bool    dma_select_dropped = false;
    bool    dma_role_batch = false;       // role_bind() batch open (defer binds)
    bool    dma_role_batch_dirty = false; // a slot registration changed in it

    // ---- Persistent state ping-pong (GDN group S / cS) ----
    // A pair owns TWO dedicated DMA buffers and maps them onto one graph input
    // slot and one graph output slot. `cur` selects the buffer that holds the
    // input role; the other one receives the output. Both roles carry the same
    // geometry, so one unbind + bind flips them: the output of this run becomes
    // the input of the next one, with no host copy and no dtype conversion.
    // The buffers are NOT dma_inputs/dma_outputs, so a per-index re-allocation
    // (subgraph switch, size growth) never frees them and the state survives.
    struct dma_state_pair {
        amlnn_dma_memory mem[2];
        amlnn_dma_config cfg[2];
        uint32_t         in_slot  = 0;
        uint32_t         out_slot = 0;
        uint32_t         bytes    = 0;   // buffer bytes (fp16 boundary size)
        int              cur      = 0;   // buffer index bound as the input role
        // Sequence cell this pair set belongs to. A server drives several
        // sequences through the same session, so every cell gets its own set;
        // only the active cell is bound to the graph slots.
        uint32_t         cell     = 0;
        // True while both buffers are mapped on the driver. A subgraph select
        // drops every mapping, so the run path checks this before amlnn_run.
        bool             bound      = false;
    };
    std::vector<dma_state_pair> dma_pairs;
    uint32_t pair_cells = 1;   // sequence cells the pairs are split into
    uint32_t pair_cell  = 0;   // cell whose pairs are bound right now
    uint32_t pair_n     = 0;   // pairs per cell (0: one set, no split)

    // Physical index of a logical pair of the active cell.
    uint32_t pair_phys(uint32_t pair) const {
        return pair_n ? pair_cell * pair_n + pair : pair;
    }

    adla_runtime_session() = default;
    ~adla_runtime_session();

    adla_runtime_session(const adla_runtime_session &) = delete;
    adla_runtime_session & operator=(const adla_runtime_session &) = delete;

    // Load a compiled .adla binary by path. Returns false if the runtime is
    // unavailable or the model failed to load. Queries and caches input/output
    // attributes and the AMLNN_QUERY_SUBGRAPH_NUM subgraph count (preserved
    // across reopen). DMA memory is NOT allocated here — it is allocated
    // lazily by ensure_dma() on the first run() call.
    bool open(const char * model_path);

    bool is_open() const { return nn_ctx != nullptr; }

    // Select the active submodel for multi-subgraph .adla binaries.
    // submodel_index is 0-based (0 = default/decode, 1+ = prefill sizes).
    // Uses amlnn_select_subgraph exclusively (unbind DMA -> select -> re-bind;
    // the deprecated amlnn_set_input_shapes path is removed). Returns false if
    // selection failed. Must be called before run(). I/O attrs (n_elems/size)
    // track the selected subgraph.
    bool select_submodel(int32_t submodel_index);

    // Select each subgraph in turn, read its hidden-state extent, restore the
    // previous selection. Empty on failure.
    const std::vector<uint32_t> & subgraph_token_sizes();

    // Return the number of submodels in the loaded .adla binary.
    // Returns 1 if the runtime does not support querying submodel count.
    int32_t get_submodel_num();

    // Destination for one NPU output: driver DMA bytes converted straight
    // into `data` as `type` (element count n_elems; 0 = all elements of the
    // output attr), skipping any float intermediate.
    struct adla_out_dst {
        void *    data    = nullptr;
        ggml_type type    = GGML_TYPE_F32;
        uint32_t  n_elems = 0;
    };

    // ---- DMA I/O: three-phase transport (no run-side copies) ----
    // The DMA memory allocated below is the ONLY memory the NPU can see (the
    // SDK rejects user-allocated virtual addresses). To stop staging every
    // block I/O through temporary host buffers, the block runners use:
    //   1. dma_available()   - DMA symbols loaded and not force-disabled.
    //   2. ensure_dma_bound() - allocate+bind per-index DMA buffers for the
    //      ACTIVE subgraph. Buffers are REUSED across subgraph switches as
    //      long as every index's size_with_stride still fits (the driver only
    //      needs unbind -> select_subgraph -> bind); memory is freed and
    //      re-allocated only when a size_with_stride outgrows its buffer.
    //   3. dma_in_ptr()/dma_out_ptr() - direct CPU access to the bound DMA
    //      regions. The runner fills inputs (and zero-pads in place) here,
    //      with NO std::vector staging. Padding is written into the DMA
    //      virtual-address range itself.
    //   4. run_bound_to(dst) - amlnn_run, then read every output straight
    //      into the dst list. Never touches input memory.
    // The only copy left is the explicit cross-context boundary write (hidden
    // state handed from one layer's NPU output to the next layer's input),
    // done by the caller through dma_in_ptr() before run_bound_to().
    bool     dma_available();
    bool     ensure_dma_bound();
    void   * dma_in_ptr (uint32_t i);          // start of bound input i
    uint32_t dma_in_bytes (uint32_t i) const;  // allocated bytes of input i
    void   * dma_out_ptr(uint32_t i);          // start of bound output i
    uint32_t dma_out_bytes(uint32_t i) const;  // allocated bytes of output i
    // Pair-aware variants: when slot i belongs to a state pair, return the
    // buffer that currently holds that role (the dma_inputs / dma_outputs
    // entry of a paired slot is unbound and must not be used).
    void   * dma_in_slot_ptr (uint32_t i);
    void   * dma_out_slot_ptr(uint32_t i);
    // Bind a caller-owned dmabuf to one I/O slot instead of a pooled buffer
    // (W3 boundary links). The caller keeps the fd; the session releases
    // whatever the slot held and re-binds. The address is the driver's mapping.
    bool     dma_slot_bind_external(uint32_t slot, bool input, int fd, uint32_t bytes);
    // Register (or replace) the caller-owned dmabuf of one slot without waiting
    // for a bind; the next dma_alloc_bind/bind_all uses it.
    void     dma_slot_set_external(uint32_t slot, bool input, int fd, uint32_t bytes);
    // Register a caller-owned dmabuf for one slot and, when the session is
    // already bound, re-bind immediately (no-op if the slot is already on it).
    // Use this instead of set_external()+bind_external(): it is correct both
    // before the first ensure_dma_bound() and after.
    bool     dma_slot_use_external(uint32_t slot, bool input, int fd, uint32_t bytes);
    // Register a batch of role slots before binding any of them. The driver's
    // unbind is global, so N registrations that each change a slot's fd must not
    // cost N full re-binds: begin() defers the binds, end() does one
    // dma_bind_all() when at least one registration changed something.
    void     dma_role_batch_begin();
    bool     dma_role_batch_end();
    // Stamp one slot as "caller-owned dmabuf fd" without binding it; the next
    // dma_bind_all() (or the role batch flush) binds it.
    void     dma_slot_stamp_external(uint32_t slot, bool input, int fd, uint32_t bytes);
    // True when the slot is registered on exactly this caller-owned dmabuf.
    // Used by the boundary links to skip a fill only when the consumer really
    // reads the region the producer wrote.
    bool     dma_slot_is_external(uint32_t slot, bool input, int fd) const;
    // ---- state ping-pong (see dma_state_pair) ----
    // Allocate both buffers of a pair for graph slots in_slot / out_slot of
    // the ACTIVE subgraph and zero them. Returns the pair index, or -1 when
    // the two slots do not share the same driver size (a pair that cannot swap
    // roles) or the driver refuses the allocation. Call dma_bind_all() after
    // the last dma_pair_open() of a set.
    int  dma_pair_open (uint32_t in_slot, uint32_t out_slot);
    // Declare the pair-set layout: `ncells` sequence cells, `per_cell` pairs
    // each. Pairs are pushed cell-major, so pair i of cell c is
    // dma_pairs[c * per_cell + i]. Accessors keep taking the logical index.
    void dma_pair_set_cells(uint32_t ncells, uint32_t per_cell);
    // Serve another sequence cell: re-bind the pairs of that cell. Returns
    // false when the cell index is out of range or the driver refuses.
    bool dma_pair_select_cell(uint32_t cell);
    uint32_t dma_pair_cell()  const { return pair_cell; }
    // Logical pairs of one cell (the count the accessors index with).
    uint32_t dma_pair_count() const { return pair_n ? pair_n : (uint32_t) dma_pairs.size(); }
    uint32_t dma_pair_cells() const { return pair_cells; }
    // Buffer bytes of one logical pair (0 when unknown).
    uint32_t dma_pair_bytes(uint32_t pair) const;
    // True when every pair of the active cell is mapped on the driver.
    bool dma_pairs_ready() const;
    // Re-bind when the driver dropped the mappings (subgraph select) or a pair
    // of the active cell is not mapped. Safe to call before every run.
    bool ensure_bindings_ready();
    // Same, but with the byte size given explicitly: the two slots may belong to
    // DIFFERENT subgraphs of the artifact (the encoder's h/ctx/q links), where
    // the current subgraph never exposes both roles at once.
    int  dma_pair_open_sized(uint32_t in_slot, uint32_t out_slot, uint32_t bytes);
    // Free every pair. Called when the nn_ctx dies; release_dma() keeps the
    // pair buffers on purpose, so a subgraph switch cannot lose the state.
    void dma_pair_close();
    // Input role of the S pairs (entry.cur); all pairs are swapped together,
    // only the boundary role reset can give S and cS a different role.
    int  dma_pair_cur()     const { return dma_pairs.empty() ? 0 : dma_pairs[pair_phys(0)].cur; }
    void * dma_pair_in_ptr (uint32_t pair);    // current input-role buffer
    void * dma_pair_out_ptr(uint32_t pair);    // current output-role buffer
    // Seed the current input role with n f32 elements (converted to the
    // boundary dtype) or read it back as f32. Boundary / cache paths only:
    // both touch mem.viraddr directly, never amlnn_inputs_set / outputs_get.
    bool dma_pair_fill_f32(uint32_t pair, const float * src, uint32_t n_elems);
    bool dma_pair_read_f32(uint32_t pair, float * dst, uint32_t n_elems);
    // Flip every pair and re-bind all buffers (unbind -> bind). Unbind+bind
    // does not destroy DMA buffer contents, so the state survives the swap.
    bool dma_pair_swap();
    // Re-stamp + re-bind one pair to the slots its current role selects, without
    // the global unbind (used by dma_pair_swap and dma_pair_set_roles).
    bool dma_pair_rebind(uint32_t pair);
    // Current input-role buffer index (0/1) of one pair, or -1 when bad.
    int  dma_pair_role(uint32_t pair) const;
    // Force the input role of every pair from `role` (indexed by pair) and
    // re-bind once when anything changed. Mirrors the host staging path's
    // entry.cur = 0 boundary reset, per state item.
    bool dma_pair_set_roles(const std::vector<int> & role);
    // Copy `bytes` host bytes into DMA input i. This is the single allowed
    // cross-context copy; it must NOT be reached from run paths.
    bool dma_fill_input(uint32_t i, const void * src, uint32_t bytes);
    // Raw native fill from an f16 source: `n_elems` values in the boundary's
    // own dtype. An fp16 boundary is a plain memcpy, an fp32 boundary widens.
    // This is the f16 counterpart of adla_out_dst{GGML_TYPE_F16}: it keeps an
    // NPU -> NPU hop in f16, with no f32 staging and no ggml tensor in between.
    bool dma_fill_input_f16(uint32_t i, const void * src, uint32_t n_elems);
    // Zero the DMA input-i tail [from_bytes, capacity) in place (batch pad).
    bool dma_zero_input_tail(uint32_t i, uint32_t from_bytes);
    // Run + read outputs into dst. Inputs must already be resident in the
    // bound DMA buffers (no copy is performed here).
    bool run_bound_to(const std::vector<adla_out_dst> & dst);

    // Read outputs (already produced by a previous run) straight into dst
    // WITHOUT running the model. Used to defer the k_normed/vcur readback of
    // a fused layer to the phase-1 event (the session must stay bound/held).
    bool read_outputs_to(const std::vector<adla_out_dst> & dst);

    // Explicitly non-DMA fallback (SDK without DMA symbols):
    // amlnn_inputs_set/outputs_get with per-index sizes and direct-dst writes.
    // Temporary staging pads (compiled batch > actual) are the caller's job.
    bool run_fallback_to(const std::vector<const void *> & data,
                         const std::vector<uint32_t> &    sizes,
                         const std::vector<adla_out_dst> & dst);

    // Destroy the nn_ctx and clear all state (including DMA).
    void close();

    // Allocate and bind DMA memory for the current submodel's input/output
    // sizes (all inputs and all outputs, per index). Returns false if DMA is
    // unsupported or allocation fails.
    // Safe to call multiple times — no-op if already allocated and sizes match.
    bool ensure_dma();

    // Unbind and free the per-index DMA memory. nn_ctx is NOT affected.
    // The state-ping-pong pair buffers are KEPT (their contents are the
    // session's state); dma_pair_close() frees them when the ctx dies.
    // Safe to call even if DMA is not allocated.
    void release_dma();

    // True when the already-allocated per-index DMA buffers cover every
    // current index's size_with_stride (i.e. a re-bind needs no re-alloc).
    bool dma_fits_current() const;

    // Bind every already-allocated DMA buffer (all inputs + all outputs).
    // Returns false on any bind failure (state left unbound).
    bool dma_bind_all();

    // Allocate + bind every input/output (per index) for the current attrs.
    // Assumes nn_ctx is open (used by ensure_dma and by the subgraph select
    // rebind path, which runs with ctx_lock held and so cannot call
    // ensure_ctx). Returns false on any allocation/bind failure (state is
    // released on failure).
    bool dma_alloc_bind();

private:
    // Re-open nn_ctx from model_path when it was closed.
    bool ensure_ctx();
};

// ---------------------------------------------------------------------------
// Qwen3-VL mmproj vision tower (same artifact mechanisms as the text sessions)
//
// The tower artifact lives in GGML_ADLA_OUTPUT_DIR next to the text artifacts.
// mtmd reaches these through the backend registry procs (the backend library is
// dlopen'ed, so it cannot be linked against directly).
// ---------------------------------------------------------------------------
#ifdef __cplusplus
extern "C" {
#endif

// mmproj the process serves. The tower artifact is named after its identity
// (<general.name>_<quant>_vtower<n_pos>.adla, see artifact_name.h), so without
// this the lookup has to fall back to the prefix-agnostic glob.
void ggml_adla_vision_set_model_path(const char * path);

// Compile the multi-subgraph tower artifact for this mmproj into out_dir.
// Only present in host compiler builds; returns 0 on success.
int ggml_adla_vision_build(const char * gguf_path, const char * out_dir);

// Drop the tower contexts: unbind, free the driver memory, destroy them. Called
// when the mmproj that owns the tower is freed.
void ggml_adla_vision_unload(void);

// 1 when a usable tower artifact exists for n_pos patches.
int ggml_adla_vision_available(int n_pos, int gw, int gh);

// inp : [n_pos, 1024] f32, post patch + position embedding
// pos : 4 * n_pos int32, m-rope planes (plane major)
// out : [n_pos/4, 8192] f32, concat(main 2048, ds5, ds11, ds17)
// gw/gh: the real patch grid; a chained artifact pads it up to its bucket and
// covers the padding with the additive mask. gw/gh <= 0 means "square".
// optional additive attention mask for the next encode call, [1, n_pos] floats
void ggml_adla_vision_set_mask(const float * mask, int n_pos);
int ggml_adla_vision_encode(const float * inp, const int32_t * pos, int n_pos,
                            int gw, int gh, float * out);

// MiniCPM-V 4.7 (minicpmv4_7) tower, one artifact per form:
//   <mmproj stem>_vtower_mcpm47m<n_merge>.adla, n_merge 2 for the "-4x" mmproj
//   (plain 27 blocks + 2x2 merge) and 4 for the vit_merger mmproj.
//   inp : [pw*ph, 1152] f32, post patch + position embedding, patch grid order
//   out : [(pw/n_merge)*(ph/n_merge), 1024] f32, the mmproj embedding
// The backend packs the patches cell-major and masks the padding, so any grid
// with pw*ph <= the artifact's row count works.
int ggml_adla_vision_available_mcpm47(int n_merge);
int ggml_adla_vision_encode_mcpm47(const float * inp, int pw, int ph, int n_merge, float * out);

// Resolved artifact path ("" when none).
const char * ggml_adla_vision_artifact(int n_pos);

#ifdef __cplusplus
}
#endif
