// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

/*
 * kernel_rope.h - host-side RoPE for the ADLA backend.
 *
 * The RoPE nodes of the transformer graph run on the CPU slice. This kernel
 * replaces ggml's rope (GGML_ROPE_TYPE_NORMAL, _NEOX and _IMROPE, n_offs == 0,
 * n_dims <= ne0) so the K branch can write the f16 KV cache rows directly:
 * the arithmetic mirrors ggml_compute_forward_rope_flt (ggml-cpu/ops.cpp) -
 * same fp32 cos/sin table, same multiply/subtract pair per element - so the
 * result is bit-identical to the CPU path.
 *
 * Only the rotation is vectorized (NEON). The cos/sin table keeps ggml's
 * scalar formula and call order, because cosf/sinf must round exactly like
 * the reference. The table is cached per plan key and per position value, so it
 * is built once instead of once per call.
 */
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ADLA_ROPE_MAX_HEAD_DIM 512

// Layout of the rotated pairs, same values as ggml's GGML_ROPE_TYPE_*.
#define ADLA_ROPE_MODE_NORMAL 0  // adjacent elements (2i, 2i+1)
#define ADLA_ROPE_MODE_NEOX   2  // the two halves (i, i + n_dims/2)
#define ADLA_ROPE_MODE_IMROPE 40 // == GGML_ROPE_TYPE_IMROPE, interleaved mrope (NEOX pairs)
#define ADLA_ROPE_MODE_VISION 24 // == GGML_ROPE_TYPE_VISION, mrope sections over the FULL head dim
                          //    (rotate_pairs(ne0, ne0/2)): n_dims must be head_dim/2

struct adla_rope_table;  // process-wide sincos table, resolved at node Init

struct adla_rope_plan {
    int64_t n_head;     // rope heads (ne1 of the src tensor)
    int     mode;       // GGML_ROPE_TYPE_NORMAL, _NEOX or _IMROPE
    int64_t head_dim;   // ne0
    int64_t n_tokens;   // ne2
    int     n_dims;     // rotated dims, <= head_dim; == head_dim for a full rotation
    int     sections[4]; // mrope sections (theta of the t/h/w/e position per sector); 0 for NORMAL/NEOX
    // Proportional rope (gemma4 global layers): per-pair frequency divisor, the
    // graph's `rope_freqs.weight`. NULL means every pair uses 1.0.
    const float * freq_factors;

    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;
    int   n_ctx_orig;

    float theta_scale;
    float corr_dims[2];

    // Shared sincos table handle. RopeNode::Init resolves it once; Run reads
    // the table directly (no parameter hash lookup). NULL for direct kernel
    // callers that have not resolved a table, or when the cache budget is full.
    struct adla_rope_table * cache;
};

// Fill `plan` from the rope parameters (same derivation as ggml): theta_scale
// and corr_dims come from n_dims, like ggml_rope_yarn_corr_dims(n_dims, ...).
//
// The last two arguments extend the original signature and default to the
// classic full rotation (n_dims = 0 means head_dim, sections = NULL means
// "no mrope"). C callers must pass both. Only mode IMROPE reads `sections`.
#ifdef __cplusplus
void adla_rope_plan_init(struct adla_rope_plan * plan, int mode,
                         int64_t n_head, int64_t head_dim, int64_t n_tokens,
                         float freq_base, float freq_scale, float ext_factor,
                         float attn_factor, float beta_fast, float beta_slow,
                         int n_ctx_orig, int n_dims = 0, const int * sections = nullptr,
                         const float * freq_factors = nullptr);
#else
void adla_rope_plan_init(struct adla_rope_plan * plan, int mode,
                         int64_t n_head, int64_t head_dim, int64_t n_tokens,
                         float freq_base, float freq_scale, float ext_factor,
                         float attn_factor, float beta_fast, float beta_slow,
                         int n_ctx_orig, int n_dims, const int * sections,
                         const float * freq_factors);
#endif

// Build the cos/sin table of one position: 2 * n_dims floats, laid out as
// (cos, sin) pairs exactly like ggml's rope cache. For IMROPE the four mrope
// positions collapse to `pos` (see adla_rope_cache_mrope for the real thing).
// The entries below use a per-plan cache of these tables; this entry always
// computes one and is kept for callers that want a single position.
void adla_rope_cache(float * cache, int64_t pos, const struct adla_rope_plan * plan);

// IMROPE table of token `tok` of the batch. `pos` is the MRoPE layout of the
// graph: p_t = pos[tok], p_h = pos[tok + n_tokens], p_w = pos[tok + 2*n_tokens],
// p_e = pos[tok + 3*n_tokens]. Same sector/theta rule as ggml_mrope_cache_init.
void adla_rope_cache_mrope(float * cache, const int32_t * pos, int64_t n_tokens, int64_t tok,
                           const struct adla_rope_plan * plan);

// True when the plan is supported by the entries below (mode NORMAL/NEOX/IMROPE,
// 0 < n_dims <= head_dim, head_dim <= ADLA_ROPE_MAX_HEAD_DIM). Anything else
// must fall back to the CPU rope.
int adla_rope_supported(const struct adla_rope_plan * plan);

// Resolve the shared sincos table for the plan's generation parameters at
// node Init. The table and its position index are created here; equal
// parameters (content hash of mode, dims, frequencies, sections and
// freq_factors) return the same table. Run reads materialized rows without a
// lock; only writing a new position row takes the per-table lock.
struct adla_rope_table * adla_rope_cache_acquire(const struct adla_rope_plan * plan);
void adla_rope_cache_release(struct adla_rope_table * table);

// tensor -> tensor. src_f16/dst_f16 select the element type (0 = fp32, 1 = fp16),
// so all four (src, dst) combinations are served; dst is contiguous
// [head_dim, n_head, n_tokens] like the source. Elements n_dims..head_dim-1 are
// copied from src unchanged. Returns 0 on success, -1 when unsupported.
int adla_rope_tensor(const struct adla_rope_plan * plan,
                     const void * src, int src_f16,
                     void * dst, int dst_f16,
                     const int32_t * pos);

/* Same rotation, but the output is head major: head h starts at
   h * n_tokens * head_dim and token t of it at t * head_dim. This is the NPU
   FlashAttention Q buffer layout [1, H=n_head, W=n_tokens, C=head_dim]; the
   source is still token major [head_dim, heads, n_tokens]. */
int adla_rope_tensor_head_major(const struct adla_rope_plan * plan,
                                const void * src, int src_f16,
                                void * dst, int dst_f16,
                                const int32_t * pos);

// rope + KV cache row write in one pass (replaces the SET_ROWS).
// Row layout = head_dim * n_head f16 values, head major; token t of the batch is
// written at cache + idxs[t] * row_stride. idx_i64 selects the index type.
int adla_rope_to_f16_rows(const struct adla_rope_plan * plan,
                          const void * src, int src_f16,
                          void * cache, size_t row_stride,
                          const void * idxs, int idx_i64,
                          const int32_t * pos);

// src/dst are contiguous [head_dim, n_head, n_tokens] fp32, pos is [n_tokens].
// Returns 0 on success, -1 when the shape is not supported (caller falls back
// to the CPU rope).
int adla_rope_neox(const struct adla_rope_plan * plan, const float * src, float * dst,
                   const int32_t * pos);

// Fused variant: rotate and store the fp16 rows into the KV cache at
// cache + idxs[t] * row_stride (row layout = head_dim * n_head fp16 values,
// head major, same order as the rope input). No intermediate fp32 buffer and
// no separate SET_ROWS pass.
int adla_rope_neox_to_f16_rows(const struct adla_rope_plan * plan, const float * src,
                               void * cache, size_t row_stride, const int64_t * idxs,
                               const int32_t * pos);

// Same, with int32 row indices (ggml I32 idx tensors).
int adla_rope_neox_to_f16_rows_i32(const struct adla_rope_plan * plan, const float * src,
                                   void * cache, size_t row_stride, const int32_t * idxs,
                                   const int32_t * pos);

// Same two entry points for an fp16 source tensor (rows are staged, maths stays fp32).
int adla_rope_neox_to_f16_rows_f16src(const struct adla_rope_plan * plan, const uint16_t * src,
                                      void * cache, size_t row_stride, const int64_t * idxs,
                                      const int32_t * pos);

int adla_rope_neox_to_f16_rows_i32_f16src(const struct adla_rope_plan * plan, const uint16_t * src,
                                          void * cache, size_t row_stride, const int32_t * idxs,
                                          const int32_t * pos);

#ifdef __cplusplus
}
#endif
