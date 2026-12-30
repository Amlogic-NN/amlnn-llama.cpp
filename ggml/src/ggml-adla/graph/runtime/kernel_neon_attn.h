// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

/*
 * kernel_neon_attn.h - attention core for the ADLA port, decode (Q=1) and
 * arbitrary Q.
 *
 * Replaces the CPU chain
 *     kq-<il> (MUL_MAT Q*K^T) + kq_soft_max-<il> (masked SOFT_MAX)
 *     + v_cont-<il> (V transpose copy) + kqv-<il> (MUL_MAT P*V)
 * with one pass over the f16 KV cache that writes the attention output
 * straight into a caller buffer (fp16 for Q=1, f32 rows for Q>1). No ggml
 * tensor round trip and no f32 V staging copy.
 *
 * Q > 1 has two engines, selected by adla_attn_arbq_mode():
 *   exact : the Q=1 kernel run once per query row. Same summation order as the
 *           CPU chain, so it is bit-exact for any Q. Skips the masked suffix,
 *           which is exact (P is 0 there) and is where most of the time goes
 *           for a short prompt in a long window.
 *   fa    : FlashAttention tiling (query block x KV tile, online softmax).
 *           Not bit-exact: it keeps P in f32 and rescales the accumulator.
 * The FA path is a prototype; the exact path is the one that can be adopted
 * without changing the port's max_err=0 gate.
 *
 * The arithmetic order is a copy of the ggml CPU kernels this replaces, so the
 * fp16 boundary values match the CPU chain bit for bit (the port's logits gate
 * is max_err=0):
 *   kq     : ggml_vec_dot_f16 (vec.cpp) - F16 x F16, 16 elements per step,
 *            4 f32 accumulators, pairwise reduce.
 *   softmax: ggml_compute_forward_soft_max_f32 (ops.cpp) + ggml_v_expf and
 *            ggml_vec_soft_max_f32 (vec.h) - wp = sp*scale + mask, scalar max,
 *            4-wide exp into a double sum, then a float 1/sum scale.
 *   kqv    : ggml_vec_dot_f16 again, with P rounded to f16 exactly like the
 *            MUL_MAT's f16 workspace conversion does.
 *
 * The board build has no -march (no FEAT_FP16 vector arithmetic), so the
 * reference widens f16 operands with vcvt_f32_f16 and accumulates in f32; the
 * kernel asserts that configuration.
 */
#ifndef GGML_ADLA_ATTN_H
#define GGML_ADLA_ATTN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Half storage. On the target this is the ARM half type the NEON intrinsics
 * take; the x86 host build only compiles (never runs) this kernel, so the
 * storage type falls back to the same 16-bit word there. */
#if defined(__ARM_FP16_FORMAT_IEEE) && defined(__ARM_NEON)
typedef __fp16 adla_attn_f16;
#else
typedef uint16_t adla_attn_f16;
#endif

typedef struct {
    int32_t n_head;          /* q heads, e.g. 8 */
    int32_t n_head_kv;       /* kv heads, e.g. 2 */
    int32_t d_head;          /* head dim, e.g. 256 */
    int32_t n_kv;            /* score rows of the window (mask length) */
    int32_t n_kv_valid;      /* rows [0, n_kv_valid) are unmasked */
    size_t  kv_row_stride;   /* bytes between consecutive rows (j) */
    size_t  kv_head_stride;  /* bytes between kv heads inside one row */
    size_t  q_head_stride;   /* bytes between q heads */
    float   scale;           /* SOFT_MAX scale (op_params[0]) */
    int32_t q_f16;           /* q source is fp16 instead of f32 */
    int32_t threads;         /* 0 = env default, else force the thread count */
    /* Arbitrary-Q extension, only used by adla_attn_forward(). */
    int32_t n_q;             /* query rows; 0/1 = the decode kernel */
    size_t  q_row_stride;    /* bytes between query rows */
    size_t  mask_row_stride; /* bytes between mask rows; 0 = one shared row */
    const int32_t * n_q_valid; /* per-row unmasked prefix, length n_q; NULL =
                                  every row uses n_kv_valid */
} adla_attn_cfg;

/* out is n_head*d_head fp16, d-contiguous per head ([head][dim] flat order,
 * the layout of the graph's attn_pregate / the NPU's wo_act input). out_f32 is
 * optional fp32 output storage for the same values. */
void adla_attn_decode(const adla_attn_cfg * cfg, const void * q, const void * k,
                      const void * v, const float * mask, adla_attn_f16 * out,
                      float * out_f32);

/* True when the geometry is one this kernel handles. */
int adla_attn_cfg_ok(const adla_attn_cfg * cfg);

/* Arbitrary-Q entry point. Q=1 goes through the decode kernel unchanged.
 * out_f32 is n_q * n_head * d_head floats ([row][head][dim], the layout of the
 * consumer's activation); out_f16 is optional fp16 output storage for Q=1.
 * Returns 0 on success, -1 when the geometry is not supported (the caller
 * falls back to the CPU chain). */
int adla_attn_forward(const adla_attn_cfg * cfg, const void * q, const void * k,
                      const void * v, const float * mask, adla_attn_f16 * out_f16,
                      float * out_f32);

/* Task-level entries for the persistent worker pool (no OpenMP, no affinity
 * changes). The caller pins and owns the worker thread. */
int adla_attn_fa_task(const adla_attn_cfg * cfg, int hk, int t0, int ntok,
                      const void * q, const void * k, const void * v,
                      const float * mask, const int32_t * n_q_valid,
                      adla_attn_f16 * out16, float * out32);

/* Decode one KV head group (qpu q heads, usually the full GQA group) starting
 * at cache row first_row with nvalid visible rows. vbuf is optional worker V
 * scratch of nvalid * d_head f16 elements; NULL disables V staging. */
int adla_attn_decode_group(const adla_attn_cfg * cfg, int hk, int qpu,
                           const void * q, const void * k, const void * v,
                           const float * mask, int first_row, int nvalid,
                           adla_attn_f16 * out16, float * out32,
                           adla_attn_f16 * vbuf);

/* Mark the current thread as a pool worker: internal affinity pin/unpin is
 * skipped, the pool pinned the thread once at startup. */
void adla_attn_set_worker(int on);

/* Query tokens per FA-tiling prefill task (`ATTN_FA_ROWS / G`). */
int adla_attn_fa_qblock_tokens(int n_head, int n_head_kv);

/* Arbitrary-Q engine: 0 = off (Q>1 stays on the CPU chain), 1 = FlashAttention
 * tiling, 2 = exact per-row loop. */
int adla_attn_arbq_mode(void);

/* Resolved OpenMP thread count. */
int adla_attn_threads(void);

/* True when a call of this geometry is worth splitting over threads. */
int adla_attn_parallel(const adla_attn_cfg * cfg);

#ifdef __cplusplus
}
#endif

#endif /* GGML_ADLA_ATTN_H */
