// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

/*
 * kernel_neon_gather.h - token -> row gather for the ADLA port.
 *
 * The port takes the token id in itself: ggml no longer runs the embedding or
 * the per-layer embedding (PLE) lookups, so these kernels read the quantized
 * ggml weights directly (address + type only, no ggml op) and write __fp16
 * straight into the NPU DMA buffer.
 *
 * Arithmetic contract, matching what the NPU will do with the buffer:
 *   - every intermediate stays in f32, one round-to-nearest-even to fp16 at the
 *     store;
 *   - flush to zero below 2^-14 (the smallest fp16 normal): the NPU flushes
 *     subnormals, so a value written there would not survive;
 *   - the PLE slice for layer L reads only [L*n_embd_layer, +n_embd_layer) of
 *     the row, never the other layers.
 */
#ifndef GGML_ADLA_GATHER_H
#define GGML_ADLA_GATHER_H

#include <stddef.h>
#include <stdint.h>

#if defined(__aarch64__) || defined(__ARM_NEON)
typedef __fp16 adla_half;
#else
typedef _Float16 adla_half;   // host reference build
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define ADLA_GATHER_OK         0
#define ADLA_GATHER_BAD_TYPE (-1)
#define ADLA_GATHER_BAD_ARG  (-2)

/* Dequantize n contiguous elements of one weight row into dst.
 * `src_row` points at the first element of the row (block aligned). */
int adla_gather_row_f16(const void * src_row, int type, int64_t n,
                        adla_half * dst, int n_threads);

/* token ids -> rows of [n_vocab, n_embd]; each element is multiplied by `scale`
 * in f32 before the store (the model scales the embedding by sqrt(n_embd)). */
int adla_gather_embed_f16(const void * base, int type, int64_t n_vocab, int64_t n_embd,
                          const int32_t * ids, int n_tok, float scale,
                          adla_half * dst, int n_threads);

/* Per-layer embedding: row = [n_ple_all] per token, and only the
 * [layer*n_embd_layer, +n_embd_layer) part is read. With proj_part non-NULL the
 * result is (16*row + proj) * (1/sqrt(2)), which is the model's chain
 * (get_rows -> scale(sqrt(256)) -> reshape -> add proj -> scale(1/sqrt(2))). */
int adla_gather_ple_layer_f16(const void * base, int type, int64_t n_vocab,
                              int64_t n_ple_all, int64_t n_embd_layer, int layer,
                              const int32_t * ids, int n_tok, const float * proj_part,
                              adla_half * dst, int n_threads);

/* PLE projection part, the model's
 *   proj = rms_norm(W_model_proj @ x / sqrt(n_embd), gamma) over n_group-wide rows
 * W is [n_in, n_out] (ne0 = n_in contiguous), x is [n_in, n_tok] row major. */
int adla_ple_proj_f32(const void * w, int wtype, int64_t n_in, int64_t n_out,
                      const float * x, int n_tok, const float * gamma, int64_t n_group,
                      float eps, float in_scale, float * dst);

#ifdef __cplusplus
}
#endif

#endif