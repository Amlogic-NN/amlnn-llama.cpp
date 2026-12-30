// SPDX-License-Identifier: MIT
/*
 * Copyright (c) 2026 The ggml authors
 * Portions Copyright (c) 2026 Amlogic, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction without limitation the rights to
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

#include "artifact_name.h"
#include "ggml-adla-runtime.h"
#include "ggml-adla-log.h"
#include "customop_ops.h"
#include "ggml-adla-dmabuf.h"
#include "ggml-adla-vision-buckets.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <glob.h>
#include <map>
#include <memory>
#include <mutex>
#include <string>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#ifndef GGML_ADLA_NNSDK_LIB
#define GGML_ADLA_NNSDK_LIB "libnnsdk.so"
#endif

// ---------------------------------------------------------------------------
// dlopen bootstrap for libnnsdk.so
//
// libnnsdk.so only exists on the aarch64 target board. On host (x86) builds
// the dlopen fails and every operation silently degrades to the CPU fallback
// backend, so the same binary can be cross-compiled and run on both.
// ---------------------------------------------------------------------------

namespace {

struct nnsdk2_api {
    void * handle = nullptr;
    bool    loaded = false;

    int (*amlnn_init)             (void **, void *, uint32_t, amlnn_init_config *) = nullptr;
    int (*amlnn_query)            (void *, amlnn_query_cmd, void *, uint32_t)      = nullptr;
    int (*amlnn_inputs_set)       (void *, uint32_t, amlnn_input [])              = nullptr;
    int (*amlnn_run)              (void *, amlnn_run_config *)                     = nullptr;
    int (*amlnn_outputs_get)      (void *, uint32_t, amlnn_output [])             = nullptr;
    int (*amlnn_destroy)          (void *)                                         = nullptr;
    // amlnn_set_input_shapes is intentionally NOT loaded: the shape-based
    // submodel-selection API is deprecated and will be removed in a future SDK;
    // amlnn_select_subgraph is the only supported selection path.
    int (*amlnn_select_subgraph)  (void *, uint32_t)                               = nullptr;

    // Custom-op registration (nnsdk2_custom_op.h; optional symbol - absent on
    // old libnnsdk builds that predate the custom-op feature).
    int (*amlnn_register_custom_ops) (void *, amlnn_custom_op [], uint32_t)        = nullptr;

    // DMA APIs (optional — loaded if available in the libnnsdk.so)
    int (*amlnn_alloc_dma_mem)    (void *, amlnn_dma_memory *, amlnn_dma_config *) = nullptr;
    int (*amlnn_bind_dma_mem)     (void *, amlnn_dma_memory *, amlnn_dma_config *) = nullptr;
    int (*amlnn_unbind_dma_mem)   (void *, int32_t)                                = nullptr;
    int (*amlnn_free_dma_mem)     (void *, amlnn_dma_memory *, amlnn_dma_config *) = nullptr;
};

nnsdk2_api & api() {
    static nnsdk2_api a;
    return a;
}

void close_api(nnsdk2_api & a) {
    if (a.handle) {
        dlclose(a.handle);
        a.handle = nullptr;
    }
    a.loaded   = false;
    a.amlnn_init             = nullptr;
    a.amlnn_query            = nullptr;
    a.amlnn_inputs_set       = nullptr;
    a.amlnn_run              = nullptr;
    a.amlnn_outputs_get      = nullptr;
    a.amlnn_destroy          = nullptr;
    a.amlnn_select_subgraph  = nullptr;
    a.amlnn_register_custom_ops = nullptr;
    a.amlnn_alloc_dma_mem    = nullptr;
    a.amlnn_bind_dma_mem     = nullptr;
    a.amlnn_unbind_dma_mem   = nullptr;
    a.amlnn_free_dma_mem     = nullptr;
}

bool is_dma_available() {
    nnsdk2_api & a = api();
    return a.handle && a.amlnn_alloc_dma_mem && a.amlnn_bind_dma_mem
        && a.amlnn_unbind_dma_mem && a.amlnn_free_dma_mem;
}

} // namespace

bool adla_runtime_load() {
    nnsdk2_api & a = api();
    if (a.loaded) return a.handle != nullptr;

    const char * candidates[] = {
        getenv("GGML_ADLA_NNSDK_LIB"),
        GGML_ADLA_NNSDK_LIB,
        "libnnsdk.so",
    };

    for (const char * path : candidates) {
        if (!path || !path[0]) continue;
        a.handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (a.handle) {
            ADLA_LOG_INFO("ADLA: loaded runtime %s\n", path);
            break;
        }
    }
    if (!a.handle) {
        ADLA_LOG_WARN("ADLA: libnnsdk.so not found (NPU runtime disabled; "
                       "ops will run on CPU): %s\n", dlerror());
        a.loaded = true;
        return false;
    }

    dlerror(); // clear
    a.amlnn_init             = (decltype(a.amlnn_init))             dlsym(a.handle, "amlnn_init");
    a.amlnn_query            = (decltype(a.amlnn_query))            dlsym(a.handle, "amlnn_query");
    a.amlnn_inputs_set       = (decltype(a.amlnn_inputs_set))       dlsym(a.handle, "amlnn_inputs_set");
    a.amlnn_run              = (decltype(a.amlnn_run))              dlsym(a.handle, "amlnn_run");
    a.amlnn_outputs_get      = (decltype(a.amlnn_outputs_get))      dlsym(a.handle, "amlnn_outputs_get");
    a.amlnn_destroy          = (decltype(a.amlnn_destroy))          dlsym(a.handle, "amlnn_destroy");
    a.amlnn_select_subgraph  = (decltype(a.amlnn_select_subgraph))  dlsym(a.handle, "amlnn_select_subgraph");
    a.amlnn_register_custom_ops = (decltype(a.amlnn_register_custom_ops)) dlsym(a.handle, "amlnn_register_custom_ops");

    // DMA APIs are optional — they may not exist in older libnnsdk.so versions.
    // If absent, the runtime falls back to the non-DMA path.
    a.amlnn_alloc_dma_mem    = (decltype(a.amlnn_alloc_dma_mem))    dlsym(a.handle, "amlnn_alloc_dma_mem");
    a.amlnn_bind_dma_mem     = (decltype(a.amlnn_bind_dma_mem))     dlsym(a.handle, "amlnn_bind_dma_mem");
    a.amlnn_unbind_dma_mem   = (decltype(a.amlnn_unbind_dma_mem))   dlsym(a.handle, "amlnn_unbind_dma_mem");
    a.amlnn_free_dma_mem     = (decltype(a.amlnn_free_dma_mem))     dlsym(a.handle, "amlnn_free_dma_mem");

    a.loaded = true;

    if (!a.amlnn_init || !a.amlnn_query || !a.amlnn_inputs_set || !a.amlnn_run ||
        !a.amlnn_outputs_get || !a.amlnn_destroy) {
        GGML_LOG_ERROR("ADLA: libnnsdk.so missing required symbols\n");
        close_api(a);
        return false;
    }

    // Report which file the loader picked: an older libnnsdk.so earlier in
    // LD_LIBRARY_PATH has no subgraph API and silently breaks fusion.
    Dl_info dli;
    if (dladdr((void *) a.amlnn_init, &dli) && dli.dli_fname) {
        ADLA_LOG_INFO("ADLA: runtime library resolved to %s\n", dli.dli_fname);
    }
    if (!a.amlnn_select_subgraph) {
        ADLA_LOG_WARN("ADLA: this libnnsdk.so has no amlnn_select_subgraph (old SDK): "
                      "multi-subgraph artifacts run their default subgraph only\n");
    }
    return true;
}

bool adla_runtime_available() {
    if (!adla_runtime_load()) return false;
    return api().handle != nullptr;
}

// ---------------------------------------------------------------------------
// Output format conversion helpers (DMA path)
// ---------------------------------------------------------------------------

// bf16 <-> f32 for a whole row. bf16 is the high 16 bits of the f32 bit pattern,
// so the widening is exact and the narrowing is round-to-nearest-even.
static inline void adla_bf16_to_f32_row(const uint16_t * x, float * y, size_t n) {
    for (size_t i = 0; i < n; i++) {
        const uint32_t u = (uint32_t) x[i] << 16;
        memcpy(&y[i], &u, sizeof(u));
    }
}

static inline void adla_f32_to_bf16_row(const float * x, uint16_t * y, size_t n) {
    for (size_t i = 0; i < n; i++) {
        uint32_t u;
        memcpy(&u, &x[i], sizeof(u));
        u += 0x7fffu + ((u >> 16) & 1u);   // round to nearest even
        y[i] = (uint16_t) (u >> 16);
    }
}

// A 2-byte float boundary. fp16 and bf16 differ only in the codec, but both are
// DMA-only and both need the row conversions below, so every type test in the
// port goes through this predicate instead of comparing against FLOAT16.
static inline bool adla_type_is_half(amlnn_tensor_type t) {
    return t == AMLNN_TENSOR_FLOAT16 || t == AMLNN_TENSOR_BFLOAT16;
}

// Convert raw DMA output bytes to a float vector based on the tensor type
// and quantization parameters.
static void dma_output_to_float(const uint8_t * raw, uint32_t n_elems,
                                amlnn_tensor_type type, int32_t zp, float scale,
                                std::vector<float> & out) {
    out.resize(n_elems);
    switch (type) {
    case AMLNN_TENSOR_FLOAT32: {
        const float * f = (const float *) raw;
        for (uint32_t i = 0; i < n_elems; i++) out[i] = f[i];
        break;
    }
    case AMLNN_TENSOR_INT8: {
        const int8_t * i8 = (const int8_t *) raw;
        for (uint32_t i = 0; i < n_elems; i++) out[i] = scale * (float)(i8[i] - (int8_t) zp);
        break;
    }
    case AMLNN_TENSOR_UINT8: {
        const uint8_t * u8 = raw;
        for (uint32_t i = 0; i < n_elems; i++) out[i] = scale * (float)((int32_t) u8[i] - zp);
        break;
    }
    case AMLNN_TENSOR_INT16: {
        const int16_t * i16 = (const int16_t *) raw;
        for (uint32_t i = 0; i < n_elems; i++) out[i] = scale * (float)(i16[i] - (int16_t) zp);
        break;
    }
    case AMLNN_TENSOR_UINT16: {
        const uint16_t * u16 = (const uint16_t *) raw;
        for (uint32_t i = 0; i < n_elems; i++) out[i] = scale * (float)((int32_t) u16[i] - zp);
        break;
    }
    case AMLNN_TENSOR_INT32: {
        const int32_t * i32 = (const int32_t *) raw;
        for (uint32_t i = 0; i < n_elems; i++) out[i] = scale * (float)(i32[i] - zp);
        break;
    }
    case AMLNN_TENSOR_UINT32: {
        const uint32_t * u32 = (const uint32_t *) raw;
        for (uint32_t i = 0; i < n_elems; i++) out[i] = scale * (float)(u32[i] - (uint32_t) zp);
        break;
    }
    case AMLNN_TENSOR_FLOAT16: {
        const ggml_fp16_t * h = (const ggml_fp16_t *) raw;
        for (uint32_t i = 0; i < n_elems; i++) out[i] = ggml_fp16_to_fp32(h[i]);
        break;
    }
    case AMLNN_TENSOR_BFLOAT16: {
        adla_bf16_to_f32_row((const uint16_t *) raw, out.data(), n_elems);
        break;
    }
    default:
        ADLA_LOG_WARN("ADLA: unsupported DMA output type %s (%d), returning zeros\n",
                      get_type_string(type), (int) type);
        std::fill(out.begin(), out.end(), 0.0f);
        break;
    }
}

// fp16 <-> f32 row conversions for the DMA readback/fill paths. The driver
// boundaries are fp16 on the LLM artifacts, so the logits readback converts
// 248320 values per token: the scalar ggml_fp16_to_fp32 loop cost ~0.5 ms, a
// plain 8-wide NEON loop ~0.15-0.35 ms, the unrolled loop below is bounded by
// the two memory streams (read 2 B + write 4 B per element).
//
// Both directions unroll 4x (32 elements per iteration) and prefetch the source
// one cache line group ahead, so the vcvt latency is hidden behind the loads and
// the store queue. Arithmetic is unchanged (same vcvt, same scalar tail), so the
// results are bit-identical to the scalar path - checked over all 65536 fp16
// patterns and 1M random/extreme f32 values by
// tmp/compiler_tests/f16conv_check.cpp.
static inline void adla_f16_to_f32_row(const ggml_fp16_t * x, float * y, size_t n) {
#if defined(__ARM_NEON)
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __builtin_prefetch(x + i + 256, 0, 0);
        const uint16x8_t u0 = vld1q_u16((const uint16_t *) (x + i));
        const uint16x8_t u1 = vld1q_u16((const uint16_t *) (x + i + 8));
        const uint16x8_t u2 = vld1q_u16((const uint16_t *) (x + i + 16));
        const uint16x8_t u3 = vld1q_u16((const uint16_t *) (x + i + 24));
        const float16x8_t h0 = vreinterpretq_f16_u16(u0);
        const float16x8_t h1 = vreinterpretq_f16_u16(u1);
        const float16x8_t h2 = vreinterpretq_f16_u16(u2);
        const float16x8_t h3 = vreinterpretq_f16_u16(u3);
        vst1q_f32(y + i,      vcvt_f32_f16(vget_low_f16(h0)));
        vst1q_f32(y + i + 4,  vcvt_f32_f16(vget_high_f16(h0)));
        vst1q_f32(y + i + 8,  vcvt_f32_f16(vget_low_f16(h1)));
        vst1q_f32(y + i + 12, vcvt_f32_f16(vget_high_f16(h1)));
        vst1q_f32(y + i + 16, vcvt_f32_f16(vget_low_f16(h2)));
        vst1q_f32(y + i + 20, vcvt_f32_f16(vget_high_f16(h2)));
        vst1q_f32(y + i + 24, vcvt_f32_f16(vget_low_f16(h3)));
        vst1q_f32(y + i + 28, vcvt_f32_f16(vget_high_f16(h3)));
    }
    for (; i + 8 <= n; i += 8) {
        const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16((const uint16_t *) (x + i)));
        vst1q_f32(y + i,     vcvt_f32_f16(vget_low_f16(h)));
        vst1q_f32(y + i + 4, vcvt_f32_f16(vget_high_f16(h)));
    }
    for (; i < n; i++) y[i] = GGML_FP16_TO_FP32(x[i]);
#else
    for (size_t i = 0; i < n; i++) y[i] = GGML_FP16_TO_FP32(x[i]);
#endif
}

static inline void adla_f32_to_f16_row(const float * x, ggml_fp16_t * y, size_t n) {
#if defined(__ARM_NEON)
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __builtin_prefetch(x + i + 256, 0, 0);
        const float32x4_t f0 = vld1q_f32(x + i);
        const float32x4_t f1 = vld1q_f32(x + i + 4);
        const float32x4_t f2 = vld1q_f32(x + i + 8);
        const float32x4_t f3 = vld1q_f32(x + i + 12);
        const float32x4_t f4 = vld1q_f32(x + i + 16);
        const float32x4_t f5 = vld1q_f32(x + i + 20);
        const float32x4_t f6 = vld1q_f32(x + i + 24);
        const float32x4_t f7 = vld1q_f32(x + i + 28);
        const float16x8_t h0 = vcombine_f16(vcvt_f16_f32(f0), vcvt_f16_f32(f1));
        const float16x8_t h1 = vcombine_f16(vcvt_f16_f32(f2), vcvt_f16_f32(f3));
        const float16x8_t h2 = vcombine_f16(vcvt_f16_f32(f4), vcvt_f16_f32(f5));
        const float16x8_t h3 = vcombine_f16(vcvt_f16_f32(f6), vcvt_f16_f32(f7));
        vst1q_u16((uint16_t *) (y + i),      vreinterpretq_u16_f16(h0));
        vst1q_u16((uint16_t *) (y + i + 8),  vreinterpretq_u16_f16(h1));
        vst1q_u16((uint16_t *) (y + i + 16), vreinterpretq_u16_f16(h2));
        vst1q_u16((uint16_t *) (y + i + 24), vreinterpretq_u16_f16(h3));
    }
    for (; i + 8 <= n; i += 8) {
        const float16x8_t h = vcombine_f16(vcvt_f16_f32(vld1q_f32(x + i)),
                                           vcvt_f16_f32(vld1q_f32(x + i + 4)));
        vst1q_u16((uint16_t *) (y + i), vreinterpretq_u16_f16(h));
    }
    for (; i < n; i++) y[i] = GGML_FP32_TO_FP16(x[i]);
#else
    for (size_t i = 0; i < n; i++) y[i] = GGML_FP32_TO_FP16(x[i]);
#endif
}

// Convert n_elems raw driver bytes into a ggml destination tensor of
// `dst_type`, writing directly into `dst` (no intermediate vector).
// F32/F16 destinations are written in place; any other ggml type falls back
// to a temporary f32 staging buffer + from_float_ref (ggml quantized types).
static bool dma_output_to_dst(const uint8_t * raw, uint32_t n_elems,
                              amlnn_tensor_type type, int32_t zp, float scale,
                              void * dst, ggml_type dst_type) {
    // In-place / self copy (dst already IS the raw DMA region): nothing to
    // convert and nothing to copy. Guards the direct-slot paths.
    if (dst == (void *) raw) return true;
    if (dst_type == GGML_TYPE_F32) {
        float * f = (float *) dst;
        switch (type) {
        case AMLNN_TENSOR_FLOAT32: memcpy(f, raw, (size_t) n_elems * sizeof(float)); return true;
        case AMLNN_TENSOR_INT8:    { const int8_t  * r8 = (const int8_t *)  raw; for (uint32_t i = 0; i < n_elems; i++) f[i] = scale * (float)(r8[i] - (int8_t) zp); return true; }
        case AMLNN_TENSOR_UINT8:   { const uint8_t * r8 = raw;                     for (uint32_t i = 0; i < n_elems; i++) f[i] = scale * (float)((int32_t) r8[i] - zp); return true; }
        case AMLNN_TENSOR_INT16:   { const int16_t * r16 = (const int16_t *) raw;  for (uint32_t i = 0; i < n_elems; i++) f[i] = scale * (float)(r16[i] - (int16_t) zp); return true; }
        case AMLNN_TENSOR_UINT16:  { const uint16_t * r16 = (const uint16_t *) raw; for (uint32_t i = 0; i < n_elems; i++) f[i] = scale * (float)((int32_t) r16[i] - zp); return true; }
        case AMLNN_TENSOR_INT32:   { const int32_t * r32 = (const int32_t *) raw;  for (uint32_t i = 0; i < n_elems; i++) f[i] = scale * (float)(r32[i] - zp); return true; }
        case AMLNN_TENSOR_UINT32:  { const uint32_t * r32 = (const uint32_t *) raw; for (uint32_t i = 0; i < n_elems; i++) f[i] = scale * (float)(r32[i] - (uint32_t) zp); return true; }
        case AMLNN_TENSOR_FLOAT16: { const ggml_fp16_t * rh = (const ggml_fp16_t *) raw; adla_f16_to_f32_row(rh, f, n_elems); return true; }
        case AMLNN_TENSOR_BFLOAT16: { const uint16_t * rb = (const uint16_t *) raw; adla_bf16_to_f32_row(rb, f, n_elems); return true; }
        default:
            ADLA_LOG_WARN("ADLA: unsupported DMA output type %s (%d), zero-filling\n",
                          get_type_string(type), (int) type);
            memset(f, 0, (size_t) n_elems * sizeof(float));
            return true;
        }
    }
    // F16 destination: scalar convert from f32 (raw f32 or dequantized).
    if (dst_type == GGML_TYPE_F16) {
        ggml_fp16_t * h = (ggml_fp16_t *) dst;
        if (type == AMLNN_TENSOR_FLOAT32) {
            const float * f = (const float *) raw;
            adla_f32_to_f16_row(f, h, n_elems);
            return true;
        }
        if (type == AMLNN_TENSOR_FLOAT16) {
            memcpy(h, raw, (size_t) n_elems * sizeof(ggml_fp16_t));
            return true;
        }
        if (type == AMLNN_TENSOR_BFLOAT16) {
            std::vector<float> tmp(n_elems);
            adla_bf16_to_f32_row((const uint16_t *) raw, tmp.data(), n_elems);
            for (uint32_t i = 0; i < n_elems; i++) h[i] = ggml_fp32_to_fp16(tmp[i]);
            return true;
        }
        std::vector<float> tmp(n_elems);
        if (!dma_output_to_dst(raw, n_elems, type, zp, scale, tmp.data(), GGML_TYPE_F32)) return false;
        for (uint32_t i = 0; i < n_elems; i++) h[i] = ggml_fp32_to_fp16(tmp[i]);
        return true;
    }
    // Quantized ggml destination: stage floats then run the type converter.
    std::vector<float> tmp(n_elems);
    if (!dma_output_to_dst(raw, n_elems, type, zp, scale, tmp.data(), GGML_TYPE_F32)) return false;
    const struct ggml_type_traits * tt = ggml_get_type_traits(dst_type);
    if (!tt || !tt->from_float_ref) return false;
    tt->from_float_ref(tmp.data(), dst, (int64_t) n_elems);
    return true;
}

// ---------------------------------------------------------------------------
// Shared amlnn_init helper. Returns AMLNN_SUCCESS on success.
//
// The model is opened by PATH only: amlnn_init's contract (nnsdk2.h:574-583) is
// "size > 0 = model bytes in memory, size = 0 = model path", and the driver maps
// the file itself. Reading the .adla into the port just added a second copy of a
// file that is hundreds of MB, plus an artificial size cap.
// ---------------------------------------------------------------------------
static int try_amlnn_init(void ** ctx, const char * path) {
    nnsdk2_api & a = api();
    amlnn_init_config init_cfg;
    memset(&init_cfg, 0, sizeof(init_cfg));
    init_cfg.backend_type = AMLNN_BACKEND_ADLA_NPU;
    init_cfg.timeout_ms   = 0;
    // This compiler supports the default priority only (nnsdk2.h maps 1..1001
    // onto ADLA priorities 0..1000).
    init_cfg.task_priority = AMLNN_MODEL_TASK_PRIOR_DEFAULT;

    {
        // existence probe only, for a clear message; the driver reads the file
        std::error_code ec;
        if (!std::filesystem::exists(path, ec)) {
            GGML_LOG_ERROR("ADLA: model file does not exist: %s\n", path);
        }
    }

    int ret = a.amlnn_init(ctx, (void *) path, 0, &init_cfg);
    if (ret != AMLNN_SUCCESS) {
        GGML_LOG_ERROR("ADLA: amlnn_init(path=%s) failed (ret=%d)\n", path, ret);
    }
    return ret;
}

// Register the custom-op callbacks on a freshly-initialized nn_ctx.
// The fused GDN groups gate this (no custom ops in the
// graphs otherwise).
// Each op is registered in its OWN amlnn_register_custom_ops call: the
// backend treats the whole call as all-or-nothing (AdlaSetCustomOperatorCallback
// fails with status=4 for any name the loaded model does not contain, and
// amlnn_register_custom_ops then returns -5 for the whole array). Different
// block kinds carry different subsets (layer pairs have CexFp32Add+CexNormMul,
// head graphs only CexNormMul, KV from_hidden only CexNormMul, MLP graphs
// neither), so a single array registration would fail on every mixed session.
// A per-name failure is expected for ops the model lacks (log at WARN, keep
// going); a name present in the model but still failing is a real error.
// The arrays are process-lifetime (valid until amlnn_destroy).
static void register_custom_ops_if_enabled(void * nn_ctx) {
    if (!adla_customop_enabled() && !adla_gdn_fuse_enabled()) return;
    nnsdk2_api & a = api();
    if (!a.amlnn_register_custom_ops) {
        ADLA_LOG_WARN("ADLA: custom ops requested but libnnsdk.so has no amlnn_register_custom_ops (old/board lib?)\n");
        return;
    }
    uint32_t n_ops = 0;
    amlnn_custom_op * ops = adla_customop_ops(&n_ops); // [CexFp32Add, CexNormMul, CexSolveTri, CexMRoPE]
    for (uint32_t i = 0; i < n_ops; i++) {
        // Only register the ops the current modes actually emit (mode 1 =
        // CexFp32Add only, 2 = CexNormMul only, 3 = both; CexSolveTri belongs
        // to the GDN group graphs).
        const bool emit = (i == 0 && adla_customop_add_mode()) ||
                          (i == 1 && adla_customop_rms_mode()) ||
                          (i == 2 && adla_gdn_fuse_enabled()) ||
                          (i == 3 && adla_mrope_enabled()) ||  // CexMRoPE (vision tower)
                          (i == 4 && adla_mrope_enabled());   // CexLayerNorm (vision tower)
        if (!emit) continue;
        int ret = a.amlnn_register_custom_ops(nn_ctx, &ops[i], 1);
        ADLA_LOG_INFO("ADLA: amlnn_register_custom_ops('%s') ret=%d\n", ops[i].custom_name, ret);
        if (ret < 0) {
            ADLA_LOG_WARN("ADLA: custom op '%s' not registered for this model "
                          "(normal when the session's block kind lacks it; "
                          "requires the SDK-paired libnnsdk.so when present)\n",
                          ops[i].custom_name);
        }
    }
}

// ---------------------------------------------------------------------------
// adla_runtime_session
// ---------------------------------------------------------------------------

// Submodel selection helper (defined after the session methods; used by
// ensure_ctx re-selection when an nn_ctx is re-opened).
static int select_via_subgraph(adla_runtime_session * s, int32_t submodel_index);

adla_runtime_session::~adla_runtime_session() {
    close();
}

bool adla_runtime_session::open(const char * path) {
    if (!adla_runtime_load()) return false;
    nnsdk2_api & a = api();
    if (!a.handle) return false;

    model_path = path;

    int ret = try_amlnn_init(&nn_ctx, path);
    if (ret != AMLNN_SUCCESS) {
        nn_ctx = nullptr;
        return false;
    }

    // Custom-op callbacks must be registered before the first amlnn_run.
    register_custom_ops_if_enabled(nn_ctx);

    // Query and cache static attributes — these never change across
    // submodel switches or re-opens, so we store them once.
    amlnn_input_output_num io_num;
    memset(&io_num, 0, sizeof(io_num));
    ret = a.amlnn_query(nn_ctx, AMLNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if (ret != AMLNN_SUCCESS) {
        GGML_LOG_ERROR("ADLA: amlnn_query IN_OUT_NUM failed (ret=%d)\n", ret);
        close();
        return false;
    }
    n_input  = io_num.n_input;
    n_output = io_num.n_output;

    input_attrs.resize(n_input);
    output_attrs.resize(n_output);
    for (uint32_t i = 0; i < n_input; i++) {
        input_attrs[i].index = i;
        a.amlnn_query(nn_ctx, AMLNN_QUERY_INPUT_ATTR, &input_attrs[i], sizeof(amlnn_tensor_attr));
    }
    for (uint32_t i = 0; i < n_output; i++) {
        output_attrs[i].index = i;
        a.amlnn_query(nn_ctx, AMLNN_QUERY_OUTPUT_ATTR, &output_attrs[i], sizeof(amlnn_tensor_attr));
    }

    // Native fp16 boundaries are DMA-ONLY: the driver rejects fp32-sized
    // buffers on amlnn_inputs_set (rc=-8) and the SDK's non-DMA output path
    // would have to upconvert every slot, so refuse the session outright
    // instead of degrading into a wrong/zero-filled run.
    if (!is_dma_available()) {
        for (uint32_t i = 0; i < n_input; i++) {
            if (adla_type_is_half(input_attrs[i].type)) {
                GGML_LOG_ERROR("ADLA: %s has an fp16 boundary (input[%u] %s) but the DMA path is "
                               "unavailable: fp16 models REQUIRE amlnn_alloc_dma_mem/"
                               "amlnn_bind_dma_mem (non-DMA amlnn_inputs_set is not usable for fp16)\n",
                               path, i, input_attrs[i].name);
                close();
                return false;
            }
        }
        for (uint32_t i = 0; i < n_output; i++) {
            if (adla_type_is_half(output_attrs[i].type)) {
                GGML_LOG_ERROR("ADLA: %s has an fp16 boundary (output[%u] %s) but the DMA path is "
                               "unavailable: fp16 models REQUIRE the DMA path\n",
                               path, i, output_attrs[i].name);
                close();
                return false;
            }
        }
    }

    // Submodel count: amlnn_select_subgraph is the ONLY supported selection
    // API (the shape-based amlnn_set_input_shapes path is deprecated/removed),
    // so enumerate via AMLNN_QUERY_SUBGRAPH_NUM at open time.
    amlnn_subgraph_num sg;
    memset(&sg, 0, sizeof(sg));
    subgraph_count = 0;
    if (a.amlnn_query(nn_ctx, AMLNN_QUERY_SUBGRAPH_NUM, &sg, sizeof(sg)) == AMLNN_SUCCESS &&
        sg.n_subgraph > 0) {
        subgraph_count = sg.n_subgraph;
    }

    ADLA_LOG_INFO("ADLA: runtime session open (inputs=%u outputs=%u subgraphs=%u)\n",
                  n_input, n_output, subgraph_count > 0 ? subgraph_count : 1);
    return true;
}

bool adla_runtime_session::ensure_ctx() {
    std::lock_guard<std::mutex> lk(ctx_lock);
    if (nn_ctx) return true;
    if (model_path.empty()) return false;

    nnsdk2_api & a = api();
    if (!a.handle) return false;

    ADLA_LOG_INFO("ADLA: re-opening session %s\n", model_path.c_str());

    int ret = try_amlnn_init(&nn_ctx, model_path.c_str());
    if (ret != AMLNN_SUCCESS) {
        GGML_LOG_ERROR("ADLA: re-open failed (ret=%d)\n", ret);
        return false;
    }

    // Re-register the custom-op callbacks on the re-initialized nn_ctx.
    register_custom_ops_if_enabled(nn_ctx);

    // The re-opened context starts at the SDK default subgraph, which is NOT
    // the one the caller last selected (the current nnsdk defaults to the
    // last subgraph). Re-apply the selection so run paths that skip the
    // explicit select_submodel call cannot hit the wrong subgraph.
    if (active_subgraph >= 0) {
        int r = select_via_subgraph(this, active_subgraph);
        if (r <= 0) {
            GGML_LOG_ERROR("ADLA: re-selection of subgraph %d failed after reopen\n",
                           (int) active_subgraph);
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// DMA management
// ---------------------------------------------------------------------------

// The driver dropped the "one unbind per re-bind" rule: a bind now REPLACES the
// mapping of its slot, so a re-bind no longer needs the global unbind first and
// an unbind is only required before the context is destroyed. That removes the
// SG-table -> SMMU mapping from every re-bind (the dmabuf role slots are the hot
// case). A driver that still rejects a bind over a live mapping is detected on
// the first such failure: that cycle is then done the legacy way and this flag
// keeps every later bind on that path.
static bool g_dma_legacy_unbind = false;
// set when amlnn_bind_dma_mem itself rejects a bind (not our size validation)
static bool g_dma_driver_bind_failed = false;

static bool dma_legacy_unbind_enabled() {
    return g_dma_legacy_unbind;
}

// True when slot i is owned by a state pair and is therefore bound (in the
// role that pair's `cur` selects) by the pair loop of dma_bind_all(), not by
// the plain per-index loop.
static bool dma_slot_paired(const std::vector<adla_runtime_session::dma_state_pair> & pairs,
                            uint32_t slot, bool input) {
    for (const auto & p : pairs) {
        if ((input ? p.in_slot : p.out_slot) == slot) return true;
    }
    return false;
}

bool adla_runtime_session::dma_fits_current() const {
    if (dma_planned) {
        if (dma_inputs.size() < n_input || dma_outputs.size() < n_output) return false;
    } else if (dma_inputs.size() != n_input || dma_outputs.size() != n_output) return false;
    // A slot owned by a state pair has no plain buffer: the pair loop binds it.
    // A slot with an external (role-shared) registration is re-registered by the
    // caller's role_bind() right after a subgraph switch - its region is sized
    // from the graph extent there, so the current cap says nothing about the
    // post-switch need. Checking it here made every decode -> chunk switch
    // release + re-allocate the whole session DMA (measured: the second prompt
    // graph of a process released twice and then crashed - the /clear
    // multi-turn path).
    for (uint32_t i = 0; i < n_input; i++) {
        if (dma_slot_paired(dma_pairs, i, true)) continue;
        if (i < dma_in_ext.size() && dma_in_ext[i].fd >= 0) {
            // The caller re-binds the region after the switch, but only a region
            // that still covers the new extent can be reused: a decode-sized
            // region must not be handed to a prefill subgraph.
            if (dma_in_ext[i].bytes < input_attrs[i].size_with_stride) return false;
            continue;
        }
        // A pooled dma-buf has no CPU address by design (nothing maps it), so
        // "no viraddr" must not be read as "not allocated": that made every
        // decode step release and re-allocate the whole session DMA.
        const bool in_fd_ok = dma_cfg_in[i].buffer_type == AMLNN_EXT_BUFFER_DMA_BUF &&
                              dma_inputs[i].fd >= 0;
        if ((!in_fd_ok && !dma_inputs[i].viraddr) ||
            dma_in_cap[i] < input_attrs[i].size_with_stride) return false;
    }
    for (uint32_t i = 0; i < n_output; i++) {
        if (dma_slot_paired(dma_pairs, i, false)) continue;
        if (i < dma_out_ext.size() && dma_out_ext[i].fd >= 0) {
            if (dma_out_ext[i].bytes < output_attrs[i].size_with_stride) return false;
            continue;
        }
        const bool out_fd_ok = dma_cfg_out[i].buffer_type == AMLNN_EXT_BUFFER_DMA_BUF &&
                               dma_outputs[i].fd >= 0;
        if ((!out_fd_ok && !dma_outputs[i].viraddr) ||
            dma_out_cap[i] < output_attrs[i].size_with_stride) return false;
    }
    return true;
}

// Every slot the graph reads or writes must carry a real address and cover the
// active subgraph. A slot that is skipped (size 0) or left unbound makes the
// driver program address 0 into the NPU: the bus then reports "DMC0 SEC READ
// CHECK ERROR addr:0x0" and the board locks up. Refuse to run instead.
static bool dma_slots_addressable(const adla_runtime_session & s, const char * where) {
    auto check = [&](uint32_t i, bool input) -> bool {
        const std::vector<amlnn_dma_memory> & mems = input ? s.dma_inputs : s.dma_outputs;
        const std::vector<amlnn_dma_config> & cfgs = input ? s.dma_cfg_in : s.dma_cfg_out;
        const std::vector<uint32_t>         & caps = input ? s.dma_in_cap : s.dma_out_cap;
        const std::vector<amlnn_tensor_attr> & ats = input ? s.input_attrs : s.output_attrs;
        if (i >= mems.size() || i >= cfgs.size()) return false;
        if (dma_slot_paired(s.dma_pairs, i, input)) return true;
        const uint32_t need = (i < ats.size()) ? ats[i].size_with_stride : 0;
        const uint32_t have = (i < caps.size()) ? caps[i] : 0;
        const bool has_addr = (cfgs[i].buffer_type == AMLNN_EXT_BUFFER_DMA_BUF)
            ? (mems[i].fd >= 0) : (mems[i].viraddr != nullptr);
        if (!has_addr || have == 0 || (need != 0 && have < need)) {
            GGML_LOG_ERROR("ADLA-dma: %s[%u] not runnable (%s): need=%u cap=%u fd=%d ptr=%p\n",
                           input ? "in" : "out", i, where, need, have,
                           mems[i].fd, (void *) mems[i].viraddr);
            return false;
        }
        return true;
    };
    for (uint32_t i = 0; i < s.n_input; i++)  if (!check(i, true))  return false;
    for (uint32_t i = 0; i < s.n_output; i++) if (!check(i, false)) return false;
    return true;
}

bool adla_runtime_session::dma_bind_all() {
    nnsdk2_api & a = api();
    if (!nn_ctx) return false;
    // Bind replaces the slot's mapping: no unbind first (legacy drivers get the
    // old cycle, either forced or after the first rejected direct bind).
    const bool had_bind = dma_bound;
    // A select leaves the driver without mappings; unbind once more before the
    // new set so a half-live mapping cannot survive the switch.
    const bool after_select = dma_select_dropped;
    dma_select_dropped = false;
    if ((had_bind && dma_legacy_unbind_enabled()) || after_select) {
        a.amlnn_unbind_dma_mem(nn_ctx, -1);
        dma_bound = false;
        dma_bound_for = -1;
    }
    bool any_bound = false;
    // Keep the buffer the slot was allocated with: re-stamping it to
    // VIRTUAL_ADDR made the driver reject the bind and leaked the pooled fd.
    for (uint32_t i = 0; i < n_input; i++) {
        if (dma_slot_paired(dma_pairs, i, true)) continue;
        if (a.amlnn_bind_dma_mem(nn_ctx, &dma_inputs[i], &dma_cfg_in[i]) != AMLNN_SUCCESS) {
            GGML_LOG_ERROR("ADLA: amlnn_bind_dma_mem(input[%u]) failed\n", i);
            g_dma_driver_bind_failed = true;
            // drop the earlier successful binds so release_dma() can free the
            // memory without stale driver bindings
            // also unbind when only the FIRST bind failed: the slots bound by the
            // previous call are still mapped, and release_dma() must not free them
            if (any_bound || had_bind) {
                a.amlnn_unbind_dma_mem(nn_ctx, -1);
            }
            dma_bound = false;
        dma_bound_for = -1;
            if (had_bind && !dma_legacy_unbind_enabled()) {
                // the driver rejected a bind over a live mapping: switch to the
                // legacy cycle for good and retry this one
                g_dma_legacy_unbind = true;
                ADLA_LOG_INFO("ADLA-dma: bind over a live mapping rejected, "
                              "falling back to unbind-before-bind\n");
                return dma_bind_all();
            }
            return false;
        }
        any_bound = true;
    }
    for (uint32_t i = 0; i < n_output; i++) {
        if (dma_slot_paired(dma_pairs, i, false)) continue;
        if (a.amlnn_bind_dma_mem(nn_ctx, &dma_outputs[i], &dma_cfg_out[i]) != AMLNN_SUCCESS) {
            GGML_LOG_ERROR("ADLA: amlnn_bind_dma_mem(output[%u]) failed\n", i);
            g_dma_driver_bind_failed = true;
            // also unbind when only the FIRST bind failed: the slots bound by the
            // previous call are still mapped, and release_dma() must not free them
            if (any_bound || had_bind) {
                a.amlnn_unbind_dma_mem(nn_ctx, -1);
            }
            dma_bound = false;
        dma_bound_for = -1;
            if (had_bind && !dma_legacy_unbind_enabled()) {
                // the driver rejected a bind over a live mapping: switch to the
                // legacy cycle for good and retry this one
                g_dma_legacy_unbind = true;
                ADLA_LOG_INFO("ADLA-dma: bind over a live mapping rejected, "
                              "falling back to unbind-before-bind\n");
                return dma_bind_all();
            }
            return false;
        }
        any_bound = true;
    }
    // State pairs: each buffer is bound once, in the role its pair `cur`
    // selects. The slot index and io_type are re-stamped per bind, so a
    // swapped buffer binds to the slot it now serves.
    for (uint32_t pi = 0; pi < dma_pairs.size(); pi++) {
        dma_state_pair & p = dma_pairs[pi];
        if (p.cell != pair_cell) continue;   // idle cell: not bound to any slot
        for (int role = 0; role < 2; role++) {
            const bool input = (role == p.cur);
            amlnn_dma_memory & m = p.mem[role];
            amlnn_dma_config & c = p.cfg[role];
            m.index  = input ? p.in_slot : p.out_slot;
            c.io_type = input ? AMLNN_EXT_IO_INPUT : AMLNN_EXT_IO_OUTPUT;
            if (a.amlnn_bind_dma_mem(nn_ctx, &m, &c) != AMLNN_SUCCESS) {
                GGML_LOG_ERROR("ADLA: state pair %u bind %s slot %u failed\n",
                               pi, input ? "input" : "output", m.index);
                g_dma_driver_bind_failed = true;
                // also unbind when only the FIRST bind failed: the slots bound by the
                // previous call are still mapped, and release_dma() must not free them
                if (any_bound || had_bind) {
                    a.amlnn_unbind_dma_mem(nn_ctx, -1);
                }
                dma_bound = false;
        dma_bound_for = -1;
                if (had_bind && !dma_legacy_unbind_enabled()) {
                    // the driver rejected a bind over a live mapping: switch to the
                    // legacy cycle for good and retry this one
                    g_dma_legacy_unbind = true;
                    ADLA_LOG_INFO("ADLA-dma: bind over a live mapping rejected, "
                                  "falling back to unbind-before-bind\n");
                    return dma_bind_all();
                }
                return false;
            }
            any_bound = true;
        }
        p.bound = true;
    }
    if (!dma_slots_addressable(*this, "bind")) {
        if (any_bound) {
            a.amlnn_unbind_dma_mem(nn_ctx, -1);
        }
        dma_bound = false;
        dma_bound_for = -1;
        return false;
    }
    dma_bound = true;
    dma_bound_for = active_subgraph;
    // The new mapping is live: the lends a role region replaced can go back now.
    dma_release_pending();
    return true;
}

bool adla_runtime_session::ensure_dma() {
    if (!is_dma_available()) return false;
    if (!ensure_ctx()) return false;

    if (n_input == 0 || n_output == 0) return false;

    // Fast path: already allocated + bound and every index still fits.
    if (dma_allocated && dma_bound && dma_fits_current()) {
        return true;
    }

    // Allocated but not bound (e.g. select_via_subgraph unbound and skipped the
    // re-bind): if the buffers still cover the current sizes, bind them
    // directly without free/alloc.
    if (dma_allocated && !dma_bound && dma_fits_current()) {
        if (dma_bind_all()) {
            return true;
        }
    }

    // Some index outgrew its buffer (submodel switch): release old DMA so the
    // re-allocation below uses the new per-index sizes.
    if (dma_allocated) {
        release_dma();
    }
    return dma_alloc_bind();
}

// Acquire one DMA slot: a pooled dmabuf fd when the pool can lend one,
// otherwise the session's own amlnn_alloc_dma_mem buffer. A pooled buffer has
// no virtual address until dma_bind_all() runs, so callers must bind first.
// Returns false only when the own-allocation fallback fails.
// Every NPU-visible buffer is allocated larger than the tensor it carries:
// the driver programs the tensor extent but the cache maintenance it issues per
// run walks whole lines, and the row-chunked graphs pad to their bucket. One
// extra page keeps both inside the allocation.
static uint32_t dma_pad_bytes(uint32_t need) {
    return need + 4096u;
}

// Device memory ceiling: the NPU drives 33 address lines, so everything it can
// reach - model weights included - has to fit in 8 GiB (the SMMU side is 64-bit,
// the NPU side is not). amlnn_dma_memory.size is int64 now, but a single buffer
// above the ceiling is still unrepresentable, so refuse it instead of binding a
// size the hardware cannot walk.
static constexpr size_t kDmaTotalLimit = (size_t) 8 << 30;
static constexpr size_t kDmaMaxSize    = kDmaTotalLimit - 8192u;

static bool dma_slot_acquire(nnsdk2_api & a, void * nn_ctx, amlnn_dma_config & cfg,
                             amlnn_dma_memory & mem, uint32_t slot, bool input,
                             bool internal_only) {
    if ((size_t) mem.size >= kDmaMaxSize) {
        GGML_LOG_ERROR("ADLA: %s[%u] needs %lld bytes, over the 8 GiB device limit "
                       "(NPU addresses 33 bits)\n",
                       input ? "input" : "output", slot, (long long) mem.size);
        return false;
    }
    mem.size = dma_pad_bytes(mem.size);
    // A private context (the vision tower) has nothing to share, so it skips the
    // dma-buf pool entirely and lets the driver own the buffer.
    const int pool_fd = internal_only ? -1 : adla_dmabuf_acquire(mem.size);
    if (pool_fd >= 0) {
        cfg.buffer_type = AMLNN_EXT_BUFFER_DMA_BUF;
        mem.fd   = pool_fd;
        mem.size = adla_dmabuf_page_align(mem.size);
        return true;
    }
    const int ret = a.amlnn_alloc_dma_mem(nn_ctx, &mem, &cfg);
    if (ret != AMLNN_SUCCESS) {
        GGML_LOG_ERROR("ADLA: amlnn_alloc_dma_mem(%s[%u]) failed (ret=%d) size=%u\n",
                       input ? "input" : "output", slot, ret, mem.size);
        return false;
    }
    return true;
}

// Allocate + bind every input/output (per index) for the current attrs.
// Assumes nn_ctx is open (callers: ensure_dma after ensure_ctx, and the
// select_via_subgraph re-bind path where nn_ctx is always live). Does NOT
// call ensure_ctx — that would re-lock ctx_lock from within the subgraph
// select path and deadlock.
void adla_runtime_session::dma_plan_max(uint32_t n_in, uint32_t n_out,
                                        const std::vector<uint32_t> & in_bytes,
                                        const std::vector<uint32_t> & out_bytes) {
    dma_planned = true;
    dma_plan_in = n_in;
    dma_plan_out = n_out;
    dma_plan_in_bytes = in_bytes;
    dma_plan_out_bytes = out_bytes;
    if (dma_allocated && !dma_fits_current()) release_dma();
}

bool adla_runtime_session::dma_alloc_bind() {
    nnsdk2_api & a = api();
    // The assign() calls below drop the previous slot array, so release it and
    // its fds first instead of overwriting them.
    if (dma_allocated || !dma_inputs.empty() || !dma_outputs.empty()) {
        release_dma();
    }
    const uint32_t n_in  = dma_planned ? std::max(dma_plan_in,  n_input)  : n_input;
    const uint32_t n_out = dma_planned ? std::max(dma_plan_out, n_output) : n_output;
    dma_inputs.assign(n_in, {});
    dma_cfg_in.assign(n_in, {});
    dma_in_cap.assign(n_in, 0);
    dma_in_owned.assign(n_in, 0);
    for (uint32_t i = 0; i < n_in; i++) {
        amlnn_dma_config & cfg = dma_cfg_in[i];
        memset(&cfg, 0, sizeof(cfg));
        cfg.cacheable   = 1;
        cfg.access_mode = AMLNN_EXT_MEM_ACCESS_READ_WRITE;
        cfg.buffer_type = AMLNN_EXT_BUFFER_VIRTUAL_ADDR;
        cfg.io_type     = AMLNN_EXT_IO_INPUT;

        amlnn_dma_memory & mem = dma_inputs[i];
        memset(&mem, 0, sizeof(mem));
        mem.index = i;
        mem.fd    = -1;
        mem.size  = i < n_input ? input_attrs[i].size_with_stride : 0;
        if (dma_planned && i < dma_plan_in_bytes.size() && dma_plan_in_bytes[i] > mem.size) {
            mem.size = dma_plan_in_bytes[i];
        }
        if (mem.size == 0) { dma_inputs[i].size = 0; continue; }
        dma_in_cap[i] = mem.size;
        // A pair-owned slot is bound by the pair loop; a pre-registered slot uses
        // the caller's dmabuf. Neither needs a pooled buffer.
        if (dma_slot_paired(dma_pairs, i, true)) continue;
        const dma_ext_slot ext = (i < dma_in_ext.size()) ? dma_in_ext[i] : dma_ext_slot{};
        if (ext.fd >= 0) {
            // A role region is sized once, the subgraph's extent is not: after a
            // select it can be larger than the region. Binding it anyway lets the
            // NPU write past the end of the region, so fall back to pooled
            // memory when it does not cover the active subgraph.
            const uint32_t ext_bytes = adla_dmabuf_page_align(ext.bytes);
            if (mem.size != 0 && ext_bytes < mem.size + 4096u) {
                GGML_LOG_WARN("ADLA-dma: in[%u] region %u B < subgraph %u B + margin, using pooled memory\n",
                              i, ext_bytes, mem.size);
                dma_slot_set_external(i, true, -1, 0);
            } else {
                cfg.buffer_type = AMLNN_EXT_BUFFER_DMA_BUF;
                mem.fd   = ext.fd;
                mem.size = ext_bytes;
                dma_in_cap[i] = mem.size;
                dma_in_owned[i] = 1;
                continue;
            }
        }
        if (!dma_slot_acquire(a, nn_ctx, cfg, mem, i, true, dma_internal_only)) {
            release_dma();
            return false;
        }
        dma_in_cap[i] = mem.size;
    }

    // Allocate every output tensor (per index).
    dma_outputs.assign(n_out, {});
    dma_cfg_out.assign(n_out, {});
    dma_out_cap.assign(n_out, 0);
    dma_out_owned.assign(n_out, 0);
    for (uint32_t i = 0; i < n_out; i++) {
        amlnn_dma_config & cfg = dma_cfg_out[i];
        memset(&cfg, 0, sizeof(cfg));
        cfg.cacheable   = 1;
        cfg.access_mode = AMLNN_EXT_MEM_ACCESS_READ_WRITE;
        cfg.buffer_type = AMLNN_EXT_BUFFER_VIRTUAL_ADDR;
        cfg.io_type     = AMLNN_EXT_IO_OUTPUT;

        amlnn_dma_memory & mem = dma_outputs[i];
        memset(&mem, 0, sizeof(mem));
        mem.index = i;
        mem.fd    = -1;
        mem.size  = i < n_output ? output_attrs[i].size_with_stride : 0;
        if (dma_planned && i < dma_plan_out_bytes.size() && dma_plan_out_bytes[i] > mem.size) {
            mem.size = dma_plan_out_bytes[i];
        }
        if (mem.size == 0) { dma_outputs[i].size = 0; continue; }
        dma_out_cap[i] = mem.size;
        if (dma_slot_paired(dma_pairs, i, false)) continue;
        const dma_ext_slot ext = (i < dma_out_ext.size()) ? dma_out_ext[i] : dma_ext_slot{};
        if (ext.fd >= 0) {
            const uint32_t ext_bytes = adla_dmabuf_page_align(ext.bytes);
            if (mem.size != 0 && ext_bytes < mem.size + 4096u) {
                GGML_LOG_WARN("ADLA-dma: out[%u] region %u B < subgraph %u B + margin, using pooled memory\n",
                              i, ext_bytes, mem.size);
                dma_slot_set_external(i, false, -1, 0);
            } else {
                cfg.buffer_type = AMLNN_EXT_BUFFER_DMA_BUF;
                mem.fd   = ext.fd;
                mem.size = ext_bytes;
                dma_out_cap[i] = mem.size;
                dma_out_owned[i] = 1;
                continue;
            }
        }
        if (!dma_slot_acquire(a, nn_ctx, cfg, mem, i, false, dma_internal_only)) {
            release_dma();
            return false;
        }
        dma_out_cap[i] = mem.size;
    }

    // Bind all buffers in one pass (self-cleaning on partial bind failure).
    if (!dma_bind_all()) {
        release_dma();
        // A pooled dmabuf the driver refuses must not take the block down:
        // disable the pool and retry once with session-owned memory.
        if (adla_dmabuf_enabled()) {
            ADLA_LOG_WARN("ADLA: dmabuf bind failed, falling back to amlnn_alloc_dma_mem\n");
            adla_dmabuf_disable();
            return dma_alloc_bind();
        }
        return false;
    }

    dma_allocated = true;
    dma_bound     = true;

    return true;
}

void adla_runtime_session::release_dma() {
    if (!dma_allocated && dma_inputs.empty() && dma_outputs.empty() && !dma_bound) return;

    nnsdk2_api & a = api();

    // Unbind unconditionally: the caller frees driver memory and closes dma-buf
    // fds below, and a mapping that outlives its buffer lets the next NPU run
    // walk freed pages. The flag alone is not trustworthy here - a bind that
    // failed halfway can leave live mappings with dma_bound already false.
    if (nn_ctx && a.handle && a.amlnn_unbind_dma_mem) {
        a.amlnn_unbind_dma_mem(nn_ctx, -1);
        dma_bound = false;
        dma_bound_for = -1;
    }

    // A pooled dmabuf stays the pool's property: only the bind is dropped
    // (already done above) and the fd goes back to the pool. A slot bound to a
    // caller-owned dmabuf (a role region) is not the pool's either, so it must
    // not be released - the backend closes those when the context dies.
    // Session-owned memory is freed through the driver.
    auto release_one = [&](amlnn_dma_memory & mem, amlnn_dma_config & cfg, bool input, uint32_t i) {
        std::vector<uint8_t> & owned = input ? dma_in_owned : dma_out_owned;
        const bool caller_owned = i < owned.size() && owned[i] != 0;
        // dma_bind_all() shrinks mem.size to the active subgraph's tensor size;
        // the driver must see the size the buffer was allocated with or its pool
        // bookkeeping (and glibc's, via the driver) is corrupted on free.
        {
            const std::vector<uint32_t> & cap = input ? dma_in_cap : dma_out_cap;
            if (i < cap.size() && cap[i] > mem.size) mem.size = cap[i];
        }
        if (cfg.buffer_type == AMLNN_EXT_BUFFER_DMA_BUF && mem.fd >= 0) {
            // pooled lends go back to the pool
            if (!caller_owned && adla_dmabuf_pooled(mem.fd)) {
                adla_dmabuf_release(mem.fd);
            }
        } else if (nn_ctx && a.handle && a.amlnn_free_dma_mem && mem.viraddr) {
            a.amlnn_free_dma_mem(nn_ctx, &mem, &cfg);
        }
        memset(&mem, 0, sizeof(mem));
        if (i < owned.size()) owned[i] = 0;
    };
    for (uint32_t i = 0; i < dma_inputs.size(); i++) {
        release_one(dma_inputs[i], dma_cfg_in[i], true, i);
    }
    for (uint32_t i = 0; i < dma_outputs.size(); i++) {
        release_one(dma_outputs[i], dma_cfg_out[i], false, i);
    }

    dma_release_pending();
    dma_allocated = false;
    dma_bound     = false;
    dma_inputs.clear();
    dma_outputs.clear();
    dma_cfg_in.clear();
    dma_cfg_out.clear();
    dma_in_cap.clear();
    dma_out_cap.clear();
    dma_in_owned.clear();
    dma_out_owned.clear();

}

// ---------------------------------------------------------------------------
// Run (DMA path)
// ---------------------------------------------------------------------------

void adla_runtime_session::close() {
    // Teardown order the driver needs:
    //   1. unbind (release_dma / dma_pair_close)
    //   2. free driver-owned DMA while the context still exists
    //   3. amlnn_destroy
    // Closing a dma-buf while a live context still maps it, or unmapping a
    // buffer the driver may still walk, is what turns a failed bind into a
    // kernel fault.
    release_dma();
    dma_pair_close();
    if (nn_ctx) {
        std::lock_guard<std::mutex> lk(ctx_lock);
        nnsdk2_api & a = api();
        // Last guarantee before the context dies: the driver must see no
        // mapping at all. release_dma()/dma_pair_close() already unbind, so
        // this is a no-op unless a path skipped them.
        if (a.handle && a.amlnn_unbind_dma_mem) {
            a.amlnn_unbind_dma_mem(nn_ctx, -1);
            dma_bound = false;
        dma_bound_for = -1;
        }
        if (a.handle && a.amlnn_destroy) a.amlnn_destroy(nn_ctx);
        nn_ctx = nullptr;
    }
    input_attrs.clear();
    output_attrs.clear();
    n_input = n_output = 0;
    model_path.clear();
    active_subgraph = -1;
    subgraph_count  = 0;
}

// Select via amlnn_select_subgraph (the ONLY supported selection API; the
// shape-based amlnn_set_input_shapes path is deprecated and will be removed
// in a future SDK). Returns:
//   1 = selected (or nothing to select)
//   0 = hard failure (symbol missing / count query unsupported / select error)
// Switch the session to another subgraph.
//
// INVARIANT for every DMA port, plain per-index buffers and state pairs alike:
//     unbind -> amlnn_select_subgraph -> bind
// A subgraph carries its own bindings and the unbind API is global, so a bind
// issued before the select attaches buffers to the wrong subgraph, and a bind
// issued without a preceding unbind leaves the previous subgraph's bindings
// live next to the new ones. Every bind below happens after the select, and
// dma_bind_all() unbinds first whenever the port still believes it is bound;
// this is the ONLY caller of amlnn_select_subgraph.
static int select_via_subgraph(adla_runtime_session * s, int32_t submodel_index) {
    nnsdk2_api & a = api();
    if (!a.amlnn_select_subgraph) {
        GGML_LOG_ERROR("ADLA: libnnsdk.so lacks amlnn_select_subgraph; "
                       "the deprecated set_input_shapes path is not supported\n");
        return 0;
    }

    if (s->subgraph_count == 0) {
        amlnn_subgraph_num sg;
        memset(&sg, 0, sizeof(sg));
        if (a.amlnn_query(s->nn_ctx, AMLNN_QUERY_SUBGRAPH_NUM, &sg, sizeof(sg)) != AMLNN_SUCCESS ||
            sg.n_subgraph == 0) {
            GGML_LOG_ERROR("ADLA: AMLNN_QUERY_SUBGRAPH_NUM unsupported\n");
            return 0;
        }
        s->subgraph_count = sg.n_subgraph;
    }
    if (s->subgraph_count <= 1) return 1;

    if ((uint32_t) submodel_index >= s->subgraph_count) {
        ADLA_LOG_WARN("ADLA: subgraph_idx=%d >= count=%u, using last\n",
                      (int) submodel_index, s->subgraph_count);
        submodel_index = (int32_t) (s->subgraph_count - 1);
    }

    // DMA buffers bind to a specific subgraph: unbind before switching. If
    // the already-allocated per-index buffers fit the refreshed sizes of the
    // new subgraph, re-bind them directly (no free/alloc); otherwise release
    // and re-allocate at the new sizes. Config fields are rebuilt on alloc.
    // legacy mode: never switch subgraphs with live mappings.
    if (s->nn_ctx && dma_legacy_unbind_enabled()) {
        a.amlnn_unbind_dma_mem(s->nn_ctx, -1);
        s->dma_bound = false;
        s->dma_bound_for = -1;
    }

    int ret = a.amlnn_select_subgraph(s->nn_ctx, (uint32_t) submodel_index);
    if (ret != AMLNN_SUCCESS && s->dma_bound) {
        // legacy driver: it refuses a switch while mappings are live, so do the
        // unbind cycle and stay on it
        g_dma_legacy_unbind = true;
        a.amlnn_unbind_dma_mem(s->nn_ctx, -1);
        s->dma_bound = false;
        s->dma_bound_for = -1;
        ADLA_LOG_INFO("ADLA-dma: subgraph switch needs the unbind cycle, "
                      "falling back to unbind-before-bind\n");
        ret = a.amlnn_select_subgraph(s->nn_ctx, (uint32_t) submodel_index);
    }
    if (ret != AMLNN_SUCCESS) {
        GGML_LOG_ERROR("ADLA: amlnn_select_subgraph(%d) failed (ret=%d)\n",
                       (int) submodel_index, ret);
        return 0;
    }

    // The driver is on the new subgraph now. Record it before the re-bind below:
    // dma_bind_all() stamps dma_bound_for from active_subgraph, and binding under
    // the old index made every later run look stale.
    s->active_subgraph = submodel_index;

    // A subgraph carries its own bindings: the select drops the previous ones.
    // Keeping dma_bound set here made the next run use the old mappings and the
    // driver answered "index 0 invalid" (ret=-5); a partially stale set is what
    // lets a later run program address 0 into the NPU. Mark unbound so the next
    // ensure_dma_bound() re-binds every slot for the new subgraph.
    s->dma_bound = false;
    s->dma_bound_for = -1;
    s->dma_select_dropped = true;

    // Re-query the I/O count: a different subgraph may have a different
    // number of inputs/outputs (decode 13/13 vs the M=64 chunk 21/6).
    amlnn_input_output_num io2;
    memset(&io2, 0, sizeof(io2));
    if (a.amlnn_query(s->nn_ctx, AMLNN_QUERY_IN_OUT_NUM, &io2, sizeof(io2)) == AMLNN_SUCCESS &&
        io2.n_input != 0 && io2.n_output != 0) {
        s->n_input  = io2.n_input;
        s->n_output = io2.n_output;
        s->input_attrs.assign(s->n_input, amlnn_tensor_attr{});
        s->output_attrs.assign(s->n_output, amlnn_tensor_attr{});
    }
    // Refresh the I/O attrs of the now-active subgraph (static attrs follow
    // the selection; includes the per-subgraph n_elems/size).
    for (uint32_t i = 0; i < s->n_input; i++) {
        amlnn_tensor_attr at;
        memset(&at, 0, sizeof(at));
        at.index = i;
        a.amlnn_query(s->nn_ctx, AMLNN_QUERY_INPUT_ATTR, &at, sizeof(at));
        s->input_attrs[i] = at;
    }
    for (uint32_t i = 0; i < s->n_output; i++) {
        amlnn_tensor_attr at;
        memset(&at, 0, sizeof(at));
        at.index = i;
        a.amlnn_query(s->nn_ctx, AMLNN_QUERY_OUTPUT_ATTR, &at, sizeof(at));
        s->output_attrs[i] = at;
    }

    // State pairs are NOT re-sized by a subgraph switch (they live outside
    // dma_inputs/dma_outputs, and dma_alloc_bind only covers those), so every
    // paired slot's buffer must still satisfy the refreshed attrs of the new
    // subgraph. It does for the GDN state, whose shape does not depend on the
    // token extent; if a future graph changed that, the bind would silently
    // describe a buffer that is too small. Refuse the switch instead.
    for (const adla_runtime_session::dma_state_pair & p : s->dma_pairs) {
        const uint32_t want_in  = p.in_slot  < s->input_attrs.size()
                                ? s->input_attrs[p.in_slot].size_with_stride  : 0;
        const uint32_t want_out = p.out_slot < s->output_attrs.size()
                                ? s->output_attrs[p.out_slot].size_with_stride : 0;
        if (p.bytes == 0 || want_in == 0 || want_out == 0 ||
            p.bytes < want_in || p.bytes < want_out) {
            GGML_LOG_ERROR("ADLA: subgraph %d: state pair in[%u]/out[%u] holds %u bytes but the "
                           "new subgraph needs in=%u out=%u; refusing the switch\n",
                           (int) submodel_index, p.in_slot, p.out_slot, p.bytes, want_in, want_out);
            return 0;
        }
    }

    // Re-bind for the new subgraph. Fast path: buffers already cover every
    // refreshed index -> bind directly. Slow path: sizes grew -> release and
    // re-allocate+bind at the new per-index sizes (alloc also re-creates the
    // config fields for the re-bind).
    if (s->dma_allocated && is_dma_available()) {
        if (s->dma_fits_current()) {
            if (!s->dma_bind_all()) {
                GGML_LOG_ERROR("ADLA: DMA re-bind after subgraph switch failed\n");
                // Our own size validation refuses a region that cannot cover the
                // new extent: re-allocate at the refreshed sizes instead of
                // disabling the pool (only a rejected driver bind does that).
                s->release_dma();
                if (g_dma_driver_bind_failed) {
                    g_dma_driver_bind_failed = false;
                    if (adla_dmabuf_enabled()) {
                        ADLA_LOG_WARN("ADLA: disabling the dmabuf pool after a rejected bind\n");
                        adla_dmabuf_disable();
                    }
                } else if (!s->dma_alloc_bind()) {
                    GGML_LOG_ERROR("ADLA: DMA re-alloc after a failed re-bind failed\n");
                }
            }
        } else {
            s->release_dma();
            // nn_ctx is live here (select_via_subgraph runs from ensure_ctx or
            // select_submodel); alloc+bind directly without ensure_ctx to avoid
            // re-locking ctx_lock.
            if (!s->dma_alloc_bind()) {
                ADLA_LOG_WARN("ADLA: DMA re-alloc after subgraph switch failed\n");
            }
        }
    }
    return 1;
}

// Hidden-state extent of the currently selected subgraph: input 0 is the
// [1,1,M,n_embd] hidden state of the encoder model.
static uint32_t current_hidden_tokens(const adla_runtime_session * s) {
    if (s->input_attrs.empty()) return 0;
    const amlnn_tensor_attr & at = s->input_attrs[0];
    if (at.n_dims == 4 && at.dims[0] == 1 && at.dims[1] == 1) return at.dims[2];
    if (at.n_dims == 3) return at.dims[1];
    return at.dims[0];
}

const std::vector<uint32_t> & adla_runtime_session::subgraph_token_sizes() {
    if (!token_sizes.empty()) return token_sizes;
    if (!ensure_ctx()) return token_sizes;
    if (subgraph_count == 0) {
        nnsdk2_api & a = api();
        amlnn_subgraph_num sg;
        memset(&sg, 0, sizeof(sg));
        if (a.amlnn_query(nn_ctx, AMLNN_QUERY_SUBGRAPH_NUM, &sg, sizeof(sg)) == AMLNN_SUCCESS) {
            subgraph_count = sg.n_subgraph;
        }
    }
    if (subgraph_count <= 1) {
        const uint32_t m = current_hidden_tokens(this);
        if (m) token_sizes.push_back(m);
        return token_sizes;
    }

    const int32_t keep = active_subgraph;
    for (uint32_t i = 0; i < subgraph_count; i++) {
        if (!select_submodel((int32_t) i)) {
            token_sizes.clear();
            break;
        }
        const uint32_t m = current_hidden_tokens(this);
        if (m == 0) {
            token_sizes.clear();
            break;
        }
        token_sizes.push_back(m);
    }
    if (keep >= 0) select_submodel(keep);

    return token_sizes;
}

bool adla_runtime_session::select_submodel(int32_t submodel_index) {
    if (!ensure_ctx()) return false;

    // Already on it and bound for it: nothing to do. Without this every caller
    // that selects before each run pays a full unbind+bind cycle.
    if (submodel_index == active_subgraph && dma_bound && dma_bound_for == submodel_index) {
        return true;
    }

    if (select_via_subgraph(this, submodel_index) <= 0) return false;

    active_subgraph = submodel_index;

    // select_via_subgraph already unbound/re-bound (or re-allocated) DMA for
    // the new subgraph sizes; if the selected subgraph outgrew the allocated
    // buffers, release so the next run's ensure_dma() re-allocates.
    if (dma_allocated && !dma_fits_current()) {
        release_dma();
    }

    return true;
}

int32_t adla_runtime_session::get_submodel_num() {
    if (subgraph_count > 0) {
        return (int32_t) subgraph_count;
    }
    return 1;
}

// ---------------------------------------------------------------------------
// DMA I/O: three-phase transport
//
// NPU-visible I/O memory is driver-allocated per (session, subgraph). Block
// runners never stage inputs through temporary host buffers: they ask the
// session for the bound DMA virtual-address regions (dma_in_ptr/dma_out_ptr),
// fill (and zero-pad) them in place, then run. run_bound_to() performs no
// input copy; the only copy left in the DMA path is the explicit
// cross-context boundary write in dma_fill_input().
// ---------------------------------------------------------------------------

bool adla_runtime_session::dma_available() {
    return is_dma_available();
}

bool adla_runtime_session::ensure_dma_bound() {
    if (!is_dma_available()) return false;
    if (!ensure_ctx()) return false;
    if (n_input == 0 || n_output == 0) return false;
    // Allocate + bind (or rebind after a subgraph switch). Buffers are reused
    // across subgraph switches while every index fits; only an outgrown
    // size_with_stride triggers a free + re-alloc (see dma_fits_current /
    // select_via_subgraph). ensure_dma() never frees a fitting buffer.
    if (!ensure_dma()) {
        GGML_LOG_ERROR("ADLA: ensure_dma_bound: DMA alloc/bind failed\n");
        return false;
    }
    return dma_allocated && dma_bound && dma_fits_current();
}

void * adla_runtime_session::dma_in_ptr(uint32_t i) {
    return (i < dma_inputs.size()) ? dma_inputs[i].viraddr : nullptr;
}

uint32_t adla_runtime_session::dma_in_bytes(uint32_t i) const {
    return (i < dma_in_cap.size()) ? dma_in_cap[i] : 0;
}

void * adla_runtime_session::dma_out_ptr(uint32_t i) {
    return (i < dma_outputs.size()) ? dma_outputs[i].viraddr : nullptr;
}

uint32_t adla_runtime_session::dma_out_bytes(uint32_t i) const {
    return (i < dma_out_cap.size()) ? dma_out_cap[i] : 0;
}

void * adla_runtime_session::dma_in_slot_ptr(uint32_t i) {
    for (const dma_state_pair & p : dma_pairs) {
        if (p.in_slot == i) return p.mem[p.cur].viraddr;
    }
    return dma_in_ptr(i);
}

void * adla_runtime_session::dma_out_slot_ptr(uint32_t i) {
    for (const dma_state_pair & p : dma_pairs) {
        if (p.out_slot == i) return p.mem[p.cur ^ 1].viraddr;
    }
    return dma_out_ptr(i);
}

// Replace one slot's buffer with a caller-owned dmabuf and re-bind the session.
// Used by the W3 boundary links: the same fd serves the producer's output slot
// and the consumer's input slot, so neither side converts or copies.
// Remember the caller-owned dmabuf of one slot. Safe to call before the session
// is bound (dma_alloc_bind then uses it) or after (the slot is re-bound).
void adla_runtime_session::dma_slot_set_external(uint32_t slot, bool input, int fd, uint32_t bytes) {
    std::vector<dma_ext_slot> & v = input ? dma_in_ext : dma_out_ext;
    if (v.size() <= slot) v.resize(slot + 1);
    v[slot].fd    = fd;
    v[slot].bytes = bytes;
}

void adla_runtime_session::dma_release_pending() {
    for (const auto & p : dma_pending_release) {
        if (p.first >= 0 && adla_dmabuf_pooled(p.first)) {
            adla_dmabuf_release(p.first);
        }
    }
    dma_pending_release.clear();
}

void adla_runtime_session::dma_slot_stamp_external(uint32_t slot, bool input, int fd, uint32_t bytes) {
    std::vector<amlnn_dma_memory> & mems = input ? dma_inputs : dma_outputs;
    std::vector<amlnn_dma_config> & cfgs = input ? dma_cfg_in : dma_cfg_out;
    std::vector<uint32_t>         & caps = input ? dma_in_cap  : dma_out_cap;
    std::vector<uint8_t>          & owned = input ? dma_in_owned : dma_out_owned;
    if (slot >= mems.size() || slot >= cfgs.size()) return;
    const uint32_t want = adla_dmabuf_page_align(bytes);
    if (cfgs[slot].buffer_type == AMLNN_EXT_BUFFER_DMA_BUF && mems[slot].fd >= 0 &&
        !(slot < owned.size() && owned[slot]) && adla_dmabuf_pooled(mems[slot].fd)) {
        // The slot held a pooled lend; the caller replaced it with a region and
        // will re-bind. Return the lend after that bind, not now.
        dma_pending_release.emplace_back(mems[slot].fd, (uint32_t) mems[slot].size);
    }
    memset(&mems[slot], 0, sizeof(mems[slot]));
    memset(&cfgs[slot], 0, sizeof(cfgs[slot]));
    cfgs[slot].cacheable   = 1;
    cfgs[slot].access_mode = AMLNN_EXT_MEM_ACCESS_READ_WRITE;
    cfgs[slot].buffer_type = AMLNN_EXT_BUFFER_DMA_BUF;
    cfgs[slot].io_type     = input ? AMLNN_EXT_IO_INPUT : AMLNN_EXT_IO_OUTPUT;
    mems[slot].index = slot;
    mems[slot].fd    = fd;
    mems[slot].size  = want;
    if (slot < caps.size())  caps[slot]  = want;
    if (slot < owned.size()) owned[slot] = 1;
}

bool adla_runtime_session::dma_slot_is_external(uint32_t slot, bool input, int fd) const {
    const std::vector<dma_ext_slot> & v = input ? dma_in_ext : dma_out_ext;
    return slot < v.size() && v[slot].fd >= 0 && v[slot].fd == fd;
}

bool adla_runtime_session::dma_slot_use_external(uint32_t slot, bool input, int fd, uint32_t bytes) {
    dma_slot_set_external(slot, input, fd, bytes);
    if (!dma_allocated) return true;   // dma_alloc_bind() will pick the fd up
    if (dma_role_batch) {
        // Defer: dma_role_batch_end() does one global unbind + bind for the
        // whole batch instead of one per slot. Only a region -> region change can
        // be deferred (nothing has to be freed, and the batch bind fills the new
        // fd in); a pooled slot goes through the immediate path.
        std::vector<amlnn_dma_config> & cfgs = input ? dma_cfg_in : dma_cfg_out;
        std::vector<amlnn_dma_memory> & mems = input ? dma_inputs : dma_outputs;
        std::vector<uint32_t>         & caps = input ? dma_in_cap  : dma_out_cap;
        const bool was_ext = slot < cfgs.size() && slot < mems.size() &&
                             cfgs[slot].buffer_type == AMLNN_EXT_BUFFER_DMA_BUF &&
                             mems[slot].fd >= 0;
        if (was_ext) {
            // Already on this link: registering it again must stay a no-op, or
            // the steady-state decode (every role, every call) pays one global
            // re-bind per graph.
            const uint32_t want = adla_dmabuf_page_align(bytes);
            if (mems[slot].fd == fd && slot < caps.size() && caps[slot] >= want && dma_bound) {
                return true;
            }
            dma_slot_stamp_external(slot, input, fd, bytes);
            dma_role_batch_dirty = true;
            return true;
        }
    }
    return dma_slot_bind_external(slot, input, fd, bytes);
}

void adla_runtime_session::dma_role_batch_begin() {
    dma_role_batch = true;
    dma_role_batch_dirty = false;
}

bool adla_runtime_session::dma_role_batch_end() {
    dma_role_batch = false;
    if (!dma_role_batch_dirty) return true;
    dma_role_batch_dirty = false;
    if (!dma_bind_all()) {
        GGML_LOG_ERROR("ADLA: role batch re-bind failed\n");
        // Unbind before clearing the flag (see dma_slot_bind_external).
        if (nn_ctx) api().amlnn_unbind_dma_mem(nn_ctx, -1);
        dma_bound = false;
        dma_bound_for = -1;
        return false;
    }
    return true;
}

bool adla_runtime_session::dma_slot_bind_external(uint32_t slot, bool input, int fd, uint32_t bytes) {
    if (!is_dma_available() || !nn_ctx || fd < 0 || bytes == 0) return false;
    // The region's size is fixed when it is created, the slot's extent follows
    // the selected subgraph: never bind a region that the active subgraph
    // overruns, the NPU would write past it.
    {
        const uint32_t need = input
            ? (slot < input_attrs.size()  ? input_attrs[slot].size_with_stride  : 0)
            : (slot < output_attrs.size() ? output_attrs[slot].size_with_stride : 0);
        if (need != 0 && adla_dmabuf_page_align(bytes) < need + 4096u) {
            GGML_LOG_ERROR("ADLA-dma: %s[%u] bind of %u B rejected, subgraph needs %u B + margin\n",
                           input ? "in" : "out", slot, adla_dmabuf_page_align(bytes), need);
            return false;
        }
    }
    dma_slot_set_external(slot, input, fd, bytes);
    std::vector<amlnn_dma_memory> & mems = input ? dma_inputs : dma_outputs;
    std::vector<amlnn_dma_config> & cfgs = input ? dma_cfg_in : dma_cfg_out;
    std::vector<uint32_t>         & caps = input ? dma_in_cap  : dma_out_cap;
    if (slot >= mems.size() || slot >= cfgs.size()) return false;

    if (bytes >= kDmaMaxSize) {
        GGML_LOG_ERROR("ADLA-dma: %s[%u] region of %u bytes is over the 32-bit DMA size limit\n",
                       input ? "in" : "out", slot, bytes);
        return false;
    }
    const uint32_t want = adla_dmabuf_page_align(bytes);
    // The early-out compares the port's OWN capacity record, not mem.size: the
    // driver owns the latter and may write it back smaller, which would turn
    // every role_bind() into an unbind + full re-bind inside a decode graph.
    const uint32_t cap = (slot < caps.size()) ? caps[slot] : 0;
    if (cfgs[slot].buffer_type == AMLNN_EXT_BUFFER_DMA_BUF &&
        mems[slot].fd == fd && cap >= want && dma_bound) {
        return true; // already on this link
    }

    nnsdk2_api & a = api();
    std::vector<uint8_t> & owned = input ? dma_in_owned : dma_out_owned;
    const bool was_owned = slot < owned.size() && owned[slot] != 0;
    const bool was_ext   = cfgs[slot].buffer_type == AMLNN_EXT_BUFFER_DMA_BUF && mems[slot].fd >= 0;

    // Hot path (the dmabuf role links): the slot already holds an external
    // dmabuf, so a new fd can REPLACE the mapping in place. That skips the
    // global unbind and, with it, the SG-table -> SMMU mapping of every other
    // slot on the next bind. Nothing is freed here, so the replace is safe even
    // on a driver that keeps the old table alive until the context dies; if the
    // driver refuses it, fall through to the legacy cycle.
    if (was_ext && !was_owned && dma_bound && !dma_legacy_unbind_enabled()) {
        amlnn_dma_memory nm;
        amlnn_dma_config nc;
        memset(&nm, 0, sizeof(nm));
        memset(&nc, 0, sizeof(nc));
        nc.cacheable   = 1;
        nc.access_mode = AMLNN_EXT_MEM_ACCESS_READ_WRITE;
        nc.buffer_type = AMLNN_EXT_BUFFER_DMA_BUF;
        nc.io_type     = input ? AMLNN_EXT_IO_INPUT : AMLNN_EXT_IO_OUTPUT;
        nm.index = slot;
        nm.fd    = fd;
        nm.size  = want;
        if (a.amlnn_bind_dma_mem(nn_ctx, &nm, &nc) == AMLNN_SUCCESS) {
            const int old_fd = mems[slot].fd;
            mems[slot] = nm;
            cfgs[slot] = nc;
            if (slot < caps.size()) caps[slot] = want;
            if (slot < owned.size()) owned[slot] = 1;
            // The slot no longer maps the old buffer, so a pooled lend goes back
            // to the pool now (one lend per slot, nothing else can hold it). A
            // caller-owned region fd is not ours: it is closed by its owner.
            if (!was_owned && adla_dmabuf_pooled(old_fd)) {
                adla_dmabuf_release(old_fd);
            }
            return true;
        }
        g_dma_legacy_unbind = true;
        ADLA_LOG_INFO("ADLA-dma: slot %u replace rejected, falling back to "
                      "unbind-before-bind\n", slot);
    }

    // legacy cycle: the unbind API is global, drop every binding first. It is
    // NOT gated on dma_bound: a failed pair/role re-bind clears the flag while
    // mappings can still be live, and the fd returned to the pool below would
    // then be re-lent and written through a stale mapping.
    if (nn_ctx) {
        a.amlnn_unbind_dma_mem(nn_ctx, -1);
        dma_bound = false;
        dma_bound_for = -1;
    }
    if (was_ext) {
        if (!was_owned) {
            adla_dmabuf_release(mems[slot].fd);
        }
    } else if (mems[slot].viraddr) {
        a.amlnn_free_dma_mem(nn_ctx, &mems[slot], &cfgs[slot]);
    }
    memset(&mems[slot], 0, sizeof(mems[slot]));
    memset(&cfgs[slot], 0, sizeof(cfgs[slot]));
    cfgs[slot].cacheable   = 1;
    cfgs[slot].access_mode = AMLNN_EXT_MEM_ACCESS_READ_WRITE;
    cfgs[slot].buffer_type = AMLNN_EXT_BUFFER_DMA_BUF;
    cfgs[slot].io_type     = input ? AMLNN_EXT_IO_INPUT : AMLNN_EXT_IO_OUTPUT;
    mems[slot].index = slot;
    mems[slot].fd    = fd;
    mems[slot].size  = want;
    if (slot < caps.size()) caps[slot] = want;
    if (slot < owned.size()) owned[slot] = 1;
    return dma_bind_all();
}

// ---------------------------------------------------------------------------
// Persistent state ping-pong (GDN group S / cS)
//
// Each pair owns two DMA buffers and serves one graph input slot and one graph
// output slot. `cur` is the buffer bound as the input role; the other one is
// bound as the output role. dma_pair_swap() flips `cur`, unbinds everything and
// re-binds: the run output of this step becomes the run input of the next one.
// No host copy and no f32 <-> fp16 reconversion is involved in a swap.
// ---------------------------------------------------------------------------

// Backing store of the S/cS ping-pong pairs. They are per-session state and
// never cross a context boundary, so they use the driver's own allocation
// (amlnn_alloc_dma_mem with cacheable=1) bound directly.
int adla_runtime_session::dma_pair_open_sized(uint32_t in_slot, uint32_t out_slot, uint32_t bytes) {
    // cross-subgraph link: skip the same-subgraph geometry probe and take the
    // caller's byte size
    if (!nn_ctx || !is_dma_available() || bytes == 0) return -1;
    if (in_slot >= 32 || out_slot >= 32) return -1;
    // The driver reads and writes the port extent the graph declares; a buffer
    // below it is an out-of-bounds access from the NPU side.
    const uint32_t need_in  = in_slot  < input_attrs.size()  ? input_attrs[in_slot].size_with_stride  : 0;
    const uint32_t need_out = out_slot < output_attrs.size() ? output_attrs[out_slot].size_with_stride : 0;
    const uint32_t need = need_in > need_out ? need_in : need_out;
    if (need > bytes) {
        GGML_LOG_ERROR("ADLA: state pair slot %u/%u needs %u B (in %u, out %u), buffer is %u B\n",
                       in_slot, out_slot, need, need_in, need_out, bytes);
        return -1;
    }
    nnsdk2_api & a = api();
    dma_state_pair p;
    p.in_slot  = in_slot;
    p.out_slot = out_slot;
    p.bytes    = bytes;
    p.cur      = 0;
    p.cell     = pair_n ? (uint32_t) (dma_pairs.size() / pair_n) : 0u;
    for (int k = 0; k < 2; k++) {
        memset(&p.mem[k], 0, sizeof(p.mem[k]));
        memset(&p.cfg[k], 0, sizeof(p.cfg[k]));
        p.mem[k].index = in_slot;
        p.mem[k].fd    = -1;
        p.mem[k].size  = bytes;
        p.cfg[k].cacheable   = 1;
        p.cfg[k].access_mode = AMLNN_EXT_MEM_ACCESS_READ_WRITE;
        p.cfg[k].buffer_type = AMLNN_EXT_BUFFER_VIRTUAL_ADDR;
        p.cfg[k].io_type     = AMLNN_EXT_IO_INPUT;
        p.mem[k].size = dma_pad_bytes(p.mem[k].size);
        const int ret = a.amlnn_alloc_dma_mem(nn_ctx, &p.mem[k], &p.cfg[k]);
        if (ret != AMLNN_SUCCESS) {
            GGML_LOG_ERROR("ADLA: sized pair alloc failed (slot %u, %u B, ret=%d)\n",
                           in_slot, bytes, ret);
            for (int j = 0; j < k; j++) a.amlnn_free_dma_mem(nn_ctx, &p.mem[j], &p.cfg[j]);
            return -1;
        }
        std::memset(p.mem[k].viraddr, 0, bytes);
    }
    dma_pairs.push_back(p);
    return (int) dma_pairs.size() - 1;
}

int adla_runtime_session::dma_pair_open(uint32_t in_slot, uint32_t out_slot) {
    if (!nn_ctx || !is_dma_available()) return -1;
    if (in_slot >= input_attrs.size() || out_slot >= output_attrs.size()) return -1;
    // A pair swaps roles, so both slots must carry the same geometry.
    const uint32_t in_bytes  = input_attrs[in_slot].size_with_stride;
    const uint32_t out_bytes = output_attrs[out_slot].size_with_stride;
    if (in_bytes == 0 || in_bytes != out_bytes) {
        ADLA_LOG_WARN("ADLA: state pair in[%u]=%uB vs out[%u]=%uB: not swappable\n",
                      in_slot, in_bytes, out_slot, out_bytes);
        return -1;
    }
    nnsdk2_api & a = api();
    dma_state_pair p;
    p.in_slot  = in_slot;
    p.out_slot = out_slot;
    p.bytes    = in_bytes;
    p.cur      = 0;
    for (int k = 0; k < 2; k++) {
        memset(&p.mem[k], 0, sizeof(p.mem[k]));
        memset(&p.cfg[k], 0, sizeof(p.cfg[k]));
        p.mem[k].index = in_slot;   // overwritten per bind by dma_bind_all()
        p.mem[k].fd    = -1;
        p.mem[k].size  = dma_pad_bytes(in_bytes);
        p.cfg[k].cacheable   = 1;
        p.cfg[k].access_mode = AMLNN_EXT_MEM_ACCESS_READ_WRITE;
        p.cfg[k].buffer_type = AMLNN_EXT_BUFFER_VIRTUAL_ADDR;
        p.cfg[k].io_type     = AMLNN_EXT_IO_INPUT;
        int ret = a.amlnn_alloc_dma_mem(nn_ctx, &p.mem[k], &p.cfg[k]);
        if (ret != AMLNN_SUCCESS) {
            GGML_LOG_ERROR("ADLA: state pair alloc in[%u]/out[%u] buffer %d failed (ret=%d) size=%u\n",
                           in_slot, out_slot, k, ret, in_bytes);
            for (int j = 0; j < k; j++) {
                a.amlnn_free_dma_mem(nn_ctx, &p.mem[j], &p.cfg[j]);
            }
            return -1;
        }
        // initial recurrent / conv state is zero
        memset(p.mem[k].viraddr, 0, in_bytes);
    }
    dma_pairs.push_back(p);
    return (int) dma_pairs.size() - 1;
}

void adla_runtime_session::dma_pair_close() {
    nnsdk2_api & a = api();
    if (nn_ctx && a.handle) {
        // pair buffers die with the ctx; unbind regardless (see release_dma)
        a.amlnn_unbind_dma_mem(nn_ctx, -1);
        dma_bound = false;
        dma_bound_for = -1;
        for (dma_state_pair & p : dma_pairs) {
            for (int k = 0; k < 2; k++) {
                if (p.mem[k].viraddr) {
                    a.amlnn_free_dma_mem(nn_ctx, &p.mem[k], &p.cfg[k]);
                }
                memset(&p.mem[k], 0, sizeof(p.mem[k]));
            }
        }
    }
    dma_pairs.clear();
}

void adla_runtime_session::dma_pair_set_cells(uint32_t ncells, uint32_t per_cell) {
    if (!dma_pairs.empty()) dma_pair_close();
    pair_cells = ncells ? ncells : 1u;
    pair_cell  = 0;
    pair_n     = (pair_cells > 1) ? per_cell : 0u;
    dma_pairs.clear();
}

bool adla_runtime_session::dma_pair_select_cell(uint32_t cell) {
    if (pair_n == 0 || pair_cells <= 1) return true;
    if (cell >= pair_cells) {
        GGML_LOG_ERROR("ADLA: state pair cell %u out of range (%u cells)\n", cell, pair_cells);
        return false;
    }
    if (cell == pair_cell) {
        // Same cell, but a subgraph select may have dropped the mappings.
        return ensure_bindings_ready();
    }
    pair_cell = cell;
    // Bind replaces the mapping on a slot, so the new cell's pairs simply take
    // the slots over; the previous cell keeps its buffers and is re-bound when
    // it comes back.
    return dma_bind_all();
}

uint32_t adla_runtime_session::dma_pair_bytes(uint32_t pair) const {
    const uint32_t ph = pair_phys(pair);
    if (ph >= dma_pairs.size()) return 0;
    return dma_pairs[ph].bytes;
}

bool adla_runtime_session::dma_pairs_ready() const {
    for (const dma_state_pair & p : dma_pairs) {
        if (p.cell != pair_cell) continue;
        if (!p.bound || !p.mem[0].viraddr || !p.mem[1].viraddr) return false;
    }
    return true;
}

bool adla_runtime_session::ensure_bindings_ready() {
    const bool stale = !dma_bound || dma_select_dropped || dma_bound_for != active_subgraph;
    if (!stale && dma_pairs_ready()) return true;
    if (!dma_bind_all()) {
        GGML_LOG_ERROR("ADLA: pre-run bind failed (bound=%d dropped=%d bound_for=%d active=%d)\n",
                       (int) dma_bound, (int) dma_select_dropped,
                       (int) dma_bound_for, (int) active_subgraph);
        return false;
    }
    return dma_pairs_ready();
}

void * adla_runtime_session::dma_pair_in_ptr(uint32_t pair) {
    const uint32_t ph = pair_phys(pair);
    if (ph >= dma_pairs.size()) return nullptr;
    return dma_pairs[ph].mem[dma_pairs[ph].cur].viraddr;
}

void * adla_runtime_session::dma_pair_out_ptr(uint32_t pair) {
    const uint32_t ph = pair_phys(pair);
    if (ph >= dma_pairs.size()) return nullptr;
    return dma_pairs[ph].mem[dma_pairs[ph].cur ^ 1].viraddr;
}

// n f32 elements <-> the boundary dtype of the pair's input slot.
static uint32_t pair_elem_bytes(amlnn_tensor_type t) {
    return adla_type_is_half(t) ? (uint32_t) sizeof(ggml_fp16_t)
                                : (uint32_t) sizeof(float);
}

// fp16 -> f32 for a whole row. The build target is aarch64, where the hardware
// conversion is IEEE-exact and matches ggml_fp16_to_fp32 bit for bit; the
// scalar loop is the portable fallback (host builds).
static void pair_fp16_to_fp32(const ggml_fp16_t * src, float * dst, uint32_t n) {
    adla_f16_to_f32_row(src, dst, n);
}

// f32 -> fp16 for a whole row (scalar: the ggml conversion is exact and this is
// a boundary-only path).
// f32 -> fp16 for a whole row. The state seed pushes ~0.8 M elements per group
// through here; the NEON conversion rounds exactly like ggml_fp32_to_fp16
// (round to nearest even), so the seeded state stays bit-identical.
// State-pair conversions go through the same unrolled row helpers as the DMA
// fill/readback, so there is exactly one fp16 <-> f32 implementation in the
// port (one code path to verify for bit-exactness).
static void pair_fp32_to_fp16(const float * src, ggml_fp16_t * dst, uint32_t n) {
    adla_f32_to_f16_row(src, dst, n);
}

bool adla_runtime_session::dma_pair_fill_f32(uint32_t pair, const float * src, uint32_t n_elems) {
    const uint32_t ph = pair_phys(pair);
    if (ph >= dma_pairs.size() || !src) return false;
    const dma_state_pair & p = dma_pairs[ph];
    if (p.in_slot >= input_attrs.size()) return false;
    const amlnn_tensor_type t = input_attrs[p.in_slot].type;
    if ((uint64_t) n_elems * pair_elem_bytes(t) > p.bytes) {
        GGML_LOG_ERROR("ADLA: state pair %u fill: %u f32 elems do not fit %u bytes\n",
                       pair, n_elems, p.bytes);
        return false;
    }
    void * dst = p.mem[p.cur].viraddr;
    if (!dst) return false;
    if (t == AMLNN_TENSOR_FLOAT16) {
        pair_fp32_to_fp16(src, (ggml_fp16_t *) dst, n_elems);
    } else if (t == AMLNN_TENSOR_BFLOAT16) {
        adla_f32_to_bf16_row(src, (uint16_t *) dst, n_elems);
    } else {
        memcpy(dst, src, (size_t) n_elems * sizeof(float));
    }
    return true;
}

bool adla_runtime_session::dma_pair_read_f32(uint32_t pair, float * dst, uint32_t n_elems) {
    const uint32_t ph = pair_phys(pair);
    if (ph >= dma_pairs.size() || !dst) return false;
    const dma_state_pair & p = dma_pairs[ph];
    if (p.in_slot >= input_attrs.size()) return false;
    const amlnn_tensor_type t = input_attrs[p.in_slot].type;
    if ((uint64_t) n_elems * pair_elem_bytes(t) > p.bytes) return false;
    // The input role always holds the newest state: dma_pair_swap() moves the
    // just-written output buffer into it.
    const void * raw = p.mem[p.cur].viraddr;
    if (!raw) return false;
    if (t == AMLNN_TENSOR_FLOAT16) {
        pair_fp16_to_fp32((const ggml_fp16_t *) raw, dst, n_elems);
    } else if (t == AMLNN_TENSOR_BFLOAT16) {
        adla_bf16_to_f32_row((const uint16_t *) raw, dst, n_elems);
    } else {
        memcpy(dst, raw, (size_t) n_elems * sizeof(float));
    }
    return true;
}

// Re-stamp and re-bind ONE state pair to the slots its `cur` now selects. The
// pair buffers hold most of a group session's bound bytes (S is 512 KB per role
// per layer) and a global unbind would force every slot - including the prefill
// role regions - to be re-bound; the driver replaces a slot's binding on the
// next bind, so the untouched slots can stay as they are.
bool adla_runtime_session::dma_pair_rebind(uint32_t pi) {
    if (pi >= dma_pairs.size() || !dma_bound) return false;
    nnsdk2_api & a = api();
    dma_state_pair & p = dma_pairs[pi];
    for (int role = 0; role < 2; role++) {
        const bool input = (role == p.cur);
        p.mem[role].index = input ? p.in_slot : p.out_slot;
        p.cfg[role].io_type = input ? AMLNN_EXT_IO_INPUT : AMLNN_EXT_IO_OUTPUT;
        if (a.amlnn_bind_dma_mem(nn_ctx, &p.mem[role], &p.cfg[role]) != AMLNN_SUCCESS) {
            GGML_LOG_ERROR("ADLA: state pair %u target re-bind (slot %u, %s) failed\n",
                           pi, p.mem[role].index, input ? "input" : "output");
            // Unbind before clearing the flag: a later release must not hand a
            // dma-buf back to the pool while this context still maps it.
            a.amlnn_unbind_dma_mem(nn_ctx, -1);
            dma_bound = false;
        dma_bound_for = -1;
            return false;
        }
    }
    return true;
}

bool adla_runtime_session::dma_pair_swap() {
    if (dma_pairs.empty() || !dma_pairs[pair_phys(0)].mem[0].viraddr) return false;
    for (dma_state_pair & p : dma_pairs) {
        if (p.cell == pair_cell) p.cur ^= 1;
    }
    if (!dma_bound) {
        if (!dma_bind_all()) {
            for (dma_state_pair & p : dma_pairs) p.cur ^= 1;  // keep bookkeeping honest
            GGML_LOG_ERROR("ADLA: state ping-pong swap re-bind failed\n");
            return false;
        }
        return true;
    }
    for (uint32_t pi = 0; pi < dma_pairs.size(); pi++) {
        if (dma_pairs[pi].cell != pair_cell) continue;
        if (!dma_pair_rebind(pi)) {
            for (dma_state_pair & q : dma_pairs) {
                if (q.cell == pair_cell) q.cur ^= 1;
            }
            GGML_LOG_ERROR("ADLA: state ping-pong swap re-bind failed\n");
            return false;
        }
    }
    return true;
}

int adla_runtime_session::dma_pair_role(uint32_t pair) const {
    const uint32_t ph = pair_phys(pair);
    if (ph >= dma_pairs.size()) return -1;
    return dma_pairs[ph].cur;
}

bool adla_runtime_session::dma_pair_set_roles(const std::vector<int> & role) {
    if (dma_pairs.empty()) return false;
    const size_t per_cell = pair_n ? pair_n : dma_pairs.size();
    if (role.size() != per_cell) {
        GGML_LOG_ERROR("ADLA: state ping-pong role list %zu vs %zu pairs\n",
                       role.size(), per_cell);
        return false;
    }
    std::vector<uint32_t> changed;
    for (size_t i = 0; i < per_cell; i++) {
        const int c = role[i] ? 1 : 0;
        const uint32_t ph = pair_phys((uint32_t) i);
        if (dma_pairs[ph].cur != c) {
            dma_pairs[ph].cur = c;
            changed.push_back(ph);
        }
    }
    if (changed.empty()) return true;
    // Full re-bind when nothing is bound; otherwise re-bind just the pairs whose
    // role changed (the prefill role regions make a global unbind + re-bind cost
    // 10-20 ms per call here).
    if (!dma_bound) {
        if (!dma_bind_all()) {
            GGML_LOG_ERROR("ADLA: state ping-pong role re-bind failed\n");
            return false;
        }
        return true;
    }
    for (uint32_t pi : changed) {
        if (!dma_pair_rebind(pi)) {
            GGML_LOG_ERROR("ADLA: state ping-pong role re-bind failed\n");
            return false;
        }
    }
    return true;
}

// The single cross-context copy: `bytes` host bytes into the bound DMA input
// region of index i. Never called from a run path. `bytes` is always the
// CALLER's f32 byte count: the native fp16 boundary is converted here, so the
// block runners keep staging f32 ggml tensors.
bool adla_runtime_session::dma_fill_input(uint32_t i, const void * src, uint32_t bytes) {
    if (!dma_allocated || !dma_bound) {
        GGML_LOG_ERROR("ADLA: dma_fill_input: DMA not bound (call ensure_dma_bound first)\n");
        return false;
    }
    if (i >= dma_inputs.size() || !src) return false;
    const amlnn_tensor_type itype = (i < input_attrs.size()) ? input_attrs[i].type
                                                             : AMLNN_TENSOR_FLOAT32;
    if (adla_type_is_half(itype)) {
        // 2-byte boundary (fp16 or bf16): the caller hands over n_elems f32
        // elements; the compiled-batch pad tail is left to dma_zero_input_tail().
        const uint32_t n    = bytes / (uint32_t) sizeof(float);
        const uint32_t nat  = n * (uint32_t) sizeof(ggml_fp16_t);
        if (bytes % (uint32_t) sizeof(float) != 0 || n > input_attrs[i].n_elems) {
            GGML_LOG_ERROR("ADLA: dma_fill_input[%u]: %u f32 bytes do not fit an fp16 boundary of %u elems\n",
                           i, bytes, input_attrs[i].n_elems);
            return false;
        }
        if (nat > dma_in_cap[i]) {
            GGML_LOG_ERROR("ADLA: dma_fill_input[%u]: fp16 %u bytes > cap %u\n", i, nat, dma_in_cap[i]);
            return false;
        }
        if (src == (void *) dma_in_slot_ptr(i)) return true; // self-copy: no-op
        const float        * f = (const float *) src;
        void               * d = dma_in_slot_ptr(i);
        if (itype == AMLNN_TENSOR_BFLOAT16) {
            adla_f32_to_bf16_row(f, (uint16_t *) d, n);
        } else {
            adla_f32_to_f16_row(f, (ggml_fp16_t *) d, n);   // NEON 4x unrolled, bit-identical to the scalar loop
        }
        return true;
    }
    if (bytes > dma_in_cap[i]) {
        GGML_LOG_ERROR("ADLA: dma_fill_input[%u]: %u bytes > cap %u\n",
                       i, bytes, dma_in_cap[i]);
        return false;
    }
    if (src == (void *) dma_in_slot_ptr(i)) return true; // self-copy: no-op
    memcpy(dma_in_slot_ptr(i), src, bytes);
    return true;
}

// Raw native f16 fill of DMA input i. `n_elems` is in elements of the SOURCE
// (f16), not f32 bytes: an fp16 boundary takes the values as they are and an
// fp32 boundary widens them. Used by the NPU -> NPU hop, where the producer
// already exported raw f16 (adla_out_dst{GGML_TYPE_F16}).
bool adla_runtime_session::dma_fill_input_f16(uint32_t i, const void * src, uint32_t n_elems) {
    if (!dma_allocated || !dma_bound) {
        GGML_LOG_ERROR("ADLA: dma_fill_input_f16: DMA not bound (call ensure_dma_bound first)\n");
        return false;
    }
    if (i >= dma_inputs.size() || !src) return false;
    const amlnn_tensor_type itype = (i < input_attrs.size()) ? input_attrs[i].type
                                                             : AMLNN_TENSOR_FLOAT32;
    const uint32_t dst_bytes = n_elems *
        (adla_type_is_half(itype) ? (uint32_t) sizeof(ggml_fp16_t) : (uint32_t) sizeof(float));
    if (dst_bytes > dma_in_cap[i]) {
        GGML_LOG_ERROR("ADLA: dma_fill_input_f16[%u]: %u elems need %u bytes > cap %u\n",
                       i, n_elems, dst_bytes, dma_in_cap[i]);
        return false;
    }
    void * dst = dma_in_slot_ptr(i);
    if (src == dst) return true; // self-copy: no-op
    const ggml_fp16_t * h = (const ggml_fp16_t *) src;
    if (itype == AMLNN_TENSOR_FLOAT16) {
        memcpy(dst, h, (size_t) n_elems * sizeof(ggml_fp16_t));
        return true;
    }
    if (itype == AMLNN_TENSOR_BFLOAT16) {
        std::vector<float> tmp(n_elems);
        adla_f16_to_f32_row(h, tmp.data(), n_elems);
        adla_f32_to_bf16_row(tmp.data(), (uint16_t *) dst, n_elems);
        return true;
    }
    float * f = (float *) dst;
    adla_f16_to_f32_row(h, f, n_elems);
    return true;
}

// Zero the DMA input-i tail [from_bytes, capacity) in place (batch padding).
// `from_bytes` is the caller's f32 byte offset, like dma_fill_input's size.
bool adla_runtime_session::dma_zero_input_tail(uint32_t i, uint32_t from_bytes) {
    if (!dma_allocated || !dma_bound || i >= dma_inputs.size()) return false;
    uint32_t off = from_bytes;
    if (i < input_attrs.size() && adla_type_is_half(input_attrs[i].type)) {
        off = from_bytes / (uint32_t) sizeof(float) * (uint32_t) sizeof(ggml_fp16_t);
    }
    if (off >= dma_in_cap[i]) return true;
    memset((uint8_t *) dma_in_slot_ptr(i) + off, 0, dma_in_cap[i] - off);
    return true;
}

// Run + read every output straight into dst. Inputs must already be resident
// in the bound DMA buffers (no input copy is performed here).
bool adla_runtime_session::run_bound_to(const std::vector<adla_out_dst> & dst) {
    if (!ensure_ctx()) return false;
    nnsdk2_api & a = api();
    if (!a.handle) return false;
    if (!dma_allocated || !dma_bound || !dma_fits_current()) {
        GGML_LOG_ERROR("ADLA: run_bound_to: DMA not bound/fitting "
                       "(call ensure_dma_bound first)\n");
        return false;
    }
    if (dma_bound_for != active_subgraph) {
        GGML_LOG_ERROR("ADLA: run_bound_to: bindings are for subgraph %d, active is %d\n",
                       (int) dma_bound_for, (int) active_subgraph);
        return false;
    }
    // A subgraph select drops EVERY mapping, including the state pairs: never
    // call amlnn_run on a set that is only partly live.
    if (!ensure_bindings_ready()) return false;
    if (!dma_slots_addressable(*this, "run")) return false;

    int ret = a.amlnn_run(nn_ctx, nullptr);
    if (ret != AMLNN_SUCCESS) {
        GGML_LOG_ERROR("ADLA: amlnn_run (DMA) failed (ret=%d)\n", ret);
        return false;
    }
    for (uint32_t i = 0; i < n_output && i < dst.size(); i++) {
        const adla_out_dst & d = dst[i];
        if (!d.data) continue;
        uint32_t n_elems = output_attrs[i].n_elems;
        uint32_t n = d.n_elems ? std::min(d.n_elems, n_elems) : n_elems;
        if (!dma_output_to_dst((const uint8_t *) dma_out_slot_ptr(i), n,
                               output_attrs[i].type, output_attrs[i].zp,
                               output_attrs[i].scale, d.data, d.type)) return false;
    }
    return true;
}

// Read outputs (already produced by a previous run) straight into dst WITHOUT
// running the model. Used to defer the k_normed/vcur readback of a fused
// layer to the phase-1 event; the session must stay bound (held) so the DMA
// buffers still hold the results.
bool adla_runtime_session::read_outputs_to(const std::vector<adla_out_dst> & dst) {
    if (!ensure_ctx()) return false;
    if (!dma_allocated || !dma_bound || !dma_fits_current()) {
        GGML_LOG_ERROR("ADLA: read_outputs_to: DMA not bound/fitting\n");
        return false;
    }
    for (uint32_t i = 0; i < n_output && i < dst.size(); i++) {
        const adla_out_dst & d = dst[i];
        if (!d.data) continue;
        uint32_t n_elems = output_attrs[i].n_elems;
        uint32_t n = d.n_elems ? std::min(d.n_elems, n_elems) : n_elems;
        if (!dma_output_to_dst((const uint8_t *) dma_out_slot_ptr(i), n,
                               output_attrs[i].type, output_attrs[i].zp,
                               output_attrs[i].scale, d.data, d.type)) return false;
    }
    return true;
}

// Explicitly non-DMA fallback (SDK without DMA symbols):
// amlnn_inputs_set/outputs_get with per-index sizes and direct-dst writes.
// Temporary staging pads (compiled batch > actual) belong to the caller here.
bool adla_runtime_session::run_fallback_to(const std::vector<const void *> & data,
                                           const std::vector<uint32_t> &    sizes,
                                           const std::vector<adla_out_dst> & dst) {
    if (!ensure_ctx()) {
        GGML_LOG_ERROR("ADLA: run_fallback_to: no ctx\n");
        return false;
    }
    nnsdk2_api & a = api();
    if (!a.handle) return false;
    if (data.size() < n_input || sizes.size() < n_input) {
        GGML_LOG_ERROR("ADLA: run_fallback_to: expected %u inputs, got %zu\n",
                       n_input, data.size());
        return false;
    }

    // Mixing transports is not safe: inputs_set() only covers the inputs it is
    // given, so state pairs and any other bound slot keep their driver mapping.
    // If that mapping is stale or absent the NPU reads address 0, which shows up
    // as a DMC secure read error and a watchdog reset. Refuse instead.
    if (dma_bound || dma_bound_for >= 0 || dma_allocated || !dma_pairs.empty()) {
        GGML_LOG_ERROR("ADLA: run_fallback_to refused: session has DMA state "
                       "(bound=%d bound_for=%d allocated=%d pairs=%zu)\n",
                       (int) dma_bound, (int) dma_bound_for, (int) dma_allocated,
                       dma_pairs.size());
        return false;
    }

    // 2-byte float boundaries are DMA-only (see open()); never guess a transport here.
    for (uint32_t i = 0; i < n_input; i++) {
        if (adla_type_is_half(input_attrs[i].type)) {
            GGML_LOG_ERROR("ADLA: run_fallback_to: refusing fp16 input[%u] (%s) - the non-DMA "
                           "amlnn_inputs_set path is not supported for fp16 boundaries; this block "
                           "must run over DMA or on the CPU\n", i, input_attrs[i].name);
            return false;
        }
    }
    for (uint32_t i = 0; i < n_output; i++) {
        if (adla_type_is_half(output_attrs[i].type)) {
            GGML_LOG_ERROR("ADLA: run_fallback_to: refusing fp16 output[%u] (%s) - the non-DMA "
                           "amlnn_outputs_get path is not supported for fp16 boundaries\n",
                           i, output_attrs[i].name);
            return false;
        }
    }

    std::vector<amlnn_input> ins(n_input);
    for (uint32_t i = 0; i < n_input; i++) {
        memset(&ins[i], 0, sizeof(amlnn_input));
        ins[i].index = i;
        ins[i].buf   = const_cast<void *>(data[i]);
        ins[i].size  = sizes[i] ? sizes[i] : input_attrs[i].size;
    }
    if (a.amlnn_inputs_set(nn_ctx, n_input, ins.data()) != AMLNN_SUCCESS) {
        GGML_LOG_ERROR("ADLA: run_fallback_to: amlnn_inputs_set failed\n");
        return false;
    }
    if (a.amlnn_run(nn_ctx, nullptr) != AMLNN_SUCCESS) {
        GGML_LOG_ERROR("ADLA: run_fallback_to: amlnn_run failed\n");
        return false;
    }
    std::vector<amlnn_output> outs(n_output);
    for (uint32_t i = 0; i < n_output; i++) {
        memset(&outs[i], 0, sizeof(amlnn_output));
        outs[i].is_float = 1;
        outs[i].index    = i;
        outs[i].buf      = nullptr;
    }
    if (a.amlnn_outputs_get(nn_ctx, n_output, outs.data()) != AMLNN_SUCCESS) {
        GGML_LOG_ERROR("ADLA: run_fallback_to: amlnn_outputs_get failed\n");
        return false;
    }
    // The driver returns f32 buffers; convert straight into the destinations.
    for (uint32_t i = 0; i < n_output && i < dst.size(); i++) {
        const adla_out_dst & d = dst[i];
        if (!d.data || !outs[i].buf || outs[i].size == 0) continue;
        uint32_t n_floats = outs[i].size / sizeof(float);
        uint32_t n = d.n_elems ? std::min(d.n_elems, n_floats) : n_floats;
        if (!dma_output_to_dst((const uint8_t *) outs[i].buf, n,
                               AMLNN_TENSOR_FLOAT32, 0, 1.0f, d.data, d.type)) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Qwen3-VL mmproj vision tower
//
// The tower is a compiled artifact with a single-shot, static I/O: the caller
// hands over one image's patch embedding and gets one embedding back. Its
// context is private to this file (nothing else binds those buffers), so the I/O
// memory comes from amlnn_alloc_dma_mem and is released with
// unbind -> free before the context is destroyed.
//
// One artifact holds every patch bucket as a subgraph (built by
// models/qwen3vl_mmproj.cpp); the caller passes the real patch grid
// and this code pads it up to the chosen bucket and covers the padding with the
// additive mask row.
// ---------------------------------------------------------------------------

namespace {

struct vision_model {
    void * nn_ctx = nullptr;
    std::string path;
    uint32_t n_in = 0, n_out = 0;
    uint32_t subgraphs = 0;
    amlnn_tensor_attr in_attr[4];
    amlnn_tensor_attr out_attr;
    // I/O memory, index-aligned with the attrs above.
    amlnn_dma_memory in_mem[4];
    amlnn_dma_config in_cfg[4];
    amlnn_dma_memory out_mem;
    amlnn_dma_config out_cfg;
    bool bound = false;
    int  active_subgraph = -1;
    // Row count of every subgraph, read from the artifact once at open. The
    // bucket ladder is then a build-time detail: the runtime picks by coverage.
    std::vector<int> sub_rows;
};

std::mutex g_vision_mtx;
std::map<std::string, std::unique_ptr<vision_model>> g_vision_models;

// The mmproj the tower is being used for, pushed in by mtmd (clip_init). It gives
// the artifact an exact name, so a directory holding several models cannot hand
// this model somebody else's tower. Without it the old prefix-agnostic glob is
// the only option.
static std::mutex  g_vision_path_mtx;
static std::string g_vision_model_path;
static std::string g_vision_identity;

extern "C" void ggml_adla_vision_set_model_path(const char * path) {
    std::lock_guard<std::mutex> lk(g_vision_path_mtx);
    g_vision_model_path = path ? path : "";
    g_vision_identity.clear();
}

// "<general.name>_<quant>" of the mmproj, computed once (metadata only).
static std::string vision_identity() {
    std::lock_guard<std::mutex> lk(g_vision_path_mtx);
    if (g_vision_identity.empty() && !g_vision_model_path.empty()) {
        g_vision_identity = adla_gguf_identity(g_vision_model_path.c_str());
    }
    return g_vision_identity;
}

static bool file_exists(const std::string & path) {
    if (FILE * f = fopen(path.c_str(), "rb")) { fclose(f); return true; }
    return false;
}

// <GGML_ADLA_OUTPUT_DIR>/*_vtower.adla: the multi-bucket artifact, preferred.
std::string vision_chain_path() {
    const char * dir = getenv("GGML_ADLA_OUTPUT_DIR");
    if (!dir || !dir[0]) return std::string();
    std::string base(dir);
    if (base.back() != '/') base.push_back('/');

    const std::string id = vision_identity();
    if (!id.empty()) {
        const std::string exact = base + id + "_vtower.adla";
        return file_exists(exact) ? exact : std::string();
    }

    std::string pattern = base + "*_vtower.adla";
    glob_t g;
    memset(&g, 0, sizeof g);
    std::string found;
    if (glob(pattern.c_str(), 0, nullptr, &g) == 0 && g.gl_pathc > 0) {
        std::vector<std::string> hits;
        for (size_t i = 0; i < g.gl_pathc; i++) hits.push_back(g.gl_pathv[i]);
        std::sort(hits.begin(), hits.end());
        found = hits.front();
    }
    globfree(&g);
    return found;
}

// <dir>/<identity>_vtower<n_pos>.adla when the mmproj identity is known (exact,
// model-derived name), else the prefix-agnostic <dir>/*_vtower<n_pos>.adla glob,
// then the old <dir>/<n_pos>/p<n_pos>.adla layout in both cases.
std::string vision_bucket_path(int n_pos) {
    const char * dir = getenv("GGML_ADLA_OUTPUT_DIR");
    if (!dir || !dir[0]) return std::string();
    std::string base(dir);
    if (base.back() != '/') base.push_back('/');

    const std::string id = vision_identity();
    if (!id.empty()) {
        const std::string exact = base + id + "_vtower" + std::to_string(n_pos) + ".adla";
        if (file_exists(exact)) return exact;
    } else {
        std::string pattern = base + "*_vtower" + std::to_string(n_pos) + ".adla";
        glob_t g;
        memset(&g, 0, sizeof g);
        if (glob(pattern.c_str(), 0, nullptr, &g) == 0 && g.gl_pathc > 0) {
            std::vector<std::string> hits;
            for (size_t i = 0; i < g.gl_pathc; i++) hits.push_back(g.gl_pathv[i]);
            std::sort(hits.begin(), hits.end());
            const std::string found = hits.front();
            globfree(&g);
            return found;
        }
        globfree(&g);
    }
    const std::string legacy = base + std::to_string(n_pos) + "/p" + std::to_string(n_pos) + ".adla";
    if (file_exists(legacy)) return legacy;
    return std::string();
}

bool vision_disabled() {
    const char * e = getenv("GGML_ADLA_VTOWER");
    return e && e[0] == '0';
}

// ---------------------------------------------------------------------------
// I/O memory of a tower context.
//
// The tower owns its context and only ever feeds it from this process, so its
// I/O buffers are plain driver memory from amlnn_alloc_dma_mem: no dma-buf, no
// pool (nothing to share across contexts). Sizes and dtypes come from the attrs
// of the selected subgraph, never from the compiler-side declaration.
// ---------------------------------------------------------------------------

// free one slot's memory; the binding must already be dropped
static void vision_slot_free(vision_model & m, amlnn_dma_memory & mem, amlnn_dma_config & cfg) {
    nnsdk2_api & a = api();
    if (mem.viraddr && a.amlnn_free_dma_mem) a.amlnn_free_dma_mem(m.nn_ctx, &mem, &cfg);
    memset(&mem, 0, sizeof(mem));
}

// Drop every binding and keep the allocations.
static void vision_io_unbind(vision_model & m) {
    nnsdk2_api & a = api();
    if (m.nn_ctx && m.bound && a.amlnn_unbind_dma_mem) a.amlnn_unbind_dma_mem(m.nn_ctx, -1);
    m.bound = false;
}

// Free the allocations, bound or not. Callers unbind first (vision_release and
// the resize retry in vision_bind_io do).
static void vision_io_free(vision_model & m) {
    for (uint32_t i = 0; i < m.n_in; i++) vision_slot_free(m, m.in_mem[i], m.in_cfg[i]);
    vision_slot_free(m, m.out_mem, m.out_cfg);
}

static void vision_slot_cfg(amlnn_dma_config & cfg, bool input) {
    memset(&cfg, 0, sizeof(cfg));
    cfg.cacheable   = 1;
    cfg.access_mode = AMLNN_EXT_MEM_ACCESS_READ_WRITE;
    cfg.buffer_type = AMLNN_EXT_BUFFER_VIRTUAL_ADDR;
    cfg.io_type     = input ? AMLNN_EXT_IO_INPUT : AMLNN_EXT_IO_OUTPUT;
}

// The driver programs the stride-padded extent, so that is what the buffer has
// to cover (same rule as dma_slots_addressable).
static int64_t vision_slot_need(const amlnn_tensor_attr & at) {
    const int64_t sz = (int64_t) at.size;
    const int64_t st = (int64_t) at.size_with_stride;
    return st > sz ? st : sz;
}

// Allocate the slot at the attr extent, i.e. drop what was there.
static bool vision_slot_alloc(vision_model & m, amlnn_dma_memory & mem, amlnn_dma_config & cfg,
                              const amlnn_tensor_attr & at, bool input) {
    nnsdk2_api & a = api();
    vision_slot_free(m, mem, cfg);
    mem.index = at.index;
    mem.fd    = -1;
    mem.size  = vision_slot_need(at);
    vision_slot_cfg(cfg, input);
    if (a.amlnn_alloc_dma_mem(m.nn_ctx, &mem, &cfg) != AMLNN_SUCCESS) {
        GGML_LOG_ERROR("ADLA-vision: alloc %s[%u] (%lld B) failed\n",
                       input ? "in" : "out", at.index, (long long) mem.size);
        memset(&mem, 0, sizeof(mem));
        return false;
    }
    return true;
}

// Keep the existing buffer when it already covers the slot; allocate only what
// the new subgraph made bigger. A subgraph switch then costs a bind, not a
// free/alloc cycle.
static bool vision_slot_reserve(vision_model & m, amlnn_dma_memory & mem, amlnn_dma_config & cfg,
                                const amlnn_tensor_attr & at, bool input) {
    if (mem.viraddr && mem.size >= vision_slot_need(at)) {
        mem.index       = at.index;
        cfg.io_type     = input ? AMLNN_EXT_IO_INPUT : AMLNN_EXT_IO_OUTPUT;
        return true;
    }
    return vision_slot_alloc(m, mem, cfg, at, input);
}

// Query the attrs of the selected subgraph, then reserve + bind every slot.
// The driver drops all bindings on a select, so this runs after it; a slot that
// kept its buffer is bound again as-is.
static bool vision_bind_io(vision_model & m) {
    nnsdk2_api & a = api();
    if (!m.nn_ctx) return false;

    auto reserve_all = [&](bool exact) {
        for (uint32_t i = 0; i < m.n_in; i++) {
            const bool ok = exact
                ? vision_slot_alloc(m, m.in_mem[i], m.in_cfg[i], m.in_attr[i], true)
                : vision_slot_reserve(m, m.in_mem[i], m.in_cfg[i], m.in_attr[i], true);
            if (!ok) return false;
        }
        return exact
            ? vision_slot_alloc(m, m.out_mem, m.out_cfg, m.out_attr, false)
            : vision_slot_reserve(m, m.out_mem, m.out_cfg, m.out_attr, false);
    };
    auto bind_all = [&]() {
        for (uint32_t i = 0; i < m.n_in; i++) {
            m.in_mem[i].index = m.in_attr[i].index;
            m.in_cfg[i].io_type = AMLNN_EXT_IO_INPUT;
            if (a.amlnn_bind_dma_mem(m.nn_ctx, &m.in_mem[i], &m.in_cfg[i]) != AMLNN_SUCCESS) {
                GGML_LOG_ERROR("ADLA-vision: bind in[%u] failed\n", i);
                return false;
            }
        }
        m.out_mem.index = m.out_attr.index;
        m.out_cfg.io_type = AMLNN_EXT_IO_OUTPUT;
        if (a.amlnn_bind_dma_mem(m.nn_ctx, &m.out_mem, &m.out_cfg) != AMLNN_SUCCESS) {
            GGML_LOG_ERROR("ADLA-vision: bind out failed\n");
            return false;
        }
        return true;
    };

    if (reserve_all(false) && bind_all()) { m.bound = true; return true; }

    // A driver that wants the buffer as big as the tensor rejects a kept, larger
    // allocation: rebuild every slot at the exact size and try once more.
    vision_io_unbind(m);
    vision_io_free(m);
    if (!reserve_all(true) || !bind_all()) {
        vision_io_unbind(m);
        return false;
    }
    m.bound = true;
    return true;
}

void vision_release(vision_model & m) {
    nnsdk2_api & a = api();
    if (!m.nn_ctx) return;
    // unbind -> free -> destroy: the driver must not outlive the buffers, and
    // the context must be destroyed after them
    vision_io_unbind(m);
    vision_io_free(m);
    if (a.amlnn_destroy) a.amlnn_destroy(m.nn_ctx);
    m.nn_ctx = nullptr;
    m.active_subgraph = -1;
}

// Teardown: unbind, free the driver buffers, destroy the contexts. Registered
// with atexit at first use so it runs BEFORE the SDK's own exit handlers (atexit
// runs last-registered-first); destroying a context after those corrupts the heap.
void vision_shutdown() {
    std::lock_guard<std::mutex> lk(g_vision_mtx);
    for (auto & kv : g_vision_models) vision_release(*kv.second);
    g_vision_models.clear();
}

// Drop the tower contexts of the process. The mmproj was freed, so the artifact
// no longer has an owner: unbind, free the driver memory, destroy the context.
// Without this the buffers and the mapped artifact would live until exit.
extern "C" void ggml_adla_vision_unload(void) {
    std::lock_guard<std::mutex> lk(g_vision_mtx);
    for (auto & kv : g_vision_models) vision_release(*kv.second);
    g_vision_models.clear();
}

// Attr queries describe the CURRENTLY selected subgraph, so they are re-run
// after every selection.
bool vision_query_io(vision_model & m, const char * path) {
    nnsdk2_api & a = api();
    if (!m.nn_ctx) return false;
    amlnn_input_output_num io;
    memset(&io, 0, sizeof io);
    if (a.amlnn_query(m.nn_ctx, AMLNN_QUERY_IN_OUT_NUM, &io, sizeof(io)) != AMLNN_SUCCESS ||
        io.n_input == 0 || io.n_output != 1 || io.n_input > 4) {
        GGML_LOG_ERROR("ADLA-vision: %s has %u inputs / %u outputs (expected 3 / 1)\n",
                       path, io.n_input, io.n_output);
        return false;
    }
    m.n_in  = io.n_input;
    m.n_out = io.n_output;
    for (uint32_t i = 0; i < m.n_in; i++) {
        memset(&m.in_attr[i], 0, sizeof(m.in_attr[i]));
        m.in_attr[i].index = i;
        if (a.amlnn_query(m.nn_ctx, AMLNN_QUERY_INPUT_ATTR, &m.in_attr[i], sizeof(m.in_attr[i])) != AMLNN_SUCCESS) {
            GGML_LOG_ERROR("ADLA-vision: input %u attr query failed\n", i);
            return false;
        }
    }
    memset(&m.out_attr, 0, sizeof(m.out_attr));
    memset(&m.out_attr, 0, sizeof(m.out_attr));
    m.out_attr.index = 0;
    if (a.amlnn_query(m.nn_ctx, AMLNN_QUERY_OUTPUT_ATTR, &m.out_attr, sizeof(m.out_attr)) != AMLNN_SUCCESS) {
        GGML_LOG_ERROR("ADLA-vision: output attr query failed\n");
        return false;
    }
    return true;
}

// Read the row count of every subgraph out of the artifact. The Qwen tower takes
// x [rows, K] plus a [1, rows] mask (a POSIO build takes pos [rows, 4] instead),
// so the smallest non-x input gives rows directly: rows floats, or 4*rows ints.
// One pass, at open time; the encode then only compares n_pos with this table.
// Rows per subgraph, read from a THROWAWAY context. Switching subgraphs in the
// live context corrupts the heap on the board once the text model's context is
// resident ("double free or corruption"), while the same sequence in a fresh
// context is safe; the live context then only ever selects the subgraph it runs.
// amlnn_init() takes the model path. Handing it a symlink makes the driver load
// only the first subgraph (measured on the board: 178 ms and 1 subgraph through
// adla_output/*.adla -> /root/chain.adla, against 935 ms and 2 subgraphs for the
// real path), and any later select of the missing subgraph is out of range.
static std::string real_artifact_path(const std::string & path) {
    char * rp = realpath(path.c_str(), nullptr);
    if (!rp) return path;
    std::string out(rp);
    free(rp);
    return out;
}

static std::map<std::string, std::vector<int>> g_vision_rows_cache;

static std::vector<int> vision_probe_rows(const std::string & path_in) {
    const std::string path = real_artifact_path(path_in);
    {
        std::lock_guard<std::mutex> lk(g_vision_path_mtx);
        auto it = g_vision_rows_cache.find(path);
        if (it != g_vision_rows_cache.end()) return it->second;
    }
    std::vector<int> rows;
    nnsdk2_api & a = api();
    void * ctx = nullptr;
    const int irc = try_amlnn_init(&ctx, path.c_str());
    if (irc != AMLNN_SUCCESS || !ctx) {
        GGML_LOG_WARN("ADLA-vision: probe init failed for %s (ret=%d)\n", path.c_str(), irc);
        return rows;
    }
    {
        amlnn_subgraph_num sg;
        memset(&sg, 0, sizeof sg);
        const int qrc = a.amlnn_query(ctx, AMLNN_QUERY_SUBGRAPH_NUM, &sg, sizeof(sg));
        // n_subgraph == 1 is the normal single-bucket deployment: probe it too
        if (qrc == AMLNN_SUCCESS) {
            const uint32_t nb = sg.n_subgraph ? sg.n_subgraph : 1;
            for (uint32_t b = 0; b < nb; b++) {
                if (a.amlnn_select_subgraph(ctx, b) != AMLNN_SUCCESS) {
                    GGML_LOG_WARN("ADLA-vision: probe select %u failed for %s\n", b, path.c_str());
                    rows.clear();
                    break;
                }
                amlnn_input_output_num io;
                memset(&io, 0, sizeof io);
                if (a.amlnn_query(ctx, AMLNN_QUERY_IN_OUT_NUM, &io, sizeof(io)) != AMLNN_SUCCESS ||
                    io.n_input == 0 || io.n_input > 4) { rows.clear(); break; }
                uint64_t xmax = 0, smin = UINT64_MAX;
                int ix = -1;
                for (uint32_t i = 0; i < io.n_input; i++) {
                    amlnn_tensor_attr at;
                    memset(&at, 0, sizeof at);
                    at.index = i;
                    if (a.amlnn_query(ctx, AMLNN_QUERY_INPUT_ATTR, &at, sizeof(at)) != AMLNN_SUCCESS) { rows.clear(); break; }
                    const uint64_t sz = (uint64_t) at.size;
                    if (sz > xmax) { xmax = sz; ix = (int) i; }
                }
                for (uint32_t i = 0; i < io.n_input && ix >= 0; i++) {
                    if ((int) i == ix) continue;
                    amlnn_tensor_attr at;
                    memset(&at, 0, sizeof at);
                    at.index = i;
                    if (a.amlnn_query(ctx, AMLNN_QUERY_INPUT_ATTR, &at, sizeof(at)) == AMLNN_SUCCESS &&
                        (uint64_t) at.size < smin) smin = (uint64_t) at.size;
                }
                int r = 0;
                if (smin != UINT64_MAX) {
                    const int cand[2] = { (int) (smin / 4), (int) (smin / 16) };
                    for (int c : cand) {
                        const int side = (int) llround(sqrt((double) c));
                        if (c > 0 && side > 0 && side * side == c) { r = c; break; }
                    }
                }
                rows.push_back(r);
            }
        }
        if (a.amlnn_destroy) a.amlnn_destroy(ctx);
    }
    {
        std::lock_guard<std::mutex> lk(g_vision_path_mtx);
        g_vision_rows_cache[path] = rows;
    }
    return rows;
}

// Rows per subgraph of a MiniCPM-V 4.7 tower artifact. The graph takes
// x [rows, K] plus mask [1, rows] (and mask2 [1, rows/4] for the merged form),
// so the input with the second largest element count is mask0 and its element
// count IS the row count. Same throwaway-context rule as vision_probe_rows.
static std::map<std::string, std::vector<int>> g_mcpm47_rows_cache;

static std::vector<int> vision_probe_rows_mcpm47(const std::string & path_in) {
    const std::string path = real_artifact_path(path_in);
    {
        std::lock_guard<std::mutex> lk(g_vision_path_mtx);
        auto it = g_mcpm47_rows_cache.find(path);
        if (it != g_mcpm47_rows_cache.end()) return it->second;
    }
    std::vector<int> rows;
    nnsdk2_api & a = api();
    void * ctx = nullptr;
    if (try_amlnn_init(&ctx, path.c_str()) != AMLNN_SUCCESS || !ctx) {
        GGML_LOG_WARN("ADLA-vision: mcpm47 probe init failed for %s\n", path.c_str());
        return rows;
    }
    amlnn_subgraph_num sg;
    memset(&sg, 0, sizeof sg);
    if (a.amlnn_query(ctx, AMLNN_QUERY_SUBGRAPH_NUM, &sg, sizeof(sg)) == AMLNN_SUCCESS) {
        const uint32_t nb = sg.n_subgraph ? sg.n_subgraph : 1;
        for (uint32_t b = 0; b < nb; b++) {
            if (a.amlnn_select_subgraph(ctx, b) != AMLNN_SUCCESS) { rows.clear(); break; }
            amlnn_input_output_num io;
            memset(&io, 0, sizeof io);
            if (a.amlnn_query(ctx, AMLNN_QUERY_IN_OUT_NUM, &io, sizeof(io)) != AMLNN_SUCCESS ||
                io.n_input < 2 || io.n_input > 4) { rows.clear(); break; }
            uint64_t largest = 0, second = 0;
            int nelem_unit[4] = { 0, 0, 0, 0 };
            for (uint32_t i = 0; i < io.n_input; i++) {
                amlnn_tensor_attr at;
                memset(&at, 0, sizeof at);
                at.index = i;
                if (a.amlnn_query(ctx, AMLNN_QUERY_INPUT_ATTR, &at, sizeof(at)) != AMLNN_SUCCESS) {
                    rows.clear();
                    break;
                }
                const uint64_t e = (uint64_t) at.n_elems ? (uint64_t) at.n_elems
                                                        : (uint64_t) at.size / (at.type == AMLNN_TENSOR_FLOAT16 ? 2 : 4);
                nelem_unit[i] = (int) e;
            }
            for (uint32_t i = 0; i < io.n_input; i++) {
                const uint64_t e = (uint64_t) nelem_unit[i];
                if (e > largest) { second = largest; largest = e; }
                else if (e > second) { second = e; }
            }
            rows.push_back((int) second);
        }
    }
    if (a.amlnn_destroy) a.amlnn_destroy(ctx);
    {
        std::lock_guard<std::mutex> lk(g_vision_path_mtx);
        g_mcpm47_rows_cache[path] = rows;
    }
    return rows;
}

vision_model * vision_open(const std::string & path_in) {
    const std::string path = real_artifact_path(path_in);
    std::lock_guard<std::mutex> lk(g_vision_mtx);
    auto it = g_vision_models.find(path);
    if (it != g_vision_models.end()) return it->second.get();

    nnsdk2_api & a = api();
    auto m = std::make_unique<vision_model>();
    m->path = path;
    if (try_amlnn_init(&m->nn_ctx, path.c_str()) != AMLNN_SUCCESS) {
        GGML_LOG_ERROR("ADLA-vision: init failed for %s\n", path.c_str());
        return nullptr;
    }
    // The tower's blocks encode m-rope as CexMRoPE, so this context needs the
    // custom op registered. The text path gates each op on the mode that emits
    // it (adla_mrope_enabled() keys off GGML_ADLA_VTOWER), which would leave the
    // tower's positions on the graph fallback; a private context can simply take
    // the whole set.
    if (a.amlnn_register_custom_ops) {
        uint32_t n_ops = 0;
        amlnn_custom_op * ops = adla_customop_ops(&n_ops);
        for (uint32_t i = 0; i < n_ops; i++) {
            const int ret = a.amlnn_register_custom_ops(m->nn_ctx, &ops[i], 1);
            if (ret < 0) {
                GGML_LOG_WARN("ADLA-vision: custom op '%s' not registered (ret=%d)\n",
                              ops[i].custom_name, ret);
            }
        }
    }

    if (!vision_query_io(*m, path.c_str())) {
        vision_release(*m);
        return nullptr;
    }
    amlnn_subgraph_num sg;
    memset(&sg, 0, sizeof sg);
    if (a.amlnn_query(m->nn_ctx, AMLNN_QUERY_SUBGRAPH_NUM, &sg, sizeof(sg)) == AMLNN_SUCCESS) {
        m->subgraphs = sg.n_subgraph;
    }
    vision_model * raw = m.get();
    static std::once_flag once;
    std::call_once(once, []() { std::atexit(vision_shutdown); });
    g_vision_models.emplace(path, std::move(m));
    return raw;
}

}  // namespace

// A square bucket of `rows` patches has side sqrt(rows). The image patch grid
// must fit inside that square in both dimensions; a 416x800 image (26x50
// patches) is not covered by a 48x48 (2304) bucket even though 26*50 < 2304.
// Qwen3-VL spatial merge is 2x2, so the patch grid must also have even sides.
static bool vision_rows_fit(int rows, int gw, int gh) {
    if (rows <= 0 || rows > ADLA_VT_MAX_PATCHES) return false;
    if (gw <= 0 || gh <= 0 || gw > ADLA_VT_MAX_SIDE || gh > ADLA_VT_MAX_SIDE) return false;
    if ((gw & 1) || (gh & 1)) return false;
    const int side = (int) llround(sqrt((double) rows));
    if (side * side != rows) return false;
    return side >= gw && side >= gh;
}

// Smallest subgraph row count that covers the image grid, or -1. The table
// comes from the artifact, so any bucket subset (or a single-bucket chain) works.
static int vision_pick_rows(const vision_model & m, int n_pos, int gw, int gh) {
    int best = -1;
    for (int rows : m.sub_rows) {
        if (rows >= n_pos && vision_rows_fit(rows, gw, gh) && (best < 0 || rows < best)) {
            best = rows;
        }
    }
    return best;
}

static int vision_pick_subgraph(const vision_model & m, int n_pos, int gw, int gh) {
    int pick = -1;
    for (size_t b = 0; b < m.sub_rows.size(); b++) {
        const int rows = m.sub_rows[b];
        if (rows >= n_pos && vision_rows_fit(rows, gw, gh) &&
            (pick < 0 || rows < m.sub_rows[pick])) {
            pick = (int) b;
        }
    }
    return pick;
}

extern "C" int ggml_adla_vision_available(int n_pos, int gw, int gh) {
    if (!adla_runtime_available() || vision_disabled() || n_pos <= 0 || gw <= 0 || gh <= 0) {
        return 0;
    }
    // Hard cap: the tower's largest subgraph is 1024x1024 (64x64 patches).
    if (gw > ADLA_VT_MAX_SIDE || gh > ADLA_VT_MAX_SIDE) return 0;
    const std::string chain = vision_chain_path();
    if (!chain.empty()) {
        const std::vector<int> rows = vision_probe_rows(chain);
        for (int r : rows) {
            if (r >= n_pos && vision_rows_fit(r, gw, gh)) return 1;
        }
        return 0;
    }
    const std::string path = vision_bucket_path(n_pos);
    if (path.empty()) return 0;
    return (n_pos == gw * gh && vision_rows_fit(n_pos, gw, gh)) ? 1 : 0;
}

extern "C" const char * ggml_adla_vision_artifact(int n_pos) {
    static std::string cached;
    static int cached_pos = -1;
    if (cached_pos != n_pos) {
        cached = vision_chain_path();
        if (cached.empty()) cached = vision_bucket_path(n_pos);
        cached_pos = n_pos;
    }
    return cached.c_str();
}

// Switch the context to `idx` (-1 = leave the driver on its default subgraph).
// INVARIANT: unbind -> select -> bind. A subgraph carries its own bindings, so a
// bind issued before the select attaches to the old subgraph, and the driver
// drops every binding on the select. The allocations survive it: see
// vision_bind_io, which only resizes the slots the new subgraph made bigger.
static bool vision_select(vision_model & m, const char * path, int idx) {
    nnsdk2_api & a = api();
    if (!m.nn_ctx) return false;
    if (idx >= 0 && idx == m.active_subgraph) return true;
    vision_io_unbind(m);
    if (idx >= 0) {
        if (!a.amlnn_select_subgraph) {
            GGML_LOG_ERROR("ADLA-vision: libnnsdk has no amlnn_select_subgraph\n");
            return false;
        }
        if (a.amlnn_select_subgraph(m.nn_ctx, (uint32_t) idx) != AMLNN_SUCCESS) {
            GGML_LOG_ERROR("ADLA-vision: select subgraph %d failed for %s\n", idx, path);
            return false;
        }
    }
    m.active_subgraph = idx;
    // attrs describe the selected subgraph, so re-read them after the switch
    return vision_query_io(m, path);
}

// optional additive attention mask for the next encode call (padded token rows), [1, n_pos]
static const float * g_vision_mask = nullptr;
static int           g_vision_mask_n = 0;

extern "C" void ggml_adla_vision_set_mask(const float * mask, int n) {
    g_vision_mask   = mask;
    g_vision_mask_n = n;
}

extern "C" int ggml_adla_vision_encode(const float * inp, const int32_t * pos, int n_pos,
                                       int gw, int gh, float * out) {
    if (!inp || !pos || !out || n_pos <= 0) return -1;
    if (!adla_runtime_available()) return -1;
    // tower hidden comes from the artifact: x is [n_pos, K], so K = in_bytes/(n_pos*4)
    // Word width of the tower output: [main | ds0..2] concatenated, so it is 4x the
    // projector width for a deepstack model and 1x otherwise. Take it from the
    // artifact instead of assuming Qwen3-VL-2B (2048 * 4).
    int EMB = 0;
    if (gw <= 0 || gh <= 0) { gw = n_pos; gh = 1; }

    std::string chain = vision_chain_path();
    bool chained = !chain.empty();
    std::vector<int> sub_rows;
    if (chained) {
        // The probe opens its own throwaway context, so it has to run BEFORE the
        // live one: two tower contexts resident at once is what made the probe
        // fail (and then the ladder guess picked the wrong subgraph).
        sub_rows = vision_probe_rows(chain);
        if (sub_rows.empty()) {
            GGML_LOG_WARN("ADLA-vision: cannot read the subgraph sizes of %s\n", chain.c_str());
        }
        vision_model * mc = vision_open(chain);
        if (!mc) return -1;
        if (mc->sub_rows.empty()) mc->sub_rows = sub_rows;
        if (!sub_rows.empty()) {
            int pick = -1;
            for (size_t b = 0; b < sub_rows.size(); b++) {
                if (sub_rows[b] >= n_pos && vision_rows_fit(sub_rows[b], gw, gh) &&
                    (pick < 0 || sub_rows[b] < sub_rows[pick])) {
                    pick = (int) b;
                }
            }
            if (pick < 0) {
                GGML_LOG_ERROR("ADLA-vision: image grid %dx%d (n_pos=%d) fits no chain bucket\n",
                               gw, gh, n_pos);
                return -1;
            }
        } else {
            // sizes unknown: do not guess a subgraph, that ran the wrong bucket
            GGML_LOG_ERROR("ADLA-vision: subgraph layout unknown for %s, refusing to guess\n",
                           chain.c_str());
            return -1;
        }
    }
    const std::string path = chained ? chain : vision_bucket_path(n_pos);
    if (path.empty()) {
        GGML_LOG_ERROR("ADLA-vision: no tower artifact for n_pos=%d in %s\n", n_pos,
                       getenv("GGML_ADLA_OUTPUT_DIR") ? getenv("GGML_ADLA_OUTPUT_DIR") : "(unset)");
        return -1;
    }
    vision_model * m = vision_open(path);
    if (!m) return -1;

    int bucket_idx = -1, rows = n_pos, mb_side = gw / 2;
    int K = 1024;
    int mb_w = gw / 2, mb_h = gh / 2;
    if (!chained) {
        if (n_pos != gw * gh || !vision_rows_fit(n_pos, gw, gh)) {
            GGML_LOG_ERROR("ADLA-vision: image grid %dx%d n_pos=%d does not fit single bucket\n",
                           gw, gh, n_pos);
            return -1;
        }
        mb_side = (int) llround(sqrt((double) n_pos)) / 2;
    }
    if (chained) {
        // Rows come from the artifact, so the runtime does not depend on which
        // buckets the build emitted.
        const int pick = m->sub_rows.empty() ? -1 : vision_pick_subgraph(*m, n_pos, gw, gh);
        if (!m->sub_rows.empty() && pick < 0) {
            GGML_LOG_ERROR("ADLA-vision: no subgraph fits grid %dx%d n_pos=%d (rows:", gw, gh,
                           n_pos);
            for (int r : m->sub_rows) GGML_LOG_ERROR(" %d", r);
            GGML_LOG_ERROR(")\n");
            return -1;
        }
        if (pick >= 0) {
            bucket_idx = pick;
            rows       = m->sub_rows[pick];
        } else {
            // artifact without the probe (single subgraph): fall back to the ladder
            bucket_idx = 0;
            const int side = adla_vt_bucket_side(n_pos);
            rows       = side * side;
        }
        const int side = (int) llround(sqrt((double) rows));
        mb_side = side / 2;
        if (mb_w <= 0 || mb_h <= 0 || mb_w > mb_side || mb_h > mb_side) {
            GGML_LOG_ERROR("ADLA-vision: grid %dx%d patches does not fit bucket side %d\n", gw, gh, side);
            return -1;
        }
    }

    nnsdk2_api & a = api();
    std::lock_guard<std::mutex> lk(g_vision_mtx);
    if (bucket_idx >= 0 && (uint32_t) bucket_idx >= (m->subgraphs ? m->subgraphs : 1)) {
        GGML_LOG_ERROR("ADLA-vision: subgraph %d requested but %s has %u\n",
                       bucket_idx, path.c_str(), m->subgraphs ? m->subgraphs : 1);
        return -1;
    }
    if (!vision_select(*m, path.c_str(), bucket_idx)) return -1;
    if (!m->bound && !vision_bind_io(*m)) return -1;

    if (chained) {
        // after the select/query, so the attr belongs to the subgraph that will run
        EMB = (int) ((uint64_t) m->out_attr.size / (uint64_t) (rows / 4) / sizeof(float));
        if (EMB <= 0) {
            GGML_LOG_ERROR("ADLA-vision: bad output size %llu for rows=%d\n",
                           (unsigned long long) m->out_attr.size, rows);
            return -1;
        }
    }
    // Map the inputs by size. The largest is x [rows, K]: K comes from it, so the
    // graph's own hidden width (768 / 1024) is used and not a model assumption.
    // Everything else is per row: pos is 4 ints per row, the additive mask 1 float.
    // Both use the BUCKET row count, not n_pos, so a padded run maps correctly.
    int i_x = -1, i_pos = -1, i_mask = -1;
    {
        uint64_t xmax = 0;
        for (uint32_t i = 0; i < m->n_in; i++) {
            const uint64_t bytes = (uint64_t) m->in_mem[i].size;
            if (bytes > xmax) { xmax = bytes; i_x = (int) i; }
        }
        if (i_x < 0 || xmax % ((uint64_t) rows * 4) != 0) {
            GGML_LOG_ERROR("ADLA-vision: x input size %llu is not rows=%d\n",
                           (unsigned long long) xmax, rows);
            return -1;
        }
        K = (int) (xmax / ((uint64_t) rows * 4));
        const uint64_t pos_bytes  = (uint64_t) rows * 4 * 4;
        const uint64_t mask_bytes = (uint64_t) rows * 4;
        for (uint32_t i = 0; i < m->n_in; i++) {
            if ((int) i == i_x) continue;
            const uint64_t bytes = (uint64_t) m->in_mem[i].size;
            if (bytes == pos_bytes)       i_pos = (int) i;
            else if (bytes == mask_bytes) i_mask = (int) i;
            else if (i_mask < 0)          i_mask = (int) i;   // unknown extra input
        }
    }
    if (i_x < 0) {   // mask and positions are optional: an exact-grid run has no mask,
                     // and a graph built without the rope does not take positions
        GGML_LOG_ERROR("ADLA-vision: cannot map inputs (x=%d pos=%d mask=%d)\n", i_x, i_pos, i_mask);
        return -1;
    }
    float * dx = (float *) m->in_mem[i_x].viraddr;
    float * dp = i_pos  >= 0 ? (float *) m->in_mem[i_pos].viraddr  : nullptr;
    float * dm = i_mask >= 0 ? (float *) m->in_mem[i_mask].viraddr : nullptr;
    // The tower's mask input is [M,M]. Fill the whole matrix: zeros for real tokens,
    // a float16-safe negative value for the padded rows and columns. -1e30/-1e9
    // overflow in f16 and turn the mask into inf/NaN, which silently disables it.
    int mask_sq = 0;
    if (i_mask >= 0) {
        const uint64_t mb_bytes = (uint64_t) m->in_mem[i_mask].size;
        auto is_sq = [](uint64_t v) {
            if (v == 0) return false;
            uint64_t r = (uint64_t) llround(sqrt((double) v));
            return r * r == v;
        };
        if (mb_bytes % 4 == 0 && is_sq(mb_bytes / 4)) mask_sq = (int) llround(sqrt((double) (mb_bytes / 4)));
    }
    if (dm) {
        // -65504 is the most negative finite fp16 value. Smaller values (e.g.
        // -1e9) become -inf/NaN after the f16 mask conversion and stop masking.
        const float mneg = -65504.0f;
        const size_t m_elems = (size_t) m->in_mem[i_mask].size / sizeof(float);
        if (m_elems == (size_t) rows) {
            // [1, rows] additive row mask: one value per key. Start fully masked and
            // let the packing below clear the real tokens, so the bucket padding (both
            // the unused blocks of a partial grid and the rows past it) is covered.
            std::fill(dm, dm + rows, mneg);
            if (g_vision_mask && g_vision_mask_n == (int) rows) {
                memcpy(dm, g_vision_mask, (size_t) rows * sizeof(float));
            }
        } else if (mask_sq > 0 && (size_t) mask_sq * mask_sq == m_elems) {
            // Full [rows, rows] mask: mark the cell-major real patch tokens
            // (top-left mb_w x mb_h cells), not a flat prefix of rows.
            std::fill(dm, dm + (size_t) mask_sq * mask_sq, mneg);
            for (int hb = 0; hb < mb_h; hb++) {
                for (int wb = 0; wb < mb_w; wb++) {
                    const size_t cell = (size_t) (hb * mb_side + wb) * 4;
                    for (int s = 0; s < 4; s++) {
                        for (int q = 0; q < 4; q++) {
                            dm[(cell + s) * mask_sq + (cell + q)] = 0.0f;
                        }
                    }
                }
            }
            if (g_vision_mask && g_vision_mask_n == mask_sq * mask_sq) {
                memcpy(dm, g_vision_mask, (size_t) mask_sq * mask_sq * sizeof(float));
            }
        } else {
            GGML_LOG_ERROR("ADLA-vision: mask input has %zu floats, expected %d or %d\n",
                           m_elems, rows, mask_sq > 0 ? mask_sq * mask_sq : 0);
            return -1;
        }
    }
    if (!dx || (i_pos >= 0 && !dp) || (i_mask >= 0 && !dm)) {
        GGML_LOG_ERROR("ADLA-vision: input memory not mapped\n");
        return -1;
    }

    std::fill(dx, dx + (size_t) rows * K, 0.0f);
    // (the mask matrix was filled above; do not overwrite it here)
    for (int hb = 0; hb < mb_h; hb++) {
        for (int wb = 0; wb < mb_w; wb++) {
            const size_t dstblk = (size_t) hb * mb_side + wb;
            const size_t srcblk = (size_t) hb * mb_w + wb;
            for (int sub = 0; sub < 4; sub++) {
                const size_t dst = dstblk * 4 + sub;
                const size_t src = srcblk * 4 + sub;
                memcpy(&dx[dst * K], inp + src * K, (size_t) K * sizeof(float));
                // plane-major, the layout CexMRoPE reads (pos_p * rows + t)
                if (dp) for (int k = 0; k < 4; k++) dp[(size_t) k * rows + dst] = (float) pos[(size_t) src * 4 + k];
                if (dm) dm[dst] = 0.0f;
            }
        }
    }
    const int32_t * poslast = pos + (size_t) (n_pos - 1) * 4;
    for (int i = 0; i < rows && dm; i++) {
        if (dm[i] == 0.0f) continue;
        if (dp) for (int k = 0; k < 4; k++) dp[(size_t) k * rows + i] = (float) poslast[k];
    }

    if (a.amlnn_run(m->nn_ctx, nullptr) != AMLNN_SUCCESS) {
        GGML_LOG_ERROR("ADLA-vision: run failed for %s\n", path.c_str());
        return -1;
    }
    const float * src = (const float *) m->out_mem.viraddr;
    const int mb_w_out = mb_w;
    if (!chained) {
        if (EMB <= 0) {
            EMB = (int) ((uint64_t) m->out_attr.size / (uint64_t) (n_pos / 4) / sizeof(float));
        }
        memcpy(out, src, (size_t) (n_pos / 4) * EMB * sizeof(float));
        return 0;
    }
    for (int hb = 0; hb < mb_h; hb++) {
        memcpy(out + (size_t) hb * mb_w_out * EMB,
               src + (size_t) hb * mb_side * EMB,
               (size_t) mb_w_out * EMB * sizeof(float));
    }
    return 0;
}


// ---------------------------------------------------------------------------
// MiniCPM-V 4.7 (minicpmv4_7) mmproj vision tower.
//
// One artifact per form: <mmproj stem>_vtower_mcpm47m<n_merge>.adla, n_merge 2
// ("-4x" mmproj) or 4 (the vit_merger mmproj). The graph takes
//   x     [M0, K]    post patch+PE, packed cell-major: four consecutive rows are
//                    the 2x2 patches of one merge cell, (0,0), (0,1), (1,0), (1,1)
//   mask  [1, M0]    additive key mask, 0 for a real row, -1e4 for padding
//   mask2 [1, M0/4]  same for the merged rows (vit_merger form only)
// and returns the mmproj embedding [n_pos/4, 1024] (n_merge 2) or
// [n_pos/16, 1024] (n_merge 4), in grid order, so the caller copies a prefix.
// ---------------------------------------------------------------------------
static std::string vision_mcpm47_path(int n_merge) {
    const char * dir = getenv("GGML_ADLA_OUTPUT_DIR");
    if (!dir || !dir[0]) return std::string();
    std::string base(dir);
    if (base.back() != '/') base.push_back('/');
    const std::string tag = "_vtower_mcpm47m" + std::to_string(n_merge) + ".adla";

    const std::string id = vision_identity();
    if (!id.empty()) {
        const std::string exact = base + id + tag;
        if (file_exists(exact)) return exact;
    }
    std::string pattern = base + "*" + tag;
    glob_t g;
    memset(&g, 0, sizeof g);
    std::string found;
    if (glob(pattern.c_str(), 0, nullptr, &g) == 0 && g.gl_pathc > 0) {
        std::vector<std::string> hits;
        for (size_t i = 0; i < g.gl_pathc; i++) hits.push_back(g.gl_pathv[i]);
        std::sort(hits.begin(), hits.end());
        found = hits.front();
    }
    globfree(&g);
    return found;
}

extern "C" int ggml_adla_vision_available_mcpm47(int n_merge) {
    if (!adla_runtime_available() || vision_disabled()) return 0;
    if (n_merge != 2 && n_merge != 4) return 0;
    return vision_mcpm47_path(n_merge).empty() ? 0 : 1;
}

namespace {

// write one feature row into a slot that may be f32 or f16 (never assume the
// dtype the compiler was handed: the artifact decides, and nnsdk reports it)
struct mcpm47_writer {
    void *   base = nullptr;
    bool     f16  = false;
    int      width = 0;
    void row(int r, const float * src) const {
        if (f16) {
            uint16_t * d = (uint16_t *) base + (size_t) r * width;
            for (int i = 0; i < width; i++) d[i] = ggml_fp32_to_fp16(src[i]);
        } else {
            memcpy((float *) base + (size_t) r * width, src, (size_t) width * 4);
        }
    }
    void scalar(int i, float v) const {
        if (f16) ((uint16_t *) base)[i] = ggml_fp32_to_fp16(v);
        else     ((float *) base)[i] = v;
    }
    void zero(void) const {
        memset(base, 0, (size_t) width * rows * (f16 ? 2 : 4));
    }
    int rows = 0;
};

}  // namespace

extern "C" int ggml_adla_vision_encode_mcpm47(const float * inp, int pw, int ph,
                                              int n_merge, float * out) {
    const int K = 1152;      // hidden width of the tower, checked against the artifact
    const int PROJ = 1024;   // mmproj embedding width
    if (!inp || !out || pw <= 0 || ph <= 0) return -1;
    if (n_merge != 2 && n_merge != 4) return -1;
    if (!adla_runtime_available()) return -1;

    const int n_pos = pw * ph;
    // the CPU gathers 2x2 blocks of patches (n_merge 2) or 2x2 blocks of merged
    // rows (n_merge 4) with integer-division side counts
    const int ow = pw / n_merge, oh = ph / n_merge;
    const int n_tok = ow * oh;
    if (n_tok <= 0) {
        GGML_LOG_ERROR("ADLA-vision: mcpm47 grid %dx%d is too small for merge %d\n", pw, ph, n_merge);
        return -1;
    }

    const std::string path = vision_mcpm47_path(n_merge);
    if (path.empty()) {
        GGML_LOG_ERROR("ADLA-vision: no mcpm47 tower artifact (form %d) in %s\n", n_merge,
                       getenv("GGML_ADLA_OUTPUT_DIR") ? getenv("GGML_ADLA_OUTPUT_DIR") : "(unset)");
        return -1;
    }
    vision_model * m = vision_open(path);
    if (!m) return -1;

    nnsdk2_api & a = api();
    std::lock_guard<std::mutex> lk(g_vision_mtx);

    // Pick the smallest subgraph whose row count covers the image, then switch
    // and bind. vision_bind_io keeps the buffers of the previous subgraph when
    // they already fit, so only a switch to a bigger bucket reallocates.
    int sub = -1;
    {
        std::vector<int> rows = vision_probe_rows_mcpm47(path);
        if (rows.empty()) rows = m->sub_rows;
        if (!rows.empty()) {
            for (size_t b = 0; b < rows.size(); b++) {
                if (rows[b] >= n_pos && (sub < 0 || rows[b] < rows[sub])) sub = (int) b;
            }
            if (sub < 0) {
                GGML_LOG_ERROR("ADLA-vision: mcpm47 artifact %s covers up to %d patches, image needs %d\n",
                               path.c_str(), rows.empty() ? 0 : *std::max_element(rows.begin(), rows.end()), n_pos);
                return -1;
            }
        }
        if (!vision_select(*m, path.c_str(), sub)) return -1;
        if (m->n_in == 0 || (uint32_t) m->n_in > 4) {
            GGML_LOG_ERROR("ADLA-vision: mcpm47 artifact has %u inputs\n", m->n_in);
            return -1;
        }
        if (m->sub_rows.size() < m->subgraphs) m->sub_rows = rows;
    }
    if (!m->bound && !vision_bind_io(*m)) return -1;
    if (m->n_in < 2 || m->n_in > 3) {
        GGML_LOG_ERROR("ADLA-vision: mcpm47 expects 2-3 inputs, artifact has %u\n", m->n_in);
        return -1;
    }

    // map the slots by element count: x [M0,K] is the largest, mask [1,M0] next,
    // mask2 [1,M0/4] last
    auto elems = [&](uint32_t i) -> uint64_t {
        const int w = (m->in_attr[i].type == AMLNN_TENSOR_FLOAT16) ? 2 : 4;
        return (uint64_t) m->in_mem[i].size / (uint64_t) w;
    };
    int i_x = -1, i_m0 = -1, i_m1 = -1;
    for (uint32_t i = 0; i < m->n_in; i++) {
        const uint64_t e = elems(i);
        if (i_x < 0 || e > elems(i_x)) { i_m1 = i_m0; i_m0 = i_x; i_x = (int) i; }
        else if (i_m0 < 0 || e > elems(i_m0)) { i_m1 = i_m0; i_m0 = (int) i; }
        else { i_m1 = (int) i; }
    }
    if (i_x < 0 || i_m0 < 0) {
        GGML_LOG_ERROR("ADLA-vision: mcpm47 cannot map its inputs\n");
        return -1;
    }
    const uint64_t x_elems  = elems(i_x);
    const uint64_t m0_elems = elems(i_m0);
    const int      M0       = (int) m0_elems;
    if (M0 <= 0 || x_elems % (uint64_t) M0 != 0) {
        GGML_LOG_ERROR("ADLA-vision: mcpm47 x has %llu elements, mask %llu\n",
                       (unsigned long long) x_elems, (unsigned long long) m0_elems);
        return -1;
    }
    const int Kx = (int) (x_elems / (uint64_t) M0);
    if (Kx != K) {
        GGML_LOG_ERROR("ADLA-vision: mcpm47 artifact hidden %d, expected %d\n", Kx, K);
        return -1;
    }
    if (n_pos > M0) {
        GGML_LOG_ERROR("ADLA-vision: mcpm47 artifact takes %d patches, image needs %d\n", M0, n_pos);
        return -1;
    }

    mcpm47_writer wx, wm0, wm1;
    wx.base   = m->in_mem[i_x].viraddr;
    wx.f16    = m->in_attr[i_x].type == AMLNN_TENSOR_FLOAT16;
    wx.width  = K;
    wx.rows   = M0;
    wm0.base  = m->in_mem[i_m0].viraddr;
    wm0.f16   = m->in_attr[i_m0].type == AMLNN_TENSOR_FLOAT16;
    wm0.width = 1;
    wm0.rows  = M0;
    if (i_m1 >= 0) {
        wm1.base  = m->in_mem[i_m1].viraddr;
        wm1.f16   = m->in_attr[i_m1].type == AMLNN_TENSOR_FLOAT16;
        wm1.width = 1;
        wm1.rows  = (int) elems(i_m1);
    }
    if (!wx.base || !wm0.base || (i_m1 >= 0 && !wm1.base)) {
        GGML_LOG_ERROR("ADLA-vision: mcpm47 input memory not mapped\n");
        return -1;
    }

    wx.zero();
    wm0.zero();
    if (wm1.base) wm1.zero();

    // ---- pack the patches cell-major
    int row = 0;
    if (n_merge == 2) {
        const int cw = pw / 2, chh = ph / 2;
        for (int i = 0; i < chh; i++) {
            for (int j = 0; j < cw; j++) {
                static const int dy[4] = { 0, 0, 1, 1 };
                static const int dx[4] = { 0, 1, 0, 1 };
                for (int k = 0; k < 4; k++) {
                    const size_t src = (size_t) (2 * i + dy[k]) * pw + (2 * j + dx[k]);
                    wx.row(row++, inp + src * K);
                }
            }
        }
    } else {
        // super-block major: one 2x2 cell block (4 cells x 4 patches) per output
        // token, then the margin cells so they take part in the merged-row
        // attention exactly like the CPU graph
        const int cw = pw / 2, chh = ph / 2;
        const int Tw = pw / 4, Th = ph / 4;
        static const int cdy[4] = { 0, 0, 1, 1 };
        static const int cdx[4] = { 0, 1, 0, 1 };
        static const int dy[4]  = { 0, 0, 1, 1 };
        static const int dx[4]  = { 0, 1, 0, 1 };
        auto put_cell = [&](int ci, int cj) {
            for (int k = 0; k < 4; k++) {
                const size_t src = (size_t) (2 * ci + dy[k]) * pw + (2 * cj + dx[k]);
                wx.row(row++, inp + src * K);
            }
        };
        for (int si = 0; si < Th; si++) {
            for (int sj = 0; sj < Tw; sj++) {
                for (int k = 0; k < 4; k++) put_cell(2 * si + cdy[k], 2 * sj + cdx[k]);
            }
        }
        for (int i = 0; i < chh; i++) {
            for (int j = 0; j < cw; j++) {
                if (i < 2 * Th && j < 2 * Tw) continue;   // already packed in a super block
                put_cell(i, j);
            }
        }
    }
    if (row != n_pos) {
        GGML_LOG_ERROR("ADLA-vision: mcpm47 packed %d of %d patches\n", row, n_pos);
        return -1;
    }

    // ---- masks: 0 for a real row, -1e4 for the padding
    const float mneg = -1.0e4f;
    for (int i = 0; i < M0; i++) wm0.scalar(i, i < n_pos ? 0.0f : mneg);
    if (wm1.base) {
        const int n_cells_real = (n_merge == 2) ? 0 : (ph / 2) * (pw / 2);
        for (int i = 0; i < wm1.rows; i++) wm1.scalar(i, i < n_cells_real ? 0.0f : mneg);
    }

    if (a.amlnn_run(m->nn_ctx, nullptr) != AMLNN_SUCCESS) {
        GGML_LOG_ERROR("ADLA-vision: mcpm47 run failed for %s (form %d)\n", path.c_str(), n_merge);
        return -1;
    }

    // ---- read the embedding: the artifact emits one row per merged cell of its
    // whole packed grid (M0 / n_merge^2), and the real tokens of this image are a
    // prefix of those rows, in grid order. Width comes from the artifact, not from
    // a model constant.
    const int lines = M0 / (n_merge * n_merge);
    const int ow_out = (m->out_attr.type == AMLNN_TENSOR_FLOAT16) ? 2 : 4;
    const uint64_t out_elems = (uint64_t) m->out_mem.size / (uint64_t) ow_out;
    if (lines <= 0 || out_elems % (uint64_t) lines != 0) {
        GGML_LOG_ERROR("ADLA-vision: mcpm47 output has %llu elements for %d rows\n",
                       (unsigned long long) out_elems, lines);
        return -1;
    }
    const int W = (int) (out_elems / (uint64_t) lines);
    if (n_tok > lines) {
        GGML_LOG_ERROR("ADLA-vision: mcpm47 needs %d tokens, artifact emits %d\n", n_tok, lines);
        return -1;
    }
    if (W != PROJ) {
        GGML_LOG_ERROR("ADLA-vision: mcpm47 artifact projects to %d, expected %d\n", W, PROJ);
        return -1;
    }
    if (m->out_attr.type == AMLNN_TENSOR_FLOAT16) {
        const uint16_t * src = (const uint16_t *) m->out_mem.viraddr;
        for (size_t i = 0; i < (size_t) n_tok * PROJ; i++) out[i] = ggml_fp16_to_fp32(src[i]);
    } else {
        memcpy(out, m->out_mem.viraddr, (size_t) n_tok * PROJ * sizeof(float));
    }
    return 0;
}
