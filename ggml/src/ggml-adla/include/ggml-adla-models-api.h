// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.
//
// Public C ABI for the prebuilt libggml-adla-models host library.
#ifndef GGML_ADLA_MODELS_API_H
#define GGML_ADLA_MODELS_API_H

#include <stddef.h>
#include <stdint.h>

#include "ggml.h"
#include "ggml-adla-exec.h"

#if defined(_WIN32)
#  define ADLA_MODELS_API __declspec(dllexport)
#elif defined(__GNUC__)
#  define ADLA_MODELS_API __attribute__((visibility("default")))
#else
#  define ADLA_MODELS_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define ADLA_MODELS_API_VERSION 1

typedef struct adla_models_ctx adla_models_ctx;

// Graph kinds. Append only: the numeric values are part of the ABI.
typedef enum {
    ADLA_GRAPH_UNKNOWN  = 0,
    ADLA_GRAPH_DECODER  = 1, // autoregressive decoder, KV cache owned by ggml
    ADLA_GRAPH_TEXT_ENC = 2, // bidirectional text encoder (embeddinggemma2)
    ADLA_GRAPH_VISION   = 3, // reserved: mtmd vision encoder
    ADLA_GRAPH_AUDIO    = 4, // reserved: mtmd audio encoder
} adla_graph_kind;

// Fields are append-only; struct_size = sizeof(adla_models_cfg).
typedef struct {
    uint32_t     struct_size;
    const char * output_dir; // artifact directory, trailing slash optional
    const char * model_name; // artifact prefix (general.name + quant)
    const char * arch;       // general.architecture, NULL when unknown
} adla_models_cfg;

// Lifecycle. One context per ggml backend context; not shared between threads.
ADLA_MODELS_API adla_models_ctx * adla_models_open (const adla_models_cfg * cfg);
ADLA_MODELS_API void              adla_models_close(adla_models_ctx * ctx);

// Update the artifact prefix. ctx may be NULL: the name then applies to every
// context of the process (llama.cpp publishes it once, after model load).
ADLA_MODELS_API void adla_models_set_name(adla_models_ctx * ctx, const char * model_name);

// Tell the models layer which general.architecture is loaded. Same lifetime
// rule as set_name: ctx may be NULL (the name applies process-wide).
ADLA_MODELS_API void adla_models_set_arch(adla_models_ctx * ctx, const char * arch);

// Tell the models layer the main GGUF path. Host compile-only mode writes the
// plan next to the artifacts after compilation. ctx may be NULL.
ADLA_MODELS_API void adla_models_set_model_path(adla_models_ctx * ctx, const char * model_path);

// Host compile-only entry: run the compile phase of the loaded model. On
// ADLA_EXEC_NOT_HANDLED the graph was not consumed.
ADLA_MODELS_API adla_exec_result adla_models_execute(adla_models_ctx * ctx, ggml_cgraph * g,
                                     int32_t * handled_nodes);

// Host compile entry: build the mmproj tower artifact for an arch/form.
ADLA_MODELS_API int adla_models_build_vision(const char * gguf_path, const char * out_dir);
ADLA_MODELS_API int adla_models_build_vision_minicpmv47(const char * gguf_path, const char * out_dir,
                                        const int * buckets, int n_buckets);

// Host plan generation: load GGUF metadata, discover artifacts and write the
// plan. Returns 0 on success. print_info/print_params enable build progress output.
ADLA_MODELS_API int adla_models_plan_build(const char * model_path, const char * art_dir,
                           const char * plan_out, const char * model_name,
                           const char * kind, int max_batch, float big_share,
                           int print_info, int print_params);

// Host C++ build entry: compile .adla and write the plan in-process.
ADLA_MODELS_API int adla_models_compile_model(const char * model_gguf, const char * art_dir,
                              int n_ctx, int n_batch, int n_ubatch, int n_threads,
                              int force_compile, int skip_compile);
ADLA_MODELS_API int adla_models_build_model(const char * model_gguf, const char * art_dir,
                            const char * plan_out, const char * model_name,
                            const char * kind, int n_ctx, int n_batch, int n_ubatch,
                            int n_threads, int max_batch, float big_share,
                            int force_compile, int skip_compile,
                            int print_info, int print_params);

// ABI identity checks for prebuilt models packages.
ADLA_MODELS_API uint32_t adla_models_api_version(void);
ADLA_MODELS_API const char * adla_models_abi_tag(void);

#ifdef __cplusplus
}
#endif

#endif // GGML_ADLA_MODELS_API_H
