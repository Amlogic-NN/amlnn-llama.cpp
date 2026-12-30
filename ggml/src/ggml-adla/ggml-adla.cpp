// SPDX-License-Identifier: MIT
/*
 * Copyright (c) 2026 The ggml authors
 * Portions Copyright (c) 2026 Amlogic, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without limitation the rights to use, copy,
 * modify, merge, publish, distribute, sublicense, and/or sell copies of the
 * Software, and to permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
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


// ggml glue for the ADLA NPU backend.
//
// This file owns the ggml objects only: the backend/device/buffer vtables, the
// registries and the CPU affinity. Runtime graph execution lives in graph/;
// compile/plan code lives in models/ and is linked only in compiler builds.

#include "ggml-adla.h"
#include "ggml-adla-log.h"

#include "ggml-adla-dmabuf.h"
#include "ggml-adla-runtime.h"
#include "runtime/runtime_api.h"

#if GGML_ADLA_WITH_MODELS
#include "ggml-adla-models-api.h"
#endif

#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <memory>
#include <mutex>
#include <sched.h>
#include <string>
#include <unistd.h>
#include <vector>

#define GGML_ADLA_NAME "ADLA"

// ---------------------------------------------------------------------------
// Backend context
//
// Runtime builds link only graph/. Host compiler builds additionally link
// models/ and use it only for the explicit compile-only path. Tensor storage
// stays host visible (dma-buf), so the CPU fallback and NPU bind share bytes.
// ---------------------------------------------------------------------------

struct ggml_backend_adla_context {
    int          device = 0;
    std::string  name   = GGML_ADLA_NAME;
    adla_graph_runtime * runtime = nullptr;
#if GGML_ADLA_WITH_MODELS
    adla_models_ctx * models = nullptr;
#endif
};

static const char * ggml_backend_adla_get_name(ggml_backend_t backend) {
    return ((ggml_backend_adla_context *) backend->context)->name.c_str();
}

// Number of live ADLA backend instances (ggml_backend_adla_init/free). The
// dma-buf pool is closed when the count reaches zero.
static std::atomic<int> g_adla_live_backends {0};

// llama.cpp publishes general.name + quant and general.architecture through the
// registry proc addresses.
static void adla_set_model_name(const char * name) {
    adla_graph_runtime_set_name(nullptr, name);
#if GGML_ADLA_WITH_MODELS
    adla_models_set_name(nullptr, name);
#endif
}

static void adla_set_model_arch(const char * arch) {
    adla_graph_runtime_set_arch(nullptr, arch);
#if GGML_ADLA_WITH_MODELS
    adla_models_set_arch(nullptr, arch);
#endif
}

static void adla_set_model_path(const char * path) {
#if GGML_ADLA_WITH_MODELS
    adla_models_set_model_path(nullptr, path);
#else
    (void) path;
#endif
}

#if GGML_ADLA_WITH_MODELS
static bool adla_compile_only_env() {
    const char * e = getenv("GGML_ADLA_COMPILE_ONLY");
    return e && (e[0] == '1' || e[0] == 'y' || e[0] == 'Y');
}
#endif

extern "C" int ggml_adla_vision_build(const char * gguf_path, const char * out_dir) {
#if GGML_ADLA_WITH_MODELS
    return adla_models_build_vision(gguf_path, out_dir);
#else
    (void) gguf_path;
    (void) out_dir;
    return -1;
#endif
}

static void ggml_backend_adla_free(ggml_backend_t backend) {
    const int left = g_adla_live_backends.fetch_sub(1, std::memory_order_acq_rel) - 1;
    auto * ctx = (ggml_backend_adla_context *) backend->context;
#if GGML_ADLA_WITH_MODELS
    if (ctx->models) adla_models_close(ctx->models);
#endif
    if (ctx->runtime) adla_graph_runtime_close(ctx->runtime);
    delete ctx;
    delete backend;
    if (left <= 0) {
        // every session released its dmabuf leases in the context destructor
        adla_dmabuf_pool_shutdown();
    }
}

static void ggml_backend_adla_synchronize(ggml_backend_t backend) {
    GGML_UNUSED(backend);
    // nnsdk2 invoke is synchronous; nothing to wait for.
}


// ---------------------------------------------------------------------------
// MLP block fusion
//
// Detects attention-free MLP blocks in the cgraph and runs each as a single
// multi-op NPU invocation (subgraph 0 = decode batch 1, submodels for prefill).
// ---------------------------------------------------------------------------

// Deterministic key for an MLP block (unique per layer).

// One graph at a time. The engine keeps per-model state (GDN ping-pong pairs,
// role regions, the detection cache), and llama-server schedules several
// sequences through the same backend; serialising here keeps two slots from
// interleaving their state.
static std::mutex & adla_graph_mutex() {
    static std::mutex m;
    return m;
}

static enum ggml_status ggml_backend_adla_graph_compute(ggml_backend_t backend,
                                                        ggml_cgraph * cgraph) {
    auto * ctx = (ggml_backend_adla_context *) backend->context;
    std::lock_guard<std::mutex> lock(adla_graph_mutex());
#if GGML_ADLA_WITH_MODELS
    if (ctx->models && adla_compile_only_env()) {
        int32_t handled = 0;
        const adla_exec_result cr = adla_models_execute(ctx->models, cgraph, &handled);
        return cr == ADLA_EXEC_FAILED ? GGML_STATUS_FAILED : GGML_STATUS_SUCCESS;
    }
#endif
    int32_t handled = 0;
    const adla_exec_result r = adla_graph_runtime_execute(ctx->runtime, cgraph, &handled);
    if (r == ADLA_EXEC_FAILED) {
        return GGML_STATUS_FAILED;
    }
    return GGML_STATUS_SUCCESS;
}

static const ggml_backend_i ggml_backend_adla_interface = {
    /* .get_name                = */ ggml_backend_adla_get_name,
    /* .free                    = */ ggml_backend_adla_free,
    /* .set_tensor_async        = */ nullptr,
    /* .get_tensor_async        = */ nullptr,
    /* .set_tensor_2d_async     = */ nullptr,
    /* .get_tensor_2d_async     = */ nullptr,
    /* .cpy_tensor_async        = */ nullptr,
    /* .synchronize            = */ ggml_backend_adla_synchronize,
    /* .graph_plan_create       = */ nullptr,
    /* .graph_plan_free         = */ nullptr,
    /* .graph_plan_update       = */ nullptr,
    /* .graph_plan_compute      = */ nullptr,
    /* .graph_compute           = */ ggml_backend_adla_graph_compute,
    /* .event_record            = */ nullptr,
    /* .event_wait              = */ nullptr,
    /* .graph_optimize          = */ nullptr,
};

static ggml_guid_t ggml_backend_adla_guid() {
    static ggml_guid guid = { 0xad, 0x1a, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                              0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01 };
    return &guid;
}

// ---------------------------------------------------------------------------
// Context structs for the device and buffer-type vtables (forward declared
// here because the device interface references them).
// ---------------------------------------------------------------------------

struct ggml_backend_adla_buffer_type_context {
    int         device;
    std::string name;
};

struct ggml_backend_adla_device_context {
    int         device;
    std::string name;
    std::string description;
};

static const char * ggml_backend_adla_device_get_name(ggml_backend_dev_t dev) {
    return ((ggml_backend_adla_device_context *) dev->context)->name.c_str();
}

static const char * ggml_backend_adla_device_get_description(ggml_backend_dev_t dev) {
    return ((ggml_backend_adla_device_context *) dev->context)->description.c_str();
}

// ---------------------------------------------------------------------------
// Buffer: the ADLA buffer type keeps host-visible memory so the CPU fallback
// and the ongoing zero-copy host access keep working. When dmabuf is available
// the memory comes from /dev/dma_heap instead of the CPU allocator, so the
// same bytes are already NPU-visible for the bind-direct path (W3). Any
// failure falls back to the CPU allocator, and the scheduler is free to keep
// using the CPU buffer type as before.
// ---------------------------------------------------------------------------

struct ggml_backend_adla_buffer_context {
    void * base = nullptr;
    int    fd   = -1;
    size_t size = 0;
    // Memory owned by the caller (a GGUF mmap range): never unmap it here.
    bool   external = false;
};

static void ggml_backend_adla_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_adla_buffer_context * ctx = (ggml_backend_adla_buffer_context *) buffer->context;
    if (!ctx->external) adla_dmabuf_map_free(ctx->fd, ctx->base, ctx->size);
    delete ctx;
}

static void * ggml_backend_adla_buffer_get_base(ggml_backend_buffer_t buffer) {
    return ((ggml_backend_adla_buffer_context *) buffer->context)->base;
}

// A buffer of borrowed memory holds GGUF-mapped weights: the mapping is
// read-only, so a write here means the caller tried to modify a weight in place
// (the compile side must work on a staging copy instead).
static void adla_external_write_guard(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor) {
    const auto * ctx = (const ggml_backend_adla_buffer_context *) buffer->context;
    if (!ctx->external) return;
    GGML_ABORT("ADLA: write to mapped weight %s (read-only GGUF mapping, "
               "use a staging copy or --load-mode none)", tensor->name);
}

static void ggml_backend_adla_buffer_memset_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor,
                                                   uint8_t value, size_t offset, size_t size) {
    adla_external_write_guard(buffer, tensor);
    memset((char *) tensor->data + offset, value, size);
}

static void ggml_backend_adla_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor,
                                                const void * data, size_t offset, size_t size) {
    adla_external_write_guard(buffer, tensor);
    memcpy((char *) tensor->data + offset, data, size);
}

static void ggml_backend_adla_buffer_get_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor,
                                                void * data, size_t offset, size_t size) {
    GGML_UNUSED(buffer);
    memcpy(data, (const char *) tensor->data + offset, size);
}

static void ggml_backend_adla_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor,
        const void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    adla_external_write_guard(buffer, tensor);
    for (size_t i = 0; i < n_copies; i++) {
        memcpy((char *) tensor->data + offset + i * stride_tensor,
               (const char *) data + i * stride_data, size);
    }
}

static void ggml_backend_adla_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor,
        void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_UNUSED(buffer);
    for (size_t i = 0; i < n_copies; i++) {
        memcpy((char *) data + i * stride_data,
               (const char *) tensor->data + offset + i * stride_tensor, size);
    }
}

static void ggml_backend_adla_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_adla_buffer_context * ctx = (ggml_backend_adla_buffer_context *) buffer->context;
    memset(ctx->base, value, ctx->size);
}

static const ggml_backend_buffer_i ggml_backend_adla_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_adla_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_adla_buffer_get_base,
    /* .init_tensor     = */ nullptr,
    /* .memset_tensor   = */ ggml_backend_adla_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_adla_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_adla_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_adla_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_adla_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ nullptr,
    /* .clear           = */ ggml_backend_adla_buffer_clear,
    /* .reset           = */ nullptr,
};

static ggml_backend_buffer_t ggml_backend_adla_buffer_type_alloc_buffer(
        ggml_backend_buffer_type_t buft, size_t size) {
    static std::atomic<uint64_t> cpu_bytes {0};

    int    fd   = -1;
    void * base = nullptr;
    if (adla_dmabuf_map_alloc(size, &fd, &base) == 0) {
        // dma-heap pages read as zero on the kernels we use, but that is a
        // kernel property, not a guarantee: clear once here so a read of never
        // written memory is deterministic.
        if (base) memset(base, 0, size);
        ggml_backend_adla_buffer_context * ctx = new ggml_backend_adla_buffer_context{ base, fd, size };
        return ggml_backend_buffer_init(buft, ggml_backend_adla_buffer_interface, ctx, size);
    }
    // The ADLA runtime commits its buffers as physical pages, so a host-memory
    // fallback would only hide an out-of-memory condition: fail the allocation
    // and let llama.cpp report it. The CPU allocator stays for the explicit
    // fallback when dma_heap is unavailable on the system.
    if (adla_dmabuf_enabled()) {
        GGML_LOG_ERROR("ADLA-buft: cannot allocate %.1f MiB of dma-buf memory "
                       "(out of device memory), refusing the buffer\n",
                       (double) size / (1024.0 * 1024.0));
        return nullptr;
    }
    if (cpu_bytes.fetch_add(size) + size > 0) {
        static std::atomic<int> warned {0};
        if (warned.fetch_add(1) == 0) {
            ADLA_LOG_WARN("ADLA-buft: dmabuf disabled, using the CPU allocator "
                          "(first request %zu bytes)\n", size);
        }
    }
    ggml_backend_buffer_t buf = ggml_backend_cpu_buffer_type()->iface.alloc_buffer(
        ggml_backend_cpu_buffer_type(), size);
    if (buf) {
        // malloc is not zeroed either: clear for the same reason as above
        ggml_backend_buffer_clear(buf, 0);
    }
    return buf;
}

static size_t ggml_backend_adla_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return 4096; // dma_heap page granularity
}

static bool ggml_backend_adla_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return true; // host-visible storage -> enables zero-copy host access
}

static const ggml_backend_buffer_type_i ggml_backend_adla_buffer_type_interface = {
    /* .get_name         = */ [](ggml_backend_buffer_type_t b) -> const char * {
        return ((ggml_backend_adla_buffer_type_context *) b->context)->name.c_str();
    },
    /* .alloc_buffer     = */ ggml_backend_adla_buffer_type_alloc_buffer,
    /* .alloc_buffer_n   = */ nullptr,
    /* .get_alignment    = */ ggml_backend_adla_buffer_type_get_alignment,
    /* .get_max_size     = */ nullptr,
    /* .get_alloc_size   = */ nullptr,
    /* .get_alloc_size_n = */ nullptr,
    /* .is_host          = */ ggml_backend_adla_buffer_type_is_host,
};

// ---------------------------------------------------------------------------
// Device vtable
// ---------------------------------------------------------------------------

static void ggml_backend_adla_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    GGML_UNUSED(dev);
    // The SDK does not expose NPU SRAM/DRAM size here; report a generous
    // placeholder so the scheduler does not avoid the backend.
    *free  = 1ULL << 30; // 1 GiB
    *total = 1ULL << 30;
}

static enum ggml_backend_dev_type ggml_backend_adla_device_get_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    // ACCEL: llama's per-op scheduler always adds ACCEL backends to the compute
    // graph, so the ADLA backend receives the layers' graphs whole (the same way
    // the NPU MLP/QKV fusion works). Registering as GPU/IGPU instead makes the
    // scheduler split the graph per op, which the whole-model encoder path
    // cannot use; the cost is that the common tools skip the device (they only
    // offload to GPU/IGPU) and their graphs run on the CPU.
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;
}

static void ggml_backend_adla_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    props->name        = ggml_backend_adla_device_get_name(dev);
    props->description = ggml_backend_adla_device_get_description(dev);
    props->type        = ggml_backend_adla_device_get_type(dev);
    ggml_backend_adla_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        // Weights are only read on the host (compiler and CPU fallback), so
        // llama.cpp may keep them in the GGUF mmap and pass the mapped ranges.
        /* .buffer_from_host_ptr  = */ true,
        /* .events                = */ false,
        /* .mmap_support          = */ true,
        /* .mmap_no_prefetch      = */ true,
    };
}

static ggml_backend_t ggml_backend_adla_device_init(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_adla_device_context * dev_ctx =
        (ggml_backend_adla_device_context *) dev->context;
    return ggml_backend_adla_init(dev_ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_adla_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_adla_device_context * dev_ctx =
        (ggml_backend_adla_device_context *) dev->context;
    return ggml_backend_adla_buffer_type(dev_ctx->device);
}

static bool ggml_backend_adla_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    // Route the whole graph to the ADLA backend. graph_compute() then splits
    // the fused MLP blocks (and standalone MUL_MAT) to the NPU and runs the
    // rest on the internal CPU fallback. Claiming every op is required so the
    // scheduler delivers complete MLP blocks in a single graph_compute call;
    // otherwise successive ops of a block get split across subgraphs and the
    // multi-op fusion cannot be detected.
    if (op->op == GGML_OP_NONE) return false;
    return true;
}

static bool ggml_backend_adla_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(dev);
    // Accept our own buffer type and the CPU type. We delegate allocation to
    // the CPU allocator, so tensors in either type can live on this backend.
    // The scheduler asserts that each backend supports its own buft, so we
    // must explicitly accept the ADLA buft here as well.
    return buft == ggml_backend_cpu_buffer_type() ||
           buft == ggml_backend_adla_buffer_type(0);
}

static bool ggml_backend_adla_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    return ggml_backend_adla_device_supports_op(dev, op);
}

// Buffer over memory llama.cpp already owns, typically a GGUF mmap range. Keeps
// the ADLA buffer type so the scheduler still places the graph on this backend;
// only the free path differs (the mapping belongs to llama.cpp).
static ggml_backend_buffer_t ggml_backend_adla_device_buffer_from_host_ptr(
        ggml_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    GGML_UNUSED(dev);
    GGML_UNUSED(max_tensor_size);
    if (!ptr || size == 0) return nullptr;
    auto * ctx = new ggml_backend_adla_buffer_context{ ptr, -1, size, /*external =*/ true };
    return ggml_backend_buffer_init(ggml_backend_adla_buffer_type(0),
                                    ggml_backend_adla_buffer_interface, ctx, size);
}

static const ggml_backend_device_i ggml_backend_adla_device_interface = {
    /* .get_name                = */ ggml_backend_adla_device_get_name,
    /* .get_description         = */ ggml_backend_adla_device_get_description,
    /* .get_memory              = */ ggml_backend_adla_device_get_memory,
    /* .get_type                = */ ggml_backend_adla_device_get_type,
    /* .get_props               = */ ggml_backend_adla_device_get_props,
    /* .init_backend            = */ ggml_backend_adla_device_init,
    /* .get_buffer_type         = */ ggml_backend_adla_device_get_buffer_type,
    /* .get_host_buffer_type    = */ nullptr,
    /* .buffer_from_host_ptr    = */ ggml_backend_adla_device_buffer_from_host_ptr,
    /* .supports_op             = */ ggml_backend_adla_device_supports_op,
    /* .supports_buft           = */ ggml_backend_adla_device_supports_buft,
    /* .offload_op              = */ ggml_backend_adla_device_offload_op,
    /* .event_new               = */ nullptr,
    /* .event_free              = */ nullptr,
    /* .event_synchronize       = */ nullptr,
};

// ---------------------------------------------------------------------------
// Registry + public API
// ---------------------------------------------------------------------------

struct ggml_backend_adla_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_adla_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_ADLA_NAME;
}

static size_t ggml_backend_adla_reg_get_device_count(ggml_backend_reg_t reg) {
    return ((ggml_backend_adla_reg_context *) reg->context)->devices.size();
}

static ggml_backend_dev_t ggml_backend_adla_reg_get_dev(ggml_backend_reg_t reg, size_t index) {
    auto * ctx = (ggml_backend_adla_reg_context *) reg->context;
    return index < ctx->devices.size() ? ctx->devices[index] : nullptr;
}

// Backend hint queried by llama.cpp through
// ggml_backend_reg_get_proc_address("ggml_backend_adla_max_ubatch"): a graph
// gains nothing above 256 rows, so larger micro-batches only cost device
// memory. 0 disables the hint (env GGML_ADLA_MAX_UBATCH=0).
static uint32_t ggml_backend_adla_max_ubatch(void) {
    static const uint32_t v = [] {
        const char * e = getenv("GGML_ADLA_MAX_UBATCH");
        const int n = (e && e[0]) ? atoi(e) : 256;
        return n > 0 ? (uint32_t) n : 0u;
    }();
    return v;
}

// Backend hint queried as "ggml_backend_adla_requires_full_prefill": the GDN
// group runner keeps ONE recurrent state per group, in its own DMA pairs, and
// llama_memory_recurrent is skipped for those layers, so the state cannot be
// rewound to a shorter reused prefix. A caller that caches a prompt prefix must
// therefore start from position 0 (a fresh prefill), or the state it seeds does
// not belong to the tokens it skips.
static uint32_t ggml_backend_adla_requires_full_prefill(void) {
    return 1;
}

// Backend hint queried as "ggml_backend_adla_kv_buft": ask llama.cpp to host the
// KV cache in the ADLA buffer type (dma-buf, NPU visible) instead of host memory.
// Env GGML_ADLA_KV_BUFT=0 disables it.
static ggml_backend_buffer_type_t ggml_backend_adla_kv_buft(void) {
    static const bool on = [] {
        const char * v = getenv("GGML_ADLA_KV_BUFT");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    return on ? ggml_backend_adla_buffer_type(0) : nullptr;
}

static void * ggml_backend_adla_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_adla_requires_full_prefill") == 0) {
        return (void *) ggml_backend_adla_requires_full_prefill;
    }
    if (strcmp(name, "ggml_backend_adla_max_ubatch") == 0) {
        return (void *) ggml_backend_adla_max_ubatch;
    }
    if (strcmp(name, "ggml_backend_adla_kv_buft") == 0) {
        return (void *) ggml_backend_adla_kv_buft;
    }
    if (strcmp(name, "adla_set_model_name") == 0) {
        return (void *) adla_set_model_name;
    }
    if (strcmp(name, "adla_set_model_arch") == 0) {
        return (void *) adla_set_model_arch;
    }
    if (strcmp(name, "adla_set_model_path") == 0) {
        return (void *) adla_set_model_path;
    }
    // Qwen3-VL mmproj tower: same runtime, private context (ggml-adla-runtime.cpp)
    if (strcmp(name, "ggml_adla_vision_available") == 0) {
        return (void *) ggml_adla_vision_available;
    }
    if (strcmp(name, "ggml_adla_vision_encode") == 0) {
        return (void *) ggml_adla_vision_encode;
    }
    if (strcmp(name, "ggml_adla_vision_artifact") == 0) {
        return (void *) ggml_adla_vision_artifact;
    }
    if (strcmp(name, "ggml_adla_vision_set_model_path") == 0) {
        return (void *) ggml_adla_vision_set_model_path;
    }
    if (strcmp(name, "ggml_adla_vision_build") == 0) {
        return (void *) ggml_adla_vision_build;
    }
    if (strcmp(name, "ggml_adla_vision_unload") == 0) {
        return (void *) ggml_adla_vision_unload;
    }
    // MiniCPM-V 4.7 (minicpmv4_7) tower form
    if (strcmp(name, "ggml_adla_vision_available_mcpm47") == 0) {
        return (void *) ggml_adla_vision_available_mcpm47;
    }
    if (strcmp(name, "ggml_adla_vision_encode_mcpm47") == 0) {
        return (void *) ggml_adla_vision_encode_mcpm47;
    }
    return nullptr;
}

ggml_backend_reg_t ggml_backend_adla_reg(void) {
    static ggml_backend_reg reg;
    static bool initialized = false;
    if (initialized) return &reg;

    reg.api_version = GGML_BACKEND_API_VERSION;
    reg.iface = {
        /* .get_name          = */ ggml_backend_adla_reg_get_name,
        /* .get_device_count  = */ ggml_backend_adla_reg_get_device_count,
        /* .get_device        = */ ggml_backend_adla_reg_get_dev,
        /* .get_proc_address  = */ ggml_backend_adla_reg_get_proc_address,
    };

    auto * dev_ctx = new ggml_backend_adla_device_context{
        /* .device      = */ 0,
        /* .name        = */ GGML_ADLA_NAME,
        /* .description = */ "Amlogic ADLA NPU",
    };
    ggml_backend_dev_t device = new ggml_backend_device{
        /* .iface   = */ ggml_backend_adla_device_interface,
        /* .reg     = */ &reg,
        /* .context = */ dev_ctx,
    };

    auto * reg_ctx = new ggml_backend_adla_reg_context;
    reg_ctx->devices.push_back(device);
    reg.context = reg_ctx;
    initialized = true;
    return &reg;
}

// ---------------------------------------------------------------------------
// CPU affinity
//
// The board is big.LITTLE (A55s plus two big cores) and every documented run
// used an external `taskset -c 6,7`. Set the same affinity at backend init so
// the caller does not need taskset:
//   GGML_ADLA_CPU_AFFINITY=<list>  pin to that list ("6,7", "6-7", "0 1 2")
//   GGML_ADLA_CPU_AFFINITY=0|off|all  leave the affinity alone
//   unset                          pin to the highest-capacity cores (sysfs)
// A process that is already restricted (an explicit taskset, a cgroup cpuset)
// is left alone: an explicit choice wins. Where sysfs has no capacity data
// (x86, a homogeneous SoC) nothing happens.
static void adla_cpu_affinity_apply() {
#if defined(__linux__)
    const long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n <= 0 || n > CPU_SETSIZE) return;

    cpu_set_t cur;
    if (sched_getaffinity(0, sizeof(cur), &cur) != 0) return;
    if (CPU_COUNT(&cur) < (int) n) {
        ADLA_LOG_INFO("ADLA-cpu-affinity: not applied, process already restricted to %d of %ld cpus\n",
                      CPU_COUNT(&cur), n);
        return;
    }

    const char * env = getenv("GGML_ADLA_CPU_AFFINITY");
    if (env && (!env[0] || strcmp(env, "0") == 0 || strcmp(env, "off") == 0 ||
                strcmp(env, "none") == 0 || strcmp(env, "all") == 0)) {
        ADLA_LOG_INFO("ADLA-cpu-affinity: disabled (GGML_ADLA_CPU_AFFINITY=%s)\n", env);
        return;
    }

    const bool list_given = env && env[0];
    cpu_set_t want;
    CPU_ZERO(&want);
    if (list_given) {
        const char * p = env;
        while (*p) {
            while (*p == ',' || *p == ' ') p++;
            if (!*p) break;
            char * end = nullptr;
            long a = strtol(p, &end, 10);
            if (end == p) break;
            long b = a;
            p = end;
            if (*p == '-') {
                p++;
                b = strtol(p, &end, 10);
                if (end != p) p = end;
            }
            for (long i = a; i <= b; i++) {
                if (i >= 0 && i < n) CPU_SET((int) i, &want);
            }
        }
        if (CPU_COUNT(&want) == 0) {
            ADLA_LOG_WARN("ADLA-cpu-affinity: cannot parse '%s', not applied\n", env);
            return;
        }
    } else {
        int cap[CPU_SETSIZE];
        int max_cap = 0;
        for (long i = 0; i < n; i++) {
            char path[96];
            snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%ld/cpu_capacity", i);
            cap[i] = -1;
            FILE * f = fopen(path, "r");
            if (f) {
                if (fscanf(f, "%d", &cap[i]) != 1) cap[i] = -1;
                fclose(f);
            }
            if (cap[i] > max_cap) max_cap = cap[i];
        }
        if (max_cap <= 0) {
            ADLA_LOG_INFO("ADLA-cpu-affinity: no cpu_capacity in sysfs, not applied\n");
            return;
        }
        for (long i = 0; i < n; i++) {
            if (cap[i] > 0 && cap[i] * 4 >= max_cap * 3) CPU_SET((int) i, &want);
        }
        if (CPU_COUNT(&want) == 0 || (long) CPU_COUNT(&want) == n) {
            ADLA_LOG_INFO("ADLA-cpu-affinity: no distinct big cores (%d of %ld), not applied\n",
                          CPU_COUNT(&want), n);
            return;
        }
    }

    if (sched_setaffinity(0, sizeof(want), &want) != 0) {
        ADLA_LOG_WARN("ADLA-cpu-affinity: sched_setaffinity failed (%s)\n", strerror(errno));
        return;
    }
    char list[128];
    int o = 0;
    for (long i = 0; i < n && o < (int) sizeof(list) - 8; i++) {
        if (CPU_ISSET((int) i, &want)) {
            o += snprintf(list + o, sizeof(list) - o, "%s%ld", o ? "," : "", i);
        }
    }
    ADLA_LOG_INFO("ADLA-cpu-affinity: pinned to %s (%s)\n", list,
                  list_given ? "GGML_ADLA_CPU_AFFINITY" : "big cores by cpu_capacity");
#endif
}

ggml_backend_t ggml_backend_adla_init(int device) {
    static std::once_flag affinity_once;
    std::call_once(affinity_once, adla_cpu_affinity_apply);
    auto * ctx = new ggml_backend_adla_context;
    ctx->device = device;
    ctx->runtime = adla_graph_runtime_open(getenv("GGML_ADLA_OUTPUT_DIR"), nullptr, nullptr);
#if GGML_ADLA_WITH_MODELS
    ctx->models = adla_models_open(nullptr);
#endif
    g_adla_live_backends.fetch_add(1, std::memory_order_relaxed);
    return new ggml_backend{
        /* .guid    = */ ggml_backend_adla_guid(),
        /* .iface   = */ ggml_backend_adla_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_adla_reg(), device),
        /* .context = */ ctx,
    };
}

bool ggml_backend_is_adla(ggml_backend_t backend) {
    if (!backend) return false;
    return backend->iface.get_name == ggml_backend_adla_get_name;
}

bool ggml_backend_adla_buffer_dmabuf(ggml_backend_buffer_t buffer, int * fd, void ** base,
                                     size_t * size) {
    if (!buffer || !buffer->context) {
        return false;
    }
    ggml_backend_adla_buffer_context * ctx =
        (ggml_backend_adla_buffer_context *) buffer->context;
    if (ctx->fd < 0 || !ctx->base || ctx->size == 0) {
        return false;
    }
    if (fd) {
        *fd = ctx->fd;
    }
    if (base) {
        *base = ctx->base;
    }
    if (size) {
        *size = ctx->size;
    }
    return true;
}

ggml_backend_buffer_type_t ggml_backend_adla_buffer_type(int device) {
    static std::mutex mtx;
    std::lock_guard<std::mutex> lock(mtx);
    static ggml_backend_buffer_type buft;
    static bool init = false;
    if (!init) {
        buft = {
            /* .iface   = */ ggml_backend_adla_buffer_type_interface,
            /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_adla_reg(), 0),
            /* .context = */ new ggml_backend_adla_buffer_type_context{ 0, GGML_ADLA_NAME },
        };
        init = true;
    }
    GGML_UNUSED(device);
    return &buft;
}

int ggml_backend_adla_get_device_count(void) {
    return (int) ggml_backend_reg_dev_count(ggml_backend_adla_reg());
}

// Dynamic backend loader entry point. The loader searches for
// libggml-adla-*.so files and calls this function to determine the
// best variant. Return a positive score to win the selection.
extern "C" int ggml_backend_score(void) {
#if GGML_ADLA_WITH_MODELS
    // Host compiler build: the backend is usable for compile-only graphs even
    // when the NPU runtime is not present on this machine.
    return 10;
#else
    // Runtime build: select the backend when the OS NNSDK runtime is available.
    // Never probe or map the compiler here: it must not be loaded in a process
    // that executes NPU graphs.
    return adla_runtime_available() ? 10 : 0;
#endif
}

GGML_BACKEND_DL_IMPL(ggml_backend_adla_reg)
