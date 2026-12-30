// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

// adla_vision.cpp - thin bridge from mtmd to the ADLA backend's vision tower.
//
// The tower runtime lives in the backend graph runtime
// (ggml/src/ggml-adla/graph/runtime/ggml-adla-runtime.cpp); host artifacts are
// built explicitly by the Qwen3-VL and MiniCPM-V 4.7 tower builders. mtmd cannot
// link against the backend library - ggml dlopens backends - so the entry points
// are fetched from the backend registry by name. When the ADLA backend is not
// loaded (no NPU, or n_gpu_layers below 99) both calls report "unavailable" and
// the caller keeps its CPU tower.

#include "adla_vision.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <string>

namespace {

typedef void (*vision_set_model_path_fn)(const char * path);
typedef int (*vision_build_fn)(const char * gguf_path, const char * out_dir);
typedef void (*vision_unload_fn)(void);
typedef int (*vision_available_fn)(int n_pos, int gw, int gh);
typedef int (*vision_encode_fn)(const float * inp, const int32_t * pos, int n_pos,
                                int gw, int gh, float * out);
typedef int (*vision_mcpm47_available_fn)(int n_merge);
typedef int (*vision_mcpm47_encode_fn)(const float * inp, int pw, int ph, int n_merge, float * out);

struct vision_procs {
    vision_set_model_path_fn set_model_path = nullptr;
    vision_build_fn          build          = nullptr;
    vision_unload_fn         unload         = nullptr;
    vision_available_fn available = nullptr;
    vision_encode_fn    encode    = nullptr;
    vision_mcpm47_available_fn mcpm47_available = nullptr;
    vision_mcpm47_encode_fn    mcpm47_encode    = nullptr;
    bool                tried     = false;
};

vision_procs & procs() {
    static vision_procs p;
    if (!p.tried) {
        p.tried = true;
        for (size_t i = 0; i < ggml_backend_reg_count(); i++) {
            ggml_backend_reg_t reg = ggml_backend_reg_get(i);
            const char * name = ggml_backend_reg_name(reg);
            if (!name || !std::strstr(name, "ADLA")) {
                continue;
            }
            p.set_model_path = (vision_set_model_path_fn) ggml_backend_reg_get_proc_address(reg, "ggml_adla_vision_set_model_path");
            p.build     = (vision_build_fn)     ggml_backend_reg_get_proc_address(reg, "ggml_adla_vision_build");
            p.unload    = (vision_unload_fn)    ggml_backend_reg_get_proc_address(reg, "ggml_adla_vision_unload");
            p.available = (vision_available_fn) ggml_backend_reg_get_proc_address(reg, "ggml_adla_vision_available");
            p.encode    = (vision_encode_fn)    ggml_backend_reg_get_proc_address(reg, "ggml_adla_vision_encode");
            p.mcpm47_available = (vision_mcpm47_available_fn) ggml_backend_reg_get_proc_address(reg, "ggml_adla_vision_available_mcpm47");
            p.mcpm47_encode    = (vision_mcpm47_encode_fn)    ggml_backend_reg_get_proc_address(reg, "ggml_adla_vision_encode_mcpm47");
            if (p.available && p.encode) {
                break;
            }
        }
    }
    return p;
}

}  // namespace

void adla_vision_set_model_path(const char * path) {
    vision_procs & p = procs();
    if (p.set_model_path) {
        p.set_model_path(path);
    }
}

bool adla_vision_build(const char * path) {
    vision_procs & p = procs();
    if (!p.build || !path) {
        return false;
    }
    const char * out_dir = std::getenv("GGML_ADLA_OUTPUT_DIR");
    if (!out_dir || !out_dir[0]) {
        return false;
    }
    static std::mutex build_mu;
    static std::set<std::string> built;
    const std::string key = std::string(path) + "\n" + out_dir;
    {
        std::lock_guard<std::mutex> lock(build_mu);
        if (built.count(key)) {
            return true;
        }
    }
    const int rc = p.build(path, out_dir);
    if (rc != 0) {
        // A runtime-only build has no compiler: the backend stub returns -1.
        // A real host compiler failure is logged by the backend.
        return false;
    }
    {
        std::lock_guard<std::mutex> lock(build_mu);
        built.insert(key);
    }
    std::fprintf(stderr, "adla-vision: host tower artifacts written to %s\n", out_dir);
    return true;
}

void adla_vision_unload() {
    vision_procs & p = procs();
    if (p.unload) {
        p.unload();
    }
}

bool adla_vision_available(int n_pos, int gw, int gh) {
    vision_procs & p = procs();
    return p.available ? p.available(n_pos, gw, gh) != 0 : false;
}

bool adla_vision_encode(const float * inp, const int32_t * pos, int n_pos,
                        int gw, int gh, float * out) {
    vision_procs & p = procs();
    return p.encode ? p.encode(inp, pos, n_pos, gw, gh, out) == 0 : false;
}

bool adla_vision_available_mcpm47(int n_merge) {
    vision_procs & p = procs();
    return p.mcpm47_available ? p.mcpm47_available(n_merge) != 0 : false;
}

bool adla_vision_encode_mcpm47(const float * inp, int pw, int ph, int n_merge, float * out) {
    vision_procs & p = procs();
    return p.mcpm47_encode ? p.mcpm47_encode(inp, pw, ph, n_merge, out) == 0 : false;
}
