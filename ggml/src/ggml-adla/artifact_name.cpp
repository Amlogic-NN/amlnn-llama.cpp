// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

/* artifact_name.cpp - artifact file names derived from the GGUF identity.
 *
 * The rule matches src/llama-model.cpp (adla_publish_model_name) so the text
 * artifacts and the towers share one namespace:
 *   general.name, anything not alphanumeric and not '.' -> '_'
 *   + '_' + the quantisation tag, lower case, no spaces
 */
#include "artifact_name.h"

#include <cctype>
#include <cstdint>
#include <cstdio>

#include "gguf.h"

// Same spellings as llama_ftype_name() in src/llama-model-loader.cpp, lower
// case and without spaces. The towers are F16 or Q8_0 in practice; anything
// else keeps a deterministic numeric tag instead of guessing.
static const char * quant_tag(int64_t ftype) {
    switch (ftype) {
        case 0:  return "f32";
        case 1:  return "f16";
        case 2:  return "q4_0";
        case 3:  return "q4_1";
        case 7:  return "q8_0";
        case 8:  return "q5_0";
        case 9:  return "q5_1";
        case 10: return "q2_k";
        case 11: return "q3_k_s";
        case 12: return "q3_k_m";
        case 13: return "q3_k_l";
        case 14: return "q4_k_s";
        case 15: return "q4_k_m";
        case 16: return "q5_k_s";
        case 17: return "q5_k_m";
        case 18: return "q6_k";
        case 32: return "bf16";
        default: return nullptr;
    }
}

std::string adla_gguf_identity(const char * gguf_path) {
    if (!gguf_path || !gguf_path[0]) return std::string();

    // metadata only: reading the whole mmproj (200 MB - 800 MB) just to get two
    // KV pairs would cost seconds at startup
    gguf_init_params ip{};
    ip.no_alloc = true;
    ip.ctx = nullptr;
    gguf_context * ctx = gguf_init_from_file(gguf_path, ip);
    if (!ctx) return std::string();

    std::string name;
    const int64_t kn = gguf_find_key(ctx, "general.name");
    if (kn >= 0 && gguf_get_kv_type(ctx, kn) == GGUF_TYPE_STRING) {
        name = gguf_get_val_str(ctx, kn);
    }
    int64_t ftype = -1;
    const int64_t kf = gguf_find_key(ctx, "general.file_type");
    if (kf >= 0 && gguf_get_kv_type(ctx, kf) == GGUF_TYPE_UINT32) {
        ftype = (int64_t) gguf_get_val_u32(ctx, kf);
    }
    gguf_free(ctx);

    if (name.empty()) return std::string();
    for (char & c : name) {
        const unsigned char u = (unsigned char) c;
        if (!isalnum(u) && c != '.') c = '_';
    }
    if (ftype >= 0) {
        name += "_";
        if (const char * q = quant_tag(ftype)) {
            name += q;
        } else {
            name += "ft" + std::to_string(ftype);
        }
    }
    return name;
}

std::string adla_derived_artifact_name(const char * gguf_path, const char * tag, int n_pos) {
    std::string stem = adla_gguf_identity(gguf_path);
    if (stem.empty()) {
        // no identity: keep naming after the file, which is what pre-identity
        // artifacts on a board are called
        stem = gguf_path ? std::string(gguf_path) : std::string("mmproj");
        const size_t slash = stem.find_last_of("/\\");
        if (slash != std::string::npos) stem = stem.substr(slash + 1);
        const size_t dot = stem.find_last_of('.');
        if (dot != std::string::npos && dot > 0) stem = stem.substr(0, dot);
    }
    std::string out = stem + "_" + (tag ? tag : "artifact");
    if (n_pos > 0) out += std::to_string(n_pos);
    return out + ".adla";
}