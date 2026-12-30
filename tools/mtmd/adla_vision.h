// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

#pragma once

#include <cstdint>

#ifdef GGML_USE_ADLA

// Qwen3-VL vision tower on the ADLA NPU: one artifact per patch bucket, looked up
// in GGML_ADLA_OUTPUT_DIR by file name. Implementation: ggml/src/ggml-adla/.
// The tower artifact is named after the mmproj identity
// (<general.name>_<quant>_vtower<n_pos>.adla), so announce the mmproj path
// before asking for availability.
void adla_vision_set_model_path(const char * path);

// Host compiler builds: compile the multi-subgraph NPU tower for this mmproj
// into GGML_ADLA_OUTPUT_DIR. No-op on builds without the compiler.
bool adla_vision_build(const char * path);

// Release the NPU tower contexts (unbind, free the driver memory, destroy them).
// Called when the clip context that named the mmproj is freed.
void adla_vision_unload();

bool adla_vision_available(int n_pos, int gw, int gh);
bool adla_vision_encode(const float * inp, const int32_t * pos, int n_pos,
                        int gw, int gh, float * out);

// MiniCPM-V 4.7 (minicpmv4_7) tower: inp [pw*ph, 1152] post patch+PE in grid
// order, out [(pw/n_merge)*(ph/n_merge), 1024]. n_merge selects the form
// (2 = the "-4x" mmproj, 4 = the vit_merger mmproj) and is part of the artifact
// name, so both mmprojs can live in one output directory.
bool adla_vision_available_mcpm47(int n_merge);
bool adla_vision_encode_mcpm47(const float * inp, int pw, int ph, int n_merge, float * out);

#ifdef __cplusplus
// While set, clip_encode builds the CPU vision graph only up to the post
// patch+PE input tensor and returns that tensor. This is the production input
// extraction for the NPU tower, not an environment switch.
extern bool clip_adla_vision_input;
#endif

#endif // GGML_USE_ADLA
