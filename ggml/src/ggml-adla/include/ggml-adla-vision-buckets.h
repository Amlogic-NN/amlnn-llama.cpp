// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

// Patch buckets of the Qwen3-VL vision tower.
//
// The builder writes ONE artifact with one subgraph per bucket, ordered
// ascending like this table; the runtime picks the smallest bucket that covers
// the image and pads the remaining rows (the additive mask covers the padding).
// Both sides read the table from here so the artifact and the selector can never
// disagree.
#pragma once

// 1024 = 32x32 patches (512x512 image), 2304 = 48x48 (768x768),
// 4096 = 64x64 (1024x1024 image). 4096 is the hard maximum: it is included in
// the production build (its pooled plan needs ~24 GiB simulated DRAM at compile
// time) and the runtime rejects any image grid beyond 64x64 patches. Images
// larger than 1024x1024 stay on the CPU tower instead of being fed to an
// out-of-range NPU graph.
static const int ADLA_VT_BUCKETS[] = { 1024, 2304, 4096 };
static const int ADLA_VT_BUCKET_COUNT = 3;
static const int ADLA_VT_MAX_SIDE = 64;
static const int ADLA_VT_MAX_PATCHES = ADLA_VT_MAX_SIDE * ADLA_VT_MAX_SIDE;

// Bucket side (patches per row/column): 32, 48, 64.
static inline int adla_vt_bucket_side(int n_pos) {
    int s = 1;
    while (s * s < n_pos) s++;
    return s;
}

// Index of the smallest bucket that covers n_pos, -1 when none does.
// `with_4096` keeps the compile/test paths in sync with the builder.
static inline int adla_vt_pick_bucket(int n_pos, bool with_4096) {
    const int n = with_4096 ? ADLA_VT_BUCKET_COUNT : ADLA_VT_BUCKET_COUNT - 1;
    for (int i = 0; i < n; i++) {
        if (ADLA_VT_BUCKETS[i] >= n_pos) return i;
    }
    return -1;
}

// The buckets a build emits: ascending, 4096 only when asked for.
static inline int adla_vt_build_buckets(int * out, int max_out, bool with_4096) {
    const int n = with_4096 ? ADLA_VT_BUCKET_COUNT : ADLA_VT_BUCKET_COUNT - 1;
    int k = 0;
    for (int i = 0; i < n && k < max_out; i++) out[k++] = ADLA_VT_BUCKETS[i];
    return k;
}
