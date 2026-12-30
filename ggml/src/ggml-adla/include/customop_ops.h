// SPDX-License-Identifier: MIT
/*
 * Copyright (c) 2026 The ggml authors
 * Portions Copyright (c) 2026 Amlogic, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

// Runtime side of the model-specific custom operators.
//
// A compiled graph may carry ICustomExtensionOperator nodes; the nnsdk2 session has to
// be told about their callbacks before the first amlnn_run. This header is what
// the nnsdk runtime layer (../ggml-adla-runtime.cpp) includes: nnsdk types
// only, no compiler3 header and no ggml type.
//
// Modes: 0 (off) | 1 (add) | 2 (rms) | 3 (both); the fused GDN groups (and
// CexSolveTri) are pinned on.

#pragma once

#include <cstddef>
#include <cstdint>

// nnsdk2 custom-op callback types (pure C declarations; safe on host builds).
#include "nnsdk2_custom_op.h"

int adla_customop_mode();
bool adla_customop_enabled();
bool adla_customop_add_mode();
bool adla_customop_rms_mode();
// GDN group fusion. When on, the group graphs carry CexSolveTri nodes and the
// runtime must register that callback even when the FP32 modes above stay off.
bool adla_gdn_fuse_enabled();

// Cache-key suffix for the active custom mode ("" when off).
const char * adla_customop_key_suffix();

// Vision tower (mmproj) path: when GGML_ADLA_VTOWER is on, the tower graphs
// carry CexMRoPE nodes and the runtime registers that callback.
bool adla_mrope_enabled();

// The process-lifetime amlnn_custom_op table (valid until amlnn_destroy), in
// the order [CexFp32Add, CexNormMul, CexSolveTri, CexMRoPE].
amlnn_custom_op * adla_customop_ops(uint32_t * n_ops);

// One-shot init of the op table (idempotent).
void adla_customop_prepare();
