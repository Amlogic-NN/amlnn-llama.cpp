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


// Shape placeholders of the serialized plan.
//
// A plan is written before the run is known, so a shape entry may stand for a
// value that only exists later: M (the ubatch size) or C (the context length),
// including C rounded up to even for 4096-aligned KV rows. These constants are
// the encoding of that promise and they live only in the plan format: ITensor
// always holds a concrete shape.
//
// Every shape in the ggml-adla code, outside the ggml tensors themselves, is
// NHWC (ADLA order).
#ifndef ADLA_GRAPH_PLAN_SHAPE_H
#define ADLA_GRAPH_PLAN_SHAPE_H

#include <cstdint>
#include <vector>

namespace ggml_adla::graph {

// 0xffffe000: replaced by the ubatch size of the run.
constexpr int32_t kPlanShapeM = -8192;
// 0xffffc000: replaced by the context length of the model.
constexpr int32_t kPlanShapeC = -16384;
// 0xffffa000: context length rounded up to an even number. A 2048-byte KV row
// (Qwen3: 1024 f16 values) then starts every K/V tensor on a 4096-byte boundary,
// the ggml ADLA buffer alignment, so the graph pool and the ggml KV block have
// the same per-tensor offsets and total size.
constexpr int32_t kPlanShapeCEven = -24576;
// Lowest placeholder value; anything at or below it is a placeholder.
constexpr int32_t kPlanShapeDynamicMin = -16384;

constexpr bool plan_shape_is_placeholder(int32_t value) {
    return value <= kPlanShapeDynamicMin;
}

// Replace the placeholders in place and return true when every entry ended up
// concrete. A placeholder left unresolved is a plan mismatch, not a default.
inline bool plan_shape_resolve(std::vector<int32_t> & shape, int32_t m, int32_t c) {
    bool ok = true;
    for (int32_t & v : shape) {
        if (v == kPlanShapeM) {
            v = m;
        } else if (v == kPlanShapeC) {
            v = c;
        } else if (v == kPlanShapeCEven) {
            v = (c + 1) & ~1;
        } else if (plan_shape_is_placeholder(v)) {
            ok = false;
        }
    }
    return ok;
}

}  // namespace ggml_adla::graph

#endif
